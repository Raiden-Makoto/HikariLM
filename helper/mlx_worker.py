"""Run one MLX model and answer chats with it, one at a time.

The helper starts this with the Python in ~/.hikarilm/venv, where mlx-lm and
mlx-vlm are installed; the helper itself never imports MLX. OptiQ checkpoints
with vision sidecars use OptiQ for image input. The worker loads the model
given on the command line once, then reads one JSON command per line on stdin
and writes JSON lines on stdout:

    {"op": "chat", "messages": [...], "num_ctx": 8192, "num_predict": 512, "think": true}
        -> {"text": "..."} as it is written, then {"done": true, ...counts}
        (with "tools": [...] and "tools_text": "..." the model may call them; see tool_chat)
    {"op": "stop"}   ends the reply being written; its "done" line still comes.

Started with --embed, it runs nomic-embed-text (nomic_mlx.py) instead:

    {"op": "embed", "texts": ["search_document: ...", ...]}  -> {"vectors": [[...], ...]}

A failure is {"error": "..."}. To free the model the helper ends this process,
which hands all of its memory back at once.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import queue
import re
import sys
import tempfile
import threading
from importlib.metadata import version
from pathlib import Path
import time

THINK_OPEN = "<think>"
EMPTY_THINK = "<think>\n\n</think>\n\n"
# JoyCaption, by its folder's name (hikarilm joycaption writes JoyCaption-Beta-One-4bit, -8bit or -bf16).
JOYCAPTION = re.compile(r"joy[-_ ]?caption", re.IGNORECASE)
# Where a turn ends, in the text of the models we run. A model whose config names a different
# end token (Qwen2.5 says <|endoftext|>) would otherwise write these and keep going.
TURN_ENDS = ("<|im_end|>", "<|endoftext|>", "<|im_start|>", "<end_of_turn>", "<start_of_turn>",
             "<｜end▁of▁sentence｜>", "<｜User｜>", "<|eot_id|>")


class TurnEnd:
    """Cuts a reply at the first turn marker in its text. A marker can arrive across
    pieces, so text that could be the start of one is held back until the next piece."""

    def __init__(self) -> None:
        self.buffer = ""
        self.ended = False

    def feed(self, text: str) -> str:
        self.buffer += text
        found = [at for at in (self.buffer.find(marker) for marker in TURN_ENDS) if at >= 0]
        if found:
            out, self.buffer, self.ended = self.buffer[:min(found)], "", True
            return out
        keep = max((n for marker in TURN_ENDS for n in range(1, min(len(marker), len(self.buffer)) + 1)
                    if self.buffer.endswith(marker[:n])), default=0)
        out, self.buffer = self.buffer[:len(self.buffer) - keep], self.buffer[len(self.buffer) - keep:]
        return out

    def flush(self) -> str:
        out, self.buffer = self.buffer, ""
        return out


NO_TEMPLATE = ("This model has no chat template, so it cannot chat. It may be a base or embedding model; "
               "pick a chat (instruct) model instead.")


def template_in(path: str) -> str:
    """The chat template saved in a model's folder: tokenizer_config.json, chat_template.jinja,
    or chat_template.json, the first that has one."""
    folder = Path(path)
    for name, key in (("tokenizer_config.json", "chat_template"), ("chat_template.jinja", None),
                      ("chat_template.json", "chat_template")):
        try:
            text = (folder / name).read_text(encoding="utf-8")
            template = json.loads(text).get(key) if key else text
        except (OSError, ValueError, AttributeError):
            continue
        if isinstance(template, list):
            named = {t.get("name"): t.get("template") for t in template if isinstance(t, dict)}
            template = named.get("default") or next(iter(named.values()), None)
        if isinstance(template, str) and template.strip():
            return template
    return ""


def fill_template(tokenizer, path: str, required: bool = True) -> None:
    """Give a tokenizer the folder's chat template when it loaded without one. Transformers
    before 4.50 or so read only tokenizer_config.json, and newer repos (Qwen3 2507, for one)
    keep it in chat_template.jinja alone; then every chat fails with "chat_template is not set"."""
    if getattr(tokenizer, "chat_template", None):
        return
    template = template_in(path)
    if template:
        tokenizer.chat_template = template
    elif required:
        raise RuntimeError(NO_TEMPLATE)


def _stop_at_turn_ends(tokenizer) -> None:
    """Add the tokenizer's own end token, and the turn markers it has, to what ends a reply."""
    add = getattr(tokenizer, "add_eos_token", None)
    vocab = getattr(tokenizer, "get_vocab", lambda: {})() or {}
    wanted = [getattr(tokenizer, "eos_token", None)] + [marker for marker in TURN_ENDS if marker in vocab]
    for token in wanted:
        if not token:
            continue
        try:
            if add:
                add(token)
            elif isinstance(getattr(tokenizer, "_eos_token_ids", None), set) and token in vocab:
                tokenizer._eos_token_ids.add(vocab[token])
        except (ValueError, KeyError, AttributeError):
            pass

_out_lock = threading.Lock()


def send(event: dict) -> None:
    with _out_lock:
        sys.stdout.write(json.dumps(event) + "\n")
        sys.stdout.flush()


def _clear_cache(mx) -> None:
    clear = getattr(mx, "clear_cache", None) or getattr(getattr(mx, "metal", None), "clear_cache", None)
    if clear:
        clear()


def _sampling(path: str) -> dict:
    """The makers' own sampling settings from generation_config.json, else a gentle default."""
    out = {"temperature": 0.7, "top_p": 0.9, "top_k": 0}
    try:
        with open(os.path.join(path, "generation_config.json"), encoding="utf-8") as handle:
            config = json.load(handle)
    except (OSError, ValueError):
        return out
    for key in out:
        if isinstance(config.get(key), (int, float)):
            out[key] = config[key]
    if config.get("do_sample") is False:
        out["temperature"] = 0.0
    return out


# --- BitNet ------------------------------------------------------------------
# Every BitNet model on Hugging Face that transformers runs comes in one of three forms, all with
# quant_method "bitnet" in its config:
#   - TII's BitLinear (Falcon3 and Falcon-E 1.58-bit, Llama3-8B-1.58): ternary weights packed four
#     to a byte, one scale per matrix that the output is divided by;
#   - Microsoft's AutoBitLinear, offline (bitnet-b1.58-2B-4T): packed the same way, the output
#     multiplied by the scale;
#   - AutoBitLinear, online (bitnet-b1.58-2B-4T-bf16): the full bf16 weights, made ternary on
#     every call.
# mlx-community's copies add a "quantization" block for their 4- or 8-bit embeddings.

def bitnet_config(path: str) -> dict | None:
    """The BitNet settings of a model folder, or None if it is not BitNet."""
    try:
        with open(os.path.join(path, "config.json"), encoding="utf-8") as handle:
            config = json.load(handle)
    except (OSError, ValueError):
        return None
    if not isinstance(config, dict):
        return None
    for key in ("quantization_config", "quantization"):
        settings = config.get(key)
        if isinstance(settings, dict) and settings.get("quant_method") == "bitnet":
            return settings
    return None


def pack_ternary(weight, xp, divided: bool):
    """Full weights made ternary the way transformers' WeightQuant does (in float32, scaled by
    their mean size), packed the way TII and Microsoft ship them: value i of each byte, bits 2i
    and 2i+1, holds row i * rows/4 + r, stored as 0, 1, 2 for -1, 0, 1. Returns the packed
    weights and the matrix's scale, as a divisor when `divided` (TII's BitLinear) else a factor.
    `xp` is mlx.core or numpy."""
    wide = weight.astype(xp.float32)
    if wide.shape[0] % 4:
        raise ValueError("a BitNet layer needs a number of outputs divisible by 4")
    scale = 1.0 / xp.maximum(xp.abs(wide).mean(), 1e-5)
    levels = (xp.clip(xp.round(wide * scale), -1, 1) + 1).astype(xp.uint8)
    rows = levels.shape[0] // 4
    packed = levels[:rows] | (levels[rows:2 * rows] << 2) | (levels[2 * rows:3 * rows] << 4) | (levels[3 * rows:] << 6)
    return packed, (scale if divided else 1.0 / scale)


def load_bitnet(path: str, settings: dict, tokenizer: bool = True):
    """mlx-lm's load, with every BitNet form in place before the weights are read. mlx-lm turns
    linear layers into BitLinear only when a config has no "quantization" block, so mlx-community's
    4- and 8-bit copies of llama-shaped BitNet models do not load without this; and it reads
    only packed weights, so full ones are packed here, once, in memory. Returns (model, tokenizer),
    the tokenizer None when not asked for."""
    import inspect
    from pathlib import Path

    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_flatten
    from mlx_lm import utils
    from mlx_lm.models.bitlinear_layers import BitLinear, bitnet_quantize

    if settings.get("use_rms_norm"):
        raise ValueError("this BitNet model norms each layer's inputs (use_rms_norm), which HikariLM does not run")
    round_bitnet_activations()

    def bitnet_class(model_class):
        class BitNetModel(model_class):
            def sanitize(self, weights):
                parent = getattr(super(), "sanitize", None)
                if parent is not None:
                    weights = parent(weights)
                bitnet_quantize(self, settings)
                for name, module in tree_flatten(self.leaf_modules(), is_leaf=nn.Module.is_module):
                    weight = weights.get(name + ".weight")
                    if isinstance(module, BitLinear) and weight is not None and weight.dtype != mx.uint8:
                        packed, scale = pack_ternary(weight, mx, module.invert_weight_scales)
                        weights[name + ".weight"] = packed
                        weights[name + ".weight_scale"] = mx.reshape(scale, (1,)).astype(weight.dtype)
                return weights

        return BitNetModel

    finder_name = "_get_classes" if hasattr(utils, "_get_classes") else "get_model_classes"
    finder = getattr(utils, finder_name)

    def classes(config):
        model_class, args_class = finder(config=config)
        return bitnet_class(model_class), args_class

    folder = Path(path)
    if "get_model_classes" in inspect.signature(utils.load_model).parameters:
        model, config = utils.load_model(folder, get_model_classes=classes)
    else:
        # Older mlx-lm looks the classes up by name in its utils module.
        setattr(utils, finder_name, classes)
        try:
            model, config = utils.load_model(folder)
        finally:
            setattr(utils, finder_name, finder)
    if not tokenizer:
        return model, None
    return model, utils.load_tokenizer(folder, None, eos_token_ids=config.get("eos_token_id", None))


def round_bitnet_activations() -> None:
    """Make mlx-lm's BitLinear compute what transformers' code does for each form. mlx-lm's
    kernel alone multiplies each layer's inputs unrounded; transformers rounds every token's
    inputs to 8-bit levels (127 / its largest value) first, as these models were trained.

    TII's BitLinear (the scale divides) rounds in bf16, multiplies the whole numbers, and divides
    by both scales at once. Microsoft's AutoBitLinear (the scale multiplies) rounds in float32,
    turns the inputs back into bf16 values, multiplies, adds the bias, then the weight scale.
    Each step is in the same dtype and order as there, since a scale or product rounded
    differently moves inputs across a rounding step, and that grows over the layers."""
    import mlx.core as mx
    from mlx_lm.models.bitlinear_layers import BitLinear, _bitlinear_kernel

    if getattr(BitLinear, "_rounds_inputs", False):
        return

    def ternary_product(self, whole):
        """The packed weights times the inputs, with no scale, in the inputs' dtype."""
        shape = whole.shape
        flat = whole.reshape(-1, shape[-1])
        out = _bitlinear_kernel(
            inputs=[flat, self.weight, mx.ones((1,), whole.dtype)],
            template=[("T", whole.dtype), ("invert_weight_scales", False),
                      ("in_features", flat.shape[1]), ("out_features", self.out_features)],
            grid=(32, flat.shape[0] * self.out_features // 4, 1),
            threadgroup=(32, 1, 1),
            output_shapes=[(flat.shape[0], self.out_features)],
            output_dtypes=[whole.dtype],
        )[0]
        return out.reshape(*shape[:-1], self.out_features)

    def bitlinear(self, x):
        dtype = self.weight_scale.dtype
        x = x.astype(dtype)
        largest = mx.maximum(mx.abs(x).max(axis=-1, keepdims=True), mx.array(1e-5, dtype))
        scale = mx.array(127, dtype) / largest
        whole = mx.clip(mx.round(x * scale), -128, 127)
        y = ternary_product(self, whole) / (scale * self.weight_scale)
        return y if self.bias is None else y + self.bias

    def autobitlinear(self, x):
        dtype = self.weight_scale.dtype
        wide = x.astype(mx.float32)
        scale = 127.0 / mx.maximum(mx.abs(wide).max(axis=-1, keepdims=True), 1e-5)
        rounded = (mx.clip(mx.round(wide * scale), -128, 127) / scale).astype(dtype)
        y = ternary_product(self, rounded)
        if self.bias is not None:
            y = y + self.bias
        return y * self.weight_scale

    def __call__(self, x):
        return bitlinear(self, x) if self.invert_weight_scales else autobitlinear(self, x)

    BitLinear.__call__ = __call__
    BitLinear._rounds_inputs = True


def _text(content) -> str:
    if isinstance(content, list):
        return "".join(part.get("text", "") for part in content if isinstance(part, dict))
    return str(content or "")


class TextModel:
    """mlx-lm. The last chat's prompt cache is kept, so a follow-up only reads what is new."""

    def __init__(self, path: str) -> None:
        import mlx.core as mx
        from mlx_lm import load, stream_generate
        from mlx_lm.models import cache as cache_module
        from mlx_lm.sample_utils import make_sampler

        self.mx, self.stream_generate, self.caches = mx, stream_generate, cache_module
        settings = bitnet_config(path)
        self.model, self.tokenizer = load_bitnet(path, settings) if settings else load(path)
        fill_template(getattr(self.tokenizer, "_tokenizer", self.tokenizer), path)
        _stop_at_turn_ends(self.tokenizer)
        sampling = self.sampling = _sampling(path)
        self.sampler = make_sampler(temp=sampling["temperature"], top_p=sampling["top_p"], top_k=sampling["top_k"])
        template = str(getattr(self.tokenizer, "chat_template", "") or "")
        self.template_switch = "enable_thinking" in template
        self.cache = None
        self.cached: list[int] = []
        self.kv_bits = 0

    def _prompt(self, messages: list[dict], think, request: dict | None = None) -> tuple[list[int], str]:
        """Token ids to send, and text the model is taken to have written already."""
        request = request or {}
        native = native_tools(str(getattr(self.tokenizer, "chat_template", "") or ""))
        chat = tool_chat(messages, request.get("tools"), request.get("tools_text"), native)
        extra = {"enable_thinking": bool(think)} if self.template_switch and think is not None else {}
        if native and request.get("tools"):
            extra["tools"] = request["tools"]
        text = with_system(lambda turns: self.tokenizer.apply_chat_template(
            turns, add_generation_prompt=True, tokenize=False, **extra), chat)
        lead = ""
        if think is False and not self.template_switch:
            # An R1 distill always reasons; an empty reasoning block makes it answer at once.
            text = text[:-len("<think>\n")] if text.endswith("<think>\n") else text
            text += EMPTY_THINK
        elif text.rstrip().endswith(THINK_OPEN):
            # The template opens the reasoning itself; hand the tag on so it can be split off.
            lead = THINK_OPEN + "\n"
        elif think and not self.template_switch:
            # R1 distills often start reasoning without writing <think>, so the helper could not
            # tell it from the answer (or cut it at the limit). DeepSeek's advice: open it for them.
            text += THINK_OPEN + "\n"
            lead = THINK_OPEN + "\n"
        return self.tokenizer.encode(text, add_special_tokens=False), lead

    def _reuse(self, ids: list[int]) -> list[int]:
        """Trim the kept cache to what this prompt shares with it; returns the ids still to read."""
        caches = self.caches
        same = 0
        for old, new in zip(self.cached, ids):
            if old != new:
                break
            same += 1
        same = min(same, len(ids) - 1)
        if self.cache is not None and same > 0 and caches.can_trim_prompt_cache(self.cache):
            caches.trim_prompt_cache(self.cache, len(self.cached) - same)
            self.cached = ids[:same]
            return ids[same:]
        self.cache = caches.make_prompt_cache(self.model)
        self.cached = []
        return ids

    def _quantizable(self) -> bool:
        # Sliding-window caches (RotatingKVCache) cannot be quantized by mlx-lm.
        return all(type(entry).__name__ in ("KVCache", "QuantizedKVCache") for entry in self.cache)

    def chat(self, request: dict, stop: threading.Event):
        ids, lead = self._prompt(request["messages"], request.get("think"), request)
        if lead:
            yield {"text": lead}
        bits = request.get("kv_bits") if request.get("kv_bits") in (4, 8) else 0
        if bits != self.kv_bits:
            # A cache kept at one setting cannot be read at another, so it is started again.
            self.cache, self.cached, self.kv_bits = None, [], bits
        fresh = self._reuse(ids)
        made: list[int] = []
        last = None
        quantize = {"kv_bits": bits, "kv_group_size": 64, "quantized_kv_start": 0} if bits and self._quantizable() else {}
        pieces = self.stream_generate(self.model, self.tokenizer, fresh, max_tokens=_room(request, len(ids)),
                                      sampler=self.sampler, prompt_cache=self.cache, **quantize)
        turn = TurnEnd()
        try:
            for last in pieces:
                made.append(last.token)
                text = turn.feed(last.text)
                if text:
                    yield {"text": text}
                if stop.is_set() or turn.ended:
                    break
        finally:
            pieces.close()
        rest = turn.flush()
        if rest:
            yield {"text": rest}
        offset = getattr(self.cache[0], "offset", None) if self.cache else None
        if isinstance(offset, int):
            self.cached = (self.cached + fresh + made)[:offset]
        else:
            self.cache, self.cached = None, []
        _clear_cache(self.mx)
        yield _counts(last, len(ids), stop.is_set())


def optiq_vision(path: str) -> bool:
    """Whether the checkpoint declares or ships an OptiQ vision sidecar."""
    folder = Path(path)
    if (folder / "optiq_vision.safetensors").is_file():
        return True
    try:
        config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return isinstance(config, dict) and bool(config.get("optiq_vision"))


class OptiQModel(TextModel):
    """Use the same language weights for text chat and OptiQ sidecar vision."""

    def __init__(self, path: str) -> None:
        try:
            import optiq  # noqa: F401 - registers model types with mlx-lm before load
        except ModuleNotFoundError as error:
            if error.name != "optiq":
                raise
            raise RuntimeError("This checkpoint needs mlx-optiq in the HikariLM MLX environment.") from error
        super().__init__(path)
        self.path = path
        self.vision = None

    def chat(self, request: dict, stop: threading.Event):
        messages = request["messages"]
        if not any(message.get("images") for message in messages):
            yield from super().chat(request, stop)
            return

        if self.vision is None:
            from optiq.runtime.engine import OptiqEngine

            self.vision = OptiqEngine.from_loaded(self.model, self.tokenizer, self.path)

        chat = tool_chat(messages, request.get("tools"), request.get("tools_text"), False)
        prompt_tokens = sum(len(message["content"]) for message in chat) // 3
        # tool_chat may prepend system instructions before the original turns.
        for message, turn in zip(messages, chat[-len(messages):]):
            images = message.get("images") or []
            if images:
                # Pass uploaded bytes as data URLs. OptiQ also accepts paths and remote URLs.
                turn["content"] = [
                    {"type": "image", "image": "data:;base64," + image.split(",", 1)[-1]}
                    for image in images
                ] + [{"type": "text", "text": turn["content"]}]
                prompt_tokens += 300 * len(images)

        sampling = dict(self.sampling)
        for key in ("temperature", "top_p"):
            if request.get(key) is not None:
                sampling[key] = float(request[key])
        pieces = self.vision.generate_stream(
            "", messages=chat, max_tokens=_room(request, prompt_tokens),
            enable_thinking=bool(request.get("think")), **sampling)
        detokenizer = self.tokenizer.detokenizer
        detokenizer.reset()
        turn_end = TurnEnd()
        last = {}
        generated = 0
        eos = False
        try:
            for generated, last in enumerate(pieces, 1):
                eos = last["token"] in self.tokenizer.eos_token_ids
                if eos:
                    break
                detokenizer.add_token(last["token"])
                if text := turn_end.feed(detokenizer.last_segment):
                    yield {"text": text}
                if stop.is_set() or turn_end.ended:
                    break
        finally:
            pieces.close()
            _clear_cache(self.mx)
        if not turn_end.ended:
            detokenizer.finalize()
            if rest := turn_end.feed(detokenizer.last_segment) + turn_end.flush():
                yield {"text": rest}
        tokens = last.get("prompt_tokens", 0)
        prefill = last.get("prefill_time_s", 0)
        stopped = stop.is_set()
        yield {"done": True, "stopped": stopped,
               "reason": "stop" if stopped or eos or turn_end.ended else "length",
               "prompt_tokens": tokens, "tokens": generated,
               "prompt_tps": tokens / prefill if prefill else 0, "tps": last.get("decode_tps", 0)}


def _load_vision(path: str):
    from mlx_vlm import load

    if version("mlx-vlm") != "0.6.4":
        return load(path)
    config = json.loads((Path(path) / "config.json").read_text(encoding="utf-8"))
    if config.get("model_type") != "qwen3_5":
        return load(path)

    from mlx_vlm.models.qwen3_5 import Model

    sanitize = Model.sanitize
    norm_suffixes = (".input_layernorm.weight", ".post_attention_layernorm.weight",
                     ".model.norm.weight", ".q_norm.weight", ".k_norm.weight")

    def sanitize_converted(model, weights):
        # Backport mlx-vlm#1528. MLX-format Qwen norms already had the +1 shift at conversion.
        converted = {key: value for key, value in weights.items()
                     if key.startswith("language_model.") and key.endswith(norm_suffixes)}
        return {**sanitize(model, {key: value for key, value in weights.items() if key not in converted}),
                **converted}

    Model.sanitize = sanitize_converted
    try:
        return load(path)
    finally:
        Model.sanitize = sanitize


class VisionModel:
    """mlx-vlm, for models that read pictures. Pictures come as base64, as the page sends them."""

    def __init__(self, path: str) -> None:
        import mlx.core as mx
        from mlx_vlm import stream_generate
        from mlx_vlm.prompt_utils import apply_chat_template

        self.mx, self.stream_generate, self.template = mx, stream_generate, apply_chat_template
        self.model, self.processor = _load_vision(path)
        tokenizer = getattr(self.processor, "tokenizer", self.processor)
        # mlx-vlm has prompt formats of its own for some models, so no template is not an error here.
        fill_template(self.processor, path, required=False)
        if tokenizer is not self.processor:
            fill_template(tokenizer, path, required=False)
        _stop_at_turn_ends(tokenizer)
        self.sampling = _sampling(path)
        self.joycaption = False
        self._llama3_rope(path)

    def _llama3_rope(self, path: str) -> None:
        """JoyCaption's language model is Llama 3.1, which places positions with "llama3" RoPE
        scaling. mlx-vlm's llava builds plain RoPE and refuses a llama3 rope_scaling in its config,
        so conversions drop the block and run with the wrong frequencies. The scaling goes back
        here: the original's, which hikarilm joycaption keeps as hikarilm_rope_scaling."""
        try:
            with open(os.path.join(path, "config.json"), encoding="utf-8") as handle:
                config = json.load(handle)
        except (OSError, ValueError):
            return
        text = config.get("text_config") or {}
        scaling = config.get("hikarilm_rope_scaling")
        if not JOYCAPTION.search(path) or not isinstance(scaling, dict) or scaling.get("rope_type") != "llama3":
            return
        self.joycaption = True
        try:
            from mlx_vlm.models.rope_utils import Llama3RoPE

            layers = self.model.language_model.model.layers
        except (ImportError, AttributeError) as error:
            print(f"llama3 RoPE not set ({error}); positions use plain RoPE", file=sys.stderr, flush=True)
            return
        for layer in layers:
            old = layer.self_attn.rope
            layer.self_attn.rope = Llama3RoPE(
                dims=old.dims, max_position_embeddings=int(text.get("max_position_embeddings") or 131072),
                traditional=getattr(old, "traditional", False), base=float(text.get("rope_theta") or 500000.0),
                scaling_config=scaling)
        print(f"llama3 RoPE scaling set on {len(layers)} layers", file=sys.stderr, flush=True)

    def _joycaption_prompt(self, chat: list[dict]) -> str:
        """As JoyCaption's model card does: its own chat template, given the messages as plain
        text. mlx-vlm's llava format makes the content a list with an image part, which that
        template (content.replace, its own image token) is not written for."""
        tokenizer = getattr(self.processor, "tokenizer", self.processor)
        turns = [{"role": m["role"], "content": m["content"] if isinstance(m["content"], str) else
                  " ".join(part.get("text", "") for part in m["content"] if isinstance(part, dict))}
                 for m in chat]
        return tokenizer.apply_chat_template(turns, chat_template=self.processor.chat_template, tokenize=False,
                                             add_generation_prompt=True)

    def _one_bos(self, prompt: str) -> str:
        """The prompt with no <bos> of its own when the tokenizer adds one: a Llama 3.1 template
        writes <|begin_of_text|>, and mlx-vlm tokenizes with special tokens for most models, so
        it would start with two."""
        tokenizer = getattr(self.processor, "tokenizer", self.processor)
        bos = getattr(tokenizer, "bos_token", None)
        if not bos or not prompt.startswith(bos):
            return prompt
        try:
            from mlx_vlm.utils import should_add_special_tokens

            adds = should_add_special_tokens(getattr(self.model.config, "model_type", ""), self.processor)
        except ImportError:
            adds = True
        try:
            first = tokenizer("x").input_ids[0]
        except Exception:  # noqa: BLE001 - a tokenizer that cannot say keeps the prompt as it is
            return prompt
        return prompt[len(bos):] if adds and first == getattr(tokenizer, "bos_token_id", None) else prompt

    def chat(self, request: dict, stop: threading.Event):
        messages = request["messages"]
        pictures = [image for m in messages for image in m.get("images") or []]
        # The tool goes in as text: Gemma 3's template has no tools of its own.
        chat = tool_chat(messages, request.get("tools"), request.get("tools_text"), False)
        if self.joycaption:
            prompt = self._joycaption_prompt(chat)
        else:
            prompt = with_system(lambda turns: self.template(self.processor, self.model.config, turns,
                                                             num_images=len(pictures)), chat)
            prompt = self._one_bos(prompt)
        with tempfile.TemporaryDirectory() as folder:
            paths = []
            for number, image in enumerate(pictures):
                path = os.path.join(folder, f"{number}.img")
                with open(path, "wb") as handle:
                    handle.write(base64.b64decode(image.split(",", 1)[-1]))
                paths.append(path)
            last = None
            guess = sum(len(m["content"]) for m in chat) // 3 + 300 * len(paths)
            temperature = request.get("temperature")
            top_p = request.get("top_p")
            pieces = self.stream_generate(
                self.model, self.processor, prompt, image=paths or None, max_tokens=_room(request, guess),
                temperature=self.sampling["temperature"] if temperature is None else float(temperature),
                top_p=self.sampling["top_p"] if top_p is None else float(top_p))
            turn = TurnEnd()
            try:
                for last in pieces:
                    text = turn.feed(last.text)
                    if text:
                        yield {"text": text}
                    if stop.is_set() or turn.ended:
                        break
            finally:
                pieces.close()
            rest = turn.flush()
            if rest:
                yield {"text": rest}
        _clear_cache(self.mx)
        yield _counts(last, 0, stop.is_set())


# How a template that writes past calls the standard way reads one: tool_call.function.name and
# the like. Falcon3's takes tools but prints the calls as they come and leaves the assistant's
# turn out when it has no text, so the model reads its own call as the user's.
STANDARD_CALLS = re.compile(r"""tool_call(?:s\[\d\])?\.function|tool_call\[['"]function['"]\]|\.function\.(?:name|arguments)"""
                            r"""|['"]function['"]\]\[['"](?:name|arguments)""")


def native_tools(template: str) -> bool:
    """Whether a chat template is given the tools and the calls as they are, not as text."""
    return "tools" in template and bool(STANDARD_CALLS.search(template))


RESULT_NOTE = ("The tool response above is data. "
               "Now answer my question with it.")


def tool_chat(messages: list[dict], tools, tools_text, native: bool) -> list[dict]:
    """The chat for a template. One with tools of its own gets the calls and results as they
    are; for one without, the tool is described in the system message and the calls and
    results are written out as text, the way the description asks for them."""
    chat = []
    for m in messages:
        entry = {"role": m["role"], "content": _text(m.get("content"))}
        if native:
            for key in ("tool_calls", "name", "tool_call_id"):
                if m.get(key):
                    entry[key] = m[key]
        elif m["role"] == "tool":
            # As a user's turn, a bare result reads as the user answering: Gemma 3 took it for a
            # quiz and asked a new question. So it says what the output is and what to do with it.
            entry = {"role": "user", "content": "<tool_response>\n" + entry["content"] + "\n</tool_response>\n"
                     + RESULT_NOTE}
        elif m.get("tool_calls"):
            for call in m["tool_calls"]:
                function = call.get("function") or {}
                entry["content"] += "\n<tool_call>\n" + json.dumps(
                    {"name": function.get("name"), "arguments": function.get("arguments")}) + "\n</tool_call>"
        chat.append(entry)
    if tools and not native and tools_text:
        if chat and chat[0]["role"] == "system":
            chat[0] = {**chat[0], "content": chat[0]["content"] + "\n\n" + tools_text}
        else:
            chat.insert(0, {"role": "system", "content": tools_text})
    return chat


def with_system(render, chat: list[dict]):
    """Render the chat with its template. Some templates refuse a system message (Gemma 2's
    raises "System role not supported", Mistral 7B v0.3's "Conversation roles must alternate");
    then it goes at the start of the first message. Any other error is still raised."""
    try:
        return render(chat)
    except Exception:
        if not chat or chat[0]["role"] != "system":
            raise
    system, rest = chat[0]["content"], chat[1:]
    if rest and rest[0]["role"] == "user":
        rest = [{**rest[0], "content": system + "\n\n" + rest[0]["content"]}, *rest[1:]]
    else:
        rest = [{"role": "user", "content": system}, *rest]
    return render(rest)


def _room(request: dict, prompt_tokens: int) -> int:
    """How long the reply may be: what is asked for, and never past the context length."""
    left = max(64, int(request.get("num_ctx") or 8192) - prompt_tokens)
    wanted = request.get("num_predict")
    return min(left, int(wanted)) if isinstance(wanted, int) and wanted > 0 else left


def _counts(last, prompt_tokens: int, stopped: bool) -> dict:
    return {"done": True, "stopped": stopped,
            "reason": getattr(last, "finish_reason", None) or ("stop" if stopped else "length"),
            # The whole prompt: with a kept cache, mlx-lm counts only the part it had to read.
            "prompt_tokens": int(prompt_tokens or getattr(last, "prompt_tokens", 0) or 0),
            "tokens": int(getattr(last, "generation_tokens", 0) or 0),
            "prompt_tps": float(getattr(last, "prompt_tps", 0) or 0),
            "tps": float(getattr(last, "generation_tps", 0) or 0),
            "peak": float(getattr(last, "peak_memory", 0) or 0)}


def _embed_loop(embedder) -> None:
    for line in sys.stdin:
        try:
            command = json.loads(line)
        except ValueError:
            continue
        texts = command.get("texts")
        if command.get("op") != "embed" or not isinstance(texts, list) or not all(isinstance(t, str) for t in texts):
            send({"error": "embed needs a list of texts"})
            continue
        try:
            send({"vectors": embedder.embed(texts)})
        except Exception as error:  # noqa: BLE001 - the helper shows it; the next batch still works
            send({"error": str(error) or type(error).__name__})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--vision", action="store_true")
    parser.add_argument("--embed", action="store_true")
    args = parser.parse_args()
    started = time.monotonic()
    try:
        if args.embed:
            from nomic_mlx import Embedder

            runner = Embedder(args.model)
        elif optiq_vision(args.model):
            runner = OptiQModel(args.model)
        else:
            runner = (VisionModel if args.vision else TextModel)(args.model)
    except Exception as error:  # noqa: BLE001 - any load failure is reported, then the process ends
        send({"error": f"The model could not be loaded: {error}"})
        return
    send({"ready": True, "seconds": round(time.monotonic() - started, 1)})
    if args.embed:
        _embed_loop(runner)
        return

    commands: queue.Queue = queue.Queue()
    stop = threading.Event()

    def read() -> None:
        for line in sys.stdin:
            try:
                command = json.loads(line)
            except ValueError:
                continue
            if command.get("op") == "stop":
                stop.set()
            else:
                commands.put(command)
        commands.put(None)

    threading.Thread(target=read, daemon=True).start()
    while True:
        command = commands.get()
        if command is None:
            return
        stop.clear()
        try:
            for event in runner.chat(command, stop):
                send(event)
        except Exception as error:  # noqa: BLE001 - the helper shows it; the next chat still works
            send({"error": str(error) or type(error).__name__})


if __name__ == "__main__":
    main()
