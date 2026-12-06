# HikariLM plan

What is coming, in order. What is already in is in the README and the release notes (6.0.1-alpha is
the latest).

- **v6**: LoRA files from this Mac (6.0.0-alpha), on the base 4B only.

## Recommended models

Any MLX model works; these are the ones to start with. Get one with
`~/.hikarilm/venv/bin/hf download <repo>`. Sizes are the download.

| For | Model | Repo | Download |
|---|---|---|---|
| Everyday chat, thinking or not | Qwen3 8B | `mlx-community/Qwen3-8B-4bit` | 4.6 GB |
| Dense reasoning, math, step-by-step analysis | DeepSeek R1 8B | `mlx-community/DeepSeek-R1-0528-Qwen3-8B-4bit` | 4.6 GB |
| Code | Qwen2.5 Coder 7B | `mlx-community/Qwen2.5-Coder-7B-Instruct-4bit` | 4.3 GB |
| Reading pictures | Gemma 3 12B | `mlx-community/gemma-3-12b-it-4bit` | 8.1 GB |
| Drawing pictures | FLUX.2 klein 4B | `mlx-community/FLUX.2-Klein-4B-4bit` | 4.6 GB |
| Drawing, more detail | FLUX.2 klein 9B | `mlx-community/flux2-klein-9b-4bit` | 9.5 GB |
| Drawing with LoRAs | FLUX.2 klein base 4B | `mflux-community/flux-2-klein-base-4b-mflux-q4` | 4.6 GB |
| Speech to text | Whisper large-v3 turbo | `mlx-community/whisper-large-v3-turbo-asr-fp16` | 1.6 GB |
| Speech to text, smaller | Whisper small | `mlx-community/whisper-small-asr-fp16` | 0.5 GB |
| Reading aloud | Kokoro 82M | `mlx-community/Kokoro-82M-bf16` | 0.4 GB |
| Optional: BitNet | Any BitNet model | `<bitnet model>` | varies |

- **Qwen3 8B** follows *Let models think* in Settings: off, it answers straight away (quick
  questions, "what is the square root of 4761"); on, it works things out first. One download for both.
- **DeepSeek R1** is the one for dense reasoning: hard math, proofs, logic, and analysis that
  has to be worked through step by step. It always thinks, at length, and that long chain of
  thought is what makes it better than Qwen3 there. On simple questions it thinks far longer
  than it needs to; use Qwen3 with thinking off for those. It is not given the Python tool:
  given the calculator, it thought about it and never called it, so it works the math out in
  its reasoning.
- **Qwen2.5 Coder** for the code editor and code questions. It does not think, and is not
  given the Python tool.
- **Gemma 3 12B** reads attached pictures and reference pictures, and chats too. It and Qwen3
  8B call the Python tool.
- **FLUX.2 klein**: the 4B is the one to take with less than 18 GB of RAM, the 9B with more. The
  base 4B is slower (50 steps) and is the one LoRAs draw on.
- **Kokoro** reads answers aloud, beside the chat model. **Whisper** writes down what you say;
  only mlx-community's `-asr-` Whisper repos work (the others have no tokenizer).
- **BitNet** models are optional: 1.58-bit weights, small for their size class. None is
  recommended over the others; any one HikariLM runs will do (the Falcon3 and Falcon-E
  1.58-bit family, Microsoft's `microsoft/bitnet-b1.58-2B-4T`). They get no tools.
- Nomic's `nomic-embed-text-v1.5` (about 0.55 GB) is downloaded by HikariLM itself, for finding
  earlier chats; nothing to do.
- **Not recommended: gpt-oss.** gpt-oss is not recommended due to outdated and not tested.

## Rules that carry over

Macs with Apple Silicon only, everything in MLX, on the Mac. The models from their makers'
official weights (or mlx-community's and mflux-community's MLX copies), not fine-tunes. One large
model in memory at a time, RAM first, nothing written to disk until Save, and chats, notes and
settings keep working across each upgrade. No tests folder: what is checked is checked on the Mac.

## Open checks

- [x] In the page: a question that wants a plot ("plot y = x² from -3 to 3") shows *Ran Python*
  with the code, the output and the picture, and the plot is still there after reopening the chat.
  An answer from 4.8 still shows its *Calculated:* line.
- [x] Any new recommended chat model: try the Python tool with it first; one that does not call
  it well goes in `tools.POOR_CALLERS`.

## Notes from earlier releases

Found while building them, and worth knowing before changing them:

- **macOS 27 and scipy.** macOS 27's loader refuses scipy 1.15 and older (`__DATA/__thread_bss has
  a zero-fill section type, but offset field is not zero`,
  [scipy#25635](https://github.com/scipy/scipy/issues/25635)); on Python 3.10 that is the newest
  scipy pip can get. So `python-venv` (the Python tool) is made with Python 3.11 or newer and
  asks for `scipy>=1.16.3`, and so is `voice-venv`.
- **The Python tool's sandbox.** Homebrew and python.org Pythons are framework builds: their
  `python3.x` is a launcher that resolves its own folder and starts `Python.app` with
  posix_spawn, so the sandbox lets the folders above the venv be looked up and lets that
  interpreter start. Gemma 3 writes its call as a ```` ```tool_call ```` block of JSON.
- **Kokoro** (mlx-audio 0.6.4, misaki 0.9.4). mlx-audio pins `mlx==0.32.4`, wants transformers
  5.14 or newer, and does not install misaki. `misaki[en]` would bring torch, so misaki's English
  parts are installed one by one, with spaCy's `en_core_web_sm` 3.8.0 (misaki would otherwise
  download it on first use). misaki needs Python 3.12 or older: `voice-venv` is made with 3.11 or
  3.12. Kokoro's config has no model_type, so it is loaded with `model_type="kokoro"`; 24 kHz;
  the 28 American and British English voices are offered.
- **Whisper** (mlx-audio 0.6.4) reads its tokenizer with transformers' `WhisperProcessor` from the
  model's folder, so only mlx-community's `-asr-` repos work; `whisper-large-v3-turbo` and
  `whisper-small-mlx` are weights only. It hears 30 seconds at a time; parts that are silence are
  skipped, since Whisper makes words up for them.

## More LoRAs (v6)

LoRA files from this Mac, on the base 4B. Hugging Face LoRAs on the base 4B are already in. A picture with a LoRA is drawn by
mflux's own command, `mflux-generate-flux2` (`mflux-generate-flux2-edit` with reference pictures),
from a JSON config passed with `--config-from-conf`, the way LoRAs were tried with mflux; it loads
the model with the LoRA for each picture. mflux bakes a LoRA into the model when it loads, and on
a saved q4 model the baked layers become 8-bit; DoRA files do not load.

### Already in: 5.9.9

- [x] **No trigger word needed.** A LoRA's trigger word is optional: empty puts nothing in front of
  the prompt, and the LoRA list and look-up say so.
- [x] **Prompt with tags**, for LoRAs trained on booru tags (`1girl, blue_hair, school_uniform`)
  rather than sentences, for whoever has a second model that turns sentences into tags. Each LoRA
  has the switch in Settings; with it on, the button by Options says *Make tags*, and the model
  the user picked under Settings, *Make tags with*, turns the box into tags to read and edit
  before drawing, the way Rewrite works (undo puts the words back). It is asked "Convert this to
  danbooru tags: …" (the form such taggers take), with what the vision model saw in a reference
  picture added, and its answer is cleaned to one comma-separated list. The trigger word, if any,
  still goes in front. Nothing is recommended or picked for it; it is the user's own model.
- [x] A tagger has to be an MLX model HikariLM lists, like any chat model; one converted by the
  user goes in `~/.hikarilm/models`. (BooruNL, for one, is a Qwen3.5 fine-tune: that is converted
  with mlx-vlm, since mlx-lm's converter drops Qwen3.5's vision part and HikariLM runs a model
  whose config has one with mlx-vlm.)
- [x] **LoRA pictures through mflux's command**, `mflux-generate-flux2 --config-from-conf <json>`,
  as above. Stopping a picture ends the command too (the worker runs in a process group of its own).
- [x] On the Mac: draw with a LoRA (with and without a reference picture), and with a tag LoRA.

### Already in: 5.9.9v2 (fixes)

- [x] The code editor opens `.jsonl` and `.jsonc` files.
- [x] The MLX and picture venvs are made with Python 3.11 or newer and ask for `scipy>=1.16.3`, so
  an old scipy 1.15.3 (which macOS 27 cannot load) is upgraded; scipy is imported once to check.
- [x] Code editor: the open file, and project files the message names (up to 8), go with every
  message, so the model sees what it changes; it may change several files, one block each.
- [x] **Apply all** goes through a reply's files one by one (review, then *Save and next*).
- [x] Apply: a block holding nearly the whole file replaces it without a model; when a model has
  to fit an edit in, `/api/apply` sends only the file and the edit, in a context sized for both.

### Already in: 6.0.0-alpha (your own LoRA files, on the base 4B; JoyCaption)

LoRAs are for FLUX.2 klein base 4B only. HikariLM does not check or offer them on the distilled
4B; anyone who draws with one there does it at their own risk.

- [x] *Add a LoRA from this Mac…* in the LoRAs part of Settings: a dialog that searches the whole
  Mac for `.safetensors` files by name (Spotlight's `mdfind`; the home folder is walked where there
  is no Spotlight), or browses any folder. Only folders and `.safetensors` files are listed, and
  only a `.safetensors` file is taken: its header has to read as safetensors and pass the same
  checks as a Hugging Face LoRA (a LoRA, not a DoRA, made for the base 4B), and nothing in it is
  run. Files over 4 GB are refused as whole models. It is copied to `~/.hikarilm/loras/`, so moving
  the original does not lose it; adding the same file again is refused; Remove deletes the copy.
- [x] The trigger word comes from the file when its trainer saved one (kohya's `ss_tag_frequency`).
  A LoRA does not always have one, so with none found there is none, and the user can type one.
- [x] Listed in the same picker as the Hugging Face ones, ready as soon as it is added;
  everything else (strength, trigger word, *Prompt with tags*) as for those.
- [x] **JoyCaption is a captioner, not a chat model** (`helper/joycaption.py`). It is left out of
  the chat models and offered only under Settings, *Read pictures with*, and for LoRA captions on
  `/setup/lora`; a chat sent to one is refused. It is prompted as its makers do: the model card's
  system prompt ("You are a helpful image captioner."), the official Space's caption prompts word
  for word (*Straightforward* for a picture read for a chat, *Descriptive*, long, for a reference
  picture, with the Space's "used by a text-to-image model" and "do not mention resolution"
  options; *Danbooru tag list* for tag captions), and the card's sampling (temperature 0.6, top_p
  0.9, 512 new tokens).
- [x] **HikariLM converts JoyCaption itself** (`hikarilm joycaption`, `helper/joycaption_convert.py`):
  it downloads the original, `fancyfeast/llama-joycaption-beta-one-hf-llava` (about 16 GB), and
  converts it with the MLX venv's stock mlx-vlm to 8-bit in `~/.hikarilm/models/JoyCaption-Beta-One-8bit`
  (the language model; mlx-vlm keeps the vision tower and projector as they are). Copies made by
  others are not used, and the start window and Settings say so: mlx-lm ones (`enet45/…`) dropped
  the vision tower, `n0kovo/…-mlx-8Bit` dropped the llama3 scaling and changed the makers' template,
  and n-Arno's declare `llava_joycaption`, which only his mlx-vlm fork loads.
- [x] **Llama 3.1's RoPE scaling put back.** mlx-vlm 0.8.3's llava builds plain RoPE and refuses
  the original's `llama3` `rope_scaling`, and without it 35 of the 64 frequency bands are wrong.
  The conversion reads a copy of the config without it and keeps it as `hikarilm_rope_scaling`;
  the worker (and `make_captions.py`) puts mlx-vlm's own `Llama3RoPE` on every layer with it. Its
  frequencies match transformers' llama3 formula exactly.
- [x] **Prompted the way the model card does it**: the makers' own chat template, given the
  messages as plain text. mlx-vlm's llava format makes the content a list with an image part, which
  that template cannot take (`'list object' has no attribute 'replace'`); it puts the picture's
  token in itself and writes no `<bos>`, so tokenizing adds the one (two make it caption worse,
  the card warns).
- [ ] On the Mac: `hikarilm joycaption`, then caption a few pictures with it, in *Read pictures
  with* and with `make_captions.py`.
- [x] README, `__version__ = "6.0.0-alpha"`, tag `v6.0.0-alpha`.

### Already in: 6.0.1-alpha (fixes)

- [x] `hikarilm joycaption` no longer converts to 8-bit only: the user picks 4-bit, 8-bit or full
  precision (bf16) with `--bits 4`, `8` or `full`, or is asked. Each goes in its own folder,
  `JoyCaption-Beta-One-4bit`, `-8bit` or `-bf16`.
- [x] `__version__ = "6.0.1-alpha"`, tag `v6.0.1-alpha`.
