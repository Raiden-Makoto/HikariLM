"""hikarilm joycaption: JoyCaption Beta One from its makers, converted here with mlx-vlm.

Run with the MLX venv's Python (it imports mlx-vlm), with 4, 8 or full. It downloads
fancyfeast/llama-joycaption-beta-one-hf-llava into the Hugging Face cache and converts it, the
language model to 4- or 8-bit or left in full precision (bf16, as the makers ship it); mlx-vlm
keeps the vision tower and projector as they are. It goes in ~/.hikarilm/models, in
JoyCaption-Beta-One-4bit, -8bit or -bf16.

mlx-vlm's llava refuses the "llama3" rope_scaling in the original's text config, so the
conversion reads a copy of the config without it and the converted config keeps it as
hikarilm_rope_scaling, which mlx_worker puts back on every layer after loading.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

ORIGINAL = "fancyfeast/llama-joycaption-beta-one-hf-llava"
CHOICES = {"4": "JoyCaption-Beta-One-4bit", "8": "JoyCaption-Beta-One-8bit", "full": "JoyCaption-Beta-One-bf16"}
GROUP_SIZE = 64
SCALING_KEY = "hikarilm_rope_scaling"


def models_folder() -> Path:
    return Path(os.environ.get("HIKARILM_HOME") or Path.home() / ".hikarilm") / "models"


def staged_config(config: dict) -> dict:
    """The original's config with its llama3 rope_scaling moved where mlx-vlm does not look."""
    config = json.loads(json.dumps(config))
    scaling = (config.get("text_config") or {}).pop("rope_scaling", None)
    if scaling:
        config[SCALING_KEY] = scaling
    return config


def stage(original: Path, folder: Path) -> None:
    """Links to the original's files, and the config mlx-vlm can read."""
    for item in original.iterdir():
        if item.name != "config.json":
            (folder / item.name).symlink_to(item.resolve())
    config = json.loads((original / "config.json").read_text(encoding="utf-8"))
    (folder / "config.json").write_text(json.dumps(staged_config(config), indent=2), encoding="utf-8")


def main(choice: str) -> None:
    from huggingface_hub import snapshot_download
    from mlx_vlm.convert import convert

    if choice not in CHOICES:
        sys.exit(f"Pick 4, 8 or full, not {choice!r}.")
    name = CHOICES[choice]
    out = models_folder() / name
    if (out / "config.json").is_file():
        print(f"{name} is already converted, in {out}.")
        return
    print(f"Downloading {ORIGINAL} (about 16 GB) into the Hugging Face cache.", flush=True)
    original = Path(snapshot_download(ORIGINAL, allow_patterns=["*.json", "*.safetensors", "*.jinja", "*.txt"]))
    if not (original / "config.json").is_file() or not any(original.glob("*.safetensors")):
        sys.exit(f"The download in {original} is incomplete. Run  hikarilm joycaption  again.")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="joycaption-", dir=out.parent) as work:
        staged, converted = Path(work) / "original", Path(work) / name
        staged.mkdir()
        stage(original, staged)
        quantize = choice != "full"
        print(f"Converting to {choice + '-bit' if quantize else 'full precision (bf16)'} with mlx-vlm.", flush=True)
        if quantize:
            convert(str(staged), mlx_path=str(converted), quantize=True, q_bits=int(choice), q_group_size=GROUP_SIZE)
        else:
            convert(str(staged), mlx_path=str(converted), dtype="bfloat16")
        config = json.loads((converted / "config.json").read_text(encoding="utf-8"))
        if SCALING_KEY not in config or quantize != ("quantization" in config):
            sys.exit(f"The converted config in {converted} is not what was asked for; nothing was kept.")
        shutil.move(str(converted), str(out))
    print(f"Done: {out}. Pick {name} in Settings, Read pictures with. The original stays in the Hugging Face "
          f"cache ({original.parent.parent}); delete that folder to free its space.")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "")
