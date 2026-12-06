"""hikarilm joycaption: JoyCaption Beta One from its makers, converted here with mlx-vlm.

Run with the MLX venv's Python (it imports mlx-vlm). It downloads
fancyfeast/llama-joycaption-beta-one-hf-llava into the Hugging Face cache and converts it to
8-bit (the language model only; mlx-vlm keeps the vision tower and projector as they are) in
~/.hikarilm/models/JoyCaption-Beta-One-8bit.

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
NAME = "JoyCaption-Beta-One-8bit"
BITS = 8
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


def main() -> None:
    from huggingface_hub import snapshot_download
    from mlx_vlm.convert import convert

    out = models_folder() / NAME
    if (out / "config.json").is_file():
        print(f"{NAME} is already converted, in {out}.")
        return
    print(f"Downloading {ORIGINAL} (about 16 GB) into the Hugging Face cache.", flush=True)
    original = Path(snapshot_download(ORIGINAL, allow_patterns=["*.json", "*.safetensors", "*.jinja", "*.txt"]))
    if not (original / "config.json").is_file() or not any(original.glob("*.safetensors")):
        sys.exit(f"The download in {original} is incomplete. Run  hikarilm joycaption  again.")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="joycaption-", dir=out.parent) as work:
        staged, converted = Path(work) / "original", Path(work) / NAME
        staged.mkdir()
        stage(original, staged)
        print(f"Converting to {BITS}-bit with mlx-vlm.", flush=True)
        convert(str(staged), mlx_path=str(converted), quantize=True, q_bits=BITS, q_group_size=GROUP_SIZE)
        config = json.loads((converted / "config.json").read_text(encoding="utf-8"))
        if SCALING_KEY not in config or "quantization" not in config:
            sys.exit(f"The converted config in {converted} lacks {SCALING_KEY} or quantization; nothing was kept.")
        shutil.move(str(converted), str(out))
    print(f"Done: {out}. Pick {NAME} in Settings, Read pictures with. The original stays in the Hugging Face "
          f"cache ({original.parent.parent}); delete that folder to free its space.")


if __name__ == "__main__":
    main()
