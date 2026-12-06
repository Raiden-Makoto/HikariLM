"""JoyCaption: an image captioner, not a chat model.

JoyCaption Beta One (fancyfeast/llama-joycaption-beta-one-hf-llava) is a LLaVA model, SigLIP2
with Llama 3.1 8B, trained to write captions for training picture models. It is not offered as
a chat model; it reads pictures (Settings, Read pictures with) and writes LoRA captions.

It is prompted the way its makers do: the system prompt from its model card, and one of the
caption prompts from the official Space (fancyfeast/joy-caption-beta-one, app.py), word for
word, picked by caption type and length, with the Space's extra options appended. Sampling as
the model card: temperature 0.6, top_p 0.9, up to 512 new tokens. Its prompt must start with
one <bos> only (the card warns that two make it worse), and its Llama 3.1 needs "llama3" RoPE
scaling, which mlx-vlm's llava does not build: mlx_worker sees to both.

Only copies that kept the vision tower can caption: mlx-vlm conversions (vision_config in their
config). mlx-lm conversions drop it and cannot see a picture at all.
"""

from __future__ import annotations

import re

SYSTEM = "You are a helpful image captioner."
SAMPLING = {"temperature": 0.6, "top_p": 0.9}
MAX_TOKENS = 512
SUGGESTED = "n0kovo/llama-joycaption-beta-one-hf-llava-mlx-8Bit"
NAME = re.compile(r"joy[-_ ]?caption", re.IGNORECASE)

# From the official Space: [any length, a word count, a length word] for each caption type.
CAPTION_TYPES = {
    "Descriptive": [
        "Write a detailed description for this image.",
        "Write a detailed description for this image in {word_count} words or less.",
        "Write a {length} detailed description for this image.",
    ],
    "Straightforward": [
        "Write a straightforward caption for this image. Begin with the main subject and medium. Mention pivotal elements—people, objects, scenery—using confident, definite language. Focus on concrete details like color, shape, texture, and spatial relationships. Show how elements interact. Omit mood and speculative wording. If text is present, quote it exactly. Note any watermarks, signatures, or compression artifacts. Never mention what's absent, resolution, or unobservable details. Vary your sentence structure and keep the description concise, without starting with “This image is…” or similar phrasing.",
        "Write a straightforward caption for this image within {word_count} words. Begin with the main subject and medium. Mention pivotal elements—people, objects, scenery—using confident, definite language. Focus on concrete details like color, shape, texture, and spatial relationships. Show how elements interact. Omit mood and speculative wording. If text is present, quote it exactly. Note any watermarks, signatures, or compression artifacts. Never mention what's absent, resolution, or unobservable details. Vary your sentence structure and keep the description concise, without starting with “This image is…” or similar phrasing.",
        "Write a {length} straightforward caption for this image. Begin with the main subject and medium. Mention pivotal elements—people, objects, scenery—using confident, definite language. Focus on concrete details like color, shape, texture, and spatial relationships. Show how elements interact. Omit mood and speculative wording. If text is present, quote it exactly. Note any watermarks, signatures, or compression artifacts. Never mention what's absent, resolution, or unobservable details. Vary your sentence structure and keep the description concise, without starting with “This image is…” or similar phrasing.",
    ],
    "Stable Diffusion Prompt": [
        "Output a stable diffusion prompt that is indistinguishable from a real stable diffusion prompt.",
        "Output a stable diffusion prompt that is indistinguishable from a real stable diffusion prompt. {word_count} words or less.",
        "Output a {length} stable diffusion prompt that is indistinguishable from a real stable diffusion prompt.",
    ],
    "Danbooru tag list": [
        "Generate only comma-separated Danbooru tags (lowercase_underscores). Strict order: `artist:`, `copyright:`, `character:`, `meta:`, then general tags. Include counts (1girl), appearance, clothing, accessories, pose, expression, actions, background. Use precise Danbooru syntax. No extra text.",
        "Generate only comma-separated Danbooru tags (lowercase_underscores). Strict order: `artist:`, `copyright:`, `character:`, `meta:`, then general tags. Include counts (1girl), appearance, clothing, accessories, pose, expression, actions, background. Use precise Danbooru syntax. No extra text. {word_count} words or less.",
        "Generate only comma-separated Danbooru tags (lowercase_underscores). Strict order: `artist:`, `copyright:`, `character:`, `meta:`, then general tags. Include counts (1girl), appearance, clothing, accessories, pose, expression, actions, background. Use precise Danbooru syntax. No extra text. {length} length.",
    ],
    "Booru-like tag list": [
        "Write a list of Booru-like tags for this image.",
        "Write a list of Booru-like tags for this image within {word_count} words.",
        "Write a {length} list of Booru-like tags for this image.",
    ],
}
LENGTHS = ("any", "very short", "short", "medium-length", "long", "very long")

# Extra options from the official Space, word for word.
NAME_OPTION = "If there is a person/character in the image you must refer to them as {name}."
NO_RESOLUTION = "Do NOT mention the image's resolution."
FOR_PICTURE_MODEL = ("Your response will be used by a text-to-image model, so avoid useless meta phrases like "
                     "“This image shows…”, \"You are looking at...\", etc.")
NO_FIXED_TRAITS = ("Do NOT include information about people/characters that cannot be changed (like ethnicity, "
                   "gender, etc), but do still include changeable attributes (like hair style).")


def is_captioner(model: str, config: dict | None = None) -> bool:
    """A JoyCaption, by its name or (for n-Arno's copies) its model type."""
    return bool(NAME.search(model or "")) or str((config or {}).get("model_type", "")).lower() == "llava_joycaption"


def can_see(config: dict | None) -> bool:
    """mlx-vlm copies keep the vision tower; mlx-lm ones lose it and see nothing."""
    return "vision_config" in (config or {})


def cannot_load(config: dict | None) -> str:
    """Why mlx-vlm cannot load this copy, or "". Its llava knows the model type "llava" only, and
    refuses a rope_scaling other than linear in its text config; the llama3 scaling a copy may keep
    is put back by mlx_worker after loading instead."""
    config = config or {}
    if str(config.get("model_type", "")).lower() != "llava":
        return f"declares the model type {config.get('model_type')!r}, which only a fork of mlx-vlm loads."
    scaling = (config.get("text_config") or {}).get("rope_scaling")
    if isinstance(scaling, dict) and scaling.get("type") != "linear":
        return "keeps Llama 3.1's rope_scaling in its config, which mlx-vlm's llava refuses to load."
    return ""


def build_prompt(caption_type: str, length: str = "long", extras: tuple[str, ...] = (), name: str = "") -> str:
    """The Space's build_prompt: the template row for the length, the extras after it."""
    if length == "any":
        row = 0
    elif str(length).isdigit():
        row = 1
    else:
        row = 2
    prompt = CAPTION_TYPES[caption_type][row]
    if extras:
        prompt += " " + " ".join(extras)
    return prompt.format(name=name or "{NAME}", length=length, word_count=length)


# What HikariLM asks it for: a picture read for a chat model (text in it quoted exactly), or a
# reference picture described for drawing.
PURPOSES = {
    "code": ("Straightforward", "any", (NO_RESOLUTION,)),
    "look": ("Descriptive", "long", (FOR_PICTURE_MODEL, NO_RESOLUTION)),
}


def messages(purpose: str, image: str) -> list[dict]:
    caption_type, length, extras = PURPOSES.get(purpose, PURPOSES["code"])
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": build_prompt(caption_type, length, extras), "images": [image]}]
