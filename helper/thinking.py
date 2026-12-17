"""Thinking, kept short.

A thinking model can reason for thousands of tokens before it answers, and a
small local model can loop there until the context runs out. So the helper
counts the thinking as it streams. At the limit it stops the model, then asks the
same model again with thinking turned off and the reasoning so far handed to
it, so the model answers at once instead of starting to think from the top.

Models that can think (their template says so) get `think` set explicitly, so
their reasoning arrives apart from the answer. Older templates (an R1 distill, say)
write it into the answer between <think> and </think>; that part is split off
here, so the page sees one shape either way.
"""

from __future__ import annotations

import re

DEFAULTS = {"enabled": True, "budget": 2048}
LOWEST, HIGHEST = 128, 32768
OPEN, CLOSE = "<think>", "</think>"
GEMMA_OPEN, GEMMA_CLOSE = "<|channel>thought\n", "<channel|>"
TAGS = {OPEN: CLOSE, GEMMA_OPEN: GEMMA_CLOSE}


def clean(raw) -> dict:
    """Blank budget means no limit; a missing one means the default."""
    raw = raw if isinstance(raw, dict) else {}
    budget = raw.get("budget", DEFAULTS["budget"])
    if budget is not None:
        try:
            budget = min(max(int(budget), LOWEST), HIGHEST)
        except (TypeError, ValueError):
            budget = DEFAULTS["budget"]
    return {"enabled": raw.get("enabled", True) is not False, "budget": budget}


def can_think(shown: dict | None) -> bool:
    return "thinking" in ((shown or {}).get("capabilities") or [])


def _levels_only(model: str) -> bool:
    # gpt-oss always thinks; it takes a level instead of on and off.
    return "gpt-oss" in model.lower()


# Models that reason before every answer, even with thinking off: an R1 distill's
# template has no switch, and gpt-oss only goes down to "low". Too slow and wordy
# for a short job such as rewriting a picture prompt.
ALWAYS_THINKS = re.compile(r"deepseek[-_ ]?r1|qwq|gpt-oss|magistral|reason|thinking", re.IGNORECASE)


def always_thinks(model: str) -> bool:
    return bool(ALWAYS_THINKS.search(str(model).rsplit("/", 1)[-1]))


def off(model: str):
    return "low" if _levels_only(model) else False


def think_value(model: str, shown: dict | None, settings: dict):
    """What to send as `think`, or None to leave it out (a model that cannot think
    refuses the field)."""
    if not can_think(shown):
        return None
    return True if settings["enabled"] else off(model)


def answer_now(messages: list[dict], thought: str) -> list[dict]:
    """The same chat, with the cut-off reasoning given back on the last message."""
    last = dict(messages[-1])
    last["content"] = (last.get("content") or "") + (
        "\n\n[What follows is your own reasoning about this request, not a message from the user and not an "
        "earlier answer. It was cut off at the thinking limit:]\n" + thought.strip() +
        "\n[Stop reasoning now. Using the reasoning above and everything given above it, write the final answer.]")
    return messages[:-1] + [last]


def without_thinking(text: str) -> str:
    """An answer with its <think>...</think> parts taken out, and everything before a
    stray </think>. A reply that never got past its thinking (it ran out of tokens
    first) has no answer at all."""
    split = InlineThink()
    _, answer = split.feed(text)
    _, rest = split.flush()
    return (answer + rest).strip()


def _half_tag(text: str, tag: str = CLOSE) -> int:
    """How many trailing characters could be the start of the closing tag."""
    return next((n for n in range(min(len(tag) - 1, len(text)), 0, -1) if tag.startswith(text[-n:])), 0)


class InlineThink:
    """Splits thinking tags out of streamed answer text, including Gemma's thought channel.
    Tags may arrive cut across pieces, so a possible half tag is held back.

    Some templates open the <think> themselves, so the model's text starts inside its
    reasoning and only a </think> shows where it ends; a model can also close its
    reasoning twice. So a </think> in the answer means the answer so far was reasoning
    (a <think> later in an answer is left as text):
    feed then puts this piece's part in the thinking, and take_back() returns what
    was already handed out as answer."""

    def __init__(self) -> None:
        self.state = "start"
        self.buffer = ""
        self.close_tag = CLOSE
        self.shown = ""          # answer handed out since the last </think>
        self.taken_back = ""
        self.closed = False      # a </think> went by, so the answer's leading blank lines go

    def feed(self, text: str) -> tuple[str, str]:
        """Returns (thinking, answer) for this piece."""
        self.buffer += text
        thought, answer = "", ""
        while True:
            if self.state == "start":
                lead = self.buffer.lstrip()
                if not lead or any(tag.startswith(lead) and lead != tag for tag in TAGS):
                    break
                opening = next((tag for tag in TAGS if lead.startswith(tag)), None)
                if opening:
                    self.close_tag = TAGS[opening]
                    self.state, self.buffer = "thinking", lead[len(opening):]
                else:
                    self.state = "answer"
                    if self.closed:
                        self.buffer = lead
            if self.state == "thinking":
                end = self.buffer.find(self.close_tag)
                if end < 0:
                    keep = _half_tag(self.buffer, self.close_tag)
                    thought += self.buffer[:len(self.buffer) - keep]
                    self.buffer = self.buffer[len(self.buffer) - keep:]
                    break
                thought += self.buffer[:end]
                self.closed = True
                self.state, self.buffer = "start", self.buffer[end + len(self.close_tag):]
                continue
            closes = self.buffer.find(CLOSE)
            if closes >= 0:
                self.taken_back += self.shown
                thought += (answer + self.buffer[:closes]).replace(OPEN, "")
                answer, self.shown, self.closed = "", "", True
                self.state, self.buffer = "start", self.buffer[closes + len(CLOSE):]
                continue
            keep = _half_tag(self.buffer)
            answer += self.buffer[:len(self.buffer) - keep]
            self.buffer = self.buffer[len(self.buffer) - keep:]
            break
        self.shown += answer
        return thought, answer

    def take_back(self) -> str:
        """Answer text handed out earlier that a later </think> showed was reasoning."""
        out, self.taken_back = self.taken_back, ""
        return out

    def flush(self) -> tuple[str, str]:
        rest, self.buffer = self.buffer, ""
        return (rest, "") if self.state == "thinking" else ("", rest)
