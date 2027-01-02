"""One text completion through the Anthropic API."""
from __future__ import annotations

import os


def _answer(msg, max_tokens: int) -> str:
    """The text of a reply. Newer models can put thinking blocks before it, and that
    thinking counts toward max_tokens, so a low limit can end a reply before any text."""
    if msg.stop_reason == "max_tokens":
        raise ValueError(f"The model's reply was cut off at max_tokens={max_tokens} (thinking counts toward it). Raise the limit.")
    text = "".join(b.text for b in msg.content if b.type == "text").strip()
    if msg.stop_reason == "refusal" or not text:
        raise ValueError(f"The model gave no usable answer (stop_reason: {msg.stop_reason}).")
    return text


def complete(model: str, system: str, user: str, max_tokens: int = 8000) -> str:
    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise SystemExit("Set ANTHROPIC_API_KEY to classify or draft replies.")
    import anthropic  # imported here so the report runs without the SDK installed

    msg = anthropic.Anthropic().messages.create(
        model=model, max_tokens=max_tokens, system=system,
        messages=[{"role": "user", "content": user}],
    )
    return _answer(msg, max_tokens)
