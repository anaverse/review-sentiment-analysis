"""One text completion through the Anthropic API."""
from __future__ import annotations

import os


def complete(model: str, system: str, user: str, max_tokens: int = 400) -> str:
    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise SystemExit("Set ANTHROPIC_API_KEY to classify or draft replies.")
    import anthropic  # imported here so the report runs without the SDK installed

    msg = anthropic.Anthropic().messages.create(
        model=model, max_tokens=max_tokens, system=system,
        messages=[{"role": "user", "content": user}],
    )
    return msg.content[0].text.strip()
