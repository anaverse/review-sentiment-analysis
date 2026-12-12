"""Store settings: what the store sells, which themes to tag, and the reply voice.

Everything brand-specific lives in a TOML file so the code stays generic.
"""
from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_CONFIG = Path(__file__).resolve().parent.parent / "config.example.toml"


@dataclass
class Config:
    store_description: str
    themes: list[str]
    backend: str = "claude"            # or "jev"
    classify_model: str = "claude-haiku-5-5"
    jev_model: str = "jev-latest"
    reply_model: str = "claude-sonnet-5-5"
    support_line: str = ""
    reply_rules: list[str] = field(default_factory=list)


def load(path: str | Path | None = None) -> Config:
    p = Path(path) if path else DEFAULT_CONFIG
    data = tomllib.loads(p.read_text())
    store, models, replies = data["store"], data.get("models", {}), data.get("replies", {})
    return Config(
        store_description=store["description"],
        themes=list(store["themes"]),
        backend=models.get("backend", Config.backend),
        classify_model=models.get("classify", Config.classify_model),
        jev_model=models.get("jev", Config.jev_model),
        reply_model=models.get("replies", Config.reply_model),
        support_line=replies.get("support_line", ""),
        reply_rules=list(replies.get("rules", [])),
    )
