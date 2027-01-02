"""Draft public replies into a Markdown checklist. A person approves and posts them.

Nothing is ever posted from here: the output is a file with one block per review and
an `[ ] approve` box, because a public reply in the brand's name needs a human.
"""
from __future__ import annotations

import logging
from typing import Callable

from .config import Config
from .data import Review

log = logging.getLogger(__name__)


def system_prompt(cfg: Config) -> str:
    rules = "\n".join(f"- {r}" for r in cfg.reply_rules)
    support = f"\n- The support line to offer is: {cfg.support_line}." if cfg.support_line else ""
    return f"""You draft a public reply from {cfg.store_description} to a customer review.
Keep the customer at the center: their experience and their result, not the company.
{rules}{support}
Return only the reply text, with no quotes, preamble or signature."""


def pick(reviews: list[Review], labels: dict[str, dict], min_rating: int) -> list[Review]:
    """Unreplied reviews at or above min_rating, urgent ones first."""
    order = {"high": 0, "medium": 1, "low": 2}
    cands = [r for r in reviews if not r.replied and r.rating >= min_rating]
    return sorted(cands, key=lambda r: (order.get(labels.get(r.id, {}).get("urgency", "low"), 2), r.date))


def draft(reviews: list[Review], labels: dict[str, dict], cfg: Config,
          complete: Callable[..., str] | None = None) -> tuple[str, int, int]:
    """Returns (markdown, drafts written, failures)."""
    if complete is None:
        from .llm import complete
    prompt = system_prompt(cfg)
    written = failed = 0
    blocks = ["# Reply drafts", "", "Tick `[x]` to approve, edit the text in place, then post by hand.", ""]
    for r in reviews:
        lab = labels.get(r.id, {})
        user = f"Customer first name: {r.author.split()[0] if r.author else 'unknown'}\n" \
               f"Sentiment: {lab.get('sentiment', 'unknown')}\n{r.as_prompt()}"
        try:
            # A reply is under 250 tokens; the rest is room for thinking, which counts toward the limit.
            text = complete(cfg.reply_model, prompt, user, max_tokens=8000)
        except Exception as e:
            log.warning("review %s skipped: %s", r.id, e)
            failed += 1
            continue
        written += 1
        blocks += [f"## {r.id} · {r.rating}★ · {lab.get('sentiment', '?')} · {r.title}", "",
                   f"> {r.body}", "", "- [ ] approve", "", text, ""]
    return "\n".join(blocks), written, failed
