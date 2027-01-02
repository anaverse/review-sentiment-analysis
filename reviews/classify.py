"""Tag each review with sentiment, themes, urgency and whether it is worth quoting.

Sentiment is judged from the words, not the stars. A 4-star review that complains
about shipping comes back "mixed", which is exactly what a star average hides.

Two backends produce the same labels:
  claude  a prompt that asks for JSON, validated here
  jev     TypeSafe's Jev (System One) model: typed questions in, typed answers with
          probabilities out, so there is no JSON to parse or repair

Labels are cached in a JSONL file keyed by review id, so a re-run only pays for new reviews.
"""
from __future__ import annotations

import json
import logging
from typing import Any, Callable

from .config import Config
from pathlib import Path

from .data import Review, append_label

log = logging.getLogger(__name__)

SENTIMENTS = {"positive", "neutral", "negative", "mixed"}
URGENCIES = {"low", "medium", "high"}
Labeler = Callable[[Review], dict]

# Shared wording, so both backends are asked the same thing.
SENTIMENT_OPTIONS = {
    "positive": "Happy overall; any complaint is trivial.",
    "neutral": "Factual or indifferent; no real praise or complaint.",
    "mixed": "Real praise and a real complaint, e.g. great product but late or damaged delivery.",
    "negative": "Mainly a complaint.",
}
URGENCY_OPTIONS = {
    "high": "Angry, threatens a chargeback or public escalation, reports a broken or dead product, or expects action.",
    "medium": "A real problem that can be resolved.",
    "low": "Nothing to act on.",
}
JUDGE_TEXT = "Judge by what the review says, not by the star rating."


# --- claude: JSON prompt -------------------------------------------------------

def system_prompt(cfg: Config) -> str:
    sent = "\n".join(f'  "{k}": {v}' for k, v in SENTIMENT_OPTIONS.items())
    urg = "\n".join(f'  "{k}": {v}' for k, v in URGENCY_OPTIONS.items())
    return f"""You classify customer reviews for {cfg.store_description}.
Return a JSON object with exactly these fields:

- sentiment, one of:
{sent}
  {JUDGE_TEXT} A 4-star review that complains about shipping is "mixed".
- themes: the subset of {cfg.themes} that the review actually addresses. Empty array if none.
- urgency, one of:
{urg}
- quote_worthy: true only for a specific, vivid positive line that marketing could reuse. Generic praise is false.

Return only the JSON object."""


def validate(obj: Any, themes: list[str]) -> dict:
    """Check a label before it is cached. A wrong type or value is an error, never a guess:
    the string "false" must not become a quote, and a garbled urgency must not hide a complaint.
    Themes outside the configured list are dropped so reports stay comparable, but a list
    with themes and none of them known is an error: it would cache as "no themes"."""
    if not isinstance(obj, dict):
        raise ValueError(f"expected a JSON object, got {type(obj).__name__}")
    # Check the type first: a list or object is unhashable and would raise TypeError on `in`.
    if not isinstance(obj.get("sentiment"), str) or obj["sentiment"] not in SENTIMENTS:
        raise ValueError(f"bad sentiment: {obj.get('sentiment')!r}")
    if not isinstance(obj.get("urgency"), str) or obj["urgency"] not in URGENCIES:
        raise ValueError(f"bad urgency: {obj.get('urgency')!r}")
    if not isinstance(obj.get("quote_worthy"), bool):
        raise ValueError(f"quote_worthy must be true or false, got {obj.get('quote_worthy')!r}")
    got = obj.get("themes")
    if not isinstance(got, list) or not all(isinstance(t, str) for t in got):
        raise ValueError(f"themes must be a list of strings, got {got!r}")
    known = [t for t in got if t in themes]
    if got and not known:
        raise ValueError(f"no known themes in {got!r}")
    unknown = [t for t in got if t not in themes]
    if unknown:
        log.warning("dropped theme(s) outside the configured list: %s", ", ".join(unknown))
    label = {"sentiment": obj["sentiment"], "themes": known,
             "urgency": obj["urgency"], "quote_worthy": obj["quote_worthy"]}
    if "confidence" in obj:
        label["confidence"] = obj["confidence"]
    return label


def load_valid_labels(path: str | Path, themes: list[str]) -> dict[str, dict]:
    """Read the label cache and re-check every entry with validate(). The file is append-only
    and the newest line for a review wins, so an entry written by an older version, edited
    by hand, or labelled against a different theme list is dropped (and re-classified on the
    next run) instead of flowing into reports. Unparseable lines are skipped the same way."""
    p = Path(path)
    if not p.exists():
        return {}
    labels: dict[str, dict] = {}
    dropped = 0
    for n, line in enumerate(p.read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
            rid = str(obj["id"])
        except (ValueError, KeyError, TypeError):
            dropped += 1
            log.warning("%s:%d: unreadable cache line skipped", path, n)
            continue
        try:
            labels[rid] = {"id": rid, **validate({k: v for k, v in obj.items() if k != "id"}, themes)}
        except (ValueError, TypeError) as e:
            labels.pop(rid, None)      # the newest entry for this review is bad: classify it again
            dropped += 1
            log.warning("%s:%d: cached label for %s dropped: %s", path, n, rid, e)
    if dropped:
        log.warning("%d cached label(s) failed validation and will be re-classified", dropped)
    return labels


def parse(text: str, themes: list[str]) -> dict:
    """Parse and validate the model's JSON answer."""
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`").removeprefix("json").strip()
    return validate(json.loads(text), themes)


def claude_labeler(cfg: Config, complete: Callable[..., str] | None = None) -> Labeler:
    if complete is None:
        from .llm import complete
    prompt = system_prompt(cfg)
    # The JSON is under 300 tokens; the rest is room for thinking, which counts toward the limit.
    return lambda r: parse(complete(cfg.classify_model, prompt, r.as_prompt(), max_tokens=4000), cfg.themes)


# --- jev: typed questions ------------------------------------------------------

def jev_questions(cfg: Config) -> dict[str, Any]:
    from typesafe_sdk import Choice, Noul

    qs: dict[str, Any] = {
        "sentiment": Choice(instructions=f"What is the customer's sentiment? {JUDGE_TEXT}",
                            criteria=SENTIMENT_OPTIONS),
        "urgency": Choice(instructions="How urgently does the store need to respond?", criteria=URGENCY_OPTIONS),
        "quote_worthy": Noul(instructions="Is there a specific, vivid positive line marketing could reuse? "
                                          "Generic praise like 'great service' does not count."),
    }
    # No multi-select type exists, so each theme is its own yes/no question in the same request.
    for t in cfg.themes:
        qs[f"theme:{t}"] = Noul(instructions=f"Does the review talk about {t.replace('_', ' ')}?")
    return qs


def from_jev_answers(answers: dict[str, Any], themes: list[str], threshold: float = 0.5) -> dict:
    """Turn Jev's typed answers into the same label shape the Claude backend produces."""
    sent = answers["sentiment"]
    return validate({
        "sentiment": sent.choice,
        "themes": [t for t in themes if answers[f"theme:{t}"].noul >= threshold],
        "urgency": answers["urgency"].choice,
        "quote_worthy": answers["quote_worthy"].noul >= threshold,
        # Jev reports how sure it is; low values are worth a human look.
        "confidence": round(sent.confidence, 3),
    }, themes)


def jev_labeler(cfg: Config, client: Any = None) -> Labeler:
    if client is None:
        try:
            from typesafe_sdk import TypeSafeClient
        except ImportError:
            raise SystemExit("pip install typesafe-sdk to use --backend jev")
        client = TypeSafeClient(model=cfg.jev_model)  # reads TYPESAFE_API_KEY
    questions = jev_questions(cfg)
    state = lambda r: f"Store: {cfg.store_description}\n{r.as_prompt()}"  # noqa: E731
    return lambda r: from_jev_answers(client.system_one(state=state(r), questions=questions).answers, cfg.themes)


# --- run -----------------------------------------------------------------------

def make_labeler(cfg: Config, backend: str) -> Labeler:
    if backend == "jev":
        return jev_labeler(cfg)
    if backend == "claude":
        return claude_labeler(cfg)
    raise SystemExit(f"unknown backend {backend!r}: use claude or jev")


def run(reviews: list[Review], cfg: Config, labels_path: str,
        labeler: Labeler | None = None, limit: int | None = None) -> tuple[int, int]:
    """Label the uncached reviews. Returns (labelled, failed); failures are not cached,
    so the next run retries them."""
    labeler = labeler or make_labeler(cfg, cfg.backend)
    done = load_valid_labels(labels_path, cfg.themes)
    todo = [r for r in reviews if r.id not in done][:limit]
    log.info("%d reviews, %d already labelled, classifying %d", len(reviews), len(done), len(todo))
    ok = failed = 0
    for r in todo:
        try:
            label = labeler(r)
        except SystemExit:
            raise
        except Exception as e:  # one bad answer should not stop the batch
            log.warning("review %s skipped: %s", r.id, e)
            failed += 1
            continue
        append_label(labels_path, r.id, label)
        ok += 1
    return ok, failed
