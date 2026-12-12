"""Monthly review report in Markdown: the numbers a marketer actually acts on."""
from __future__ import annotations

from collections import Counter
from datetime import date

from .data import Review


def month_of(d: date) -> str:
    return d.strftime("%Y-%m")


def previous_month(label: str) -> str:
    y, m = map(int, label.split("-"))
    return f"{y - 1}-12" if m == 1 else f"{y}-{m - 1:02d}"


def _avg(xs: list[float]) -> float | None:
    return round(sum(xs) / len(xs), 2) if xs else None


def _quote(r: Review, limit: int = 200) -> str:
    body = r.body.replace("\n", " ")
    if len(body) > limit:
        body = body[: limit - 1] + "…"
    return f"- **{r.id}** ({r.rating}★) _{r.title}_: {body}"


def build(month: str, reviews: list[Review], labels: dict[str, dict]) -> str:
    rows = [r for r in reviews if month_of(r.date) == month]
    prior = [r for r in reviews if month_of(r.date) == previous_month(month)]
    if not rows:
        return f"# Reviews: {month}\n\n_No reviews in this month._\n"

    lab = lambda r: labels.get(r.id, {})  # noqa: E731
    n = len(rows)
    avg, prior_avg = _avg([r.rating for r in rows]), _avg([r.rating for r in prior])
    unlabelled = sum(1 for r in rows if r.id not in labels)

    mix = Counter(lab(r).get("sentiment", "unlabelled") for r in rows)
    prior_neg = sum(1 for r in prior if lab(r).get("sentiment") in {"negative", "mixed"})
    # The insight a star average hides: happy stars, unhappy words.
    drift = [r for r in rows if r.rating >= 4 and lab(r).get("sentiment") in {"negative", "mixed"}]

    pos_themes, neg_themes = Counter(), Counter()
    for r in rows:
        s = lab(r).get("sentiment")
        bucket = pos_themes if s == "positive" else neg_themes if s in {"negative", "mixed"} else None
        if bucket is not None:
            bucket.update(lab(r).get("themes", []))
    prior_neg_themes = Counter()
    for r in prior:
        if lab(r).get("sentiment") in {"negative", "mixed"}:
            prior_neg_themes.update(lab(r).get("themes", []))

    needs_reply = [r for r in rows if lab(r).get("urgency") == "high" and not r.replied]
    quotes = [r for r in rows if lab(r).get("quote_worthy")]

    out = [f"# Reviews: {month}", ""]
    delta = ""
    if avg is not None and prior_avg is not None:
        diff = avg - prior_avg
        delta = f" ({'▲' if diff > 0 else '▼' if diff < 0 else '→'} {diff:+.2f} vs {previous_month(month)})"
    out += [f"**{n} reviews** · average **{avg}★**{delta}", ""]
    if unlabelled:
        out += [f"> {unlabelled} reviews are not classified yet. Run `classify` first.", ""]

    out += ["## Sentiment mix", "", "| Sentiment | Reviews | Share |", "|---|---|---|"]
    for s in ("positive", "neutral", "mixed", "negative"):
        out.append(f"| {s} | {mix.get(s, 0)} | {round(100 * mix.get(s, 0) / n)}% |")
    neg_now = mix.get("negative", 0) + mix.get("mixed", 0)
    if prior:
        out += ["", f"Negative or mixed: **{neg_now}** this month vs **{prior_neg}** in {previous_month(month)}."]

    if drift:
        out += ["", f"### ⚠️ {len(drift)} high-star reviews with negative content",
                "", "The stars say fine; the words say otherwise. A star average would never show these.", ""]
        out += [_quote(r) for r in drift]

    out += ["", "## What drives the sentiment", "", "| Theme | Positive mentions | Negative or mixed | Change in negatives |",
            "|---|---|---|---|"]
    for t in sorted(set(pos_themes) | set(neg_themes), key=lambda t: (-neg_themes[t], -pos_themes[t], t)):
        change = neg_themes[t] - prior_neg_themes[t]
        out.append(f"| {t} | {pos_themes[t]} | {neg_themes[t]} | {change:+d} |" if prior else
                   f"| {t} | {pos_themes[t]} | {neg_themes[t]} | n/a |")

    out += ["", "## Needs a reply (high urgency, no reply yet)", ""]
    out += [_quote(r) for r in needs_reply] or ["- None. Every high-urgency review has a reply."]

    out += ["", "## Quote-worthy lines for marketing", ""]
    out += [_quote(r) for r in quotes[:10]] or ["- None flagged this month."]
    return "\n".join(out) + "\n"
