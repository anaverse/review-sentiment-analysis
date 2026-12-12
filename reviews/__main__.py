"""Command line: python -m reviews {classify,report,replies} ..."""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from . import classify, config, replies, report
from .data import load_reviews


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="reviews", description=__doc__)
    p.add_argument("--reviews", default="sample/reviews.csv", help="review CSV")
    p.add_argument("--labels", default="labels.jsonl", help="JSONL label cache")
    p.add_argument("--config", help="TOML config (default: config.example.toml)")
    sub = p.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("classify", help="tag unlabelled reviews with an LLM")
    c.add_argument("--limit", type=int)
    c.add_argument("--backend", choices=["claude", "jev"], help="override the config's backend")

    r = sub.add_parser("report", help="write the monthly Markdown report")
    r.add_argument("--month", required=True, help="YYYY-MM")
    r.add_argument("--out", help="file to write (default: print)")

    d = sub.add_parser("replies", help="draft replies for approval")
    d.add_argument("--min-rating", type=int, default=1)
    d.add_argument("--limit", type=int, default=20)
    d.add_argument("--out", default="reply-drafts.md")

    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = config.load(a.config)
    reviews = load_reviews(a.reviews)

    if a.cmd == "classify":
        if a.backend:
            cfg.backend = a.backend
        ok, failed = classify.run(reviews, cfg, a.labels, limit=a.limit)
        print(f"classified {ok} reviews into {a.labels}, {failed} failed")
        if failed and not ok:
            print("error: every review failed; check the API key and model", file=sys.stderr)
            return 1
    elif a.cmd == "report":
        md = report.build(a.month, reviews, classify.load_valid_labels(a.labels, cfg.themes))
        if a.out:
            Path(a.out).write_text(md)
            print(f"wrote {a.out}")
        else:
            sys.stdout.write(md)
    elif a.cmd == "replies":
        labels = classify.load_valid_labels(a.labels, cfg.themes)
        picked = replies.pick(reviews, labels, a.min_rating)[: a.limit]
        md, written, failed = replies.draft(picked, labels, cfg)
        if failed and not written:
            # Leave any existing drafts file alone rather than replace it with an empty checklist.
            print(f"error: every draft failed ({failed}); {a.out} left unchanged. "
                  "Check the API key and model", file=sys.stderr)
            return 1
        out = Path(a.out)
        tmp = out.with_name(f".{out.name}.tmp")
        tmp.write_text(md)
        tmp.replace(out)
        print(f"wrote {written} drafts to {a.out}, {failed} failed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
