"""Load reviews from a CSV and labels from a JSONL cache.

Review CSV columns (header names are case-insensitive):
  id, date (YYYY-MM-DD), rating (1-5), title, body, author (optional), replied (optional: yes/no)

Any review platform export can be mapped to these columns in a spreadsheet first.
"""
from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from datetime import date
from pathlib import Path


@dataclass
class Review:
    id: str
    date: date
    rating: int
    title: str
    body: str
    author: str = ""
    replied: bool = False

    def as_prompt(self) -> str:
        # Stars go in so the model can see them, but the prompt tells it to judge the text.
        return f"[stars: {self.rating}]\nTitle: {self.title}\nBody: {self.body}"


def load_reviews(path: str | Path) -> list[Review]:
    out = []
    with open(path, newline="", encoding="utf-8") as f:
        for raw in csv.DictReader(f):
            row = {k.strip().lower(): (v or "").strip() for k, v in raw.items()}
            out.append(Review(
                id=row["id"],
                date=date.fromisoformat(row["date"][:10]),
                rating=int(float(row["rating"])),
                title=row.get("title", ""),
                body=row.get("body", ""),
                author=row.get("author", ""),
                replied=row.get("replied", "").lower() in {"yes", "true", "1"},
            ))
    return out


def load_labels(path: str | Path) -> dict[str, dict]:
    p = Path(path)
    if not p.exists():
        return {}
    labels = {}
    for line in p.read_text().splitlines():
        if line.strip():
            obj = json.loads(line)
            labels[str(obj["id"])] = obj
    return labels


def append_label(path: str | Path, review_id: str, label: dict) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps({"id": review_id, **label}) + "\n")
