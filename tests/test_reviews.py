"""Offline tests: the LLM is replaced by a stub, so no API key is needed."""
import importlib.util
import json
import sys
import tempfile
import unittest
from datetime import date
from pathlib import Path
from types import SimpleNamespace as NS
from unittest import mock

from reviews import classify, config, llm, replies, report
from reviews.data import Review, load_labels, load_reviews

ROOT = Path(__file__).resolve().parent.parent
CFG = config.load()


def review(id_, rating, body, d="2026-11-05", replied=False):
    return Review(id_, date.fromisoformat(d), rating, "t", body, "Sam Lee", replied)


class Parse(unittest.TestCase):
    def test_strips_code_fences_and_unknown_themes(self):
        raw = '```json\n{"sentiment":"mixed","themes":["packaging","made_up"],"urgency":"high","quote_worthy":false}\n```'
        self.assertEqual(classify.parse(raw, CFG.themes),
                         {"sentiment": "mixed", "themes": ["packaging"], "urgency": "high", "quote_worthy": False})

    def test_bad_sentiment_is_an_error(self):
        with self.assertRaises(ValueError):
            classify.parse('{"sentiment":"angry"}', CFG.themes)

    def test_malformed_fields_are_errors_not_guesses(self):
        ok = {"sentiment": "positive", "themes": [], "urgency": "low", "quote_worthy": False}
        bad = [{"urgency": "!!"}, {"quote_worthy": "false"}, {"quote_worthy": 1}, {"themes": "packaging"},
               {"themes": [3]}, {"themes": None}, {"themes": ["made_up", "also_made_up"]}]
        for change in bad:
            with self.subTest(change=change), self.assertRaises(ValueError):
                classify.parse(json.dumps(ok | change), CFG.themes)
        with self.assertRaises(ValueError):
            classify.parse("[]", CFG.themes)


class Run(unittest.TestCase):
    def test_caches_labels_and_skips_failures(self):
        good = '{"sentiment":"%s","themes":[],"urgency":"low","quote_worthy":false}'
        answers = iter([good % "positive", '{"sentiment":"positive","quote_worthy":"false"}'])
        stub = lambda *a, **k: next(answers)  # noqa: E731
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "labels.jsonl"
            reviews = [review("a", 5, "x"), review("b", 1, "y")]
            self.assertEqual(classify.run(reviews, CFG, str(path), classify.claude_labeler(CFG, stub)), (1, 1))
            self.assertEqual(set(load_labels(path)), {"a"})
            # second run only retries the review that failed
            calls = []
            again = classify.claude_labeler(CFG, lambda *a, **k: calls.append(a) or good % "negative")
            self.assertEqual(classify.run(reviews, CFG, str(path), again), (1, 0))
            self.assertEqual(len(calls), 1)

    def test_bad_cached_labels_are_dropped_and_reclassified(self):
        good = {"sentiment": "positive", "themes": [], "urgency": "low", "quote_worthy": False}
        theme = CFG.themes[0]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "labels.jsonl"
            lines = [
                {"id": "ok", **good, "themes": [theme, "made_up"]},   # mixed: unknown theme dropped
                {"id": "str", **good, "quote_worthy": "false"},        # string boolean from an old run
                {"id": "urg", **good, "urgency": "whenever"},
                {"id": "list", **good, "sentiment": ["positive"]},     # unhashable: used to raise TypeError
                {"id": "obj", **good, "urgency": {"level": "low"}},
                {"id": "late", **good},
                {"id": "late", **good, "sentiment": "ecstatic"},       # newest entry is bad: it wins
            ]
            path.write_text("\n".join(json.dumps(x) for x in lines) + "\nnot json\n")
            labels = classify.load_valid_labels(path, CFG.themes)
            with self.assertLogs("reviews.classify", "WARNING") as logs:
                labels = classify.load_valid_labels(path, CFG.themes)
            self.assertEqual(set(labels), {"ok"})
            self.assertEqual(labels["ok"]["themes"], [theme])
            self.assertTrue(any("made_up" in m for m in logs.output))
            calls = []
            stub = classify.claude_labeler(CFG, lambda *a, **k: calls.append(a) or json.dumps(good))
            reviews = [review(i, 5, "x") for i in ("ok", "str", "urg", "late")]
            self.assertEqual(classify.run(reviews, CFG, str(path), stub), (3, 0))
            self.assertEqual(len(calls), 3)
            self.assertEqual(set(classify.load_valid_labels(path, CFG.themes)), {"ok", "str", "urg", "late"})


def jev_answers(themes_yes=(), sentiment="mixed", conf=0.81):
    a = {"sentiment": NS(choice=sentiment, confidence=conf), "urgency": NS(choice="medium", confidence=0.9),
         "quote_worthy": NS(noul=0.2)}
    a.update({f"theme:{t}": NS(noul=0.9 if t in themes_yes else 0.1) for t in CFG.themes})
    return a


class Jev(unittest.TestCase):
    def test_typed_answers_map_to_the_same_label_shape(self):
        label = classify.from_jev_answers(jev_answers({"packaging", "shipping_damage"}), CFG.themes)
        self.assertEqual(label, {"sentiment": "mixed", "themes": ["packaging", "shipping_damage"],
                                 "urgency": "medium", "quote_worthy": False, "confidence": 0.81})

    @unittest.skipUnless(importlib.util.find_spec("typesafe_sdk"), "typesafe-sdk not installed")
    def test_one_request_per_review_with_every_question(self):
        sent = {}

        class FakeClient:
            def system_one(self, state, questions):
                sent.update(state=state, questions=questions)
                return NS(answers=jev_answers({"pricing"}, sentiment="positive"))

        label = classify.jev_labeler(CFG, FakeClient())(review("a", 4, "worth every penny"))
        self.assertEqual(label["themes"], ["pricing"])
        self.assertIn("[stars: 4]", sent["state"])
        self.assertEqual(set(sent["questions"]) - {f"theme:{t}" for t in CFG.themes},
                         {"sentiment", "urgency", "quote_worthy"})


# What an SDK reply looks like: a list of typed blocks, where a thinking block has no `.text`.
THINKING = NS(type="thinking", thinking="", signature="sig")


def text_block(text):
    return NS(type="text", text=text)


def fake_anthropic(create):
    """Stand in for the SDK: `create` gets the request's keyword arguments and returns a reply."""
    client = NS(messages=NS(create=create))
    return mock.patch.dict(sys.modules, {"anthropic": NS(Anthropic=lambda: client)})


def reply(*blocks, stop_reason="end_turn"):
    return lambda **kw: NS(content=list(blocks), stop_reason=stop_reason)


def thinks_first(answer, answer_tokens, thinking_tokens=3000):
    """A model whose thinking uses up part of max_tokens before the answer starts."""
    def create(**kw):
        if kw["max_tokens"] < thinking_tokens + answer_tokens:
            return NS(content=[THINKING], stop_reason="max_tokens")
        return NS(content=[THINKING, text_block(answer)], stop_reason="end_turn")
    return create


class Llm(unittest.TestCase):
    def setUp(self):
        env = mock.patch.dict("os.environ", {"ANTHROPIC_API_KEY": "test"})
        env.start()
        self.addCleanup(env.stop)

    def test_plain_reply(self):
        with fake_anthropic(reply(text_block("Hello."))):
            self.assertEqual(llm.complete("m", "s", "u"), "Hello.")

    def test_skips_thinking_and_joins_the_text_blocks(self):
        with fake_anthropic(reply(THINKING, text_block("Hello "), text_block("there."))):
            self.assertEqual(llm.complete("m", "s", "u"), "Hello there.")

    def test_cut_off_reply_names_the_limit(self):
        for blocks in ([THINKING], [THINKING, text_block("Half an ans")]):
            with self.subTest(blocks=len(blocks)), fake_anthropic(reply(*blocks, stop_reason="max_tokens")):
                with self.assertRaisesRegex(ValueError, "max_tokens"):
                    llm.complete("m", "s", "u")

    def test_refused_or_empty_reply_names_the_stop_reason(self):
        for blocks, stop in (([], "refusal"), ([text_block("I can")], "refusal"), ([THINKING], "end_turn")):
            with self.subTest(stop=stop, blocks=len(blocks)), fake_anthropic(reply(*blocks, stop_reason=stop)):
                with self.assertRaisesRegex(ValueError, stop):
                    llm.complete("m", "s", "u")

    def test_classify_limit_leaves_room_for_thinking(self):
        answer = '{"sentiment":"positive","themes":[],"urgency":"low","quote_worthy":false}'
        with fake_anthropic(thinks_first(answer, 300)):
            self.assertEqual(classify.claude_labeler(CFG)(review("a", 5, "great"))["sentiment"], "positive")

    def test_reply_limit_leaves_room_for_thinking(self):
        with fake_anthropic(thinks_first("Thanks Sam!", 250)):
            md, written, failed = replies.draft([review("a", 5, "great")], {}, CFG)
        self.assertEqual((written, failed), (1, 0))
        self.assertIn("Thanks Sam!", md)


class Report(unittest.TestCase):
    def test_drift_flags_high_stars_with_negative_words(self):
        rs = [review("a", 5, "late and broken"), review("b", 5, "lovely"), review("c", 1, "bad")]
        labels = {"a": {"sentiment": "mixed", "themes": ["shipping_damage"], "urgency": "medium"},
                  "b": {"sentiment": "positive", "themes": [], "quote_worthy": True},
                  "c": {"sentiment": "negative", "themes": [], "urgency": "high"}}
        md = report.build("2026-11", rs, labels)
        self.assertIn("1 high-star reviews with negative content", md)
        self.assertIn("**a** (5★)", md)
        self.assertIn("## Needs a reply", md)
        self.assertIn("**c** (1★)", md)

    def test_previous_month_wraps_the_year(self):
        self.assertEqual(report.previous_month("2026-01"), "2025-12")

    def test_empty_month(self):
        self.assertIn("No reviews", report.build("2020-01", [], {}))

    def test_sample_report_matches_committed_output(self):
        rs = load_reviews(ROOT / "sample/reviews.csv")
        md = report.build("2026-11", rs, load_labels(ROOT / "sample/labels.jsonl"))
        self.assertEqual(md, (ROOT / "sample/report-2026-11.md").read_text())


class Replies(unittest.TestCase):
    def test_urgent_first_and_replied_skipped(self):
        rs = [review("low", 5, "x"), review("hot", 1, "y"), review("done", 1, "z", replied=True)]
        labels = {"hot": {"urgency": "high"}, "low": {"urgency": "low"}}
        self.assertEqual([r.id for r in replies.pick(rs, labels, 1)], ["hot", "low"])

    def test_draft_is_a_checklist_with_first_name(self):
        seen = {}
        stub = lambda model, system, user, **k: seen.update(user=user) or "Thanks Sam!"  # noqa: E731
        md, written, failed = replies.draft([review("a", 5, "great")], {}, CFG, complete=stub)
        self.assertEqual((written, failed), (1, 0))
        self.assertIn("- [ ] approve", md)
        self.assertIn("Customer first name: Sam", seen["user"])


    def test_failed_drafts_are_counted_not_reported_as_written(self):
        def boom(*a, **k):
            raise RuntimeError("401")
        md, written, failed = replies.draft([review("a", 5, "x"), review("b", 4, "y")], {}, CFG, complete=boom)
        self.assertEqual((written, failed), (0, 2))
        self.assertNotIn("- [ ] approve", md)


class Cli(unittest.TestCase):
    def test_exit_nonzero_when_every_call_fails(self):
        from unittest import mock
        from reviews.__main__ import main

        def boom(*a, **k):
            raise RuntimeError("provider down")
        with tempfile.TemporaryDirectory() as tmp, mock.patch("reviews.llm.complete", boom):
            args = ["--reviews", str(ROOT / "sample/reviews.csv"), "--labels", f"{tmp}/l.jsonl"]
            self.assertEqual(main(args + ["classify", "--backend", "claude", "--limit", "2"]), 1)
            Path(f"{tmp}/r.md").write_text("previous drafts")
            self.assertEqual(main(args + ["replies", "--limit", "2", "--out", f"{tmp}/r.md"]), 1)
            self.assertEqual(Path(f"{tmp}/r.md").read_text(), "previous drafts")   # not overwritten


if __name__ == "__main__":
    unittest.main()
