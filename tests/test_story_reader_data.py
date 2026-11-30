import json
from pathlib import Path
import tempfile
import unittest

from story_reader_data import answer_metrics, load_stories, split_stories, validate_disjoint


def story(sid, language="en"):
    return {"id": sid, "language": language, "turns": [f"I packed the atlas for {sid}.", "I also packed my hat."],
            "qa": [{"q": "What book did I pack?", "answer": "the atlas", "evidence": [0]},
                   {"q": "Who gave me the hat?", "answer": None, "evidence": []}]}


class StoryReaderDataTests(unittest.TestCase):
    def load(self, rows):
        with tempfile.TemporaryDirectory() as work:
            path = Path(work, "stories.jsonl")
            path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
            return load_stories(path)

    def test_evidence_can_span_more_than_one_turn(self):
        row = story("s01")
        row["qa"][0].update(answer="THE ATLAS", evidence=[1, 0])
        self.assertEqual(self.load([row]), [row])

    def test_invalid_support_is_not_silently_accepted(self):
        for answer, evidence in [(None, [0]), ("the atlas", []), ("hat", [0]), ("at", [0]), ("hat", [-1]),
                                 ("hat", [True]), ("hat", [1, 1]), ("hat", [2])]:
            with self.subTest(answer=answer, evidence=evidence):
                row = story("s01")
                row["qa"][0].update(answer=answer, evidence=evidence)
                with self.assertRaisesRegex(ValueError, "line 1: s01"):
                    self.load([row])

    def test_duplicate_story_under_a_new_id_cannot_cross_sets(self):
        original = story("s01")
        copied = story("s02")
        copied["turns"] = ["I PACKED THE ATLAS FOR s01!! I also packed my hat."]
        copied["qa"] = [{"q": "Is my sister there?", "answer": None, "evidence": []}]
        with self.assertRaisesRegex(ValueError, "duplicate narrative"):
            self.load([original, copied])
        with self.assertRaisesRegex(ValueError, "shared narrative"):
            validate_disjoint(iter([original]), [copied])
        with self.assertRaisesRegex(ValueError, "duplicate story id"):
            split_stories([original, original])

    def test_distractors_must_be_traceable_distinct_alternatives(self):
        for values in ("hat", ["the atlas"], ["not in this story"], ["at"], ["hat", "HAT"]):
            row = story("s01")
            row["qa"][0]["distractors"] = values
            with self.subTest(values=values), self.assertRaisesRegex(ValueError, "distractor"):
                self.load([row])

    def test_each_language_split_is_reproducible_on_reordered_stories(self):
        rows = [story(f"{language}{i}", language) for language in ("en", "ru") for i in range(50)]
        train, dev = split_stories(rows)
        self.assertEqual((train, dev), split_stories(reversed(rows)))
        self.assertEqual([sum(row["language"] == "ru" for row in subset) for subset in (train, dev)], [40, 10])
        self.assertEqual([len(subset) for subset in (train, dev)], [80, 20])
        self.assertNotEqual(dev, split_stories(rows, seed=91)[1])
        validate_disjoint(train, dev)

    def test_abstentions_are_counted_separately_from_answer_word_overlap(self):
        result = answer_metrics([("my blue pen", "the blue pen."), ("тёмный зал", "Темный зал!"),
                                 ("exit", None), (None, "the café"), (None, None)])
        self.assertEqual(result["exact"], 2)
        self.assertAlmostEqual(result["answerable_token_f1"], (2 / 3 + 1) / 3)
        self.assertEqual(result["unknown_precision"], .5)
        self.assertEqual(result["unknown_recall"], .5)
        self.assertIsNone(answer_metrics([])["exact_match"])
