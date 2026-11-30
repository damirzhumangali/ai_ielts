import hashlib
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

import story_reader as reader
from scripts.train_story_reader import examples


class StoryReaderModelTests(unittest.TestCase):
    def test_subwords_round_trip_and_keep_unseen_letters(self):
        tokenizer = reader.WordPieces.train(["трамвай tram tram", "место трамвай"])
        restored = reader.WordPieces(tokenizer.alphabet, tokenizer.merges)
        self.assertEqual(restored.encode("ТРАМВАЙ"), tokenizer.encode("трамвай"))
        self.assertIn(1, restored.encode("tramΩ"))
        self.assertNotIn(0, restored.encode("tramΩ"))

    def test_same_quote_is_supervised_only_in_its_evidence_turn(self):
        row = {"id": "two-notes", "turns": ["First I wrote «Вера».", "Потом я подписал «Вера»."],
               "qa": [{"q": "Что я подписал?", "answer": "Вера", "evidence": [1]}]}
        tokenizer = reader.WordPieces.train(row["turns"])
        item, = examples([row], tokenizer)
        matches = [span for span, marked in zip(item.reading.origins, item.target) if marked]
        start = row["turns"][1].index("Вера")
        self.assertEqual(matches, [(1, start, start + 4)])

    def test_checkpoint_matches_the_corpus_and_the_final_refit(self):
        corpus = Path(reader.ROOT, "data/story_reader_200.jsonl")
        metadata = torch.load(reader.MODEL, map_location="cpu", weights_only=True)["metadata"]
        self.assertEqual(metadata["corpus_sha256"], hashlib.sha256(corpus.read_bytes()).hexdigest())
        training, dev = set(metadata["train_ids"]), set(metadata["dev_ids"])
        self.assertEqual((len(training), len(dev), len(training & dev)), (160, 40, 0))
        self.assertEqual(training | dev, set(metadata["refit_ids"]))
        self.assertEqual((metadata["stories"], metadata["questions"] - metadata["event_questions"]), (200, 600))
        self.assertGreaterEqual(metadata["event_questions"], 400)
        for name, digest in metadata["annotation_sha256"].items():
            self.assertEqual(digest, hashlib.sha256((reader.ROOT / "data" / name).read_bytes()).hexdigest())
        self.assertEqual(metadata["contrast_questions"], 300)

    def test_shortened_number_is_a_distractor_including_inside_the_full_amount(self):
        row = {"id": "invoice", "turns": ["Eighty pounds on the board. I paid one hundred and eighty pounds."],
               "qa": [{"q": "What did I pay?", "answer": "one hundred and eighty pounds",
                       "evidence": [0], "distractors": ["eighty pounds"]}]}
        item, = examples([row], reader.WordPieces.train(row["turns"]))
        self.assertEqual((item.target.sum(), item.distractors.sum()), (1, 2))
        self.assertFalse((item.target & item.distractors).any())
        from story_reader_contrast import CONTRAST_FEATURES
        split = item.reading.context[:, 13 + CONTRAST_FEATURES.index("split_number_left")]
        self.assertEqual(split[item.distractors].tolist(), [0., 1.])

    def test_threshold_controls_abstention_and_reported_quote_matches_input(self):
        words, model, _ = reader._load()
        turns = ["The boat was called Golden Finch.", "I kept the ticket in my notebook."]
        q = "What was the boat called?"
        with patch.object(reader, "_load", return_value=(words, model, float("-inf"))):
            answer = reader.predict(q, turns)
        self.assertTrue(answer["answerable"])
        self.assertEqual(answer["quote"], turns[answer["turn"]][answer["start"]:answer["end"]])
        with patch.object(reader, "_load", return_value=(words, model, float("inf"))):
            missing = reader.predict(q, turns)
        self.assertFalse(missing["answerable"])
        self.assertNotIn("quote", missing)

    def test_expected_and_paid_are_different_complete_amounts(self):
        story = ["Я думал, суп стоит восемьдесят, но заплатил сто восемьдесят."]
        self.assertEqual(reader.predict("Сколько ты ожидал заплатить?", story)["quote"], "восемьдесят")
        self.assertEqual(reader.predict("Сколько заплатил?", story)["quote"], "сто восемьдесят")
        self.assertIsNone(reader._narrator_question("Сколько ты ожидал заплатить?", ["Я платил за тебя. Ты ушёл."]))
        self.assertIsNone(reader._narrator_question("Сэм, сколько ты ожидал заплатить?", story))
