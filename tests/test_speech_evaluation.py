import json
from pathlib import Path
import tempfile
import unittest

from scripts.evaluate_speech import evaluate, load_manifest, score, summarize


class SpeechEvaluationTests(unittest.TestCase):
    def test_only_delivered_order_choices_receive_semantic_credit(self):
        self.assertEqual(score("cafe_milk", {"milk": "no"}, "No, thank you."), "correct")
        self.assertEqual(score("cafe_milk", {"milk": "yes"}, "Without milk, please."), "inversion")
        self.assertEqual(score("cafe_place", {"place": "here"}, "To go, please."), "inversion")
        self.assertEqual(score("cafe_order", {"drink": "coffee"}, "I am want a coffee."), "wrong")
        self.assertEqual(score("cafe_order", {"drink": "coffee"}, "I'd like a coffee to go."), "wrong")
        self.assertEqual(score("cafe_place", {"place": "here"}, "Goodbye!"), "wrong")
        self.assertEqual(score("cafe_milk", None, "Milk, please."), "false_accept")

    def test_independent_denominators_for_controls_and_answers(self):
        outcomes = ["correct", "wrong", "inversion", "rejected", "correct_reject", "false_accept"]
        summary = summarize([{"outcome": outcome, "asr_ms": 10} for outcome in outcomes])
        self.assertEqual((summary["accuracy"], summary["answers"], summary["controls"]), (.25, 4, 2))
        self.assertEqual((summary["false_accepts"], summary["inversions"]), (1, 1))

    def test_manifests_reject_speaker_leakage_duplicates_and_missing_labels(self):
        row = {"audio": "p01.wav", "speaker": "P01", "condition": "quiet", "state": "cafe_milk",
               "split": "dev", "expected": {"milk": "no"}}
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "manifest.json"
            for rows in ([row, dict(row, audio="p01-other.wav", split="test")],
                         [row, row], [dict(row, expected={"milk": "uncertain"})],
                         [{key: value for key, value in row.items() if key != "expected"}]):
                with self.subTest(rows=rows):
                    path.write_text(json.dumps(rows))
                    with self.assertRaises(ValueError):
                        load_manifest(path)

    def test_real_decoder_rejects_the_generated_silence_control(self):
        row = {"speaker": "digital", "split": "diagnostic", "state": "cafe_milk", "condition": "silence",
               "control": "digital_silence", "expected": None}
        with tempfile.TemporaryDirectory() as temp:
            manifest = Path(temp) / "manifest.json"
            manifest.write_text(json.dumps([row]))
            report = evaluate(load_manifest(manifest), "diagnostic", Path(temp))
        self.assertEqual(report["overall"]["controls"], 1)
        self.assertIsNone(report["overall"]["accuracy"])
        self.assertEqual(report["trials"][0]["outcome"], "correct_reject")
        self.assertEqual(report["trials"][0]["reason"], "silence")
