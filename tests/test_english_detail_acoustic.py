import unittest
from unittest.mock import patch

import numpy as np

import english_detail_acoustic as detail


class FixedUnits:
    def encode_word(self, word):
        return {"go": (1,), "home": (2,)}[word]


class DetailSpeechTests(unittest.TestCase):
    def test_two_repeated_words_need_separate_peaks(self):
        scores = np.full((3, 3), -10.0, dtype="f")
        scores[np.arange(3), [1, 0, 1]] = 0
        self.assertEqual(
            detail.align(scores, ["go", "go"], FixedUnits()), [(0, 1), (1, 3)]
        )
        self.assertEqual(detail.align(scores[:2], ["go", "go"], FixedUnits()), [])

    def test_contrast_in_one_acoustic_word_preserves_boundaries(self):
        scores = np.full((4, 3), -8.0, dtype="f")
        scores[np.arange(4), [1, 1, 0, 2]] = 0
        self.assertEqual(
            detail.align(scores, ["go", "home"], FixedUnits()), [(0, 2), (2, 4)]
        )
        self.assertEqual(detail.kind("didn't"), "negation")
        self.assertEqual(detail.kind("three"), "number")
        self.assertNotEqual(
            detail.canonical_detail("mother"), detail.canonical_detail("father")
        )

    def test_no_internal_evidence_in_public_or_confirmed_reply(self):
        for evidence in ({}, {"paths": {"I left": []}}):
            raw = {"text": "I left", "firstPass": True, "detailEvidence": evidence}
            self.assertEqual(
                detail.refine([], raw), {"text": "I left", "firstPass": True}
            )

    def test_changed_reading_keeps_confirmation_and_reindexes_uncertainty(self):
        raw = {
            "text": "we left",
            "firstPass": False,
            "confirm": True,
            "confidence": 0.57,
            "uncertainWords": [0],
            "detailEvidence": {"paths": {"we left": []}},
        }
        with (
            patch.object(detail, "selection", return_value=([], 0.0, [0.93, 2, 0, 0])),
            patch.object(detail, "best_path", return_value="we didn't leave"),
            patch.object(detail, "correct", return_value=("we didn't leave", [])),
            patch(
                "english_answer_support.readings_support",
                side_effect=lambda r, n: {**r, "uncertainWords": [2]},
            ),
        ):
            revised = detail.refine(np.zeros((20, 70), "f"), raw)
        self.assertEqual(revised["text"], "we didn't leave")
        self.assertFalse(revised["firstPass"])
        self.assertTrue(revised["confirm"])
        self.assertEqual(revised["confidence"], 0.0)
        self.assertEqual(revised["uncertainWords"], [2])
        self.assertNotIn("detailEvidence", revised)

    def test_acoustic_vocabulary_coverage_cannot_certify_a_disputed_sentence(self):
        words = "they helped us"
        raw = dict(text=words, firstPass=False, confirm=True, confidence=.28,
                   readings=[words], greedy=["they held us"], detailEvidence={"paths": {words: [True]}})
        features = np.ones(25)
        selection = (None, 0., (), np.ones(25) / 25, np.zeros(25), np.ones(25), .55)
        with patch.object(detail, "selection", return_value=selection), \
             patch.object(detail, "best_path", return_value=words), \
             patch.object(detail, "correct", return_value=(words, [])), \
             patch.object(detail, "path_features", return_value=features):
            self.assertFalse(detail.refine([], raw)["firstPass"])
            supported = detail.refine([], {**raw, "greedy": [words]})
        self.assertTrue(supported["firstPass"])
        self.assertAlmostEqual(supported["confidence"], 0.731, places=3)


if __name__ == "__main__":
    unittest.main()
