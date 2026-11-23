import unittest
from unittest.mock import patch

import numpy as np
import english_conversational_ctc as reader


class ConversationalCTCTests(unittest.TestCase):
    def test_word_and_phone_readers_produce_normalized_posteriors(self):
        word, phones, _, vocab, _ = reader.models()
        frames = np.zeros((24, 70), dtype="f")
        for weights, size in (
            (word, len(vocab) + len(reader.phone.LABELS)),
            (phones, len(reader.phone.LABELS)),
        ):
            posteriors = np.exp(reader.log_probabilities(frames, weights))
            self.assertEqual(posteriors.shape, (24, size))
            np.testing.assert_allclose(posteriors.sum(1), 1.0, atol=1e-5)

    def test_explicit_draft_cannot_authorize_a_tentative_hypothesis(self):
        policy = {k: v.copy() for k, v in reader.models()[-1].items()}
        policy["gate"][:] = 0
        policy["gate"][-1] = -12
        signal = np.zeros(16000, dtype="f")
        for candidate in ("my family lives nearby", "what are your plans"):
            with self.subTest(candidate=candidate):
                readings = (
                    [candidate],
                    np.zeros((1, 19)),
                    {"length": 50, "mean": -0.3, "word": -0.2},
                )
                with (
                    patch.object(
                        reader, "models", return_value=({}, {}, None, [], policy)
                    ),
                    patch.object(reader, "readings", return_value=readings),
                ):
                    observed = np.zeros((50, 70), "f")
                    default = reader.review(signal, {}, observed=observed)
                    result = reader.review(
                        signal, {}, observed=observed, return_draft=True
                    )
                self.assertEqual(default, {})
                if candidate.startswith("what"):
                    self.assertEqual(result, {})
                else:
                    self.assertEqual(result["text"], "My family lives nearby.")
                    self.assertTrue(result["confirm"])
                    self.assertFalse(result["firstPass"])

    def test_an_existing_verified_or_silent_turn_is_preserved(self):
        for turn in (
            {"text": "I play tennis.", "firstPass": True},
            {"text": "", "reason": "silence"},
            {"text": "A partial answer.", "partialExcerpt": True},
        ):
            with self.subTest(turn=turn):
                with patch.object(
                    reader,
                    "models",
                    side_effect=AssertionError("Unexpected acoustic search"),
                ):
                    self.assertIs(reader.review(np.zeros(16000, "f"), turn), turn)
