import unittest
from unittest.mock import patch

import numpy as np

import multispeaker_acoustic
import starter
import word_dictation


class MultispeakerAcousticTests(unittest.TestCase):
    def test_scores_use_the_tutors_phonemes_and_normalized_probabilities(self):
        noise = np.random.default_rng(17).normal(0, .02, 10000).astype("f")
        spectrum = starter._spectrum(noise)
        expected_labels = word_dictation._acoustic_model()["labels"]
        np.testing.assert_array_equal(multispeaker_acoustic._model()["labels"], expected_labels)
        scores = multispeaker_acoustic.scores(spectrum)
        self.assertEqual(scores.shape, (len(spectrum), len(expected_labels)))
        np.testing.assert_allclose(np.exp(scores).sum(axis=1), 1., atol=1e-6)

    def test_uncorroborated_acoustic_fallback_keeps_a_spoken_check(self):
        noise = np.random.default_rng(7).normal(0, .02, 9500).astype("f")
        frame_count = len(starter._spectrum(noise))
        phones = len(word_dictation._acoustic_model()["labels"])
        frames = np.full((frame_count, phones), -4., dtype="f")
        frames[np.arange(frame_count), np.arange(frame_count) % 7] = 0.
        candidate = ["what", "size", "coat"]
        for original, expected in ((["the", "stars", "light"], candidate),
                                   (["can", "you", "come"], ["can", "you", "come"])):
            # The original and alternate each disagree with their reverse search.
            paths = [(original, .52), (["light", "is", "there"], .51),
                     (candidate, .48), (["hat", "size", "what"], .49)]
            evidence = {}
            with self.subTest(original=original), patch.object(word_dictation, "_acoustic_frames", return_value=frames), \
                    patch.object(multispeaker_acoustic, "scores", return_value=frames), \
                    patch.object(word_dictation, "_search", side_effect=paths):
                result = word_dictation.decode(noise, evidence=evidence)
                self.assertEqual(result["text"], word_dictation._display(expected))
                self.assertTrue(result["confirm"])
                self.assertFalse(result.get("directionAgreement"))
                self.assertFalse(result.get("firstPass"))
                self.assertEqual(evidence["forward"][0], original)
                self.assertEqual(evidence.get("multispeakerFallback"), tuple(candidate) if expected == candidate else None)


if __name__ == "__main__":
    unittest.main()
