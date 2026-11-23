import unittest

import numpy as np

import english_phone_model as english
import starter
import word_dictation


class EnglishAnswerPhoneTests(unittest.TestCase):
    def test_answer_model_preserves_decoder_phone_order_and_audio_hop(self):
        rng = np.random.default_rng(91)
        samples = np.r_[np.zeros(1600), rng.normal(0, 0.03, 9200), np.zeros(480)]
        spectrum = starter._spectrum(samples)
        result = english.scores(spectrum)
        labels = word_dictation._acoustic_model()["labels"]
        np.testing.assert_array_equal(english.model()["labels"], labels)
        self.assertEqual(result.shape, (len(spectrum), len(labels)))
        np.testing.assert_allclose(np.exp(result).sum(1), 1, atol=1e-6)

    def test_quiet_or_single_frame_still_has_finite_scores(self):
        for length in [1, 8000]:
            frames = english.scores(starter._spectrum(np.zeros(length)))
            self.assertEqual(len(frames), length // 160 + 1)
            self.assertTrue(np.isfinite(frames).all())
