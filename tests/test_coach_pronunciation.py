import io
import unittest
import wave
from unittest.mock import patch

import numpy as np

import coach_pronunciation as pronunciation


def acoustic_frames(sounds):
    ids = pronunciation._phone_ids()
    frames = np.full((len(sounds) * 6, len(ids)), -8., dtype=np.float32)
    for i, phone in enumerate(sounds):
        frames[i * 6:(i + 1) * 6, ids[phone]] = -0.02
    return frames


class ClientVowelTest(unittest.TestCase):
    def test_button_timing_does_not_change_the_single_word_analysis_grid(self):
        t = np.arange(7040) / 16000
        voiced = (.3 * np.sin(np.pi * t / t[-1]) ** 2 * np.sin(2 * np.pi * (125 * t + 35 * t * t))).astype("f")
        original = np.pad(voiced, (180, 510))
        expected = pronunciation._isolated_word(original)
        self.assertIsNotNone(expected)
        for lead, tail in ((79, 4800), (161, 8001), (7923, 18000)):
            actual = pronunciation._isolated_word(np.pad(original, (lead, tail)))
            np.testing.assert_allclose(actual, expected, atol=1e-7)

    def test_alignment_contrasts_vowels_in_the_same_consonant_frame(self):
        for vowels, expected in ((["ay", "ax"], "has_glide"), (["iy", "y", "eh"], "needs_glide")):
            frames = acoustic_frames(["pau", "k", "l", *vowels, "n", "t", "pau"])
            decision, miss, margin, _, _, _ = pronunciation._measure(frames)
            self.assertEqual(decision, expected)
            self.assertLess(miss, .01)
            self.assertGreater(margin, .25)

    def test_spelling_and_silence_do_not_reveal_how_a_learner_said_client(self):
        data = io.BytesIO()
        with wave.open(data, "wb") as wav:
            wav.setparams((1, 2, 16000, 0, "NONE", "NONE"))
            wav.writeframes(bytes(16000))
        for transcript in ("client", "клиент", "клайнт", "My client took the train"):
            self.assertIsNone(pronunciation.assess_client(data.getvalue(), transcript))
            self.assertIsNone(pronunciation.assess_client(b"broken recording", transcript))

    def test_only_one_target_in_an_english_answer_is_eligible(self):
        with patch.object(pronunciation.starter, "read_wav", side_effect=AssertionError("unexpected audio analysis")):
            for text in ("Клиент ушёл домой", "my clientele", "my clients", "client or client?", None):
                self.assertIsNone(pronunciation.assess_client(b"", text))
