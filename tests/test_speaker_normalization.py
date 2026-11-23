import unittest
from unittest.mock import patch

import numpy as np

import starter
import starter_tts
from voice import _wav


class SpeakerNormalizationTests(unittest.TestCase):
    def test_disagreeing_frequency_views_cannot_override_the_first_pass(self):
        original = ("Could you repeat that?", 1.8, .1)
        yes, no = ("Yes, please.", .9, .6), ("No, thanks.", 1., .7)
        sample = starter.read_wav(starter_tts.synthesize("Could you repeat that?"))
        with patch.object(starter, "_phrase_match", side_effect=[original, yes, no, None]):
            self.assertEqual(starter.match_audio(sample), original)

    def test_frequency_shifted_responses_keep_their_words_and_polarity(self):
        # These artificial fixtures move pitch and formants together without any
        # learner recordings. Exercise both directions and both fixture voices.
        for phrase, speaker, speed in (("Yes, please.", "bdl", .8),
                                       ("No, thank you.", "slt", 1.15)):
            with self.subTest(phrase=phrase):
                clip = starter.read_wav(starter_tts.synthesize(phrase, speaker=speaker))
                shifted = np.interp(np.arange(0, len(clip), speed), np.arange(len(clip)), clip)
                wav = _wav(shifted)
                result = starter.recognize(wav, starter.listening_lines("cafe_milk"))
                self.assertEqual(result["text"], phrase)
                wrong_step = starter.recognize(wav, starter.listening_lines("cafe_place"))
                self.assertFalse(wrong_step["text"])
                self.assertNotIn("suggestion", wrong_step)
