import unittest

import numpy as np

import dialog
import starter
import starter_tts
import voice


class SpokenVariantTests(unittest.TestCase):
    def test_both_speakers_and_the_order_use_the_same_words(self):
        examples = [
            ("cafe_order", "I'd like tea, please.", {}, {"drink": "tea"}),
            ("cafe_order", "I'd like a coffee to go.", {}, {"drink": "coffee", "place": "to_go"}),
            ("cafe_milk", "Yes, please.", {"drink": "tea"}, {"drink": "tea", "milk": "yes"}),
            ("cafe_milk", "Yes, thank you.", {"drink": "tea"}, {"drink": "tea", "milk": "yes"}),
            ("cafe_milk", "No, thank you.", {"drink": "tea"}, {"drink": "tea", "milk": "no"}),
            ("cafe_milk_last", "No, thanks.", {"drink": "tea", "place": "here"},
             {"drink": "tea", "milk": "no", "place": "here"}),
            ("cafe_milk", "Without milk, please.", {"drink": "coffee"}, {"drink": "coffee", "milk": "no"}),
            ("cafe_place", "To go, thanks.", {"drink": "tea", "milk": "yes"},
             {"drink": "tea", "milk": "yes", "place": "to_go"}),
        ]
        for state, phrase, previous, expected in examples:
            for speaker in ("slt", "bdl"):
                with self.subTest(phrase=phrase, speaker=speaker):
                    source = starter_tts.synthesize(phrase, speaker=speaker)
                    capture = voice._wav(np.pad(starter.read_wav(source) * .5, (4200, 6800)))
                    transcript = starter.recognize(capture, starter.listening_lines(state))
                    self.assertEqual(transcript["text"], phrase)
                    self.assertEqual(dialog.turn(state, transcript["text"], previous)["order"], expected)

    def test_short_responses_are_only_offered_at_their_question(self):
        for stage, phrase in (("cafe_order", "No, thanks."), ("cafe_place", "Yes, please."),
                              ("cafe_milk", "To go, thanks."), ("name", "Without milk, please.")):
            with self.subTest(stage=stage, phrase=phrase):
                audio = starter_tts.synthesize(phrase)
                self.assertNotIn(phrase, starter.candidate_lines(stage))
                transcript = starter.recognize(audio, starter.listening_lines(stage))
                self.assertFalse(transcript["text"])
                self.assertNotIn("suggestion", transcript)
