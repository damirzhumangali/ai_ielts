"""Contextual fixed-phrase recognition, checked with generated local fixtures."""
import unittest

import numpy as np

import dialog
from lessons import LESSONS
import starter
import voice


class CafeSpeechTests(unittest.TestCase):
    def test_menu_is_covered_through_every_roleplay_stage(self):
        with self.assertRaises(ValueError):
            starter.candidate_lines("bad_state")
        self.assertEqual(starter.candidate_lines("cafe_done"), [])
        self.assertEqual(starter.candidate_lines("done"), [])
        for phrase in dialog.spoken_lines("cafe") + starter.lesson_lines("cafe"):
            with self.subTest(phrase=phrase):
                sound = starter.read_wav(starter.synthesize(phrase))
                self.assertGreater(len(sound), 1600)
        self.assertSetEqual(set(starter.LEARNER_LINES),
                            {line for course in LESSONS for line in starter.lesson_lines(course)}
                            | set(starter.candidate_lines("review_friend_city")))

    def test_different_orders_are_preserved(self):
        stages = {
            "cafe_order": ["Coffee, please.", "Tea, please.", "I would like a coffee.",
                           "I am want a coffee."],
            "cafe_milk": ["Milk, please.", "No milk, please."],
            "cafe_place": ["For here, please.", "To go, please."],
        }
        for state, phrases in stages.items():
            for phrase in phrases:
                with self.subTest(state=state, phrase=phrase):
                    src = starter.read_wav(starter.synthesize(phrase))
                    captured = voice._wav(np.pad(src * .48, (3800, 6000)))
                    self.assertEqual(starter.recognize(captured, starter.candidate_lines(state))["text"], phrase)

    def test_wrong_stage_silence_and_other_lesson_do_not_advance(self):
        allowed = starter.candidate_lines("cafe_milk")
        for phrase in ("My name is Sam.", "Tea, please.", "To go, please."):
            response = starter.recognize(starter.synthesize(phrase), allowed)
            self.assertFalse(response["text"])
            self.assertNotIn("suggestion", response)
        silent = voice._wav(np.zeros(24000))
        self.assertEqual(starter.recognize(silent, allowed)["reason"], "silence")
        self.assertFalse(starter.recognize(starter.synthesize("Milk, please."), [])["text"])


if __name__ == "__main__":
    unittest.main()
