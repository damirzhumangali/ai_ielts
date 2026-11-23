import unittest

import dialog
import starter


class CoachingTests(unittest.TestCase):
    def test_two_attempts_and_repeat_then_recovery(self):
        first = dialog.turn("city", "My name is Alex.")
        repeat = dialog.turn("city", "Could you repeat that?", attempts=first["attempts"])
        second = dialog.turn("city", "My name is Sam.", attempts=repeat["attempts"])
        self.assertEqual((first["action"], first["attempts"]), ("wrong_step", 1))
        self.assertEqual(repeat["attempts"], 1)
        self.assertEqual((second["state"], second["attempts"]), ("city", 2))
        self.assertIn("«я из»", second["hint"])
        corrected = dialog.turn("city", "I'm from London.", attempts=2)
        self.assertEqual((corrected["state"], corrected["attempts"]), ("question", 0))

    def test_known_spoken_answer_is_recoverable_on_another_step(self):
        for state, phrase in (("city", "My name is Alex."), ("name", "I'm from London.")):
            with self.subTest(state=state):
                audio = starter.synthesize(phrase)
                heard = starter.recognize(audio, starter.listening_lines(state))["text"]
                reply = dialog.turn(state, heard)
                self.assertEqual((heard, reply["state"], reply["action"]), (phrase, state, "wrong_step"))

    def test_voice_milk_revision_then_order(self):
        order = {"drink": "tea", "milk": "yes"}
        audio = starter.synthesize("No milk, please.")
        heard = starter.recognize(audio, starter.listening_lines("cafe_place"))["text"]
        revised = dialog.turn("cafe_place", heard, order, attempts=1)
        self.assertEqual((revised["state"], revised["order"]["milk"], revised["attempts"]),
                         ("cafe_place", "no", 0))
        receipt = dialog.turn(revised["state"], "To go, please.", revised["order"])
        self.assertEqual(receipt["order"], {"drink": "tea", "milk": "no", "place": "to_go"})
