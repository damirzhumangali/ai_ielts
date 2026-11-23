import unittest

import dialog
import native_lines


class CafeRevisions(unittest.TestCase):
    def test_replace_drink_then_change_milk_before_choosing_place(self):
        order = dialog.turn("cafe_order", "Tea, please.")
        changed = dialog.turn(order["state"], "Actually, coffee instead.", order["order"])
        self.assertEqual((changed["action"], changed["state"]), ("revise", "cafe_milk"))
        self.assertEqual(changed["order"], {"drink": "coffee"})
        self.assertEqual(order["order"], {"drink": "tea"})
        self.assertIn("кофе", changed["hint"])
        add_milk = dialog.turn(changed["state"], "Milk, please.", changed["order"])
        for correction in ("Actually, no milk.", "No milk, please."):
            with self.subTest(correction=correction):
                changed = dialog.turn(add_milk["state"], correction, add_milk["order"])
                self.assertEqual((changed["action"], changed["state"]), ("revise", "cafe_place"))
                self.assertEqual(changed["order"], {"drink": "coffee", "milk": "no"})
                self.assertIn("без молока", changed["hint"])
                self.assertIsNotNone(native_lines.lookup(changed["text"]))
                result = dialog.turn(changed["state"], "To go, please.", changed["order"])
                self.assertIn("кофе, без молока, с собой", result["hint"])

    def test_change_all_choices_keeps_exact_receipt_and_existing_voice(self):
        old = {"drink": "tea", "place": "here"}
        for phrase in ("Actually, coffee with milk to go.", "Could I switch to coffee with milk to go?"):
            with self.subTest(phrase=phrase):
                reply = dialog.turn("cafe_milk_last", phrase, old)
                self.assertEqual(reply["order"], {"drink": "coffee", "milk": "yes", "place": "to_go"})
                self.assertEqual(reply["state"], "cafe_done")
                self.assertIn("кофе, с молоком, с собой", reply["hint"])
                self.assertIsNotNone(native_lines.lookup(reply["text"]))

    def test_contextual_instead_of_and_bare_milk_confirmation(self):
        changed = dialog.turn("cafe_milk_last", "Coffee instead of tea, please.",
                              {"drink": "tea", "place": "here"})
        self.assertEqual(changed["state"], "cafe_milk_last")
        self.assertEqual(changed["order"], {"drink": "coffee", "place": "here"})
        add_milk = dialog.turn("cafe_place", "Milk, please.", {"drink": "tea", "milk": "no"})
        self.assertEqual((add_milk["state"], add_milk["order"]["milk"]), ("cafe_place", "yes"))

    def test_denial_questions_conflicting_choices_and_unrelated_mentions(self):
        old = {"drink": "tea"}
        for phrase in ("I didn’t order coffee with milk.", "I didn't order coffee.",
                       "Do you have coffee instead?", "Actually, coffee or tea?",
                       "Actually I watched a movie about coffee with milk.", "Actually, coffee and tea.",
                       "Coffee instead of milk.", "Could you repeat that?"):
            with self.subTest(phrase=phrase):
                reply = dialog.turn("cafe_milk", phrase, old)
                self.assertEqual((reply["state"], reply["order"]), ("cafe_milk", old))
                self.assertIn(reply["action"], ("clarify", "repeat"))
        unrelated = dialog.turn("cafe_order", "Actually, my daughter spilled tea with milk.")
        self.assertEqual((unrelated["state"], unrelated["order"]), ("cafe_order", {}))

    def test_answer_place_before_drink(self):
        reply = dialog.turn("cafe_order", "To go, please.")
        self.assertEqual(reply["state"], "cafe_order")
        self.assertEqual(reply["order"], {"place": "to_go"})
        self.assertIn("с собой", reply["hint"])
        reply = dialog.turn(reply["state"], "Coffee, please.", reply["order"])
        self.assertEqual(reply["state"], "cafe_milk_last")
        reply = dialog.turn(reply["state"], "No milk, please.", reply["order"])
        self.assertEqual(reply["state"], "cafe_done")
        self.assertEqual(reply["order"], {"place": "to_go", "drink": "coffee", "milk": "no"})
