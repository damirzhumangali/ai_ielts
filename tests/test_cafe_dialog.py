import unittest

import dialog
import review


class CafeLesson(unittest.TestCase):
    def test_menu_and_receipt(self):
        reply = dialog.start("cafe")
        self.assertEqual(reply["order"], {})
        for phrase, expected in (("Tea, please.", "cafe_milk"), ("No milk, please.", "cafe_place"),
                                 ("For here, please.", "cafe_done")):
            reply = dialog.turn(reply["state"], phrase, reply["order"])
            self.assertEqual(reply["state"], expected)
            self.assertIn(reply["text"], dialog.spoken_lines("cafe"))
        self.assertEqual(reply["order"], {"drink": "tea", "milk": "no", "place": "here"})
        for detail in ("чай", "без молока", "здесь"):
            self.assertIn(detail, reply["hint"])

    def test_compound_remembers_and_negation_stays_local(self):
        first = dialog.turn("cafe_order", "I would like a coffee to go.")
        self.assertEqual(first["order"], {"drink": "coffee", "place": "to_go"})
        self.assertEqual(first["state"], "cafe_milk_last")
        result = dialog.turn(first["state"], "No, thanks.", first["order"])
        self.assertEqual(result["order"], {"drink": "coffee", "milk": "no", "place": "to_go"})
        self.assertEqual(result["state"], "cafe_done")
        choice = dialog.turn("cafe_order", "Tea instead of coffee, please.")
        self.assertEqual(choice["order"], {"drink": "tea"})
        follow = dialog.turn("cafe_milk", "No milk to go, please.", choice["order"])
        self.assertEqual(follow["order"], {"drink": "tea", "milk": "no", "place": "to_go"})

    def test_ambiguous_order_does_not_change_choices(self):
        for phrase in ("I don't want coffee.", "Coffee or tea?", "I would like pizza and coffee.",
                       "My friend drinks tea.", "What is your name?"):
            with self.subTest(phrase=phrase):
                reply = dialog.turn("cafe_order", phrase)
                self.assertEqual((reply["order"], reply["action"]), ({}, "clarify"))
        prior = {"drink": "coffee"}
        for phrase in ("I have a milk allergy.", "Will milk stay fresh?", "Milk costs too much.",
                       "I don't know whether I want milk.", "I don't want coffee with milk."):
            with self.subTest(phrase=phrase):
                reply = dialog.turn("cafe_milk", phrase, prior)
                self.assertEqual((reply["order"], reply["action"]), (prior, "clarify"))

    def test_repair_repeat_and_shortcuts(self):
        for bad in ("I would coffee", "I am want a coffee."):
            self.assertIn("grammarQuestion", dialog.turn("cafe_order", bad))
        self.assertNotIn("grammarQuestion", dialog.turn("cafe_order", "I would like coffee."))
        for state in dialog.CAFE_STATES[:-1]:
            self.assertEqual(dialog.turn(state, "Could you repeat that?")["state"], state)
            self.assertEqual(dialog.turn(state, "Goodbye!")["state"], "cafe_done")
        all_at_once = dialog.turn("cafe_order", "Tea without milk to go, please.")
        self.assertEqual(all_at_once["state"], "cafe_done")
        self.assertEqual(all_at_once["order"], {"drink": "tea", "milk": "no", "place": "to_go"})

    def test_test_paraphrase_families_are_unseen(self):
        # Dataset loader rejects duplicates across any split and checks family IDs as a unit.
        corpus = dialog._cafe_dataset()
        self.assertEqual(sum(map(len, corpus["test"].values())), 32)
        for name in ("train", "validation", "test"):
            self.assertEqual(set(corpus[name]), {"order", "milk", "place", "repeat", "other"})

    def test_small_talk_does_not_place_an_order_or_create_a_review_failure(self):
        for state, phrase, order in (
            ("cafe_order", "Could you recommend a tea?", {}),
            ("cafe_order", "I love black coffee.", {}),
            ("cafe_place", "Come here.", {"drink": "tea", "milk": "no"}),
            ("cafe_place", "Please come here.", {"drink": "coffee", "milk": "yes"}),
            ("cafe_place", "I love it here.", {"drink": "tea", "milk": "no"}),
        ):
            with self.subTest(phrase=phrase):
                reply = dialog.turn(state, phrase, order)
                self.assertEqual((state, order, "clarify"), (reply["state"], reply["order"], reply["action"]))
                repeated = dialog.turn(state, "Could you repeat that?", reply["order"])
                self.assertEqual((state, order, "repeat"), (repeated["state"], repeated["order"], repeated["action"]))
                graded = review.evaluate(state, phrase)
                self.assertFalse(graded["correct"])
                self.assertFalse(graded["graded"])
                answer = "Tea, please." if state == "cafe_order" else "For here, please."
                self.assertIn(dialog.turn(state, answer, order)["action"], {"advance", "done"})

    def test_milk_refusal_never_becomes_a_request_for_milk(self):
        for state, order in (("cafe_milk", {"drink": "tea"}),
                             ("cafe_milk_last", {"drink": "tea", "place": "here"})):
            for text in ("I doesn't want milk.", "I do not wants any milk, please."):
                with self.subTest(state=state, text=text):
                    reply = dialog.turn(state, text, order)
                    self.assertEqual((reply["state"], reply["action"], reply["order"]), (state, "repair", order))
                    self.assertIn("don't want", reply["hint"])
                    self.assertNotIn("milk", dialog.cafe_slots(text, state))
                    retry = dialog.turn(state, "I don't want milk.", reply["order"])
                    self.assertEqual(retry["order"], {**order, "milk": "no"})

    def test_missing_to_keeps_the_order_open_for_a_retry(self):
        order = {"drink": "coffee", "milk": "no"}
        for text, corrected, place in (("I want stay here.", "I want to stay here.", "here"),
                                       ("I want take it to go.", "I want to take it to go.", "to_go")):
            with self.subTest(text=text):
                reply = dialog.turn("cafe_place", text, order)
                self.assertEqual((reply["state"], reply["action"], reply["order"]), ("cafe_place", "repair", order))
                self.assertIn(corrected, reply["hint"])
                retry = dialog.turn("cafe_place", corrected, order)
                self.assertEqual((retry["state"], retry["order"]["place"]), ("cafe_done", place))


if __name__ == "__main__":
    unittest.main()
