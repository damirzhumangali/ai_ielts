import unittest

import dialog
import review
import starter


class ReviewExerciseTests(unittest.TestCase):
    def test_all_six_examples_can_be_heard_and_spoken(self):
        skills = ("name", "city", "question", "cafe_order", "cafe_milk", "cafe_place")
        for skill in skills:
            with self.subTest(skill=skill):
                card = review.exercise(skill)
                example = card["example"]
                self.assertIn(example, card["recognizableLines"])
                self.assertIn(example, starter.candidate_lines(card["state"]))
                self.assertNotIn(example, starter.PRACTICE_ERRORS)
                audio = starter.synthesize(example)
                heard = starter.recognize(audio, starter.listening_lines(card["state"]))["text"]
                self.assertEqual(heard, example)
                self.assertTrue(review.evaluate(skill, heard)["graded"])
                for line in card["recognizableLines"]:
                    result = review.evaluate(skill, line)
                    self.assertEqual(result["correct"], line not in card["practiceErrors"])
                    self.assertTrue(result["graded"])

    def test_correct_answers_may_differ_from_examples(self):
        alternatives = {
            "name": ["My name is Aruzhan.", "I go by Maya.", "Call me Sara.", "i am molly"],
            "city": ["I grew up near Oxford.", "I live in Astana.", "My hometown is Tbilisi."],
            "question": ["What should I call you?", "What country do you come from?",
                         "Could you tell me your name?", "Where do you live?"],
            "cafe_order": ["Tea, please.", "Coffee to go, please.", "A tea with milk to go, please."],
            "cafe_milk": ["Yes, thank you.", "Without milk, please.", "Actually, with milk."],
            "cafe_place": ["For here, please.", "To go, thanks.", "I'll have it here."],
        }
        for skill, lines in alternatives.items():
            for line in lines:
                with self.subTest(skill=skill, line=line):
                    result = review.evaluate(skill, line)
                    self.assertTrue(result["correct"])
                    self.assertTrue(result["graded"])

    def test_controls_ambiguity_and_unrelated_answers_earn_no_credit(self):
        for skill in review.PROMPTS:
            for line in ("Could you repeat that?", "Goodbye!", "Qwerty", "I don't understand."):
                with self.subTest(skill=skill, line=line):
                    result = review.evaluate(skill, line)
                    self.assertFalse(result["correct"])
                    self.assertFalse(result["graded"])
            for other in review.PROMPTS.keys() - {skill}:
                with self.subTest(skill=skill, other=other):
                    also_names_self = {skill, other} == {"name", "hotel_name"}
                    self.assertEqual(review.evaluate(skill, review.exercise(other)["example"])["correct"], also_names_self)

    def test_new_situations_require_the_requested_meaning(self):
        for level in (1, 2):
            for skill in review.PROMPTS:
                with self.subTest(skill=skill, level=level):
                    card = review.exercise(skill, level)
                    self.assertTrue(review.evaluate(skill, card["example"], level)["correct"])
                    self.assertIn(card["example"], starter.candidate_lines(card["state"]))
        for skill, text in (("city", "I am from London."), ("city", "My friend is from Almaty."),
                            ("cafe_order", "Coffee, please."), ("cafe_milk", "Without milk, please."),
                            ("cafe_place", "To go, please.")):
            with self.subTest(skill=skill, text=text):
                result = review.evaluate(skill, text, 1)
                self.assertTrue(result["graded"])
                self.assertFalse(result["correct"])
        self.assertFalse(review.evaluate("city", "Could you repeat that?", 1)["graded"])

    def test_full_intro_phrases_and_explicit_questions(self):
        for skill in ("name", "city"):
            for text in ("Alex", "London", "New York"):
                with self.subTest(skill=skill, text=text):
                    self.assertFalse(review.evaluate(skill, text)["correct"])
        for text in ("My name is Alex. And you?", "And you?", "Where do you work?",
                     "Where are you going?", "When were you born?", "What's your dog's name?",
                     "Where is your coffee from?", "How do you spell your name?",
                     "Do you like where you live?", "What's your hometown like?"):
            with self.subTest(text=text):
                self.assertFalse(review.evaluate("question", text)["correct"])

    def test_only_the_requested_order_detail_counts(self):
        self.assertEqual(review.exercise("cafe_milk_last"), review.exercise("cafe_milk"))
        self.assertTrue(review.evaluate("cafe_milk_last", "No, thanks.")["correct"])
        for skill, text in (("cafe_order", "Actually, for here."), ("cafe_place", "Actually, with milk."),
                            ("cafe_order", "Could you recommend a tea?"), ("cafe_order", "I love black coffee."),
                            ("cafe_place", "Come here."), ("cafe_place", "I love it here."),
                            ("cafe_place", "I want to go to school."), ("cafe_milk_last", "Coffee, please.")):
            with self.subTest(skill=skill, text=text):
                self.assertFalse(review.evaluate(skill, text)["correct"])

    def test_feedback_carries_the_specific_correction(self):
        for skill, text in (("name", "My name Alex."), ("city", "I from Almaty."),
                            ("cafe_order", "I am want a coffee."),
                            ("cafe_milk", "I doesn't want milk."), ("cafe_place", "I want take it to go.")):
            with self.subTest(skill=skill):
                reply = dialog.turn(skill, text, review.SEED_ORDERS.get(skill))
                self.assertEqual(reply["action"], "repair")
                result = review.evaluate(skill, text)
                self.assertFalse(result["correct"])
                self.assertTrue(result["graded"])
                self.assertEqual(result["feedback"], reply["hint"])

    def test_invalid_inputs(self):
        for skill in ("done", "arbitrary", None, []):
            with self.subTest(skill=skill), self.assertRaises(ValueError):
                review.exercise(skill)
        for text in (None, {}, "  ", "a" * 401):
            with self.subTest(text=text), self.assertRaises(ValueError):
                review.evaluate("name", text)
