import unittest

import story_price


class StoryPriceTests(unittest.TestCase):
    def test_named_item_matches_its_own_amount(self):
        cases = (
            ("How much did the lamp cost?", "I paid 24 dollars for the lamp and 30 dollars for the chair.", "24 dollars."),
            ("What was the price of the tripod?", "I bought the tripod for €15.80. The spare battery cost €8.", "€15.80."),
            ("How much was the blanket?", "The blanket cost one hundred and five pounds.", "one hundred and five pounds."),
            ("Сколько стоил багаж?", "Я купил билет за 400 тенге, а за багаж заплатил 250 тенге.", "250 тенге."),
            ("Во сколько обошлась доставка?", "Доставка обошлась мне в 1 250 рублей, а сам стол стоил 5 000 рублей.", "1 250 рублей."),
            ("За сколько я купил лестницу?", "Я купил лестницу за три тысячи рублей.", "три тысячи рублей."),
            ("How much did my tent cost?", "My tent cost around $35.", "around $35."),
            ("Сколько стоила чашка?", "Чашка стоила не больше 300 тенге.", "не больше 300 тенге."),
            ("Сколько стоила папка?", "Я купил папку за 25 рублей.", "25 рублей."),
        )
        for question, story, expected in cases:
            with self.subTest(question=question):
                self.assertEqual(story_price.answer(question, [story], "en"), expected)

    def test_corrections_are_scoped_to_the_item(self):
        story = ["My mug cost £11 and my hat cost £21.", "Actually, the mug cost £14."]
        self.assertEqual(story_price.answer("How much did my mug cost?", story, "en"), "£14.")
        self.assertEqual(story_price.answer("How much did my hat cost?", story, "en"), "£21.")
        story = ["Блокнот стоил 20 евро.", "Блокнот стоил не 20 евро, а 15 евро."]
        self.assertEqual(story_price.answer("Сколько стоил блокнот?", story, "ru"), "15 евро.")
        story = ["The lamp cost $9.", "The lamp didn't cost $9."]
        self.assertNotIn("9", story_price.answer("How much was the lamp?", story, "en"))

    def test_uncertainty_or_multiple_purchases(self):
        for story in (
            ["I budgeted $45 for a tent."], ["If I had found a sale, the tent cost $40."],
            ["The tent cost between 5 and 35 pounds."], ["The ticket cost $7 and I put my tent away."],
            ["The tent cost £5 last year. The tent cost £8 this year."],
            ["My tent didn't cost 6 euros."], ['My sister asked, "Did the tent cost $16?"'],
        ):
            with self.subTest(story=story):
                answer = story_price.answer("How much did my tent cost?", story, "en")
                self.assertIsNotNone(answer)
                self.assertNotRegex(answer, r"\d")
        self.assertEqual(story_price.answer("How much did it cost?", ["A lamp cost £3 and a mug cost £1."], "en"),
                         "Which purchase do you mean?")
        self.assertIsNone(story_price.answer("How much time did you spend walking?", [], "en"))
        self.assertIsNone(story_price.answer("Where did I buy a lamp?", ["The lamp cost £3."], "en"))
        self.assertIsNone(story_price.answer("How much does a helicopter cost?", ["The lamp cost £3."], "en"))
        self.assertIsNone(story_price.answer("Сколько стоит самолёт?", ["Я взял ломтик сыра."], "ru"))
