import unittest

from world_reasoning import answer


class ConversationalWorldTests(unittest.TestCase):
    def test_cities_in_subordinate_clauses_bind_the_requested_place(self):
        self.assertEqual(answer("I'm headed to Osaka for work. Which currency should I bring?")[0].subject, "Japan")
        self.assertEqual(answer("If I travel from China to Italy, what money should I bring?")[0].subject, "Italy")
        self.assertEqual(answer("When I get off the train in Naples, which country am I in?")[0].object, "Italy")
        self.assertEqual(answer("I'm flying to Moscow. On which continent will I land?")[0].object, "Europe")
        self.assertIsNone(answer("What currency would I need in Manchester?"))
        self.assertEqual(answer("What cash should I use in Manchester, United Kingdom?")[0].subject, "the United Kingdom")

    def test_do_not_borrow_an_entity_from_an_unrelated_clause(self):
        self.assertIsNone(answer("What is the currency of Atlantis if I currently live in France?"))
        self.assertIsNone(answer("What currency should I bring to Antarctica when I visit Peru instead?"))
        self.assertIsNone(answer("What was the exchange rate in Tokyo last week?"))
        self.assertIsNone(answer("How much cash is a flight to Japan?"))

    def test_fractional_quantities_and_units_are_semantic(self):
        self.assertEqual(answer("A bottle holds one and a half liters. How many milliliters is that?")[0].object, "1500 milliliters")
        self.assertEqual(answer("What is two thirds of ninety?")[0].object, "60")
        self.assertEqual(answer("How many minutes are in a quarter of an hour?")[0].object, "15 minutes")
        self.assertEqual(answer("I walked four kilometers and then 500 meters. How far did I walk in total in meters?")[0].object, "4500 meters")
        self.assertIsNone(answer("A box holds three liters. How many minutes is that?"))

    def test_embedded_arithmetic_and_operand_roles(self):
        self.assertEqual(answer("I walk 2 kilometers every day for four days. What is the total distance?")[0].object, "8 kilometers")
        self.assertEqual(answer("I had nine pens and gave four pens away. How many are left?")[0].object, "5 pens")
        self.assertEqual(answer("I had nine pens and Jack gave me four pens. How many do I have now?")[0].object, "13 pens")
        self.assertIsNone(answer("I had nine pens and Jack gave four pens away. How many pens do I have now?"))
        self.assertEqual(answer("Six boxes each contain seven markers. How many markers are there in all?")[0].object, "42 markers")
        self.assertEqual(answer("I buy 3 tickets at $15 each. What do I pay?")[0].object, "45 dollars")
        self.assertEqual(answer("I paid 45 dollars in total for three tickets. How much did each ticket cost?")[0].object, "15 dollars")
        self.assertEqual(answer("A coat costs 80 euros and is 25 percent off. What do I pay?")[0].object, "60 euros")


class NumericTokenTests(unittest.TestCase):
    def test_grouped_english_numbers_are_read_as_whole_operands(self):
        self.assertEqual(answer("How many liters are in 1,500 millilitres?")[0].object, "1.5 liters")
        self.assertEqual(answer("Convert 12,500 millimeters to meters")[0].object, "12.5 meters")
        self.assertEqual(answer("I poured 1,234.50 milliliters, what is that in liters?")[0].object, "1.2345 liters")
        self.assertEqual(answer("Calculate 1,234.50 plus 12,500")[0].object, "13734.5")
        self.assertEqual(answer("After my walk, I drank 1,500 milliliters, how many liters is that?")[0].object, "1.5 liters")
        self.assertEqual(answer("How many minutes is 1½ hours?")[0].object, "90 minutes")

    def test_invalid_groups_cannot_become_a_suffix_measurement(self):
        from measurement_language import answer as read_measures
        for number in ("12,34", "12,34,567", "1.234,50", "12,,500", "12'500", "12_500", "1e-2", "12.3.4", "1, 500"):
            question = f"the bottle holds {number} milliliters, what is that in liters"
            with self.subTest(number=number):
                self.assertIsNone(answer(question))
                self.assertIsNone(read_measures(question))
        self.assertIsNone(answer("Calculate 12,34 plus 5"))
