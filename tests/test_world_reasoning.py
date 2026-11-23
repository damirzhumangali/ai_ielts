import unittest

from answer_realizer import Fact
from world_reasoning import answer


class WorldReasoningTests(unittest.TestCase):
    def test_geography_inverses_and_two_hop_joins(self):
        self.assertEqual(answer("Which country is Accra the capital of?"), [Fact("capital", "Ghana", "Accra")])
        self.assertEqual(answer("What currency would I need in Prague?"), [Fact("uses_currency", "Czechia", "the Czech koruna")])
        self.assertEqual(answer("What is the capital of the country that uses the Kazakhstani tenge?"),
                         [Fact("capital", "Kazakhstan", "Astana")])
        self.assertEqual(answer("What is the capital of the country that uses the euro?"), None)
        self.assertEqual(answer("Which continent is Ankara in?"), [Fact("located_in", "Ankara", "Asia")])

    def test_comparisons_use_the_numeric_order_in_both_directions(self):
        self.assertEqual(answer("Which has a larger area, Chad or Poland?"), [Fact("larger", "Chad", "Poland")])
        self.assertEqual(answer("Between Chad and Poland, which one is smaller?"), [Fact("smaller", "Poland", "Chad")])
        self.assertEqual(answer("Is Poland larger than Chad?"), [Fact("larger", "Poland", "Chad", False)])
        self.assertEqual(answer("Is Dublin larger than Vienna?"), None)
        self.assertEqual(answer("Is Poland bigger than Chad by population?"), None)

    def test_questions_compare_data_instead_of_word_order(self):
        self.assertEqual(answer("Which country is bigger: Finland or Italy?"), [Fact("larger", "Finland", "Italy")])
        self.assertEqual(answer("Do Finland and Ireland use the same currency?"),
                         [Fact("uses_currency", "Finland", "the euro", True), Fact("uses_currency", "Ireland", "the euro")])
        self.assertEqual(answer("What currency do both Finland and Sweden use?"),
                         [Fact("uses_currency", "Finland", "the euro"), Fact("uses_currency", "Sweden", "the Swedish krona")])
        self.assertEqual(answer("Which country's capital city is Lima?"), [Fact("capital", "Peru", "Lima")])
        self.assertEqual(answer("In which country is Lima located?"), [Fact("located_in", "Lima", "Peru")])

    def test_places_currencies_and_borders_remain_distinct(self):
        self.assertEqual(answer("Do Slovakia and Austria share a border?"), [Fact("borders", "Slovakia", "Austria", True)])
        self.assertEqual(answer("Which currency is used in Bulgaria?"), [Fact("uses_currency", "Bulgaria", "the euro")])
        self.assertEqual(answer("Is the capital of Finland better than Spain's capital?"), None)
        self.assertEqual(answer("What was the currency of Finland in 1980?"), None)
        self.assertEqual(answer("What is the capital of South Africa?"), None)
        facts = answer("Name two countries in Africa")
        self.assertEqual(facts[0].relation, "examples")
        self.assertEqual(len(facts[0].object.split(" and ")), 2)

    def test_conversion_handles_fractional_results_offsets_and_dimensions(self):
        self.assertEqual(answer("Convert 37 degrees Celsius to Fahrenheit"),
                         [Fact("equals", "37 degrees Celsius", "98.6 degrees Fahrenheit")])
        self.assertEqual(answer("How many centimeters are in three inches?"),
                         [Fact("equals", "3 inches", "7.62 centimeters")])
        self.assertEqual(answer("Convert 0.00000001 meters to kilometers"),
                         [Fact("equals", "0.00000001 meters", "0.00000000001 kilometers")])
        self.assertEqual(answer("How many liters are in four pounds?"), None)
        self.assertEqual(answer("Convert two dollars to yen"), None)

    def test_arithmetic_calculates_unseen_compositions(self):
        self.assertEqual(answer("What is eighteen minus six divided by three?")[0].object, "16")
        self.assertEqual(answer("Calculate (18 minus 6) divided by 3")[0].object, "4")
        self.assertEqual(answer("What is 14.5 percent of 268?")[0].object, "38.86")
        self.assertIsNone(answer("Calculate 9 divided by (3 minus 3)"))
        self.assertIsNone(answer("What is 100 ** 100?"))
