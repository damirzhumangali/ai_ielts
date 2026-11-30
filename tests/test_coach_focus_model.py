import unittest

import coach_focus_model as focus


class FocusModelTests(unittest.TestCase):
    def test_details_from_earlier_answers_give_way_to_the_new_information(self):
        prior = "I work at the sailing club with my brother."
        detail = "All the dinghies have names from a comic book."
        for answer in (prior + " " + detail, detail + " " + prior):
            self.assertEqual(focus.select(answer, previous=prior), detail)

    def test_corrections_qualifiers_and_units_travel_with_the_claim(self):
        for answer in ("Я не водитель. Я механик.", "I met him in August. Actually, I meant April.",
                       "Actually I did not name it. My brother did.",
                       "I make fifteen dollars per hour. Except on Sundays.", "My flat is 3.5 km from work."):
            self.assertEqual(focus.select(answer), answer)

    def test_new_event_in_unpunctuated_speech_can_be_selected(self):
        prior = "i usually hang around our old bookshop for a bit after work in the evening to catch up with everyone"
        later = "and then i found a sealed letter from my dad in an atlas"
        self.assertEqual(focus.select(prior + " " + later, previous=prior), later)
