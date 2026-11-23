import unittest

import dialog
from tutor_search import lookup


class LessonExplanationTest(unittest.TestCase):
    def test_each_spoken_repair_opens_a_relevant_card_and_student_can_retry(self):
        cases = [
            ("name", "My name Alex.", "introduce-name", "My name is Alex.", "city"),
            ("city", "I from Almaty.", "from-live", "I am from Almaty.", "question"),
            ("cafe_order", "I am want a coffee.", "cafe-would-like", "I would like a coffee.", "cafe_milk"),
            ("cafe_order", "I am want a tea.", "cafe-would-like", "I would like tea.", "cafe_milk"),
            ("shop_price", "How much this bag?", "shop-price", "How much is this hat?", "shop_buy_hat"),
            ("shop_buy", "I will takes it.", "will-base", "I'll take it.", "shop_done"),
            ("directions_ask", "Where the bank?", "directions-where", "Where is the bank?", "directions_check_bank"),
            ("hotel_checkin", "I have reservation.", "hotel-reservation", "I have a reservation.", "hotel_name"),
            ("hotel_nights", "Two night.", "hotel-nights", "Two nights, please.", "hotel_done"),
        ]
        for state, mistake, source, retry, next_state in cases:
            with self.subTest(mistake=mistake):
                repair = dialog.turn(state, mistake)
                self.assertEqual(repair["action"], "repair")
                explanation = lookup(repair["grammarQuestion"])
                self.assertTrue(explanation["found"], repair["grammarQuestion"])
                self.assertEqual(explanation["source"]["id"], source)
                self.assertEqual(dialog.turn(repair["state"], retry)["state"], next_state)
