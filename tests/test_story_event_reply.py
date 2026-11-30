import unittest

from story_event_reply import realize


class GroundedTransportTests(unittest.TestCase):
    def line(self, q, turn, span):
        a = turn.index(span)
        return realize(q, turn, a, a + len(span))

    def test_expands_vehicle_only_inside_its_own_asserted_clause(self):
        text = "Но в ту пятницу линия была закрыта, и коллега подвёз меня на мотоцикле."
        question = "На чём я приехала в пятницу?"
        self.assertEqual(self.line(question, text, "на мотоцикле"), "Тебя подвёз коллега на мотоцикле.")
        self.assertEqual(self.line(question, text, "мотоцикле"), "Тебя подвёз коллега на мотоцикле.")
        self.assertIsNone(self.line(question, text, "линия была закрыта"))
        self.assertIsNone(self.line("Почему я опоздала?", text, "на мотоцикле"))

    def test_lift_and_own_journey_switch_person(self):
        pairs = [
            ("How did we get there?", "Our neighbour gave us a lift in her car.", "her car",
             "Your neighbour gave you a lift in her car."),
            ("How did I travel home?", "I took the tram, because our car broke down.", "the tram",
             "You took the tram."),
            ("На чём я добрался домой?", "Я приехал домой на автобусе.", "автобусе",
             "Ты приехал домой на автобусе."),
        ]
        for question, turn, span, answer in pairs:
            with self.subTest(turn=turn):
                self.assertEqual(self.line(question, turn, span), answer)

    def test_ambiguous_mentions_keep_original_extract(self):
        for question, turn, span in [
            ("How did I arrive?", "I thought my neighbour drove me in her car.", "car"),
            ("How did I arrive?", "My colleague didn't drive me on a motorbike.", "motorbike"),
            ("На чём я приехала?", "Мама спросила: «Ты приехала на автобусе?»", "автобусе"),
            ("На чём я приехала?", "Я хотел приехать на такси.", "такси"),
            ("Как я добрался домой?", "Я пересказал историю про автобус.", "автобус"),
            ("How did I arrive?", "I took the bus или ехал на поезде.", "the bus"),
            ("How did I arrive?", "My sister took the bus.", "the bus"),
            ("How did I arrive?", "We took the bus and she rode her bike.", "the bus"),
        ]:
            with self.subTest(turn=turn):
                self.assertIsNone(self.line(question, turn, span))
