import unittest

import server


class QuestionFormTests(unittest.TestCase):
    def setUp(self):
        self.start = server.start_coach("ru")

    def turn(self, text):
        return server.coach_turn(text, self.start["memory"], self.start["coachState"], "ru")

    def test_spoken_question_word_inflections_without_punctuation(self):
        for question, answer in (("Какая столица Италии.", "Рим"), ("Какую валюту используют в Канаде.", "CAD")):
            with self.subTest(question=question):
                reply = self.turn(question)
                self.assertIn("IELTS", reply["voiceText"])
                self.assertNotIn(answer, reply["text"])
                self.assertEqual(reply["coachState"], self.start["coachState"])

    def test_vocabulary_used_in_connected_utterances(self):
        for question, expected in [
                ("Как будет доброе утро на английском.", "Good morning"),
                ("Скажи, как сказать мы не хотим хлеб по-английски.", "We don't want bread"),
                ("Переведи я люблю рисовать на английский.", "I like to draw")]:
            with self.subTest(question=question):
                self.assertIn(expected, self.turn(question)["text"])
