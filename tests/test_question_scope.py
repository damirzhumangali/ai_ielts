import unittest

import conversation
from question_language import asks_about_question_scope


class QuestionScopeTest(unittest.TestCase):
    def test_scope_is_answered_without_punctuation_in_both_languages(self):
        first = conversation.turn("Can you answer every question")
        again = conversation.turn("ты на все вопросы будешь отвечать", first["memory"])
        self.assertTrue(first["understood"] and again["understood"])
        self.assertIn("If I don't know", first["text"])
        self.assertIn("teach", again["text"])
        self.assertNotEqual(first["text"], again["text"])

    def test_scope_does_not_capture_an_actual_subject_question(self):
        self.assertFalse(asks_about_question_scope("do you know where i live"))
        self.assertFalse(asks_about_question_scope("what questions can you answer about my brother"))
        saved = conversation.turn("I live in Almaty.")
        result = conversation.turn("Where do I live?", saved["memory"])
        self.assertIn("Almaty", result["text"])
