import unittest
from unittest.mock import patch

import ielts_support
import server
import speaking_coach


class StoryReaderAccountTests(unittest.TestCase):
    def test_temporal_accounts_and_genuine_questions(self):
        for text in ("When the shower stopped we moved to the courtyard.",
                     "When the bell rang, I carried out the sandwiches.",
                     "Когда он остыл, я положила его в коробку.",
                     "Когда репетировали танец, зеркало запотело."):
            with self.subTest(text=text):
                self.assertFalse(speaking_coach.is_question(text))
        for text in ("When the bell rang, did we go downstairs?",
                     "When exactly did we move to the courtyard",
                     "Когда он остыл, ты помнишь", "Когда пришёл курьер"):
            with self.subTest(text=text):
                self.assertTrue(speaking_coach.is_question(text))

    def test_unpunctuated_followup_preserves_spoken_account_and_indirect_questions(self):
        account = "я опоздала на лодку и перебралась через реку на пароме"
        q = "на чём я добралась до рынка"
        self.assertEqual(ielts_support.account_and_question(account + " " + q), (account, q))
        self.assertEqual(ielts_support.account_and_question(account + " напомни " + q), (account, "напомни " + q))
        for statement in ("я переспросила у брата на чём я приехала вчера",
                          "сначала я опоздала а потом забыла на каком автобусе мы уехали",
                          "я посмотрела на чём я сижу", "я повторила «На чём я настаивала?»"):
            with self.subTest(statement=statement):
                self.assertIsNone(ielts_support.account_and_question(statement))

    def test_temporal_narrative_reaches_the_model_in_separate_and_combined_turns(self):
        cases = (
            ("en", "We thought the foreman needed five planks.",
             "When the lorry arrived, we unloaded fourteen planks.", "How many planks arrived on the lorry?"),
            ("ru", "Я оставил на подносе записку с именем автора.",
             "Когда дежурная развернула записку, оттуда выпала марка.", "Что выпало из записки?"),
        )
        abstention = {"text": "Unknown.", "answerable": False, "score": -3., "threshold": 0.}
        for lang, first, second, question in cases:
            for mixed in (True, False):
                with self.subTest(lang=lang, mixed=mixed), patch("story_reader.predict", return_value=abstention) as model:
                    page = server.start_coach(lang, coach_style="edgy")
                    messages = [first, second + " " + question] if mixed else [first, second, question]
                    for text in messages:
                        page = server.coach_turn(text, page["memory"], page["coachState"], page["language"],
                                                 coach_style="edgy", auto_language=True, web_selection="browser")
                    model.assert_called_once_with(question, [first, second])
                    self.assertIn("storyReader", page)
