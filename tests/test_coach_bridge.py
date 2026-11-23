import os
import tempfile
import unittest
from unittest.mock import patch

import coach_bridge as bridge
import learned_dialogue
import world_reasoning


class RussianKnowledgeTests(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.dict(os.environ, {"CHAT_DATA_DIR": directory}))

    def test_geographic_context_and_repeated_wording(self):
        lima = bridge.ask("Какая столица у Перу?")
        self.assertIn("Лима", lima["text"])
        tokyo = bridge.ask("А у Японии?", lima["memory"])
        self.assertIn("Токио", bridge.ask("Сэм, кстати, а у Японии?", lima["memory"])["text"])
        self.assertIn("CHF", bridge.ask("Подскажи, а какая валюта в Швейцарии?")["text"])
        again = bridge.ask("А у Японии?", tokyo["memory"])
        self.assertIn("Токио", again["text"])
        self.assertNotEqual(again["text"], tokyo["text"])
        self.assertEqual(again["basis"], "world")
        self.assertEqual(again["memory"]["last"], again["text"])

    def test_regions_bind_all_iso_codes_and_declined_forms(self):
        self.assertEqual(set(bridge._countries().values()), set(world_reasoning._index()[0]))
        for country, capital in (("казахстана", "Astana"), ("южной кореи", "Seoul"),
                                 ("Мозамбика", "Maputo"), ("Молдовы", "Chisinau")):
            with self.subTest(country=country):
                self.assertIn(capital, bridge.ask(f"Как называется столица {country}?")["text"])
        currency = bridge.ask("Подскажи, какая валюта в Швейцарии?")
        self.assertIn("CHF", currency["text"])
        self.assertIn("AUD", bridge.ask("А в Австралии?", currency["memory"])["text"])
        self.assertIn("Южная Америка", bridge.ask("На каком континенте находится Перу?")["text"])

    def test_english_sense_and_exact_russian_gloss_are_distinguished(self):
        for spelling in ("Как будет “umbrella” по-русски?", "Что означает umbrella?", "Как будет по-русски «umbrella»?"):
            self.assertIn("зонт", bridge.ask(spelling)["text"])
        definition = bridge.ask("Что значит «stapler»?")
        self.assertIn("по-английски", definition["text"])
        self.assertIn("stapler", definition["text"])
        unknown = bridge.ask("Что означает zzzblib?")
        self.assertFalse(unknown["understood"])
        self.assertIn("написание", unknown["text"])

    def test_russian_decimals_and_fractions_use_the_english_solver(self):
        for question, expected in (
            ("Сколько миллилитров в 1,5 литрах?", "1500 мл"),
            ("Сколько л в 2 500 мл?", "2,5 л"),
            ("Сколько миллиметров в полутора метрах?", "1500 мм"),
            ("Сколько часов в двух с половиной днях?", "60 ч"),
            ("Сколько секунд в минуте?", "60 с"),
        ):
            with self.subTest(question=question):
                self.assertIn(expected, bridge.ask(question)["text"])
        for question in ("Сколько литров в двух килограммах?", "Сколько литров в миллилитрах?",
                         "Сколько мл в 3,5,0 литрах?"):
            self.assertFalse(bridge.ask(question)["understood"])

    def test_unknown_context_and_coach_priority(self):
        self.assertFalse(bridge.ask("А у Японии?")["understood"])
        self.assertFalse(bridge.ask("Какая столица у Зырболии?")["understood"])
        self.assertIsNone(bridge.ask("Слушай, а как стать богатым?"))
        self.assertIsNone(bridge.ask("Я живу в Японии."))
        self.assertIsNone(bridge.ask("What is the capital of Peru?"))
        self.assertNotIn("стране", bridge.ask("А у тебя?")["text"])

    def test_original_explicitly_taught_russian_question_is_preserved(self):
        learned_dialogue.teach("Как зовут моего кактуса?", "Его зовут Тим.")
        reply = bridge.ask("Как зовут моего кактуса?")
        self.assertEqual(reply["source"], "learned")
        self.assertEqual(reply["text"], "Его зовут Тим.")
