import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import reference_pronunciation as pronunciation
from reference_pronunciation import spoken_text


class ReferencePronunciationTests(unittest.TestCase):
    def test_english_product_name_and_initials(self):
        for name in ("ChatGPT", "chatgpt", "Chat GPT", "chat-gpt"):
            with self.subTest(name=name):
                self.assertEqual(spoken_text(f"Have you tried {name}?"), "Have you tried Chat gee pee tee?")
        self.assertEqual(spoken_text("What is GPT?"), "What is gee pee tee?")

    def test_uses_context_on_each_side_of_a_language_switch(self):
        self.assertEqual(
            spoken_text("Открой ChatGPT. Have you tried ChatGPT? Я часто использую GPT."),
            "Открой чат джи пи ти. Have you tried Chat gee pee tee? Я часто использую джи пи ти.",
        )
        self.assertEqual(spoken_text("ChatGPT для занятий"), "чат джи пи ти для занятий")
        self.assertEqual(spoken_text("чатгпт"), "чат джи пи ти")

    def test_does_not_rewrite_similar_words(self):
        sentence = "I chat online. SuperChatGPT and GPTtools are identifiers."
        self.assertEqual(spoken_text(sentence), sentence)

    def test_grew_up_uses_a_long_vowel_only_in_the_phrasal_verb(self):
        self.assertEqual(spoken_text("I grew up in Almaty."), "I groo up in Almaty.")
        self.assertEqual(spoken_text("GREW up", {"grew up": "my reading"}), "my reading")
        self.assertEqual(spoken_text("It grew quickly. The group grew upstairs."),
                         "It grew quickly. The group grew upstairs.")

    def test_personal_forms_replace_whole_names_once(self):
        forms = {"SQL": "sequel", "D'Amico": "damiko", "sequel": "sequence", "ChatGPT": "Chat gee pee tee"}
        self.assertEqual(spoken_text("D’Amico uses SQL and SQLite. Открой ChatGPT.", forms),
                         "damiko uses sequel and SQLite. Открой Chat gee pee tee.")
        self.assertEqual(spoken_text("SQL2 and NoSQL. GPT помогает.", forms),
                         "SQL2 and NoSQL. джи пи ти помогает.")

    def test_phrase_matches_longest_whole_expression_and_joins_horizontal_spaces(self):
        forms = {"grew": "short", "grew up": "pair", "Grew up in": "long", "Алматы": "Алматы́"}
        self.assertEqual(spoken_text("GREW   up in Алматы, grew\tup. They grew.", forms),
                         "long Алматы́, pair. They short.")
        self.assertEqual(spoken_text("I ‘grew up’ there.", forms), "I ‘pair’ there.")
        for source in ("grew, up", "grew. Up", "grew! Up", "grew\nup", "grew upstate",
                       "regrew up", "grew up-side", "grew up's", "out-grew up"):
            with self.subTest(source=source):
                self.assertEqual(spoken_text(source, {"grew up": "pair"}), source)

    def test_phrase_preserves_apostrophes_hyphens_and_nonrecursive_forms(self):
        forms = {"Jean-Luc D'Amico": "Jack", "Jack": "Jay"}
        self.assertEqual(spoken_text("Jean‑Luc D’Amico met Jack.", forms), "Jack met Jay.")

    def test_storage_persists_changes_and_serializes_concurrent_writes(self):
        with TemporaryDirectory() as tmp, patch.dict("os.environ", VOICE_DATA_DIR=tmp):
            self.assertEqual(pronunciation.entries(), {})
            self.assertFalse((Path(tmp) / "recordings").exists())
            items = [("Curaçao", "кураса́о"), ("Zürich", "Цюрих"), ("SQL", "sequel")]
            with ThreadPoolExecutor(max_workers=3) as pool:
                list(pool.map(lambda pair: pronunciation.save(*pair), items))
            self.assertEqual(pronunciation.entries(), dict(items))
            pronunciation.save("sql", "ess cue el")
            pronunciation.forget("CURAÇAO")
            self.assertEqual(pronunciation.entries(), {"Zürich": "Цюрих", "sql": "ess cue el"})
            pronunciation.save("grew  up", "group")
            pronunciation.save("GREW\tUP", "grew upp")
            self.assertEqual(pronunciation.entries()["GREW UP"], "grew upp")
            pronunciation.forget("grew up")
            self.assertNotIn("GREW UP", pronunciation.entries())
            for word, spoken in (("one two three four five six", "okay"), ("my\nline", "okay"),
                                 ("SQL", "-"), ("SQL", "word\nword"), ("SQL", "")):
                with self.assertRaises(ValueError):
                    pronunciation.save(word, spoken)

    def test_for_russian_f5_verbalizes_math_numbers_and_embedded_english(self):
        self.assertEqual(
            pronunciation.for_russian_f5("Вообще-то 2 + 2 = 4, а не 5!"),
            "Вообще-то два плюс два равно четыре, а не пять!",
        )
        self.assertEqual(
            pronunciation.for_russian_f5("Нужно сказать didn't go, а не went!"),
            "Нужно сказать дидэнт гоу, а не уэнт!",
        )
        self.assertEqual(
            pronunciation.for_russian_f5("Режим 18+ на 100%, версия № 2."),
            "Режим восемнадцать плюс на сто процентов, версия номер два.",
        )
        # Pure English IELTS lines stay unchanged
        self.assertEqual(pronunciation.for_russian_f5("What about 2 apples and Python?"), "What about 2 apples and Python?")
        # Personal pronunciation rules still override
        self.assertEqual(pronunciation.for_russian_f5("Проверь SQL.", {"SQL": "sequel"}), "Проверь sequel.")
        # Unambiguous yo-words and phrases get proper stress/vowel quality
        self.assertEqual(
            pronunciation.for_russian_f5("Все равно еще разберемся и пойдем вперед!"),
            "Всё равно ещё разберёмся и пойдём вперёд!",
        )
        # Embedded English profanity, masked swear words, and slang yo-roots render phonetically for F5
        self.assertEqual(
            pronunciation.for_russian_f5("Ты долбоеб и не выебывайся! What the fuck, f*ck, bullshit!"),
            "Ты долбоёб и не выёбывайся! уот зэ фак, фак, булшит!",
        )
        self.assertEqual(
            pronunciation.for_russian_f5("Бл*дь, на х*й этот п*здец!"),
            "Блядь, на хуй этот пиздец!",
        )
        # Single-word translation readouts pronounce cleanly without breaking existing Python sentences.
        self.assertEqual(
            pronunciation.for_russian_f5("Всё вместе — Yep, two pizza."),
            "Всё вместе — йеп, ту пицца.",
        )
        self.assertEqual(
            pronunciation.for_russian_f5("Я пишу на Python каждый день."),
            "Я пишу на пайтон каждый день.",
        )

    def test_for_speech_verbalizes_english_math_currency_numbers_and_acronyms(self):
        self.assertEqual(pronunciation.for_speech("3 + 4 = 7"), "three plus four equals seven")
        self.assertEqual(pronunciation.for_speech("27 * 14 = 378"), "twenty seven times fourteen equals three hundred seventy eight")
        self.assertEqual(pronunciation.for_speech("Save 15% on $25.50!"), "Save fifteen percent on twenty five dollars fifty cents!")
        self.assertEqual(pronunciation.for_speech("Check the API and SQL."), "Check the A P I and S Q L.")
        self.assertEqual(pronunciation.for_speech("Check SQL.", {"SQL": "sequel"}), "Check sequel.")
        self.assertEqual(pronunciation.for_speech("What is GPT?"), "What is gee pee tee?")
