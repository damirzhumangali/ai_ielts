import unittest

import ru_question_language as language


class RussianQuestionLanguageTests(unittest.TestCase):
    def test_unseen_combinations_choose_independent_words(self):
        for intro in ("", "подскажи ", "кстати а "):
            for question in (
                "как мне стать инженером",
                "какой город является столицей канады",
                "сколько секунд в пяти минутах",
                "как будет мы не хотим чай по-английски",
                "что означает английское слово тикет",
                "можешь привести ещё один пример",
            ):
                with self.subTest(intro=intro, question=question):
                    self.assertTrue(language.accepts(intro + question))
        self.assertTrue(language.accepts("а у китая"))
        self.assertTrue(language.accepts("я не люблю готовить"))

    def test_graph_rejects_wrong_slots_and_incomplete_questions(self):
        for phrase in (
            "", "подскажи", "у", "как мне стать", "как мне выучить пилотом",
            "какая валюта в канады", "сколько секунд в италии",
            "не останови разговор", "скажи как сказать по-английски",
            "как стать врачом нет", "скажи валюта богатым",
        ):
            with self.subTest(phrase=phrase):
                self.assertFalse(language.accepts(phrase))

    def test_formatting_keeps_negation_and_restores_words(self):
        self.assertEqual(language.display("ну я не хочу чай"), "Ну я не хочу чай.")
        self.assertEqual(language.display("скажи какая столица канады"),
                         "Скажи, какая столица Канады?")
        self.assertEqual(language.display(("что", "означает", "слово", "бук")),
                         "Что означает слово book?")
        self.assertEqual(language.display("давай сменим тему"), "Давай сменим тему.")

    def test_acoustic_vocabulary_and_decoder_graph_agree(self):
        edges, ends = language.graph()
        words = {word for row in edges for word in row}
        self.assertEqual(words, set(language.vocabulary()))
        self.assertLess(len(edges), 300)
        self.assertNotIn(0, ends)
        self.assertTrue(ends)
        self.assertTrue(all(isinstance(idx, int) and 0 <= idx < len(edges)
                            for row in edges for idx in row.values()))


if __name__ == "__main__":
    unittest.main()
