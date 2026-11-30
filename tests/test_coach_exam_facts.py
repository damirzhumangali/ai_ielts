import unittest

from coach_exam_facts import time_reasoning


PAGE = (
    "Time allowed: 11–14 minutes. Part 1 is 4–5 minutes long. "
    "Part 2 lasts 3–4 minutes, including the preparation time. Part 3 lasts 4–5 minutes."
)


class ExamTimingTests(unittest.TestCase):
    def test_natural_comparisons_in_both_languages(self):
        for question, language, expected in (
            ("Какая часть IELTS Speaking дольше, первая или третья?", "ru", "одинаковый диапазон — 4–5"),
            ("Is Part One longer than Part Three in IELTS Speaking?", "en", "same time range, 4–5"),
            ("Вторая часть IELTS короче первой?", "ru", "Обе могут занять по 4"),
            ("Which part is shorter in IELTS Speaking, Part 1 or Part 2?", "en", "Both can last 4"),
        ):
            with self.subTest(question=question):
                self.assertIn(expected, time_reasoning(question, PAGE, language))

    def test_summing_parts(self):
        self.assertIn("8–10", time_reasoning("How long are Parts 1 and 3 together?", PAGE, "en"))
        self.assertIn("7–9", time_reasoning("Сколько займут в сумме первая и вторая части?", PAGE, "ru"))

    def test_elapsed_clock_and_early_finish(self):
        for question, language, span in (
            ("Если прошло 5 минут IELTS Speaking, сколько времени осталось?", "ru", "6–9"),
            ("Six minutes have passed since the start of IELTS Speaking. How much time is left?", "en", "5–8"),
            ("How much time is left two minutes into Part 2?", "en", "1–2"),
            ("Если уже прошло 13 минут, сколько ещё осталось на IELTS Speaking?", "ru", "0–1"),
        ):
            with self.subTest(question=question):
                self.assertIn(span, time_reasoning(question, PAGE, language))

    def test_parts_already_finished(self):
        for question, language, span in (
            ("If Part 1 took five minutes, how much time is left in IELTS Speaking?", "en", "7–9"),
            ("Если первая часть заняла пять минут, сколько займёт весь экзамен?", "ru", "12–14"),
            ("Если вторая часть длилась 3 минуты, сколько времени осталось?", "ru", "4–5"),
            ("Part 3 took four minutes. How much time is left?", "en", "final part"),
        ):
            with self.subTest(question=question):
                self.assertIn(span, time_reasoning(question, PAGE, language))

    def test_reasons_from_source_instead_of_hardcoded_timings(self):
        self.assertIn("3–6", time_reasoning("How much time is left after 5 minutes?", PAGE.replace("11–14", "8 to 11"), "en"))
        self.assertIsNone(time_reasoning("Is Part 1 longer than Part 2?", "Time allowed: 11–14 minutes.", "en"))

    def test_irrelevant_incomplete_and_ambiguous_questions(self):
        for query in (
            "I scored 5 on IELTS. How much time do I need to improve?",
            "I talk about my family for 4 minutes in Part 1 and cook for 5 minutes at home.",
            "How much IELTS Speaking is left after 1.5 minutes?",
            "If Part 1 took about 5 minutes, how much time is left?",
            "I practice for 5 minutes before IELTS Speaking. How much time is left?",
            "If 4 or 5 minutes have passed, how much is left?",
            "Part 1 took 20 minutes. How much time is left?",
        ):
            with self.subTest(query=query):
                self.assertIsNone(time_reasoning(query, PAGE, "en"))
