import unittest

import server


class CoachConversationTests(unittest.TestCase):
    def test_changing_language_after_an_off_topic_request_keeps_the_interview(self):
        def turn(reply, text):
            return server.coach_turn(text, reply["memory"], reply["coachState"], reply["language"])

        initial = server.start_coach("ru")
        redirect = turn(initial, "Слушай, а как стать богатым?")
        self.assertIn("IELTS", redirect["voiceText"])
        self.assertEqual(redirect["coachState"], initial["coachState"])
        english = turn(redirect, "Давай продолжим на английском")
        self.assertEqual(english["language"], "en")
        self.assertEqual(english["coachState"], initial["coachState"])
        capital = turn(english, "What is the capital of Peru?")
        self.assertIn("IELTS", capital["text"])
        self.assertNotIn("Lima", capital["text"])
        russian = turn(capital, "Could we switch to Russian, please?")
        self.assertEqual(russian["language"], "ru")
        self.assertRegex(russian["text"], "[а-яё]")
        self.assertEqual(russian["coachState"], initial["coachState"])

    def test_rejects_unknown_mode_or_invalid_history(self):
        with self.assertRaises(ValueError):
            server.start_coach("de")
        with self.assertRaises(ValueError):
            server.coach_turn("Hi", None, {"goal":"invented"}, "en")

    def test_individual_can_request_a_language_without_finishing_the_pending_answer(self):
        session = server.start_coach("en")
        for question, expected in (("Можно мне ответить по-русски?", "ru"),
                                   ("May I answer in Russian?", "ru"),
                                   ("Понимаете ли вы итальянский?", "en")):
            result = server.coach_turn(question, session["memory"], session["coachState"], "en")
            self.assertEqual(result["language"], expected)
            self.assertEqual(result["coachState"], session["coachState"])
            if "итальянский" in question:
                self.assertIn("с русским и английским", result["text"])

    def test_language_questions_bind_the_language_and_keep_the_interview(self):
        initial = server.start_coach("ru")
        def turn(text):
            return server.coach_turn(text, initial["memory"], initial["coachState"], "ru")

        for question in ("Мы можем говорить по-французски.", "На иврите мы с тобой можем говорить?",
                         "Можно ли пообщаться на клингонском языке?", "Could we chat in Swahili?"):
            reply = turn(question)
            self.assertIn("с русским и английским", reply["text"])
            self.assertEqual(reply["coachState"], initial["coachState"])
            self.assertEqual(reply["language"], "ru")
        self.assertEqual(turn("По английски можем ли мы говорить.")["language"], "en")
        self.assertEqual(turn("Можем ли мы теперь продолжить наш диалог на английском?")["language"], "en")
        self.assertIn("с русским и английским", turn("Продолжим сегодня наш разговор на венгерском.")["text"])
        self.assertEqual(turn("Can we continue our conversation in English?")["language"], "en")
        self.assertEqual(turn("Ты говоришь по-английски.")["language"], "ru")
        self.assertIn("I like coffee", turn("Как сказать я люблю кофе по-английски?")["text"])
        self.assertEqual(turn("Я люблю французский.")["coachState"]["move"], "reason")

    def test_unrelated_referential_questions_do_not_replace_interview_or_update_facts(self):
        initial = server.start_coach("ru")
        for question in ("Это из Китая?", "Это безопасно?", "Это что нибудь очень хрупкое?"):
            reply = server.coach_turn(question, initial["memory"], initial["coachState"], "ru")
            self.assertIn("IELTS", reply["text"])
            self.assertEqual(reply["coachState"], initial["coachState"])
        for description in ("Это хрупкое стекло.", "Я люблю что-нибудь хрустящее."):
            reply = server.coach_turn(description, initial["memory"], initial["coachState"], "ru")
            self.assertEqual(reply["coachState"]["move"], "reason")
        facts = server.coach_turn("Какая столица Японии?", initial["memory"], initial["coachState"], "ru")
        reply = server.coach_turn("Это дорогое?", facts["memory"], facts["coachState"], "ru")
        self.assertIn("IELTS", reply["text"])
        self.assertEqual(reply["memory"]["focus"], initial["memory"]["focus"])
        self.assertEqual(reply["memory"]["facts"], initial["memory"]["facts"])

    def test_spoken_questions_addressed_to_the_tutor_preserve_interview_state(self):
        initial = server.start_coach("ru")
        for question, expected in (
            ("Вы говорите по немецки.", "с русским и английским"),
            ("Вы можете подсказать, какая валюта у Канады.", "IELTS"),
            ("Можешь чинить велосипеды.", "IELTS"),
        ):
            with self.subTest(question=question):
                reply = server.coach_turn(question, initial["memory"], initial["coachState"], "ru")
                self.assertIn(expected, reply["text"])
                self.assertEqual(reply["coachState"], initial["coachState"])
        for answer in ("Я могу читать на русском языке.", "Знаешь, я очень люблю готовить."):
            reply = server.coach_turn(answer, initial["memory"], initial["coachState"], "ru")
            self.assertEqual(reply["coachState"]["move"], "reason")
        for clarification in ("Сэм, умеешь ли ты читать на русском языке.", "Понимаешь мою мысль."):
            reply = server.coach_turn(clarification, initial["memory"], initial["coachState"], "ru")
            self.assertEqual(reply["coachState"], initial["coachState"])
