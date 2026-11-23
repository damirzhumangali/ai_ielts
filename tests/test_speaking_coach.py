import json
import unittest

import speaking_coach as coach


class SpeakingCoachTests(unittest.TestCase):
    def setUp(self):
        self.opening, self.initial = coach.start_session()

    def test_unseen_interest_is_the_subject_of_the_next_question(self):
        for interest in ("restoring old radios", "sketching street markets", "reading"):
            with self.subTest(interest=interest):
                reply, state = coach.continue_session(f"I really enjoy {interest}.", self.initial)
                self.assertEqual(reply, f"What do you enjoy most about {interest}?")
                self.assertTrue(coach.validate_state(state))
                self.assertEqual(state["move"], "reason")
                self.assertEqual(self.initial["detail"], "")

    def test_recognises_a_reason_and_skips_the_reason_prompt(self):
        reply, state = coach.continue_session("I enjoy map making because I get to explore my city.", self.initial)
        self.assertIn("map making", reply)
        self.assertEqual(state["move"], "example")
        _, state = coach.continue_session("When I was nine, I drew the street where we lived.", state)
        self.assertEqual(state["move"], "compare")
        _, state = coach.continue_session("Now everything is on my phone.", state)
        self.assertEqual((state["move"], state["topic"]), ("opening", "home"))

    def test_negative_preference_and_topic_change(self):
        reply, state = coach.continue_session("I don't like karaoke.", self.initial)
        self.assertIn("unpleasant about karaoke", reply)
        _, state = coach.continue_session("Next topic.", state)
        self.assertEqual((state["topic"], state["detail"]), ("home", ""))
        reply, state = coach.continue_session("I learned to tune a piano.", state)
        self.assertIn("tune a piano", reply)
        self.assertEqual(state["topic"], "learning")

    def test_factual_aside_keeps_the_interview_question(self):
        prompt, state = coach.continue_session("I love baking bread.", self.initial)
        for text in ("Where is Peru", "I wonder where Peru is", "I like your question. What is a loaf?",
                     "Что такое вулкан?", "How many miles are in an hour?"):
            with self.subTest(text=text):
                self.assertEqual(coach.continue_session(text, state), (None, state))
        self.assertEqual(coach.continue_session("Could you repeat the question?", state), (prompt, state))

    def test_empty_and_hesitant_answers_receive_a_smaller_task(self):
        for text in ("", "  ", "I don't know.", "Не знаю", "…"):
            with self.subTest(text=text):
                reply, found = coach.continue_session(text, self.initial)
                self.assertIn("yesterday", reply)
                self.assertEqual(found, self.initial)
        _, state = coach.continue_session("I love gardening.", self.initial)
        self.assertIn("because", coach.continue_session("Um.", state)[0])

    def test_goal_aside_first_step_and_return(self):
        pending, session = coach.continue_session("I live in Almaty.", self.initial)
        goal, state = coach.continue_session("Слушай, а как стать богатым?", session)
        self.assertIn("treasure chest", goal)
        self.assertIn("skill", goal)
        self.assertEqual(coach.continue_session("Where is Brazil?", state), (None, state))
        practical, state = coach.continue_session("What should I do first?", state)
        self.assertIn("one job", practical)
        self.assertIn("when", practical.lower())
        self.assertNotEqual(practical, goal)
        self.assertEqual(coach.continue_session("Resume the interview", state), (pending, session))

    def test_goal_interview_is_grounded_and_can_end_naturally(self):
        reply, state = coach.continue_session("How can I become a chef?", self.initial)
        self.assertIn("dish", reply)
        response, state = coach.continue_session("Lentil soup.", state)
        self.assertIn("Lentil soup", response)
        response, state = coach.continue_session("On Sunday.", state)
        self.assertIn("Sunday", response)
        response, state = coach.continue_session("If it tastes good.", state)
        self.assertIn("free time", response)
        self.assertEqual(state, self.initial)

    def test_open_ended_goals_and_language_switch_survive_json(self):
        for text, detail in (
            ("How can I become a museum curator?", "museum curator"),
            ("How do I improve my handwriting?", "my handwriting"),
            ("Скажи, как научиться жонглировать?", "жонглировать"),
        ):
            with self.subTest(text=text):
                _, state = coach.continue_session(text, self.initial, language="ru")
                self.assertEqual(state["goal"], detail)
                _, state = coach.continue_session("С чего начать?", json.loads(json.dumps(state)), language="en")
                self.assertTrue(coach.validate_state(state))

    def test_russian_interview_uses_open_slot_and_skips_an_already_given_reason(self):
        greeting, state = coach.start_session(language="ru")
        self.assertIn("свободное время", greeting)
        reply, state = coach.continue_session("Мне нравится собирать старые радиолы, потому что это интересно.",
                                              state, language="ru")
        self.assertIn("собирать старые радиолы", reply)
        self.assertIn("случай", reply)
        self.assertTrue(coach.validate_state(state))
        reply, state = coach.continue_session("Новая тема", state, language="ru")
        self.assertEqual(state["topic"], "home")
        self.assertIn("живёшь", reply)
        self.assertIn("Я живу в Алматы.", coach.speech_examples(state, language="ru"))
        self.assertIn("I live in London.", coach.speech_examples(state, language="en"))

    def test_wrong_shapes_and_oversize_state_are_rejected(self):
        for bad in (None, [], {}, {**self.initial, "topic": []}, {**self.initial, "detail": "x" * 900},
                    {**self.initial, "goal": "unused"}, {**self.initial, "surplus": True}):
            with self.subTest(bad=bad):
                self.assertFalse(coach.validate_state(bad))
        with self.assertRaises(ValueError):
            coach.continue_session("x" * 401, self.initial)

    def test_unfamiliar_trips_sport_and_changing_the_subject(self):
        for language, opening, topic, fragment in (
            ("en", "I visited the marshes near Ely.", "travel", "trip"),
            ("ru", "В выходные я побывал в Бишкеке.", "travel", "поездке"),
            ("en", "I love playing volleyball with my cousin.", "sport", "with your cousin"),
        ):
            reply, state = coach.continue_session(opening, self.initial, language=language)
            self.assertIn(fragment, reply)
            self.assertEqual(state["topic"], topic)
            for decline in ("I'd rather not say.", "Can we talk about something else?", "Я пока не готов отвечать."):
                replacement, fresh = coach.continue_session(decline, state, language=language)
                self.assertEqual(fresh["move"], "opening")
                self.assertNotEqual(fresh["topic"], topic)
                self.assertNotIn(decline, replacement)

    def test_russian_to_english_phrase_composition_and_interview_resume(self):
        prompt, state = coach.continue_session("Я люблю плести гобелены.", self.initial, language="ru")
        for question, expression in (
            ("Как сказать я хочу кофе по-английски?", "I want coffee"),
            ("Как будет по-английски мы не хотим играть в шахматы?", "We don't want to play chess"),
            ("Как сказать по-английски мне нравится плавать?", "I like to swim"),
            ("Переведи «Сколько это стоит?» на английский.", "How much does this cost?"),
        ):
            answer, state = coach.continue_session(question, state, language="ru")
            self.assertIn(expression, answer)
            again, state = coach.continue_session(question, state, language="ru")
            self.assertIn(expression, again)
            self.assertNotEqual(again, answer)
            self.assertTrue(coach.validate_state(state))
        self.assertEqual(coach.continue_session("Повтори вопрос.", state, language="ru")[0], prompt)

    def test_offline_russian_goal_paraphrases(self):
        answer, state = coach.continue_session("Кстати, а как мне стать инженером?", self.initial, language="ru")
        self.assertIn("engineer", answer)
        self.assertEqual(state["goal_type"], "career")
        for wording in ("Вот скажи, а как мне стать богатым?", "Слушайте, как можно разбогатеть?",
                        "А как стать миллионером?"):
            answer, state = coach.continue_session(wording, self.initial, language="ru")
            self.assertIn("навык", answer)
            self.assertEqual(state["goal_type"], "wealth")
            step, revised = coach.continue_session("Что посоветуешь сделать в первую очередь?", state, language="ru")
            self.assertIn("вакансию", step)
            self.assertIn("Tomorrow morning.", coach.speech_examples({
                "goal_type": revised["goal_type"], "goal_move": revised["goal_move"],
            }))
            _, following = coach.continue_session("I want to learn to cook.", state)
            self.assertEqual(following["goal_type"], "wealth")
