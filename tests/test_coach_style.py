import json
import unittest

import coach_style
from conversation import _memory


class ContextualDeliveryTests(unittest.TestCase):
    def setUp(self):
        self.memory = _memory(None)

    def reply(self, answer, language="en", question="Can you tell me more?"):
        return coach_style.followup(question, self.memory, language, answer=answer)

    def test_repeated_and_reworded_stories_rotate_after_a_client_round_trip(self):
        answers = [
            "I waited forty minutes for the bus.",
            "The bus was late. I waited forty minutes.",
            "I waited forty minutes for the bus.",
            "I waited forty minutes for the bus.",
            "I waited forty minutes for the bus.",
        ]
        replies = []
        for answer in answers:
            self.memory = _memory(json.loads(json.dumps(self.memory)))
            reply, tone = self.reply(answer)
            self.assertEqual(tone, "playful")
            self.assertTrue(reply.endswith("?"))
            replies.append(reply)
        self.assertEqual(len(replies), len(set(replies)))
        self.assertIn("forty minutes", replies[0])

    def test_angry_about_what_happened_and_preserves_the_exam_question(self):
        examples = (
            ("en", "My landlord kept my deposit even though I left the flat spotless.", "deposit", "spotless"),
            ("ru", "Начальник украл мою зарплату, хотя я отработал все смены.", "зарплату", "украл"),
        )
        for language, answer, noun, context in examples:
            question = "How could this affect other people?" if language == "en" else "А как это повлияло бы на других людей?"
            reply, tone = self.reply(answer, language, question)
            self.assertEqual(tone, "angry")
            self.assertIn(noun, reply)
            self.assertIn(context, reply)
            self.assertTrue(reply.endswith(question))
            self.assertNotIn(answer, reply)

    def test_unfairness_requires_an_asserted_event(self):
        for answer in ("My landlord never kept my deposit.", "If they withheld our wages, I'd quit.",
                       "She might have kept my deposit.", "I kept my deposit.", "My aunt kept my money safe.",
                       "Мой начальник никогда не забирал наши чаевые.", "Он не украл мою зарплату.",
                       "Если хозяин забрал мой залог, я попрошу его вернуть."):
            with self.subTest(answer=answer):
                self.assertNotEqual(self.reply(answer)[1], "angry")
        self.assertEqual(self.reply("They didn't pay me for overtime.")[1], "angry")
        for answer in ("The landlord kept my deposit because the flat wasn't spotless.",
                       "He kept my deposit and expected the kitchen to be spotless."):
            self.assertNotIn("left the place spotless", self.reply(answer)[0])

    def test_personal_loss_and_uncertainty_get_a_gentle_reply(self):
        for language, answer in (("en", "My grandmother passed away while I was waiting for the bus."),
                                 ("ru", "Я сжёг тост в день похорон дедушки.")):
            reply, tone = self.reply(answer, language)
            self.assertEqual(tone, "encouraging")
            self.assertNotRegex(reply.lower(), r"fuck|shit|хрен|бля|кулинар|timetable")
            self.assertIn("?", reply)
        self.assertIn("example", self.reply("I don’t know.")[0])

    def test_open_vocabulary_and_specific_exam_question_survive(self):
        self.assertIn("Tórshavn", self.reply("I grew up in Tórshavn.")[0])
        self.assertIn("Кокшетау", self.reply("Я вырос в Кокшетау.", "ru", "Расскажешь подробнее?")[0])
        self.assertIn("repair concertinas", self.reply("My aunt taught me how to repair concertinas.")[0])
        answer = "Whenever it snows, commuting feels impossible."
        question = "Which group would experience this differently?"
        line = f'You said “{answer[:-1]}”. {question}'
        replies = [self.reply(answer, question=line)[0] for _ in range(3)]
        self.assertEqual(len(set(replies)), len(replies))
        for reply in replies:
            self.assertIn("commuting", reply)
            self.assertNotIn(answer[:-1], reply)
            self.assertTrue(reply.endswith(question))

    def test_trip_followup_preserves_both_prompts_without_replaying_the_answer(self):
        prompt = "Take me to one moment on that trip. What could you see or hear?"
        reply, tone = self.reply("We forgot our lunch.", question=f'You said, "We forgot our lunch." {prompt}')
        self.assertEqual(tone, "playful")
        self.assertTrue(reply.endswith(prompt))
        self.assertNotIn("You said", reply)
        self.assertEqual(coach_style._follow_question('Ты говоришь «мост». Что было потом?'), 'Что было потом?')
        plain = 'You said it was important. Which part?'
        self.assertEqual(coach_style._follow_question(plain), plain)

    def test_learner_appraisal_works_for_an_unlisted_event(self):
        self.assertEqual(self.reply("They painted over the mural. I was absolutely furious.")[1], "angry")
        self.assertEqual(self.reply("We wore identical shirts. We found it hilarious.")[1], "playful")
        self.assertEqual(self.reply("I was furious, but I can laugh about it now.")[1], "playful")
        for answer in ("I was furious with myself.", "If I was furious I would leave.",
                       "I imagined that I was furious.", "Say that in a furious voice."):
            self.assertNotEqual(self.reply(answer)[1], "angry")

    def test_negated_preferences_keep_the_subject_and_the_exam_prompt(self):
        question = "Can you recall an evening when you did that?"
        answer, tone = self.reply("I really don't enjoy my commute.", question=question)
        self.assertIn("not keen on your commute", answer)
        self.assertTrue(answer.endswith(question))
        self.assertEqual(tone, "encouraging")
        line = self.reply("Honestly, I don't love jazz.")[0]
        self.assertIn("isn't the word you'd use for jazz", line)
        for complex_answer in ("If I don't like coffee, I order tea.", "I don't like nothing more than music."):
            self.assertNotIn("not keen on", self.reply(complex_answer)[0])

    def test_stolen_belongings_keep_the_detail_and_distinguish_metaphor(self):
        for answer, item in (("Someone stole our old guitar during rehearsal.", "old guitar"),
                             ("My headphones were stolen yesterday.", "headphones")):
            reply, tone = self.reply(answer)
            self.assertEqual(tone, "angry")
            self.assertIn(item, reply)
        for answer in ("The puppy stole my heart.", "I thought someone stole our laptop.",
                       "Our suitcase was nearly stolen.", "I stole my coat back."):
            self.assertNotEqual(self.reply(answer)[1], "angry", answer)
        for answer in ("I missed my bus and was stranded.", "I burned dinner during an emergency."):
            self.assertNotEqual(self.reply(answer)[1], "playful", answer)

    def test_unknown_answer_and_specific_prompt_do_not_loop(self):
        responses = [self.reply("It is what it is.", question="How does it affect others?")[0] for _ in range(3)]
        self.assertEqual(len(responses), len(set(responses)))

    def test_repeated_measurement_changes_the_exam_question_itself(self):
        question = "How did that work out in practice?"
        answer = "I waited forty minutes for the tram."
        spoken = [self.reply(answer, question=question)[0] for _ in range(3)]
        self.assertTrue(spoken[0].endswith(question))
        self.assertTrue(all(not line.endswith(question) for line in spoken[1:]))
        self.assertEqual(self.reply("I missed the bus. The owner stole my wallet.")[1], "angry")

    def test_does_not_turn_ordinary_commutes_into_a_joke_about_delays(self):
        for answer in ("I enjoy waiting for the bus.", "I never missed the train."):
            self.assertNotEqual(self.reply(answer)[1], "playful")
        delay, _ = self.reply("When I was ten years old, I waited thirty-five minutes for the bus.")
        self.assertIn("thirty-five minutes", delay)
        self.assertNotIn("ten years", delay)
        reply, tone = self.reply("I missed the train because I overslept.")
        self.assertEqual(tone, "playful")
        self.assertIn("train", reply)
        self.assertNotIn("timetable", reply)

    def test_reacts_to_the_speakers_experience_and_distinguishes_shared_laughter(self):
        for text in ("My savings were stolen while I was abroad.", "We were scammed when we bought concert tickets.",
                     "В тот день нас обокрали."):
            self.assertEqual(self.reply(text)[1], "angry", text)
        for text in ("I thought my savings were stolen, but they were there.", "Imagine if we were scammed.",
                     "She kept my phone charged during our hike.", "Нам приснилось, что нас ограбили."):
            self.assertNotEqual(self.reply(text)[1], "angry", text)
        for text in ("We both burst out laughing when the tent fell over.", "На последней репетиции мы все расхохотались."):
            self.assertEqual(self.reply(text)[1], "playful", text)
        for text in ("We both laughed at him.", "We both laughed because we were nervous.",
                     "We both laughed once, before my mother passed away."):
            self.assertNotEqual(self.reply(text)[1], "playful", text)

    def test_credit_and_forgotten_items_preserve_roles_and_serious_consequences(self):
        direct, tone = self.reply("You took credit for our project.")
        self.assertEqual(tone, "angry")
        self.assertIn("I took", direct)
        self.assertEqual(self.reply("My boss stole our designs.")[1], "angry")
        self.assertNotEqual(self.reply("Suppose my boss stole our designs.")[1], "angry")
        self.assertNotEqual(self.reply("I thought they stole my work.")[1], "angry")
        remark, tone = self.reply("We forgot our umbrella.")
        self.assertEqual(tone, "playful")
        self.assertIn("umbrella", remark)
        self.assertNotEqual(self.reply("I forgot my keys and was locked out all night.")[1], "playful")
        self.assertNotEqual(self.reply("I was born in 1997.")[1], "playful")

    def test_feedback_mentions_the_learners_answer_and_keeps_the_correction(self):
        correction = 'Use the past form “grew”.'
        replies = [coach_style.feedback(correction, self.memory, "en", answer="I grew up in Almaty.")[0]
                   for _ in range(3)]
        self.assertEqual(len(set(replies)), len(replies))
        self.assertTrue(all("Almaty" in reply and correction in reply for reply in replies))

    def test_repeated_debrief_varies_on_unfair_sensitive_and_brief_answers(self):
        correction = 'You spoke for 78 seconds. Say “went” in the past.'
        for answer, first_tone in (
            ("They kept my deposit even though I left the room spotless.", "angry"),
            ("My boss withheld my wages.", "angry"), ("My father passed away.", "encouraging"),
            ("It is what it is.", "encouraging"),
        ):
            with self.subTest(answer=answer):
                reviews = [coach_style.feedback(correction, self.memory, "en", answer=answer) for _ in range(3)]
                self.assertEqual([tone for _, tone in reviews], [first_tone, "encouraging", "encouraging"])
                self.assertEqual(len({text for text, _ in reviews}), 3)
                self.assertTrue(all(text.endswith(correction) for text, _ in reviews))


if __name__ == "__main__":
    unittest.main()
