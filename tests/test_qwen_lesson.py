from unittest import TestCase
from unittest.mock import Mock, patch

import ielts_practice
import server


class QwenLessonTests(TestCase):
    def send(self, page, text, model, history=None):
        return server.coach_turn(text, page["memory"], page["coachState"], page["language"],
                                 coach_style=page["coachStyle"], dialogue_model=model,
                                 history=history, auto_language=True)

    def test_speculative_lookup_waits_for_final_capture_even_for_standard_exam_facts(self):
        page = server.start_coach("en", coach_style="edgy")
        for question in ("How long does IELTS Speaking last?", "Search online for coffee."):
            with self.subTest(question=question), patch.object(server.coach_web, "answer") as lookup:
                result = server.coach_turn(question, page["memory"], page["coachState"], "en",
                                           coach_style="edgy", web_selection="browser", preview=True)
                self.assertEqual(result, {"deferred": True})
                lookup.assert_not_called()

    def test_followup_uses_history_and_repeats_the_question_actually_asked(self):
        page = server.start_coach("en", coach_style="edgy")
        question = "What did your teammates say at the finish line?"
        history = [{"role": "assistant", "text": page["text"]}]
        model = Mock(return_value=question)
        reply = self.send(page, "I ran a relay race on Sunday.", model, history)
        self.assertEqual(model.call_args.kwargs["history"], history)
        self.assertEqual(reply["dialogueEngine"], server.sam_qwen.MODEL)
        self.assertEqual(reply["memory"]["last"], question)
        self.assertEqual(reply["voiceText"], question)
        self.assertIn(question, self.send(reply, "Repeat the question", model)["text"])
        model.assert_called_once()

    def test_examiner_can_follow_up_and_still_moves_to_the_next_topic(self):
        page = server.start_coach("en")
        model = Mock(side_effect=["Who else works in the shop?", "When did you start working together?"])
        page = self.send(page, "I grew up in Bristol.", model)
        page = self.send(page, "My aunt works there too.", model)
        self.assertTrue(ielts_practice.validate_state(page["coachState"]))
        page = self.send(page, "We started working together last year.", model)
        self.assertEqual(model.call_count, 2)
        self.assertEqual(page["coachState"]["practice"]["turn"], 0)
        self.assertNotIn("dialogue", page["coachState"]["practice"])

    def test_recall_only_uses_learner_evidence_and_does_not_count_as_exam_answer(self):
        page = server.start_coach("en", coach_style="edgy")
        account = "I gave the old map to my cousin before I left."
        page = self.send(page, account, Mock(return_value="Did the librarian need help?"))
        model = Mock(return_value="You gave it to your cousin.")
        result = self.send(page, "Who did I give the map to?", model)
        self.assertEqual(model.call_args.kwargs["task"], "recall")
        self.assertEqual(model.call_args.kwargs["history"], [{"role": "user", "text": account}])
        self.assertEqual(result["coachState"], page["coachState"])
        self.assertTrue(result["aside"])
        self.assertEqual(result["text"], result["voiceText"])

    def test_spoken_exam_transition_acknowledges_the_answer_and_keeps_the_next_question(self):
        page = server.start_coach("en")
        model = Mock(side_effect=["Do you usually go alone?", "Who joins you on the trail?",
                                  "Your sister joined you for the longest walk. Did she enjoy it?"])
        for answer in ("I often walk through the woods.", "I walk with my family on weekends.",
                       "My sister came along for the longest walk."):
            page = server.coach_turn(answer, page["memory"], page["coachState"], "en",
                                     coach_style="standard", spoken_answer=True, dialogue_model=model)
        prompt = ielts_practice.prompt(page["coachState"], "en")
        self.assertEqual(model.call_args.kwargs["task"], "spoken_transition")
        self.assertEqual(page["text"], "Your sister joined you for the longest walk. " + prompt)
        self.assertEqual(page["coachState"]["practice"]["turn"], 0)
        self.assertEqual(page["dialogueEngine"], server.sam_qwen.MODEL)
        self.assertIn(prompt, self.send(page, "Repeat the question", model)["text"])

    def test_recognized_utterance_requests_a_spoken_reply_and_plays_it(self):
        page = server.start_coach("en", coach_style="edgy")
        text = "I spend Saturdays cycling by the river."
        model = Mock(return_value="Which stretch of the river do you like best?")
        result = server.coach_turn(text, page["memory"], page["coachState"], "en",
                                   coach_style="edgy", spoken_answer=True, dialogue_model=model)
        self.assertEqual(model.call_args.args, (text,))
        self.assertEqual(model.call_args.kwargs["task"], "spoken")
        self.assertEqual(result["voiceText"], model.return_value)

    def test_spoken_followup_keeps_the_observation_and_drops_an_answered_question(self):
        page = server.start_coach("en", coach_style="edgy")
        history = [{"role": "assistant", "text": "Tell me about your job. When did you start there?"},
                   {"role": "user", "text": "I started in January."}]
        model = Mock(return_value="Your first shift was in winter. When did you start there?")
        result = server.coach_turn("There was snow on my first shift.", page["memory"], page["coachState"], "en",
                                   spoken_answer=True, coach_style="edgy", dialogue_model=model, history=history)
        self.assertEqual(result["voiceText"], "Your first shift was in winter.")
        self.assertEqual(model.call_count, 1)

    def test_a_wholly_duplicated_question_gets_a_new_acknowledgement(self):
        page = server.start_coach("en", coach_style="edgy")
        history = [{"role": "assistant", "text": "How long was the trip?"}]
        model = Mock(side_effect=["How long was the trip?", "Five hours was a long time to spend on that train."])
        result = server.coach_turn("It took five hours by train.", page["memory"], page["coachState"], "en",
                                   spoken_answer=True, coach_style="edgy", dialogue_model=model, history=history)
        self.assertEqual(result["voiceText"], "Five hours was a long time to spend on that train.")
        self.assertEqual(model.call_args.kwargs["task"], "spoken_transition")

    def test_failed_model_keeps_old_conversation_and_commands_still_work(self):
        page = server.start_coach("en", coach_style="edgy")
        model = Mock(return_value=None)
        reply = self.send(page, "I grew up on a farm close to the river.", model)
        self.assertEqual(reply["dialogueEngine"], "local-fallback")
        self.assertTrue(reply["text"])
        self.assertTrue(ielts_practice.validate_state(reply["coachState"]))
        self.send(reply, "Let's change the topic.", model)
        model.assert_called_once()

    def test_novel_question_uses_the_dialogue_and_keeps_interview_in_place(self):
        page = server.start_coach("en", coach_style="edgy")
        account = "My cousin and I paddle along the canal on Sundays."
        page = self.send(page, account, Mock(return_value="How did that tradition start?"))
        history = [{"role": "user", "text": account}, {"role": "assistant", "text": page["text"]}]
        model = Mock(return_value="That opening is conversational. You can keep it.")
        result = self.send(page, "Would that opening sound too formal for a speaking exam?", model, history)
        self.assertEqual(model.call_args.kwargs["task"], "question")
        self.assertEqual(model.call_args.kwargs["history"], history)
        self.assertEqual(result["voiceText"], model.return_value)
        self.assertTrue(result["aside"])
        self.assertEqual(result["coachState"], page["coachState"])

        model.return_value = None
        result = self.send(page, "Could you build me a garden shed?", model, history)
        self.assertEqual(result["dialogueEngine"], "local-fallback")
        self.assertEqual(result["coachState"], page["coachState"])
        self.assertEqual(model.call_count, 2)

    def test_angry_edgy_ai_reply_reaches_coach_turn_tone_for_voice_and_avatar(self):
        import sam_qwen
        page = server.start_coach("ru", coach_style="edgy")
        angry_reply = "Блядь, ну это полный пиздец. Какого хуя он так сделал?"
        prompt_text = "Мне начальник не заплатил за месяц работы."

        def fake_model(text, **kwargs):
            sam_qwen._remember_tone(text, angry_reply, "angry")
            return angry_reply

        res = server.coach_turn(prompt_text, page["memory"], page["coachState"], "ru",
                                coach_style="edgy", dialogue_model=fake_model, auto_language=True)
        self.assertEqual(res["tone"], "angry")
        self.assertIsNone(res.get("voiceBeats"))
        self.assertEqual(res["text"], angry_reply)

        calm_question = "А как долго ты там работал?"
        angry_with_calm_q = "Блядь, ну это полный пиздец. " + calm_question

        def fake_mixed(text, **kwargs):
            sam_qwen._remember_tone(text, angry_with_calm_q, "angry")
            return angry_with_calm_q

        mixed = server.coach_turn("Меня снова кинули с оплатой.", page["memory"], page["coachState"], "ru",
                                  coach_style="edgy", dialogue_model=fake_mixed, auto_language=True)
        self.assertEqual(mixed["tone"], "angry")
        self.assertEqual([b["tone"] for b in mixed["voiceBeats"]], ["angry", "encouraging"])
        self.assertEqual(mixed["voiceBeats"][1]["text"], calm_question)

        hostile_reply = "Да ты охуел, что ли? Да ты вообще чё несешь?"

        def fake_hostile(text, **kwargs):
            sam_qwen._remember_tone(text, hostile_reply, "angry")
            return hostile_reply

        confront = server.coach_turn("Ты бесишь, блядь", page["memory"], page["coachState"], "ru",
                                     coach_style="edgy", dialogue_model=fake_hostile, auto_language=True)
        self.assertEqual(confront["tone"], "angry")
        self.assertIsNone(confront.get("voiceBeats"))

    def test_assistant_mode_streams_events_and_accepts_long_general_questions(self):
        import sam_qwen
        page = server.start_coach("ru", chat_mode="assistant", coach_style="edgy")
        self.assertEqual(page["text"], "")

        long_prompt = "Объясни подробно, как работает async/await в Python. " + ("Деталь. " * 90)
        self.assertGreater(len(long_prompt), 400)

        def fake_assistant(text, **kwargs):
            self.assertEqual(kwargs["task"], "assistant")
            sam_qwen._remember_tone(text, "Короче, это цикл событий.", "encouraging")
            return "Короче, это цикл событий."

        turned = server.coach_turn(long_prompt, page["memory"], page["coachState"], "ru",
                                   chat_mode="assistant", coach_style="edgy",
                                   dialogue_model=fake_assistant, auto_language=True)
        self.assertEqual(turned["text"], "Короче, это цикл событий.")
        self.assertEqual(turned["tone"], "encouraging")

        def fake_stream(text, **kwargs):
            yield ("tone", "angry")
            yield ("delta", "Какого хрена? ")
            yield ("sentence", "Какого хрена?")
            yield ("delta", "Вот код.")
            yield ("sentence", "Вот код.")
            yield ("done", {"text": "Какого хрена? Вот код.", "tone": "angry", "doneReason": "stop"})

        events = list(server.coach_stream_events(
            "Explain X", page["memory"], page["coachState"], "en",
            coach_style="edgy", auto_language=True, stream_model=fake_stream
        ))
        self.assertEqual([e[0] for e in events], ["tone", "delta", "sentence", "delta", "sentence", "done"])
        self.assertEqual(events[-1][1]["tone"], "angry")
        self.assertEqual(events[-1][1]["dialogueEngine"], sam_qwen.MODEL)
        followup_memory = dict(events[-1][1]["memory"], last="Here is code:\n\n```python\nx = 1\n```")
        followup_events = list(server.coach_stream_events(
            "Next question", followup_memory, events[-1][1]["coachState"], "en",
            coach_style="edgy", auto_language=True, stream_model=fake_stream
        ))
        self.assertEqual(followup_events[-1][0], "done")

    def test_standard_mode_never_emits_angry_tone_from_stream_or_turn(self):
        std_page = server.start_coach("ru", chat_mode="assistant", coach_style="standard")

        def fake_stream(text, **kwargs):
            yield ("tone", "angry")
            yield ("delta", "Всё спокойно.")
            yield ("sentence", "Всё спокойно.")
            yield ("done", {"text": "Всё спокойно.", "tone": "angry", "doneReason": "stop"})

        events = list(server.coach_stream_events(
            "Привет", std_page["memory"], std_page["coachState"], "ru",
            coach_style="standard", auto_language=True, stream_model=fake_stream
        ))
        self.assertEqual([d for k, d in events if k == "tone"], ["encouraging"])
        self.assertEqual(events[-1][1]["tone"], "encouraging")

        def fake_angry_model(text, **kwargs):
            return "Спокойный ответ."

        with patch("server.sam_qwen.take_tone", return_value="angry"):
            reply = server.coach_turn(
                "Привет", std_page["memory"], std_page["coachState"], "ru",
                chat_mode="assistant", coach_style="standard", dialogue_model=fake_angry_model
            )
        self.assertEqual(reply["tone"], "encouraging")
