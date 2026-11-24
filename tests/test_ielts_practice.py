import json
import unittest
from unittest.mock import Mock, patch

import ielts_practice
import server
import speaking_coach


def turn(previous, words, **fields):
    return server.coach_turn(words, previous["memory"], previous["coachState"], previous["language"], **fields)


def audio_timing():
    return {"speechDetected": True, "durationSeconds": 81.3, "spanSeconds": 78.4, "speakingSeconds": 66.1,
            "longPauses": 3, "longestPauseSeconds": 3.2}


class CoachStyleTests(unittest.TestCase):
    def test_angry_replay_reads_the_last_remark_once_in_either_language(self):
        for language, request, answer in (("ru", "Скажи это злым голосом!", "Я вырос в Алматы."),
                                          ("en", "Say that in an angry voice.", "I grew up in Almaty.")):
            with self.subTest(language=language):
                start = server.start_coach(language, coach_style="edgy")
                detail = turn(start, answer, coach_style="edgy")
                replay = turn(detail, request, coach_style="edgy")
                self.assertEqual((replay["text"], replay["voiceText"]), (detail["text"], detail["voiceText"]))
                self.assertEqual(replay["tone"], "angry")
                self.assertEqual(replay["coachState"], detail["coachState"])
                back = turn(replay, "Repeat the question.", coach_style="edgy")
                self.assertNotEqual(back["tone"], "angry")
                self.assertEqual(back["coachState"], detail["coachState"])

    def test_redirect_streak_resets_after_an_answer_and_does_not_leak_into_examiner_style(self):
        start = server.start_coach("en", coach_style="edgy")
        first = turn(start, "What is the capital of France?", coach_style="edgy")
        second = turn(first, "Какая валюта в Канаде?", coach_style="edgy")
        self.assertEqual((first["tone"], second["tone"]), ("neutral", "angry"))
        self.assertEqual(second["coachState"], start["coachState"])
        standard = turn(second, "What is the price of oil?", coach_style="standard")
        self.assertNotEqual(standard["tone"], "angry")
        words = "I get angry when my team loses."
        answer = turn(second, words, coach_style="edgy")
        self.assertEqual(answer["coachState"]["practice"]["samples"], [words])
        self.assertNotEqual(answer["tone"], "angry")
        self.assertEqual(turn(answer, "What is the capital of France?", coach_style="edgy")["tone"], "neutral")

    def test_personal_reaction_at_the_part_two_handoff_keeps_the_card_and_timer(self):
        page = server.start_coach("en", coach_style="edgy")
        for words in ("I grew up in Almaty.", "I work with my brother.",
                      "My landlord kept my deposit even though I left the flat spotless."):
            page = turn(page, words, coach_style="edgy")
        self.assertEqual(page["tone"], "angry")
        self.assertEqual(page["practice"]["phase"], "preparation")
        self.assertIn("deposit", page["displayText"])
        self.assertIn("minute", page["displayText"])
        self.assertIn(page["practice"]["cueCard"]["title"], page["voiceText"])

    def test_http_style_reaches_both_the_opening_and_the_next_reply(self):
        handler = server.TutorHandler.__new__(server.TutorHandler)
        handler._check_origin = Mock()
        handler._json = Mock()
        handler.path = "/api/coach?language=en&coachStyle=edgy"
        with patch.object(server, "prepare_coach_listening"):
            handler._dispatch(False)
        start = handler._json.call_args.args[0]
        self.assertEqual(start["coachStyle"], "edgy")
        self.assertIn("Where are you from?", start["voiceText"])

        handler.path = "/api/coach"
        answer = "I grew up in Almaty."
        body = {"text": answer, "language": "en", "coachStyle": "edgy",
                "coachState": start["coachState"], "memory": start["memory"]}
        handler._body = Mock(return_value=json.dumps(body).encode())
        handler._dispatch(True)
        reply = handler._json.call_args.args[0]
        self.assertEqual(reply["coachStyle"], "edgy")
        self.assertEqual(reply["coachState"]["practice"]["samples"], [answer])

    def test_teacher_can_swear_in_both_languages_without_the_learner_swearing(self):
        cases = (
            ("en", "I grew up in Almaty.", "Give me feedback.", r"(?i)\b(?:\w*fuck\w*|\w*shit\w*)\b"),
            ("ru", "Я вырос в Алматы.", "Разбери мой ответ.", r"(?i)\b\w*(?:бля|еб[аиёу]|ёб|ху[йяеё]|пизд)\w*\b"),
        )
        for language, answer, feedback, swearing in cases:
            for style in ("standard", "edgy"):
                with self.subTest(language=language, style=style):
                    start = server.start_coach(language, coach_style=style)
                    follow = turn(start, answer, coach_style=style, spoken_answer=True)
                    review = turn(follow, feedback, coach_style=style)
                    self.assertEqual(follow["coachState"]["practice"]["samples"], [answer])
                    self.assertEqual(review["coachState"], follow["coachState"])
                    for field in ("text", "voiceText"):
                        speech = follow[field] + " " + review[field]
                        if style == "edgy":
                            self.assertRegex(speech, swearing)
                        else:
                            self.assertNotRegex(start[field] + " " + speech, swearing)

    def test_style_switch_and_off_topic_question_preserve_the_pending_exam_turn(self):
        start = server.start_coach("en", coach_style="standard")
        answer = "I grew up in a small town where my grandparents still live."
        page = turn(start, answer, coach_style="edgy")
        with patch("real_ai_engine.generate_free_chat_reply", side_effect=AssertionError("unexpected free chat")):
            aside = turn(page, "What is the capital of France?", chat_mode="free", coach_style="edgy")
        self.assertNotIn("Paris", aside["text"] + aside["voiceText"])
        self.assertIn("IELTS", aside["text"])
        self.assertEqual(aside["coachState"], page["coachState"])
        repeated = turn(aside, "Repeat the question.", coach_style="standard")
        self.assertEqual(repeated["text"], ielts_practice.prompt(page["coachState"], "en"))
        self.assertEqual(repeated["coachState"]["practice"]["samples"], [answer])

        excerpt = turn(page, "village", coach_style="edgy", partial_excerpt=True, grounded_topic=True)
        self.assertIn("“village”", excerpt["text"])
        self.assertNotIn("village", excerpt["voiceText"].lower())
        self.assertEqual(excerpt["coachState"], page["coachState"])
        with self.assertRaises(ValueError):
            turn(excerpt, "village", coach_style="edgy", partial_excerpt=True, grounded_topic=True)

    def test_edgy_style_leaves_room_for_a_timed_monologue(self):
        start = server.start_coach("en", coach_style="edgy")
        card = turn(start, "Part two", coach_style="edgy")
        ready = turn(card, "I'm ready", coach_style="edgy")
        answer = "My grandmother and I walked to the park every Sunday."
        listening = turn(ready, answer, coach_style="edgy", spoken_answer=True)
        self.assertTrue(listening["listenAgain"])
        self.assertEqual((listening["text"], listening["voiceText"]), ("", ""))
        self.assertEqual(listening["coachState"]["practice"]["longAnswer"], answer)
        finished = turn(listening, "Finish my answer", coach_style="edgy", speech_timing=audio_timing())
        self.assertEqual(finished["practice"]["phase"], "discussion")
        self.assertEqual(finished["coachState"]["practice"]["longAnswer"], answer)
        self.assertEqual(finished["coachState"]["practice"]["timing"], audio_timing())


class UnifiedPracticeTests(unittest.TestCase):
    def test_exam_answers_can_discuss_the_same_subjects_as_lookup_requests(self):
        page = server.start_coach("en")
        for words in ("Weather in Almaty changes a lot between seasons.",
                      "Book clubs in my town meet at the library.",
                      "My sister asked, 'What the fuck?' and we both laughed."):
            with self.subTest(words=words):
                self.assertEqual(turn(page, words)["coachState"]["practice"]["samples"], [words])

    def test_off_topic_questions_and_tasks_do_not_advance_or_answer_in_either_chat_mode(self):
        for mode in ("ielts", "free"):
            start = server.start_coach("en", mode)
            answer = "I live in Boston."
            page = turn(start, answer, chat_mode=mode)
            for words, spoken in (("What's the fucking capital of Peru?", False),
                                  ("Write me a Python script to sort files", True),
                                  ("Какая валюта в Канаде", True)):
                with self.subTest(mode=mode, words=words), \
                     patch("real_ai_engine.is_live_mode", return_value=True), \
                     patch("real_ai_engine.generate_free_chat_reply", side_effect=AssertionError("free chat invoked")), \
                     patch("real_ai_engine.generate_examiner_reply", side_effect=AssertionError("off-topic turn delegated")):
                    reply = turn(page, words, chat_mode=mode, spoken_answer=spoken)
                    self.assertIn("IELTS", reply["voiceText"])
                    self.assertNotRegex(reply["text"], r"Lima|CAD|import os")
                    self.assertEqual(reply["coachState"], page["coachState"])
                    self.assertEqual(reply["memory"]["facts"], page["memory"]["facts"])
                    self.assertEqual(turn(reply, "Repeat the question", chat_mode=mode)["text"], page["text"])

    def test_coursework_accepts_profanity_in_both_languages_and_preserves_spoken_details(self):
        initial = server.start_coach("en", "ielts")
        criteria = turn(initial, "How the fuck is IELTS Speaking assessed?", chat_mode="ielts")
        self.assertIn("fluency", criteria["text"].lower())
        self.assertEqual(criteria["coachState"], initial["coachState"])
        usage = turn(initial, "Can I say “fucking cold” in IELTS Speaking?", chat_mode="ielts")
        self.assertIn("fucking cold", usage["voiceText"])
        self.assertIn("examiner", usage["voiceText"])
        self.assertEqual(usage["coachState"], initial["coachState"])
        answer = "I still use that fucking skate ramp because my sister built it herself."
        for spoken in (True, False):
            reply = turn(initial, answer, chat_mode="ielts", spoken_answer=spoken)
            self.assertEqual(reply["coachState"]["practice"]["samples"], [answer])
            self.assertIn("fucking skate ramp", reply["voiceText"])
            self.assertIn("my sister built it herself", reply["voiceText"])
        russian = server.start_coach("ru", "ielts")
        answer = "О, Алматы, ебать! Я вырос там, рядом с горами."
        reply = turn(russian, answer, chat_mode="ielts", spoken_answer=True)
        self.assertEqual(reply["coachState"]["practice"]["samples"], [answer])
        monologue = turn(turn(initial, "Start Part 2"), "I'm ready")
        answer = "My dad showed me how he fixed the damn roof after the storm."
        with patch("real_ai_engine.is_live_mode", return_value=True), \
             patch("real_ai_engine.generate_examiner_reply", side_effect=AssertionError("unexpected interruption")):
            reply = turn(monologue, answer, chat_mode="ielts", spoken_answer=True)
        self.assertEqual(reply["coachState"]["practice"]["longAnswer"], answer)
        self.assertTrue(reply["listenAgain"])

    def test_spoken_ielts_uses_the_full_answer_for_local_followups(self):
        start = server.start_coach("en", "ielts")
        discussion = turn(start, "Part three", chat_mode="ielts")
        words = "I live in a small town because my parents bought a house near the station."
        with patch("real_ai_engine.is_live_mode", side_effect=AssertionError("unexpected provider probe")):
            for page in (start, discussion):
                result = turn(page, words, chat_mode="ielts", spoken_answer=True)
                self.assertEqual(result["coachState"]["practice"]["samples"], [words])
                self.assertIn("near the station", result["text"])
            for answer in ("People need time to think about this.", "I would spend that money on the park."):
                result = turn(result, answer, chat_mode="ielts", spoken_answer=True)
            self.assertEqual(result["practice"]["phase"], "complete")

    def test_typed_ielts_uses_the_same_immediate_followup_as_speech(self):
        start = server.start_coach("en", "ielts")
        words = "I live in a small town because my sister lives near the mountains."
        with patch("real_ai_engine.is_live_mode", side_effect=AssertionError("unexpected provider probe")):
            for page in (start, turn(start, "Part three", chat_mode="ielts")):
                typed = turn(page, words, chat_mode="ielts")
                spoken = turn(page, words, chat_mode="ielts", spoken_answer=True)
                self.assertEqual(typed["voiceText"], spoken["voiceText"])
                self.assertIn("my sister lives near the mountains", typed["voiceText"])
                self.assertEqual(typed["coachState"]["practice"]["samples"], [words])

    def test_home_questions_distinguish_birth_origin_and_residence(self):
        start = server.start_coach()
        examples = {
            "I was born in a small hospital.": "Can you tell me more?",
            "I was born on an island.": "Can you tell me more?",
            "My parents met in Madrid.": "Can you tell me more?",
            "I grew up in Bristol.": "What was that like?",
            "We used to live by the sea.": "What was that like?",
            "I was raised in a village.": "What was that like?",
            "I'm originally from Toronto.": "How would you describe it?",
            "I don't live in Bristol.": "Can you tell me more?",
            "I live in Boston.": "What do you like most about living in Boston?",
            "I grew up in Lima, but now I live in Boston.": "What do you like most about living in Boston?",
            "I'm currently living in New York.": "What do you like most about living in New York?",
        }
        for words, expected in examples.items():
            with self.subTest(words=words):
                result = turn(start, words, spoken_answer=True)
                self.assertEqual(result["text"], expected)
                self.assertEqual(result["coachState"]["practice"]["samples"], [words])
                self.assertEqual(turn(result, "Repeat the question")["text"], expected)

    def test_skip_moves_to_a_standalone_question_and_accepts_the_next_answer(self):
        start = server.start_coach()
        first = turn(start, "", skip_unclear=True)
        self.assertTrue(first["skippedUnclear"])
        self.assertFalse(first["understood"])
        self.assertIn("skip that question", first["text"])
        self.assertIn("What's your neighborhood like?", first["voiceText"])
        self.assertEqual(first["coachState"]["practice"]["samples"], [])
        self.assertEqual(start["coachState"]["practice"]["turn"], 0)
        prompt = turn(first, "Repeat the question")["text"]
        self.assertEqual(prompt, "What's your neighborhood like?")
        words = "I live near a busy park because I love watching people play football."
        result = turn(first, words, spoken_answer=True)
        self.assertEqual(result["coachState"]["practice"]["samples"], [words])
        self.assertFalse(result["coachState"]["practice"]["afterUnclear"])
        self.assertIn("watching people", result["text"])

    def test_skip_preserves_previous_samples_and_can_finish_each_part(self):
        words = "I live in London."
        heard = turn(server.start_coach(), words)
        middle = turn(heard, "", skip_unclear=True)
        self.assertEqual(middle["practice"]["phase"], "interview")
        self.assertNotIn("London", middle["text"])
        self.assertEqual(heard["memory"]["facts"], middle["memory"]["facts"])
        card = turn(middle, "", skip_unclear=True)
        self.assertEqual(card["practice"]["phase"], "preparation")
        self.assertIn(card["practice"]["cueCard"]["title"], card["text"])
        self.assertEqual(card["coachState"]["practice"]["samples"], [words])
        part3 = turn(card, "Part three")
        opinion = "I think it varies because some cities spend more on parks."
        reply = turn(part3, opinion)
        fresh = turn(reply, "", skip_unclear=True)
        self.assertIn("future", fresh["text"])
        self.assertNotIn("spend more", fresh["text"])
        self.assertTrue(fresh["text"].endswith(turn(fresh, "Repeat the question")["text"]))
        completed = turn(fresh, "", skip_unclear=True)
        self.assertEqual(completed["practice"]["phase"], "complete")
        self.assertEqual(completed["coachState"]["practice"]["samples"], [words, opinion])
        self.assertIn("Which part", completed["text"])
        empty = turn(server.start_coach(), "Part three")
        for _ in range(3):
            empty = turn(empty, "", skip_unclear=True)
        self.assertEqual(empty["coachState"]["practice"]["samples"], [])
        self.assertNotIn("You said", empty["text"])
        self.assertEqual(empty["practice"]["phase"], "complete")

    def test_skip_validates_payload_context_and_older_sessions(self):
        start = server.start_coach()
        del start["coachState"]["practice"]["afterUnclear"]
        skipped = turn(start, "", skip_unclear=True)
        self.assertTrue(ielts_practice.validate_state(skipped["coachState"]))
        for text, options in (("uncertain guess", {}), ("", {"spoken_answer": True}),
                              ("", {"speech_timing": audio_timing()}), ("", {"partial_excerpt": True})):
            with self.subTest(text=text, options=options), self.assertRaises(ValueError):
                turn(start, text, skip_unclear=True, **options)
        pending = {**start, "memory": {**start["memory"], "awaiting": "teach_answer"}}
        for page in (turn(start, "Part two"), pending):
            with self.subTest(page=page["coachState"]), self.assertRaises(ValueError):
                turn(page, "", skip_unclear=True)

    def test_developed_answer_keeps_the_qualification_and_measure(self):
        original = server.start_coach()
        answer = ("I started out riding my bicycle every morning. "
                  "But I could only do it twice a week because the bridge closed.")
        reply = turn(original, answer, spoken_answer=True)
        self.assertIn("twice a week because the bridge closed", reply["text"])
        self.assertEqual(reply["coachState"]["practice"]["samples"], [answer])
        self.assertEqual(reply["text"], turn(reply, "Repeat the question")["text"])
        self.assertIn("only", turn(reply, "Review my answer")["text"])

    def test_quoted_and_embedded_questions_preserve_the_whole_spoken_answer(self):
        start = server.start_coach("en")
        for answer in (
            'My sister asked me, “Can we do it?” and we built a desk together.',
            "I learned how the camera worked and why we needed more light to get a clear image.",
        ):
            reply = turn(start, answer, spoken_answer=True)
            self.assertEqual(reply["coachState"]["practice"]["samples"], [answer])
        self.assertTrue(speaking_coach.is_question('She asked me “When?” Can you repeat the task?'))

    def test_detail_at_the_end_of_an_unpunctuated_voice_answer(self):
        answer = ("i started making things with my sister when we were at school and we tried "
                  "lots of ideas together in her garage on the weekends after class and then "
                  "we used to sell them for fifteen dollars but only when the market was open")
        reply = turn(server.start_coach(), answer, spoken_answer=True)
        self.assertIn("fifteen dollars but only when the market was open", reply["text"])
        self.assertEqual(reply["coachState"]["practice"]["samples"], [answer])

    def test_feedback_does_not_cut_before_a_spoken_correction(self):
        page = turn(turn(server.start_coach(), "Part two"), "I'm ready")
        text = "I paid thirty dollars, sorry I mean thirteen dollars, for the entire trip."
        result = turn(page, "I'm done", speech_timing=audio_timing(), spoken_text=text)
        self.assertIn("sorry I mean thirteen dollars", result["text"])
        self.assertEqual(result["coachState"]["practice"]["longAnswer"], text)

    def test_extended_microphone_answer_survives_next_turn_in_full(self):
        page = server.start_coach("en")
        message = "I learned to cook with my grandmother. " * 12 + "I still use her handwritten recipe."
        answer = turn(page, message, spoken_answer=True)
        self.assertEqual(answer["coachState"]["practice"]["samples"], [message])
        self.assertTrue(ielts_practice.validate_state(answer["coachState"]))
        self.assertEqual(turn(answer, "Repeat the question")["coachState"], answer["coachState"])

    def test_excerpt_prompts_for_a_new_detail_without_saving_an_incomplete_answer(self):
        start = server.start_coach("en")
        follow = turn(start, "the local park", partial_excerpt=True)
        self.assertTrue(follow["partialExcerpt"])
        self.assertIn("the local park", follow["text"])
        self.assertIn("place", follow["text"])
        self.assertEqual(follow["coachState"]["practice"], start["coachState"]["practice"])
        self.assertEqual(follow["memory"]["facts"], {})
        with self.assertRaises(ValueError):
            turn(follow, "the local park", partial_excerpt=True)

    def test_single_audible_detail_does_not_become_an_exam_answer(self):
        start = server.start_coach("en")
        result = turn(start, "village", partial_excerpt=True, grounded_topic=True)
        self.assertIn("village", result["text"])
        self.assertTrue(result["groundedTopic"])
        self.assertEqual(result["coachState"], start["coachState"])
        self.assertEqual(result["memory"]["facts"], {})
        self.assertIn(result["voiceText"], ielts_practice.detail_questions("village", "interview"))
        for invalid in ("village life", "yeah", "деревня"):
            with self.assertRaises(ValueError):
                turn(start, invalid, partial_excerpt=True, grounded_topic=True)
        with self.assertRaises(ValueError):
            turn(start, "village", grounded_topic=True)
        with self.assertRaises(ValueError):
            turn(result, "village", partial_excerpt=True, grounded_topic=True)

    def test_three_parts_flow_with_adaptive_questions_and_grounded_feedback(self):
        page = server.start_coach()
        self.assertEqual(page["text"], "Where are you from?")
        page = turn(page, "I'm from Almaty.")
        self.assertEqual(page["text"], "How would you describe it?")
        self.assertEqual(page["coachState"]["practice"]["samples"], ["I'm from Almaty."])
        aside = turn(page, "Сколько минут в двух часах?")
        self.assertIn("IELTS", aside["text"])
        self.assertNotIn("120", aside["text"])
        self.assertEqual(aside["coachState"], page["coachState"])
        page = turn(aside, "I like the quiet park near my house.")
        self.assertIn("quiet park", page["text"])
        page = turn(page, "Last Saturday I showed the new playground to my nephew.")
        self.assertEqual(page["practice"]["phase"], "preparation")
        self.assertEqual(len(page["practice"]["cueCard"]["points"]), 4)
        self.assertIn("place", page["practice"]["cueCard"]["title"])
        self.assertEqual(page["practice"]["preparationSeconds"], 60)
        self.assertEqual(page["practice"]["speakingSeconds"], 120)
        page = turn(page, "I'm ready")
        self.assertEqual(page["practice"]["phase"], "longTurn")
        interrupted = turn(page, "Что мне говорить?")
        self.assertEqual(interrupted["coachState"], page["coachState"])
        self.assertIn("где оно находится", interrupted["text"])
        page = turn(interrupted, "I visit the botanical garden because my flat is noisy.")
        self.assertEqual(page["text"], "")
        self.assertTrue(page["listenAgain"])
        page = turn(page, "Last weekend we had a picnic there.")
        page = turn(page, "Finish my answer")
        self.assertIn("botanical garden", page["text"])
        self.assertIn("reason and a concrete example", page["text"])
        self.assertIn("neighbourhoods", page["text"])
        self.assertEqual(page["practice"]["phase"], "discussion")
        page = turn(page, "I think it varies because some cities spend more on parks.")
        self.assertIn("some cities spend more on parks", page["text"])
        old = page
        page = turn(page, "Repeat the question")
        self.assertEqual(old["text"], page["text"])
        self.assertEqual(old["coachState"], page["coachState"])
        page = turn(page, "Working parents have few alternatives.")
        self.assertIn("future", page["text"])
        page = turn(page, "I am agree with the idea of more school gardens.")
        self.assertEqual(page["practice"]["phase"], "complete")
        self.assertIn("I agree", page["text"])
        again = turn(page, "Start a new practice")
        self.assertEqual(again["practice"]["phase"], "interview")
        self.assertNotEqual(again["coachState"]["topic"], page["coachState"]["topic"])
        self.assertEqual(again["coachState"]["practice"]["samples"], [])

    def test_bilingual_support_resumes_exam_in_selected_language(self):
        initial = server.start_coach()
        for question in ("Что мне говорить?", "Объясни вопрос.", "Я не понял этот вопрос", "What does the question mean?"):
            with self.subTest(question=question):
                page = turn(initial, question)
                self.assertEqual(page["language"], "en")
                self.assertIn("I'm from", page["text"])
                self.assertEqual(page["coachState"], initial["coachState"])
        page = turn(initial, "У вас сейчас снег.")
        self.assertIn("IELTS", page["text"])
        self.assertEqual(page["coachState"], initial["coachState"])
        page = turn(initial, "Какая валюта в Канаде?")
        self.assertIn("IELTS", page["text"])
        self.assertNotIn("CAD", page["text"])
        self.assertEqual(page["coachState"], initial["coachState"])
        self.assertEqual(turn(page, "Продолжим интервью")["text"], initial["text"])
        russian = turn(turn(page, "Start Part 2"), "Давай продолжим по-русски")
        self.assertEqual(russian["language"], "ru")
        self.assertEqual(russian["practice"]["part"], 2)
        self.assertIn("где оно находится", russian["practice"]["cueCard"]["points"])
        self.assertEqual(turn(russian, "перейдём к третьей части")["practice"]["phase"], "discussion")

    def test_long_utterances_and_recorded_feedback(self):
        ready = turn(turn(server.start_coach(), "Start Part 2"), "I'm ready")
        long_text = "Yesterday I went to the greenhouse with my neighbour. " * 18
        typed = turn(ready, long_text)
        self.assertEqual(typed["coachState"]["practice"]["longAnswer"], long_text.strip())
        typing_finished = turn(ready, "Finish my answer", spoken_text="People is gardening together.")
        self.assertIn("people are", typing_finished["text"])
        self.assertNotIn("microphone", typing_finished["text"])
        audio = turn(ready, "Finish my answer", speech_timing=audio_timing())
        self.assertIn("66 seconds", audio["text"])
        self.assertIn("3 seconds", audio["text"])
        self.assertNotIn("You said", audio["text"])
        self.assertEqual(audio["coachState"]["practice"]["longAnswer"], "")
        self.assertEqual(audio["practice"]["phase"], "discussion")
        supplied = turn(audio, "My favourite place is the harbour because I love boats.", long_turn_transcript=True)
        self.assertIn("harbour", supplied["text"])
        self.assertIn("neighbourhoods", supplied["text"])
        self.assertEqual(supplied["coachState"]["practice"]["turn"], 0)
        transcript = turn(ready, "I'm done", speech_timing=audio_timing(), spoken_text="I like the park because it is calm.")
        self.assertIn("You explained why", transcript["text"])
        self.assertIn("66 seconds", transcript["text"])

    def test_tutoring_requests_keep_the_card_and_change_the_real_playback_rate(self):
        page = turn(server.start_coach(), "Part two")
        for question, part in (
            ("Could I get a small hint?", "where it is"),
            ("Я не совсем понял, что от меня требуется.", "где оно находится"),
            ("How would you say «мы любим гулять с друзьями» in English?", "We like to go for a walk with friends"),
            ("What do you mean by neighbourhood?", "neighbourhood"),
            ("Можно делать заметки?", "минута"),
            ("What's my IELTS band?", "examiner"),
            ("Can I describe my grandparents' village?", "this particular question"),
            ("Сколько длится весь устный экзамен?", "11–14"),
        ):
            with self.subTest(question=question):
                reply = turn(page, question)
                self.assertIn(part, reply["text"])
                self.assertEqual(reply["practice"], page["practice"])
                self.assertEqual(reply["coachState"]["practice"], page["coachState"]["practice"])
        slower = turn(page, "Could you please repeat the question a bit more slowly?")
        self.assertEqual(slower["playbackRate"], .8)
        self.assertEqual(turn(slower, "Repeat the question")["playbackRate"], .8)
        self.assertEqual(turn(slower, "Говори в обычном темпе.")["playbackRate"], 1)
        self.assertEqual(turn(slower, "I'm ready")["playbackRate"], .8)
        pending = turn(page, "Please slow down a little.")
        self.assertEqual(pending["playbackRate"], .8)

    def test_relative_clause_answers_are_not_taken_for_questions(self):
        initial = server.start_coach()
        for text in ("What I like most is the peace and quiet.", "Where I grew up the roads are narrow."):
            self.assertEqual(turn(initial, text)["coachState"]["practice"]["samples"], [text])

    def test_russian_ideas_are_supported_without_counting_as_english_answers(self):
        initial = server.start_coach()
        for question, expected in (("Я из Самарканда.", "I'm from"), ("Я люблю читать после работы.", "I like to read after work"),
                                   ("Я живу в маленьком посёлке.", "I live in")):
            reply = turn(initial, question)
            self.assertEqual(reply["coachState"], initial["coachState"])
            self.assertIn(expected, reply["text"])
        english = turn(initial, "My grandmother lives in Алматы.")
        self.assertEqual(english["coachState"]["practice"]["turn"], 1)
        part_two = turn(turn(initial, "Start Part 2"), "I'm ready")
        russian = "Я думаю, этот музей понравился бы моим друзьям."
        for reply in (turn(part_two, russian), turn(part_two, "Finished", spoken_text=russian, speech_timing=audio_timing())):
            self.assertEqual(reply["coachState"], part_two["coachState"])
            self.assertIn("I think", reply["text"])
        part_three = turn(initial, "Start Part 3")
        self.assertEqual(turn(part_three, "Библиотека закрывается слишком рано.")["coachState"], part_three["coachState"])
        ru_mode = turn(server.start_coach("ru"), "Я из Самарканда.")
        self.assertEqual(ru_mode["coachState"]["practice"]["turn"], 1)

    def test_context_rejects_misplaced_and_inconsistent_data(self):
        initial = server.start_coach()
        ready = turn(initial, "Part two")
        for kwargs in ({"speech_timing": audio_timing()}, {"spoken_text": "the path"}, {"long_turn_transcript": True}):
            with self.assertRaises(ValueError):
                turn(initial, "Finish my answer", **kwargs)
        for field, value in (("durationSeconds", False), ("durationSeconds", float("nan")),
                             ("spanSeconds", 3), ("longPauses", 400), ("speakingSeconds", 110)):
            with self.assertRaises(ValueError):
                turn(ready, "Finished", speech_timing={**audio_timing(), field: value})
        quiet = {"speechDetected": False, "durationSeconds": 2, "speakingSeconds": 0, "spanSeconds": 0,
                 "longPauses": 0, "longestPauseSeconds": 0}
        page = turn(ready, "Finished", speech_timing=quiet)
        self.assertEqual(page["practice"]["phase"], "preparation")
        self.assertNotIn("You said", page["text"])
        with self.assertRaises(ValueError):
            turn(ready, "Finished", spoken_text="I like the harbour", speech_timing=quiet)
        with self.assertRaises(ValueError):
            turn(initial, "z" * 401)
        with self.assertRaises(ValueError):
            turn(ready, "z" * 4001)

    def test_legacy_chat_upgrades_without_losing_the_question(self):
        _, state = speaking_coach.start_session(language="en")
        _, state = speaking_coach.continue_session("I like to travel by train.", state)
        self.assertTrue(ielts_practice.validate_state(state))
        view = server.coach_turn("Repeat the question", None, state, "en")
        self.assertTrue(ielts_practice.validate_state(view["coachState"]))
        self.assertEqual(view["coachState"]["detail"], state["detail"])
        self.assertEqual(view["practice"]["part"], 1)

    def test_early_reason_does_not_replace_topic_when_advancing_to_part_two(self):
        page = server.start_coach()
        for words in ("I live in Glasgow because my family is there.", "Yesterday I saw my grandparents.",
                      "It feels different to visitors."):
            page = turn(page, words)
        self.assertEqual(page["practice"]["phase"], "preparation")
        self.assertIn("place in your area", page["practice"]["cueCard"]["title"])
