import json
import unittest
from unittest.mock import Mock, patch

import english_trainer
import server


class EnglishTrainerTests(unittest.TestCase):
    def test_load_curriculum_includes_all_training_modules(self):
        data = english_trainer.load_curriculum()
        self.assertGreaterEqual(len(data["vocabTopics"]), 6)
        self.assertGreaterEqual(len(data["vocabCards"]), 15)
        self.assertGreaterEqual(len(data["grammarTopics"]), 4)
        self.assertGreaterEqual(len(data["listeningItems"]), 5)
        self.assertGreaterEqual(len(data["readingPassages"]), 2)
        self.assertGreaterEqual(len(data["writingPrompts"]), 3)
        self.assertGreaterEqual(len(data["speakingCards"]), 3)
        self.assertIn("fluency_and_coherence", data["rubrics"])
        self.assertIn("band_9", data["rubrics"]["fluency_and_coherence"])
        self.assertIn("framework", data["band9Template"])

    def test_grade_dictation_scores_exact_partial_and_invalid(self):
        exact = english_trainer.grade_dictation("l1", "Could you tell me how to get to the train station?")
        self.assertTrue(exact["exact"])
        self.assertEqual(exact["accuracy"], 100)
        self.assertEqual(exact["missed"], [])
        self.assertEqual(exact["extra"], [])

        partial = english_trainer.grade_dictation("l1", "Could you tell me how to get to station now")
        self.assertFalse(partial["exact"])
        self.assertIn("the", partial["missed"])
        self.assertIn("train", partial["missed"])
        self.assertIn("now", partial["extra"])
        self.assertLess(partial["accuracy"], 100)

        with self.assertRaises(ValueError):
            english_trainer.grade_dictation("missing_id", "hello")
        with self.assertRaises(ValueError):
            english_trainer.grade_dictation("l1", "   ")

    def test_evaluate_writing_deterministic_and_llm_paths(self):
        det = english_trainer.evaluate_writing(
            "Translate agreement",
            "I am agree that practice is very important.",
            mode="translation",
        )
        self.assertEqual(det["engine"], "deterministic")
        self.assertGreaterEqual(det["wordCount"], 6)
        self.assertTrue(det["corrections"])

        fake_post = Mock(return_value={
            "message": {
                "content": json.dumps({
                    "scoreLabel": "B2–C1 · Band ~7.5",
                    "summary": "Сильный связный ответ с хорошей лексикой.",
                    "corrections": ["am agree -> agree (глагол не требует связки am)"],
                    "improvedVersion": "I wholeheartedly agree that consistent practice is indispensable.",
                }, ensure_ascii=False)
            }
        })
        ai_result = english_trainer.evaluate_writing(
            "Write a short argument",
            "I am agree that daily practice helps us speak fluently.",
            mode="writing",
            post_fn=fake_post,
        )
        self.assertEqual(ai_result["scoreLabel"], "B2–C1 · Band ~7.5")
        self.assertIn("indispensable", ai_result["improvedVersion"])
        self.assertEqual(len(ai_result["corrections"]), 1)

        bad_json_post = Mock(return_value={"message": {"content": "not json"}})
        fallback = english_trainer.evaluate_writing("Prompt", "Short English sentence.", post_fn=bad_json_post)
        self.assertEqual(fallback["engine"], "deterministic")

    def test_server_english_routes_dispatch_and_validate(self):
        handler = server.TutorHandler.__new__(server.TutorHandler)
        handler._check_origin = Mock()
        handler._json = Mock()
        handler._send = Mock()

        handler.path = "/api/english/curriculum"
        server.TutorHandler._dispatch(handler, False)
        curriculum = handler._json.call_args.args[0]
        self.assertIn("speakingCards", curriculum)

        handler.path = "/static/english-trainer.js"
        server.TutorHandler._dispatch(handler, False)
        status, body, mime = handler._send.call_args.args[:3]
        self.assertEqual(status, 200)
        self.assertIn("text/javascript", mime)
        self.assertIn(b"EnglishTrainer", body)

        handler.path = "/api/english/check-dictation"
        handler._body = Mock(return_value=json.dumps({
            "itemId": "l2",
            "typed": "I usually unwind after work by going for a quiet walk in the park.",
        }).encode())
        server.TutorHandler._dispatch(handler, True)
        dictation = handler._json.call_args.args[0]
        self.assertEqual(dictation["accuracy"], 100)

        handler.path = "/api/english/evaluate"
        handler._body = Mock(return_value=json.dumps({
            "prompt": "Describe a skill",
            "answer": "I learned Python three years ago because it helps automate repetitive work.",
            "mode": "part2",
        }).encode())
        server.TutorHandler._dispatch(handler, True)
        evaluated = handler._json.call_args.args[0]
        self.assertIn("scoreLabel", evaluated)

        handler._body = Mock(return_value=json.dumps({
            "prompt": "Prompt",
            "answer": "Hello world",
            "mode": "unknown_mode",
        }).encode())
        with self.assertRaises(server.RequestError):
            server.TutorHandler._dispatch(handler, True)

    def test_english_tutor_mode_detects_mistakes_and_streams(self):
        import sam_qwen

        notes = sam_qwen.find_english_mistakes("I have 20 years and I am agree, yesterday I didn't went home.")
        self.assertGreaterEqual(len(notes), 2)
        self.assertEqual(sam_qwen.find_english_mistakes("Yesterday I walked home happily."), [])

        started = server.start_coach("en", chat_mode="tutor", coach_style="edgy")
        self.assertIn("Let's start", started["text"])

        def fake_tutor(text, **kwargs):
            self.assertEqual(kwargs["task"], "english_tutor")
            return "Разбор ошибок: I agree.\n\nGreat! What do you enjoy doing in your free time?"

        turned = server.coach_turn(
            "I am agree with you",
            started["memory"],
            started["coachState"],
            "en",
            chat_mode="tutor",
            coach_style="edgy",
            dialogue_model=fake_tutor,
        )
        self.assertIn("Разбор ошибок", turned["text"])
        self.assertEqual(turned["tone"], "angry")

        offline = server.coach_turn(
            "Yesterday I didn't went there",
            started["memory"],
            started["coachState"],
            "en",
            chat_mode="tutor",
            coach_style="standard",
            dialogue_model=None,
        )
        self.assertIn("didn't", offline["text"])

        def fake_tutor_stream(text, **kwargs):
            self.assertEqual(kwargs["task"], "english_tutor")
            yield ("tone", "encouraging")
            yield ("delta", "Разбор: чисто. ")
            yield ("sentence", "Разбор: чисто.")
            yield ("done", {"text": "Разбор: чисто.", "tone": "encouraging", "doneReason": "stop"})

        events = list(server.coach_stream_events(
            "I like coding every morning.",
            started["memory"],
            started["coachState"],
            "en",
            coach_style="standard",
            chat_mode="tutor",
            stream_model=fake_tutor_stream,
        ))
        self.assertEqual([e[0] for e in events], ["tone", "delta", "sentence", "done"])
        self.assertEqual(events[-1][1]["tone"], "encouraging")

    def test_english_voice_shaping_and_pronunciation_avoid_clipping(self):
        import numpy as np
        import local_voice_clone
        import reference_pronunciation

        bilingual = reference_pronunciation.for_speech("Разбор: It works, I agree with your IT choice.")
        self.assertIn("ит", bilingual)
        self.assertIn("ай агр+и", bilingual)
        self.assertIn("ай ти", bilingual)

        self.assertTrue(local_voice_clone._is_english_speech("Wait, did your brain go on airplane mode?"))
        self.assertFalse(local_voice_clone._is_english_speech("Разбор ошибок: вот так правильно."))
        self.assertGreaterEqual(local_voice_clone._spoken_seconds("Wait, did your brain stop?", 2.0), 2.1)

        t = np.linspace(0, 1.0, 24000, dtype=np.float32)
        wave_in = 0.25 * np.sin(2 * np.pi * 220 * t) + 0.08 * np.sin(2 * np.pi * 9000 * t)
        shaped = local_voice_clone._shape_delivery(wave_in, 24000, tone="angry", english=True)
        self.assertLessEqual(float(np.max(np.abs(shaped))), 0.85)
        self.assertGreater(float(np.max(np.abs(shaped))), 0.05)

    def test_english_comebacks_and_tutor_profanity_roast(self):
        import coach_comebacks
        import sam_qwen

        memory = server.start_coach("en", chat_mode="assistant", coach_style="edgy")["memory"]
        comeback = coach_comebacks.reply(
            memory,
            language="en",
            topic="generic",
            image="stop giving me advice",
            previous_image="",
            firm=True,
            wording="You always try to give stupid advice and interrupt me",
        )
        self.assertTrue(sam_qwen.has_profanity(comeback) or "bicycle" in comeback.lower() or "brain" in comeback.lower())

        orig_post = sam_qwen._post
        orig_stream = sam_qwen._stream_post
        try:
            sam_qwen._post = lambda *a, **kw: {
                "message": {
                    "role": "assistant",
                    "content": "Разбор ошибок: ❌ I am agree → ✅ I agree.\n\nWhat do you do next?",
                }
            }
            edgy_out = sam_qwen.generate("I am agree with you", language="en", style="edgy", task="english_tutor")
            self.assertTrue(sam_qwen.has_profanity(edgy_out))
            self.assertIn("Разбор ошибок:", edgy_out)

            sam_qwen._stream_post = lambda *a, **kw: iter([
                {"message": {"content": "Разбор ошибок: ❌ I didn't went → ✅ I didn't go.\n\nTry again!"}, "done": True, "done_reason": "stop"}
            ])
            stream_events = list(sam_qwen.generate_stream(
                "Yesterday I didn't went home", language="en", style="edgy", task="english_tutor"
            ))
            tones = [v for k, v in stream_events if k == "tone"]
            done_payload = [v for k, v in stream_events if k == "done"][-1]
            self.assertIn("angry", tones)
            self.assertTrue(sam_qwen.has_profanity(done_payload["text"]))
        finally:
            sam_qwen._post = orig_post
            sam_qwen._stream_post = orig_stream

        started_std = server.start_coach("en", chat_mode="tutor", coach_style="standard")
        clean_offline = server.coach_turn(
            "I am agree with you",
            started_std["memory"],
            started_std["coachState"],
            "en",
            chat_mode="tutor",
            coach_style="standard",
            dialogue_model=None,
        )
        self.assertFalse(sam_qwen.has_profanity(clean_offline["text"]))

    def test_expanded_esl_rules_and_tutor_ui_controls(self):
        from pathlib import Path
        import sam_qwen

        notes = sam_qwen.find_english_mistakes(
            "It depends of you, please explain me in Monday why I can't go to home and listen music."
        )
        joined = " ".join(notes)
        self.assertIn("depend on", joined)
        self.assertIn("explain to me", joined)
        self.assertIn("on Monday", joined)
        self.assertIn("go home", joined)

        root = Path(__file__).resolve().parent.parent
        html = (root / "static" / "lesson.html").read_text(encoding="utf-8")
        talk_js = (root / "static" / "talk.js").read_text(encoding="utf-8")
        app_js = (root / "static" / "app.js").read_text(encoding="utf-8")
        for token in ('id="talk-hold"', 'id="coach-mute"', 'id="coach-sound-on"', 'id="talk-compose-mute"', 'id="coach-history"'):
            self.assertIn(token, html)
        self.assertNotIn('id="workspace-nav"', html)
        self.assertNotIn('id="coach-mode-picker"', html)
        self.assertIn("submitHoldAnalysis", app_js)
        self.assertIn("normalizeChatMode(chat.chatMode)", talk_js)
        self.assertIn("showTranscript: false", talk_js)
        self.assertIn("currentChat.showTranscript === true", talk_js)
        self.assertNotIn("currentChat.showTranscript = true", talk_js)
        self.assertIn('button.querySelector("span").textContent = "Переписка"', talk_js)

        ielts_ctx = sam_qwen._english_training_context("Дай карточку IELTS Part 2 и слова C1")
        self.assertIn("IELTS", ielts_ctx)
        self.assertIn("C1", ielts_ctx)
        self.assertEqual(sam_qwen._english_training_context("Привет, как дела?"), "")

    def test_english_tutor_keeps_english_turns_free_of_russian_and_catches_blunders(self):
        import re
        import neural_tts
        import sam_qwen

        clean_msgs = sam_qwen._messages(
            "I deployed my first web app today and it works great.",
            "en", "edgy", [], "", "", "english_tutor",
        )
        sys_clean = clean_msgs[0]["content"]
        self.assertNotIn("spotless", sys_clean.lower())
        self.assertNotIn("Разбор ошибок", sys_clean)
        self.assertFalse(re.search(r"[а-яё]", sys_clean, re.I))

        err_msgs = sam_qwen._messages(
            "I didn't went home yesterday.",
            "en", "edgy", [], "", "", "english_tutor",
        )
        sys_err = err_msgs[0]["content"]
        self.assertIn("STRICTLY in natural English", sys_err)
        self.assertNotIn("spotless", sys_err.lower())
        self.assertNotIn("Разбор ошибок", sys_err)

        turn_lang, mistakes, blunder, *_ = sam_qwen._prepare_prose_turn("1+1=3", "en", "english_tutor", [])
        self.assertEqual(turn_lang, "en")
        self.assertEqual(mistakes, [])
        self.assertIsNotNone(blunder)
        self.assertEqual(blunder.right, "2")

        spoken_clean = neural_tts.clean_text_for_speech("**Fix:** ❌ didn't went → ✅ didn't go.")
        self.assertEqual(spoken_clean, "Fix: didn't went didn't go.")

    def test_english_intonation_contour_classification_and_shaping(self):
        import numpy as np
        import local_voice_clone

        self.assertEqual(
            local_voice_clone._english_intonation_kind("Did you really think that would work?", "neutral", True),
            "yesno_question",
        )
        self.assertEqual(
            local_voice_clone._english_intonation_kind("What did you expect from that?", "neutral", True),
            "wh_question",
        )
        self.assertEqual(
            local_voice_clone._english_intonation_kind("Wait, what did you actually expect from that?!", "angry", True),
            "incredulous_q",
        )
        self.assertEqual(
            local_voice_clone._english_intonation_kind("That's awesome, tell me how it went!", "encouraging", True),
            "exclamation",
        )
        self.assertEqual(
            local_voice_clone._english_intonation_kind("Honestly,", "neutral", False),
            "continuation",
        )
        self.assertEqual(
            local_voice_clone._english_intonation_kind("and you handled it well.", "neutral", True),
            "statement",
        )

        # Russian path (english=False) must return the exact waveform untouched.
        rate = 24000
        t = np.linspace(0.0, 1.4, int(rate * 1.4), endpoint=False, dtype=np.float32)
        ru_raw = (0.18 * np.sin(2.0 * np.pi * 150.0 * t)).astype(np.float32)
        self.assertIs(local_voice_clone._apply_live_prosody(ru_raw, rate, "neutral", text="Всё хорошо.", english=False), ru_raw)

        # Synthetic falling monotone English yes/no question (160Hz -> 115Hz) should bend upward smoothly.
        freq_q = np.linspace(160.0, 115.0, len(t))
        q_raw = (0.20 * np.sin(2.0 * np.pi * np.cumsum(freq_q) / rate)).astype(np.float32)
        q_shaped = local_voice_clone._apply_live_prosody(
            q_raw, rate, "neutral", text="Did you really think that would work?", english=True
        )
        self.assertTrue(np.isfinite(q_shaped).all())
        self.assertLessEqual(float(np.max(np.abs(q_shaped))), 0.85)
        f0_q, voiced_q, _ = local_voice_clone._yin_f0_track(q_shaped, rate, max(1, round(rate * 0.011)))
        self.assertIsNotNone(f0_q)
        vf0_q = f0_q[voiced_q]
        tail_q = float(np.median(vf0_q[int(len(vf0_q) * 0.80):]))
        mid_q = float(np.median(vf0_q[int(len(vf0_q) * 0.20):int(len(vf0_q) * 0.50)]))
        self.assertGreater(tail_q, mid_q * 1.10)

        # Synthetic flat English statement should finish lower than its bright onset/body.
        s_raw = (0.20 * np.sin(2.0 * np.pi * 145.0 * t)).astype(np.float32)
        s_shaped = local_voice_clone._apply_live_prosody(
            s_raw, rate, "neutral", text="Honestly, it was great.", english=True
        )
        f0_s, voiced_s, _ = local_voice_clone._yin_f0_track(s_shaped, rate, max(1, round(rate * 0.011)))
        self.assertIsNotNone(f0_s)
        vf0_s = f0_s[voiced_s]
        self.assertGreater(float(np.median(vf0_s[:max(3, len(vf0_s) // 4)])), float(np.median(vf0_s[-max(3, len(vf0_s) // 4):])) * 1.05)

        # Lexical focus maps stressed words ("really", "work") higher than unstressed function fillers ("that would").
        rms_flat = np.full(80, 0.08, dtype=np.float64)
        lex = local_voice_clone._english_lexical_focus("Did you really think that would work", rms_flat, 0.08)
        self.assertEqual(len(lex), 80)
        self.assertTrue(np.isfinite(lex).all())
        self.assertGreater(float(np.max(lex[16:40])), float(np.min(lex[42:62])))

    def test_deep_english_proofreader_and_native_upgrade_api(self):
        import json
        import sam_qwen

        # Expanded deterministic ESL rules catch article, -ed/-ing, since/for, and gerund mistakes cleanly.
        det = sam_qwen.find_english_corrections(
            "Yesterday I saw a apple and I was very boring because he doesn't has money since 2 years."
        )
        wrongs = " | ".join(c["wrong"].lower() for c in det)
        self.assertIn("a apple", wrongs)
        self.assertIn("boring", wrongs)
        self.assertIn("doesn't has", wrongs)
        self.assertIn("since 2 years", wrongs)

        # Focused proofreader pass rejects hallucinated spans not present in user text and keeps valid catches.
        def fake_proofread_post(messages, **kwargs):
            return {
                "done": True,
                "message": {
                    "role": "assistant",
                    "content": json.dumps({
                        "corrections": [
                            {"wrong": "went to store", "right": "went to the store", "rule": "Нужен определённый артикль «the» перед конкретным магазином."},
                            {"wrong": "nonexistent phantom words", "right": "other words", "rule": "Fake hallucination."},
                        ]
                    }),
                },
            }

        proofed = sam_qwen.proofread_english("Yesterday I went to store early.", post_fn=fake_proofread_post)
        self.assertEqual(len(proofed), 1)
        self.assertEqual(proofed[0]["wrong"], "went to store")
        self.assertEqual(proofed[0]["right"], "went to the store")

        # Native upgrade returns Casual + C1/IELTS variants via LLM or deterministic fallback.
        def fake_upgrade_post(messages, **kwargs):
            user_text = messages[-1]["content"]
            if "ESL proofreader" in messages[0]["content"]:
                return {"done": True, "message": {"role": "assistant", "content": json.dumps({"corrections": []})}}
            return {
                "done": True,
                "message": {
                    "role": "assistant",
                    "content": json.dumps({
                        "casual": "Honestly, I think it was awesome.",
                        "advanced": "From my perspective, it was genuinely remarkable.",
                        "note": "Убрали лишнее «very» и заменили базовую лексику на более живую и C1.",
                    }),
                },
            }

        upgraded = sam_qwen.native_upgrade("I think it is very good.", post_fn=fake_upgrade_post)
        self.assertEqual(upgraded["casual"], "Honestly, I think it was awesome.")
        self.assertEqual(upgraded["advanced"], "From my perspective, it was genuinely remarkable.")
        self.assertIn("C1", upgraded["note"])

        # Offline deterministic fallback always returns clean non-empty casual & advanced variants.
        offline = sam_qwen.native_upgrade("I very like this idea because I think it is very good.", post_fn=lambda *a, **kw: None)
        self.assertIn("really like", offline["casual"])
        self.assertIn("exceptionally strong", offline["advanced"])
        self.assertIn("From my perspective", offline["advanced"])
        self.assertEqual(offline["engine"], "deterministic-fallback")

        # HTTP endpoint and UI wiring checks
        handler = server.TutorHandler.__new__(server.TutorHandler)
        handler._check_origin = Mock()
        handler._json = Mock()
        handler._send = Mock()

        with patch.object(sam_qwen, "native_upgrade", return_value=upgraded) as mock_upg:
            handler.path = "/api/english/native-upgrade"
            handler._body = Mock(return_value=json.dumps({"text": "I think it is very good."}).encode())
            server.TutorHandler._dispatch(handler, True)
            body = handler._json.call_args.args[0]
            self.assertEqual(body["casual"], upgraded["casual"])
            mock_upg.assert_called_once_with("I think it is very good.")

        handler.path = "/api/status"
        server.TutorHandler._dispatch(handler, False)
        status = handler._json.call_args.args[0]
        self.assertEqual(status["llmModel"], sam_qwen.MODEL)
        self.assertEqual(status["proofreadModel"], sam_qwen.PROOFREAD_MODEL)

        from pathlib import Path
        talk_js = (Path(__file__).resolve().parent.parent / "static" / "talk.js").read_text(encoding="utf-8")
        self.assertIn("native-upgrade-btn", talk_js)
        self.assertIn("/api/english/native-upgrade", talk_js)


if __name__ == "__main__":
    unittest.main()
