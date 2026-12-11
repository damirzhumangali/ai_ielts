import json
import unittest
from unittest.mock import Mock, patch

import english_trainer
import server


class EnglishTrainerTests(unittest.TestCase):
    def test_long_english_words_have_time_to_finish(self):
        from local_voice_clone import _render_timing

        def seconds(line):
            return _render_timing(line, 5.7, "reference " * 10, "neutral")[0]

        self.assertGreater(seconds("Communication takes practice."), 1.9)
        self.assertGreater(seconds("Could you describe your responsibilities?"),
                           seconds("Could you describe your day?") + .6)
        self.assertLess(seconds("How was your day?"), 1.5)

    def test_long_russian_words_and_soft_tail_release_preserved(self):
        import numpy as np
        import local_voice_clone

        ru_long, _ = local_voice_clone._render_timing(
            "Просто скажи мне честно, как переводится слово достопримечательность?",
            1.54, "Я рядом и помогу, чем смогу.", "neutral",
        )
        self.assertGreaterEqual(ru_long, 4.85)

        ru_playful, _ = local_voice_clone._render_timing(
            "Повтори слово программирование ещё раз.",
            2.98, "Давай спокойно обсудим, что нужно сделать дальше.", "playful",
        )
        self.assertGreaterEqual(ru_playful, 3.10)

        rate = 24000
        pcm = np.zeros(int(rate * 1.4), dtype=np.float32)
        pcm[int(rate * .30):int(rate * .85)] = 0.25 * np.sin(2.0 * np.pi * 140.0 * np.arange(int(rate * .55)) / rate)
        pcm[int(rate * .92):int(rate * 1.00)] = 0.014 * np.sin(2.0 * np.pi * 3200.0 * np.arange(int(rate * .08)) / rate)
        trimmed = local_voice_clone._trim_chunk_silence(pcm, rate)
        self.assertGreater(len(trimmed), int(rate * .78))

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
        with patch.object(local_voice_clone, "_warp_pitch_preserving_formants") as pitch_warp:
            shaped = local_voice_clone._shape_delivery(wave_in, 24000, tone="angry", english=True, text="Are you sure?")
            pitch_warp.assert_not_called()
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
        for token in (
            'id="talk-hold"', 'id="coach-mute"', 'id="coach-sound-on"', 'id="talk-compose-mute"', 'id="coach-history"',
            'id="coach-subs-on"', 'id="coach-subs-off"', 'id="coach-subtitle-stage"', 'id="coach-subtitle-word"',
        ):
            self.assertIn(token, html)
        tutor_face_js = (root / "static" / "tutor-face.js").read_text(encoding="utf-8")
        tutor_face_css = (root / "static" / "tutor-face.css").read_text(encoding="utf-8")
        style_css = (root / "static" / "style.css").read_text(encoding="utf-8")
        self.assertNotIn("sam-torso", tutor_face_js)
        self.assertIn("sam-halo", tutor_face_js)
        self.assertIn("sam-shell-rage", tutor_face_js)
        self.assertIn(".sam-halo-outer", tutor_face_css)
        self.assertIn("stage-ambience", html)
        self.assertIn("stage-particles", html)
        self.assertIn("ambience-rage-vignette", html)
        self.assertIn("initAmbienceParticles", talk_js)
        self.assertIn("sam-shell-rage-grad", tutor_face_js)
        self.assertIn('id="coach-lang-group"', html)
        self.assertIn('id="ui-theme-group"', html)
        self.assertNotIn('class="session-bar"', html)
        self.assertIn("document.documentElement.dataset.samTone", talk_js)
        self.assertIn("sam.ui.theme.v1", talk_js)
        self.assertIn("--rage-opacity: 1", style_css)
        self.assertIn("max-width: 760px", style_css)
        self.assertIn("syncClipSubtitles", talk_js)
        self.assertIn("syncClipSubtitles", app_js)
        self.assertNotIn('id="workspace-nav"', html)
        self.assertNotIn('id="coach-mode-picker"', html)
        self.assertIn("submitHoldAnalysis", app_js)
        self.assertIn("normalizeChatMode(chat.chatMode)", talk_js)
        self.assertIn("showTranscript: false", talk_js)
        self.assertIn("currentChat.showTranscript === true", talk_js)
        self.assertIn('data-chat-mode="lesson"', html)
        self.assertIn('data-chat-mode="assistant"', html)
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

    def test_lively_english_chest_anchor_russian_question_lift_and_f5_delivery(self):
        from pathlib import Path
        from types import SimpleNamespace
        from unittest.mock import patch
        import numpy as np
        import torch
        import local_voice_clone

        rate = 24000
        t = np.linspace(0.0, 1.4, int(rate * 1.4), endpoint=False, dtype=np.float32)

        # High-drifted neutral English (162 Hz) is grounded back toward Sam's chest register (~130-150 Hz).
        high_en = (0.20 * np.sin(2.0 * np.pi * 162.0 * t)).astype(np.float32)
        grounded = local_voice_clone._apply_live_prosody(
            high_en, rate, "neutral", text="Honestly, it was great.", english=True
        )
        f0_en, voiced_en, _ = local_voice_clone._yin_f0_track(grounded, rate, max(1, round(rate * 0.011)))
        self.assertIsNotNone(f0_en)
        self.assertLess(float(np.median(f0_en[voiced_en])), 152.0)

        # Falling Russian question inside _shape_delivery lifts its final focus tail without altering _apply_live_prosody.
        freq_fall = np.linspace(172.0, 114.0, len(t))
        ru_fall = (0.18 * np.sin(2.0 * np.pi * np.cumsum(freq_fall) / rate)).astype(np.float32)
        ru_q = local_voice_clone._shape_delivery(
            ru_fall, rate, tone="neutral", english=False, text="А ты вообще проверял?"
        )
        ru_stmt = local_voice_clone._shape_delivery(
            ru_fall, rate, tone="neutral", english=False, text="Всё уже готово."
        )
        self.assertTrue(np.isfinite(ru_q).all())
        self.assertGreaterEqual(len(ru_q) / len(ru_fall), 0.85)
        self.assertLessEqual(len(ru_q) / len(ru_fall), 1.10)
        f0_rq, v_rq, _ = local_voice_clone._yin_f0_track(ru_q, rate, max(1, round(rate * 0.011)))
        f0_rs, v_rs, _ = local_voice_clone._yin_f0_track(ru_stmt, rate, max(1, round(rate * 0.011)))
        vf0_rq, vf0_rs = f0_rq[v_rq], f0_rs[v_rs]
        tail_rq = float(np.percentile(vf0_rq[int(len(vf0_rq) * 0.72):int(len(vf0_rq) * 0.94)], 70))
        tail_rs = float(np.percentile(vf0_rs[int(len(vf0_rs) * 0.72):int(len(vf0_rs) * 0.94)], 70))
        self.assertGreater(tail_rq, tail_rs * 1.08)

        # Preserve the vocoder's contrast between a stressed syllable and its quiet ending.
        sampled = {}
        wave_out = torch.from_numpy((0.20 * np.sin(2.0 * np.pi * 145.0 * t)).astype(np.float32)).unsqueeze(0)
        wave_out[:, rate:] *= .08

        def fake_sample(**kwargs):
            sampled.update(kwargs)
            return torch.zeros((1, 400, 100), dtype=torch.float32), None

        fake_model = SimpleNamespace(sample=fake_sample)
        fake_vocoder = SimpleNamespace(decode=lambda spec: wave_out)
        local_voice_clone._render_english_f5_chunk.cache_clear()
        try:
            with patch("local_voice_clone._load_english_f5", return_value=(fake_model, fake_vocoder, "cpu", rate, 256)), \
                 patch("local_voice_clone._english_f5_reference", return_value=(Path("/tmp/en.wav"), "Reference sentence.", 0.)), \
                 patch("local_voice_clone._english_f5_conditioning", return_value=(torch.zeros((1, 100, 100)), 24000, torch.tensor(0.15))), \
                 patch("local_voice_clone._render_timing", return_value=(1.4, "Wait, seriously?")), \
                 patch("f5_tts.model.utils.convert_char_to_pinyin", side_effect=lambda x: x):
                pcm = local_voice_clone._render_english_f5_chunk("Wait, seriously?", steps=10, tone="playful", preset="nurlan")
            self.assertGreaterEqual(sampled["steps"], 15)
            self.assertGreater(len(pcm), rate)
            samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32)
            loud = samples[rate // 4:rate // 2]
            quiet = samples[rate + rate // 10:rate + rate // 4]
            self.assertAlmostEqual(float(np.std(quiet) / np.std(loud)), .08, delta=.004)
        finally:
            local_voice_clone._render_english_f5_chunk.cache_clear()

        # Reference pre-clarifier removes sub-85 Hz rumble while lifting upper vocal presence cleanly.
        ref_mix = (0.15 * np.sin(2.0 * np.pi * 45.0 * t)
                   + 0.15 * np.sin(2.0 * np.pi * 220.0 * t)
                   + 0.08 * np.sin(2.0 * np.pi * 2600.0 * t)).astype(np.float32)
        clarified = local_voice_clone._clarify_reference(ref_mix, rate)
        spec_in = np.abs(np.fft.rfft(ref_mix)) ** 2
        spec_out = np.abs(np.fft.rfft(clarified)) ** 2
        freqs = np.fft.rfftfreq(len(ref_mix), 1 / rate)
        self.assertLess(spec_out[np.argmin(np.abs(freqs - 45.0))], spec_in[np.argmin(np.abs(freqs - 45.0))] * 0.25)
        self.assertGreater(spec_out[np.argmin(np.abs(freqs - 2600.0))], spec_in[np.argmin(np.abs(freqs - 2600.0))] * 1.4)
        fluent_en, _ = local_voice_clone._render_timing(
            "Did you really think that would work?", 4.54,
            "Honestly bro, your English sounds clean today, keep going and say one more example.", "neutral",
        )
        self.assertLess(fluent_en, 2.35)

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

    def test_evaluate_writing_four_criteria_and_daily_study_plan(self):
        import os
        import tempfile
        import user_profiles
        from pathlib import Path

        det = english_trainer.evaluate_writing(
            "Discuss remote work",
            (
                "However, remote work allows professionals to balance family commitments because it saves commuting hours. "
                "For example, workers often feel more productive in a quiet environment, although clear communication remains essential."
            ),
            mode="writing",
        )
        self.assertIn("bandEstimate", det)
        self.assertIsInstance(det["bandEstimate"], float)
        for key in ("taskResponse", "coherence", "lexicalResource", "grammarAccuracy"):
            self.assertIn(key, det["criteria"])
            self.assertGreaterEqual(det["criteria"][key]["band"], 4.0)
            self.assertLessEqual(det["criteria"][key]["band"], 9.0)
            self.assertTrue(det["criteria"][key]["note"])

        llm_post = Mock(return_value={
            "message": {
                "content": json.dumps({
                    "scoreLabel": "C1 · Band ~8.0",
                    "summary": "Сильный развёрнутый абзац.",
                    "corrections": [],
                    "improvedVersion": "Remote work substantially enhances productivity.",
                    "criteria": {
                        "taskResponse": {"band": 7.8, "note": "Позиция аргументирована."},
                        "coherence": {"band": 9.5, "note": "Логичные переходы."},
                        "lexicalResource": {"band": 7.5, "note": "Точные коллокации."},
                        "grammarAccuracy": {"band": 7.5, "note": "Без сбоев."},
                    },
                }, ensure_ascii=False)
            }
        })
        ai = english_trainer.evaluate_writing("Prompt", "Remote work saves time every day.", mode="writing", post_fn=llm_post)
        self.assertEqual(ai["criteria"]["taskResponse"]["band"], 8.0)
        self.assertEqual(ai["criteria"]["coherence"]["band"], 9.0)
        self.assertEqual(ai["bandEstimate"], 8.0)

        starter_plan = english_trainer.daily_study_plan({})
        self.assertEqual(len(starter_plan["tasks"]), 3)
        self.assertEqual(starter_plan["weakSpotsCount"], 0)

        weak_plan = english_trainer.daily_study_plan({
            "cefrLevel": "B2",
            "targetBand": "8.0",
            "stats": {"turns": 5, "masteredCount": 1},
            "topMistakes": [
                {
                    "wrong": "depends of weather",
                    "right": "depends on weather",
                    "rule": "depend on preposition",
                    "hits": 3,
                    "masteredStreak": 0,
                },
                {
                    "wrong": "I am agree",
                    "right": "I agree",
                    "rule": "agree verb",
                    "hits": 2,
                    "masteredStreak": 3,
                },
            ],
        })
        self.assertEqual(weak_plan["weakSpotsCount"], 1)
        self.assertEqual(weak_plan["tasks"][0]["id"], "plan_weak_spot")
        self.assertEqual(weak_plan["tasks"][0]["topicId"], "articles_prepositions")

        tense_plan = english_trainer.daily_study_plan({
            "topMistakes": [{"wrong": "didn't went", "right": "didn't go", "rule": "Past Simple V1", "hits": 2, "masteredStreak": 0}],
        })
        self.assertEqual(tense_plan["tasks"][0]["topicId"], "tenses_past_perfect")

        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"SAM_DB_PATH": str(Path(tmp) / "db.sqlite")}):
            user_profiles.record_turn(
                user_text="It depends of the city and I would go yesterday",
                corrections=[{"wrong": "depends of", "right": "depends on", "rule": "preposition depend on"}],
            )
            handler = server.TutorHandler.__new__(server.TutorHandler)
            handler._check_origin = Mock()
            handler._json = Mock()
            handler._send = Mock()
            handler.headers = {}
            handler.path = "/api/profile"
            server.TutorHandler._dispatch(handler, False)
            payload = handler._json.call_args.args[0]
            self.assertIn("dailyPlan", payload)
            self.assertEqual(payload["dailyPlan"]["weakSpotsCount"], 1)
            self.assertEqual(payload["dailyPlan"]["tasks"][0]["tab"], "grammar")

        trainer_js = (Path(__file__).resolve().parent.parent / "static" / "english-trainer.js").read_text(encoding="utf-8")
        self.assertIn("eng-criteria-grid", trainer_js)
        self.assertIn("eng-plan-box", trainer_js)

    def test_expanded_ielts_bank_speaking_scorecard_and_profile_sync(self):
        import io
        import os
        import tempfile
        import user_profiles
        from pathlib import Path

        english_trainer.load_curriculum.cache_clear()
        english_trainer._load_bank.cache_clear()
        data = english_trainer.load_curriculum()
        self.assertGreaterEqual(len(data["grammarTopics"]), 6)
        self.assertGreaterEqual(len(data["listeningItems"]), 10)
        self.assertGreaterEqual(len(data["readingPassages"]), 6)
        self.assertGreaterEqual(len(data["writingPrompts"]), 6)
        self.assertGreaterEqual(len(data["speakingCards"]), 8)
        for card in data["speakingCards"]:
            self.assertTrue(card.get("part1"))
            self.assertTrue(card.get("part3"))
        self.assertEqual(
            english_trainer.grade_dictation(
                "l6",
                "Although public buses can be crowded, they remain far cheaper than owning a car.",
            )["accuracy"],
            100,
        )

        # Text-only Speaking session evaluation
        det_speaking = english_trainer.evaluate_speaking_session([
            {"part": "part1", "question": "Where are you from?", "answer": "I am from Almaty, and I work in software."},
            {"part": "part2", "question": "Describe a skill", "answer": "However, learning Python helped me save hours every week because I automated reports cleanly."},
        ])
        self.assertFalse(det_speaking["hasVoiceMetrics"])
        self.assertGreaterEqual(det_speaking["overallBand"], 5.0)
        for key in ("fluencyCoherence", "lexicalResource", "grammarAccuracy", "pronunciation"):
            self.assertIn(key, det_speaking["criteria"])

        # Voice metrics present: measured acoustic pronunciation band must be preserved over LLM overrides
        llm_post = Mock(return_value={
            "message": {
                "content": json.dumps({
                    "scoreLabel": "IELTS Speaking · Band ~7.5",
                    "summary": "Уверенный развёрнутый ответ.",
                    "strengths": ["Чёткая логика PPF"],
                    "corrections": [],
                    "improvedVersion": "Learning automation proved remarkably rewarding over time.",
                    "criteria": {
                        "fluencyCoherence": {"band": 7.5, "note": "Беглый ответ"},
                        "lexicalResource": {"band": 7.5, "note": "Хорошая лексика"},
                        "grammarAccuracy": {"band": 7.5, "note": "Чисто"},
                        "pronunciation": {"band": 9.0, "note": "Завышение модели"},
                    },
                }, ensure_ascii=False)
            }
        })
        voiced = english_trainer.evaluate_speaking_session(
            [{
                "part": "part2",
                "question": "Describe a practical skill",
                "answer": "Although the learning curve felt steep, I stayed consistent and automated repetitive tasks.",
                "pronunciationReport": {"overallScore": 60, "wpm": 132, "pauseCount": 1, "weakWords": [{"word": "curve"}], "tip": "Чётче [ɜː]"},
            }],
            post_fn=llm_post,
        )
        self.assertTrue(voiced["hasVoiceMetrics"])
        # 4.5 + 4.5 * 0.60 = 7.2 -> nearest 0.5 is 7.0
        self.assertEqual(voiced["criteria"]["pronunciation"]["band"], 7.0)
        self.assertIn("curve", voiced["criteria"]["pronunciation"]["note"])

        # HTTP routes: /api/english/speaking-scorecard & /api/english/progress -> closes weak spot in dailyPlan
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"SAM_DB_PATH": str(Path(tmp) / "db.sqlite")}):
            user_profiles.record_turn(
                user_text="Yesterday I didn't went to the gym.",
                corrections=[{"wrong": "didn't went", "right": "didn't go", "rule": "Past Simple V1 after didn't"}],
            )
            handler = server.TutorHandler.__new__(server.TutorHandler)
            handler._check_origin = Mock()
            handler._json = Mock()
            handler._send = Mock()
            handler.headers = {"Host": "127.0.0.1:8765"}

            def call_post(route, obj):
                raw = json.dumps(obj).encode("utf-8")
                handler.path = route
                handler.rfile = io.BytesIO(raw)
                handler.headers = Mock()
                handler.headers.get_content_type = lambda: "application/json"
                handler.headers.get = lambda k, d=None: {"Host": "127.0.0.1:8765"}.get(k, d)
                handler.headers.get_all = lambda k, d=None: [str(len(raw))] if k == "Content-Length" else (d or [])
                server.TutorHandler._dispatch(handler, True)
                return handler._json.call_args.args[0]

            score_res = call_post("/api/english/speaking-scorecard", {
                "turns": [{"part": "part1", "question": "Do you like cities?", "answer": "I enjoy peaceful parks because they help me relax."}],
            })
            self.assertIn("criteria", score_res)

            with self.assertRaises(server.RequestError):
                call_post("/api/english/speaking-scorecard", {"turns": []})

            # Solve 3 grammar questions matching tenses_past_perfect (+ duplicate retry shouldn't double count)
            p1 = call_post("/api/english/progress", {"kind": "grammar", "topicId": "tenses_past_perfect", "itemId": "q0", "passed": True})
            call_post("/api/english/progress", {"kind": "grammar", "topicId": "tenses_past_perfect", "itemId": "q0", "passed": True})
            call_post("/api/english/progress", {"kind": "grammar", "topicId": "tenses_past_perfect", "itemId": "q1", "passed": True})
            p3 = call_post("/api/english/progress", {"kind": "grammar", "topicId": "tenses_past_perfect", "itemId": "q2", "passed": True})
            self.assertEqual(p1["stats"]["grammarSolved"], 1)
            self.assertEqual(p3["stats"]["grammarSolved"], 3)
            self.assertEqual(p3["stats"]["masteredCount"], 1)
            self.assertEqual(p3["dailyPlan"]["weakSpotsCount"], 0)

            p4 = call_post("/api/english/progress", {"kind": "speaking_mock", "topicId": "card_skill", "itemId": "m1", "passed": True, "band": 7.5})
            self.assertEqual(p4["stats"]["mockCompleted"], 1)
            self.assertEqual(p4["stats"]["lastSpeakingBand"], 7.5)

        html = (Path(__file__).resolve().parent.parent / "static" / "lesson.html").read_text(encoding="utf-8")
        self.assertIn("eng-tab-mock", html)
        self.assertIn("eng-panel-mock", html)
        talk_js = (Path(__file__).resolve().parent.parent / "static" / "talk.js").read_text(encoding="utf-8")
        self.assertIn("/api/english/speaking-scorecard", talk_js)


if __name__ == "__main__":
    unittest.main()
