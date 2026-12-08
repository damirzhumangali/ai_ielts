import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

import coach_audio
import coach_pronunciation
import local_voice_clone
import sam_qwen
import server
import user_profiles


def _make_handler(path, payload=None, headers=None, client_ip="127.0.0.1"):
    hdrs = {"Host": "127.0.0.1:8765"}
    if headers:
        hdrs.update(headers)
    handler = Mock(path=path)
    handler.headers = Mock()
    handler.headers.get_all = lambda name, default=None: [hdrs[name]] if name in hdrs else (default or [])
    handler.headers.get = lambda name, default=None: hdrs.get(name, default)
    handler.client_address = (client_ip, 51234)
    handler.server = Mock(server_address=("127.0.0.1", 8765))
    raw = json.dumps(payload).encode("utf-8") if payload is not None else b"{}"
    handler.rfile = io.BytesIO(raw)
    handler.headers.get_content_type = lambda: "application/json"
    handler.headers.get_all = lambda name, default=None: (
        [str(len(raw))] if name == "Content-Length" else ([hdrs[name]] if name in hdrs else (default or []))
    )
    handler._optional_fields = lambda allowed, maximum=8192: server.TutorHandler._optional_fields(handler, allowed, maximum=maximum)
    handler._fields = lambda *names, **kw: server.TutorHandler._fields(handler, *names, **kw)
    handler._body = lambda ct, mx: server.TutorHandler._body(handler, ct, mx)
    handler._send_cors_headers = Mock()
    handler._check_origin = lambda writing: server.TutorHandler._check_origin(handler, writing)
    return handler


class UserProfileStorageTests(unittest.TestCase):
    def test_extracts_facts_tracks_mistakes_and_mastery_streak(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "users.db"
            prof = user_profiles.record_turn(
                "u1",
                "My name is Damir and I am a software developer. I live in Almaty. I am preparing for IELTS 7.5.",
                corrections=[{"wrong": "i go yesterday", "right": "I went yesterday", "rule": "Past Simple"}],
                session_id="chat-1",
                reply_text="Nice to meet you!",
                db_path=db,
            )
            self.assertEqual(prof["name"], "Damir")
            self.assertIn("IELTS 7.5", prof["goal"])
            self.assertTrue(any("developer" in f for f in prof["facts"]))
            self.assertTrue(any("Almaty" in f for f in prof["facts"]))
            self.assertEqual(prof["stats"]["turns"], 1)
            self.assertEqual(prof["stats"]["mistakesCaught"], 1)
            self.assertEqual(prof["topMistakes"][0]["hits"], 1)
            self.assertEqual(prof["topMistakes"][0]["masteredStreak"], 0)

            for _ in range(3):
                prof = user_profiles.record_turn(
                    "u1",
                    "I went to the office early and finished the release cleanly.",
                    corrections=(),
                    db_path=db,
                )
            self.assertEqual(prof["stats"]["masteredCount"], 1)
            self.assertGreaterEqual(prof["topMistakes"][0]["masteredStreak"], 3)

            rule_key = prof["topMistakes"][0]["ruleKey"]
            after_forget = user_profiles.forget_memory("u1", rule_key=rule_key, fact=prof["facts"][0], db_path=db)
            self.assertEqual(after_forget["topMistakes"], [])

    def test_build_prompt_context_empty_vs_populated(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "users.db"
            self.assertEqual(user_profiles.build_prompt_context("fresh", language="en", db_path=db), "")
            user_profiles.update_profile("fresh", name="Aida", cefr_level="B2", target_band="8.0",
                                         goal="Pass IELTS Academic", db_path=db)
            user_profiles.record_turn(
                "fresh",
                "I live in Astana.",
                corrections=[{"wrong": "She go", "right": "She goes", "rule": "3rd person singular"}],
                db_path=db,
            )
            ctx_en = user_profiles.build_prompt_context("fresh", language="en", db_path=db)
            ctx_ru = user_profiles.build_prompt_context("fresh", language="ru", db_path=db)
            self.assertIn("Aida", ctx_en)
            self.assertIn("B2", ctx_en)
            self.assertIn("She go -> She goes", ctx_en)
            self.assertFalse(any("а" <= c.lower() <= "я" or c in "ёЁ" for c in ctx_en))
            self.assertIn("Профиль ученика", ctx_ru)
            self.assertIn("Aida", ctx_ru)

    def test_session_tokens_and_google_linking(self):
        tok = user_profiles.issue_session_token("google_abc")
        self.assertEqual(user_profiles.verify_session_token(tok), "google_abc")
        self.assertIsNone(user_profiles.verify_session_token(tok + "tamper"))
        self.assertIsNone(user_profiles.verify_session_token("broken"))
        with self.assertRaises(RuntimeError), patch.dict(os.environ, {"SAM_GOOGLE_CLIENT_ID": ""}):
            user_profiles.verify_google_id_token("dummy.jwt.token")

        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "users.db"
            p1, t1 = user_profiles.link_google_user("sub-42", email="damir@example.com", name="Damir", db_path=db)
            p2, t2 = user_profiles.link_google_user("sub-42", email="damir@example.com", name="Damir S.", db_path=db)
            self.assertEqual(p1["userId"], p2["userId"])
            self.assertEqual(p2["name"], "Damir S.")
            self.assertEqual(user_profiles.verify_session_token(t1), p1["userId"])
            self.assertEqual(user_profiles.verify_session_token(t2), p1["userId"])


class SamQwenUserContextTests(unittest.TestCase):
    def test_messages_and_generate_inject_user_context_cleanly(self):
        msgs_plain = sam_qwen._messages("Hello Sam!", "en", "standard", [], "", "", "english_tutor")
        self.assertNotIn("Learner name:", msgs_plain[0]["content"])

        ctx = "Learner level: CEFR B2 (target IELTS 7.5). Learner name: Damir."
        msgs = sam_qwen._messages("Hello Sam!", "en", "standard", [], "", "", "english_tutor", user_context=ctx)
        self.assertIn("Damir", msgs[0]["content"])
        msgs_ru = sam_qwen._messages("Объясни мне времена", "ru", "standard", [], "", "", "assistant", user_context=ctx)
        self.assertIn("Damir", msgs_ru[0]["content"])

        with patch.object(sam_qwen, "_post", return_value={"message": {"role": "assistant", "content": "Hi Damir! Tell me about work."}}) as post:
            out = sam_qwen.generate("Hello Sam", language="en", style="standard", task="english_tutor", user_context=ctx)
            self.assertIn("Damir", out)
            sent_messages = post.call_args.args[0]
            self.assertIn("CEFR B2", sent_messages[0]["content"])


class AcousticPronunciationTests(unittest.TestCase):
    def test_assess_utterance_flags_weak_words_and_computes_wpm(self):
        labels = list(coach_pronunciation.word_dictation._acoustic_model()["labels"])
        ids = {p: i for i, p in enumerate(labels)}
        words = ("i", "think", "weather")
        # Build clean acoustic frames matching "i think weather", then corrupt "think" ('th' -> 's').
        seq = ["ay", "th", "ih", "ng", "k", "w", "eh", "dh", "er"]
        frames = np.full((len(seq) * 6, len(labels)), -6.0, dtype=np.float32)
        for i, phone in enumerate(seq):
            p = "s" if phone == "th" else phone
            frames[i * 6:(i + 1) * 6, ids[p]] = -0.05
        report = coach_pronunciation.assess_utterance(np.zeros(24000, dtype=np.float32), "I think weather", frames=frames)
        self.assertIsNotNone(report)
        self.assertIn("overallScore", report)
        self.assertIn("wpm", report)
        self.assertIn("drill", report)
        weak = [w["word"].lower() for w in report["weakWords"]]
        self.assertIn("think", weak)
        think_item = next(w for w in report["weakWords"] if w["word"].lower() == "think")
        self.assertEqual(think_item["phonemeHint"], "th / θ-ð")
        self.assertEqual(think_item["issueType"], "th")

    def test_whisper_word_confidence_ending_and_drill_evaluation(self):
        import local_whisper
        raw = {
            "language": "en",
            "segments": [{
                "text": "I worked on my report.",
                "avg_logprob": -0.25,
                "no_speech_prob": 0.02,
                "words": [
                    {"word": " I", "start": 0.0, "end": 0.1, "probability": 0.99},
                    {"word": " work", "start": 0.1, "end": 0.3, "probability": 0.96},
                    {"word": "ed", "start": 0.3, "end": 0.4, "probability": 0.35},
                    {"word": " on", "start": 0.4, "end": 0.5, "probability": 0.97},
                    {"word": " my", "start": 0.5, "end": 0.6, "probability": 0.98},
                    {"word": " report.", "start": 0.6, "end": 1.0, "probability": 0.42},
                ],
            }],
        }
        reading = local_whisper._reading(raw)
        self.assertEqual(len(reading["wordScores"]), 5)
        worked_score = next(w for w in reading["wordScores"] if w["word"] == "worked")
        self.assertEqual(worked_score["confidence"], 0.35)

        labels = list(coach_pronunciation.word_dictation._acoustic_model()["labels"])
        ids = {p: i for i, p in enumerate(labels)}
        # Align "worked" with weak final 't', and "report" with degraded 'r'.
        seq = ["ay", "w", "er", "k", "t", "aa", "n", "m", "ay", "r", "ih", "p", "ao", "r", "t"]
        frames = np.full((len(seq) * 6, len(labels)), -6.0, dtype=np.float32)
        for i, phone in enumerate(seq):
            p = "pau" if (phone == "t" and i == 4) else ("l" if phone == "r" else phone)
            frames[i * 6:(i + 1) * 6, ids[p]] = -0.05
        report = coach_pronunciation.assess_utterance(
            np.zeros(24000, dtype=np.float32),
            "I worked on my report",
            frames=frames,
            whisper_words=reading["wordScores"],
        )
        self.assertIsNotNone(report)
        weak_map = {w["word"].lower(): w for w in report["weakWords"]}
        self.assertIn("worked", weak_map)
        self.assertEqual(weak_map["worked"]["issueType"], "ending")
        self.assertIn("report", weak_map)
        self.assertEqual(weak_map["report"]["issueType"], "r")
        self.assertIsNotNone(report.get("drill"))
        self.assertTrue(len(report["drill"]["drillPhrase"].split()) >= 3)

    def test_pronunciation_prompt_context_and_drill_endpoint(self):
        ctx = server._format_pronunciation_context({
            "weakWords": [{"word": "weather", "score": 60, "phonemeHint": "w / v"}],
            "drill": {"drillPhrase": "Very warm weather every week."},
        }, "en")
        self.assertIn("weather", ctx)
        self.assertIn("Very warm weather every week.", ctx)

        wav = coach_audio.wave_bytes(np.ones(16000, dtype=np.float32) * 0.05)
        fake_report = {"overallScore": 89, "wpm": 140, "words": [{"word": "weather", "score": 89}], "weakWords": [], "tip": "OK"}
        handler = _make_handler("/api/coach/pronunciation/drill?target=" + "Very%20warm%20weather%20every%20week.")
        handler._body = lambda ct, mx: wav
        with patch.object(server.coach_audio, "assess_drill", return_value={"target": "Very warm weather every week.", "recognizedText": "Very warm weather every week.", "pronunciationReport": fake_report}) as drill_fn:
            server.TutorHandler._dispatch(handler, True)
            drill_fn.assert_called_once()
            self.assertEqual(handler._json.call_args.args[0]["pronunciationReport"]["overallScore"], 89)

    def test_assess_utterance_ignores_russian_and_synthetic_sine(self):
        self.assertIsNone(coach_pronunciation.assess_utterance(np.zeros(24000, dtype=np.float32), "Привет как дела"))
        t = np.arange(32000) / 16000
        sine = (.05 * np.sin(2 * np.pi * 210 * t) + .03 * np.sin(2 * np.pi * 510 * t)).astype("f")
        self.assertIsNone(coach_pronunciation.assess_utterance(sine, "I think today is nice"))

    def test_listen_attaches_pronunciation_report_when_available(self):
        t = np.arange(32000) / 16000
        wav = coach_audio.wave_bytes((.05 * np.sin(2 * np.pi * 220 * t)).astype("f"))
        fake_report = {"overallScore": 84, "wpm": 135, "weakWords": [], "tip": "OK"}
        with patch.object(coach_audio, "_whisper_reading", return_value={"text": "I think today", "firstPass": True, "confidence": .95, "heardLanguage": "en"}), \
             patch.object(coach_audio.coach_pronunciation, "assess_utterance", return_value=fake_report):
            res = coach_audio.listen(wav, "en", None, recognizer=Mock())
            self.assertEqual(res["pronunciationReport"], fake_report)


class ServerProfileAndApiTests(unittest.TestCase):
    def test_profile_and_coach_persistence_endpoints(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"SAM_DB_PATH": str(Path(tmp) / "db.sqlite")}):
            h_post = _make_handler("/api/profile", {"name": "Damir", "cefrLevel": "B2", "targetBand": "7.5", "goal": "Fluency"})
            server.TutorHandler._dispatch(h_post, True)
            prof = h_post._json.call_args.args[0]
            self.assertEqual(prof["name"], "Damir")
            self.assertEqual(prof["cefrLevel"], "B2")

            h_get = _make_handler("/api/profile")
            server.TutorHandler._dispatch(h_get, False)
            self.assertEqual(h_get._json.call_args.args[0]["targetBand"], "7.5")

            seen_contexts = []

            def fake_model(text, **kwargs):
                seen_contexts.append(kwargs.get("user_context", ""))
                return "Hey Damir! Nice try — say 'went' instead of 'go' for yesterday. What happened next?"

            state = server.ielts_practice.start("en")[1]
            with patch.object(server.sam_qwen, "generate", side_effect=fake_model), \
                 patch.object(server.sam_qwen, "proofread_english", return_value=[{"wrong": "go yesterday", "right": "went yesterday", "rule": "Past Simple"}]):
                reply = server.coach_turn(
                    "I go yesterday and I work as a developer",
                    None,
                    state,
                    "en",
                    chat_mode="tutor",
                    dialogue_model=server.sam_qwen.generate,
                    session_id="chat-test",
                    pronunciation={"overallScore": 81, "wpm": 130},
                )
            self.assertIn("Damir", seen_contexts[0])
            self.assertEqual(reply["profileSummary"]["name"], "Damir")
            stored = user_profiles.get_profile()
            self.assertTrue(any("developer" in f for f in stored["facts"]))
            self.assertEqual(stored["topMistakes"][0]["rule"], "Past Simple")

    def test_opt_in_api_token_cors_and_rate_limit(self):
        with patch.dict(os.environ, {
            "SAM_API_TOKENS": "secret-app-token",
            "SAM_ALLOWED_ORIGINS": "https://app.example.com",
        }):
            unauth = _make_handler("/api/profile", headers={"Host": "api.example.com", "Origin": "https://app.example.com"})
            with self.assertRaises(server.RequestError) as ctx:
                server.TutorHandler._dispatch(unauth, False)
            self.assertEqual(ctx.exception.status, 401)

            bad_origin = _make_handler("/api/profile", headers={
                "Host": "api.example.com",
                "Origin": "https://evil.site",
                "Authorization": "Bearer secret-app-token",
            })
            with self.assertRaises(server.RequestError) as ctx:
                server.TutorHandler._dispatch(bad_origin, True)
            self.assertEqual(ctx.exception.status, 403)

            with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"SAM_DB_PATH": str(Path(tmp) / "db.sqlite")}):
                ok = _make_handler("/api/profile", headers={
                    "Host": "api.example.com",
                    "Origin": "https://app.example.com",
                    "Authorization": "Bearer secret-app-token",
                    "X-Sam-User": "mobile_user_1",
                })
                server.TutorHandler._dispatch(ok, False)
                self.assertEqual(ok._json.call_args.args[0]["userId"], "mobile_user_1")

        server._RATE_BUCKETS.clear()
        with tempfile.TemporaryDirectory() as tmp, \
             patch.dict(os.environ, {"SAM_RATE_LIMIT_RPM": "2", "SAM_DB_PATH": str(Path(tmp) / "rl.sqlite")}), \
             patch.object(server.TutorHandler, "_json"):
            for i in range(2):
                h = _make_handler("/api/profile", {"name": f"U{i}"}, client_ip="10.0.0.9")
                server.TutorHandler._dispatch(h, True)
            h3 = _make_handler("/api/profile", {"name": "U3"}, client_ip="10.0.0.9")
            with self.assertRaises(server.RequestError) as ctx:
                server.TutorHandler._dispatch(h3, True)
            self.assertEqual(ctx.exception.status, 429)


class VoiceScalingAndCacheTests(unittest.TestCase):
    def test_workers_bounds_and_disk_cache_reuse(self):
        with patch.dict(os.environ, {"SAM_TTS_WORKERS": "8"}):
            self.assertEqual(local_voice_clone._tts_workers(), 4)
        with patch.dict(os.environ, {"SAM_TTS_WORKERS": "2"}):
            self.assertEqual(local_voice_clone._tts_workers(), 2)

        with tempfile.TemporaryDirectory() as tmp, \
             patch.dict(os.environ, {"SAM_VOICE_CACHE_DIR": tmp, "SAM_VOICE_CACHE": "1"}), \
             patch.object(local_voice_clone, "_pool") as pool:
            pool.return_value.submit.return_value.result.return_value = b"RIFF" + b"0" * 60
            first = local_voice_clone._render_in_worker("Hello world test cache.")
            second = local_voice_clone._render_in_worker("Hello world test cache.")
            self.assertEqual(first, second)
            self.assertEqual(pool.return_value.submit.call_count, 1)

    def test_kokoro_routes_english_while_keeping_russian_on_f5(self):
        import coach_language
        self.assertEqual(coach_language.turn_language("Дай мне пример Present Perfect", "en"), "ru")
        with patch.object(sam_qwen, "_post", side_effect=AssertionError("proofread_english should skip Russian grammar query")):
            self.assertEqual(sam_qwen.proofread_english("Объясни разницу Present Perfect и Past Simple"), [])

        msgs_ru = sam_qwen._messages(
            "Объясни мне разницу Present Perfect и Past Simple",
            "ru",
            "edgy",
            [{"role": "assistant", "text": "Sounds great!"}],
            "",
            "",
            "english_tutor",
        )
        self.assertIn("ОТВЕЧАЙ СТРОГО НА РУССКОМ", msgs_ru[0]["content"])
        self.assertNotIn("Fucking hell", msgs_ru[0]["content"])

        msgs_pref = sam_qwen._messages(
            "Говори со мной по-русски",
            "ru",
            "edgy",
            [{"role": "assistant", "text": "Let us practice English!"}],
            "",
            "",
            "english_tutor",
        )
        self.assertIn("Всегда отвечай по-русски", msgs_pref[0]["content"])

        tone_pcm = (np.sin(2 * np.pi * 150.0 * np.arange(12000) / 24000) * 0.25).astype(np.float32)
        polished = local_voice_clone._polish_kokoro_english(tone_pcm, 24000, "encouraging")
        self.assertTrue(np.isfinite(polished).all())
        self.assertLessEqual(float(np.max(np.abs(polished))), 0.89)

        with patch.object(local_voice_clone, "_kokoro_enabled", return_value=True), \
             patch.object(local_voice_clone, "_kokoro_english_pcm", return_value=b"\x01\x00" * 100) as kokoro_fn, \
             patch.object(local_voice_clone, "_render_chunk", return_value=b"\x02\x00" * 100) as f5_fn:
            wav_en = local_voice_clone._render_spoken("Hello there, how are you?", tone="encouraging")
            kokoro_fn.assert_called_once()
            f5_fn.assert_not_called()
            self.assertTrue(wav_en.startswith(b"RIFF"))

            kokoro_fn.reset_mock()
            wav_ru = local_voice_clone._render_spoken("Привет, всё отлично!", tone="encouraging")
            kokoro_fn.assert_not_called()
            f5_fn.assert_called_once()
            self.assertTrue(wav_ru.startswith(b"RIFF"))

            kokoro_fn.reset_mock()
            f5_fn.reset_mock()
            wav_mix = local_voice_clone._render_spoken(
                "Скажи так: «I'm really excited about it» и попробуй повторить.",
                tone="neutral",
            )
            self.assertEqual(kokoro_fn.call_count, 1)
            self.assertEqual(f5_fn.call_count, 2)
            self.assertIn("I'm really excited about it", kokoro_fn.call_args.args[0])
            self.assertTrue(wav_mix.startswith(b"RIFF"))

            kokoro_fn.reset_mock()
            f5_fn.reset_mock()
            local_voice_clone._render_spoken("Я пишу на Python каждый день.", tone="neutral")
            kokoro_fn.assert_not_called()
            f5_fn.assert_called_once()


class BilingualAutoDetectionTests(unittest.TestCase):
    def test_turn_language_and_start_coach_bilingual_defaults(self):
        import coach_language

        self.assertEqual(coach_language.turn_language("у меня ошибка TypeError cannot read property of null", "en"), "ru")
        self.assertEqual(coach_language.turn_language("почему he don't work?", "en"), "ru")
        self.assertEqual(coach_language.turn_language("How do I say «я вырос в Алматы»?", "ru"), "en")
        self.assertEqual(coach_language.turn_language("давай говорить на английском", "ru"), "en")
        self.assertEqual(coach_language.turn_language("switch to russian please", "en"), "ru")
        self.assertEqual(coach_language.turn_language("I went to work early today.", "ru"), "en")

        ru_start = server.start_coach("ru", chat_mode="tutor")
        self.assertEqual(ru_start["language"], "ru")
        self.assertNotIn("Let's start", ru_start["text"])
        self.assertIn("Сэм", ru_start["text"])

        en_start = server.start_coach("en", chat_mode="tutor")
        self.assertIn("Let's start", en_start["text"])

    def test_stream_russian_drift_guard_and_edgy_no_duplicate_roast(self):
        seen_calls = []

        def fake_drift_then_ru(messages, **kwargs):
            seen_calls.append(messages)
            if len(seen_calls) == 1:
                yield {
                    "message": {
                        "content": (
                            "Oh, that happens because you are trying to read a property on an undefined "
                            "object in JavaScript right there."
                        )
                    },
                    "done": True,
                    "done_reason": "stop",
                }
            else:
                yield {
                    "message": {"content": "Эта ошибка возникает, когда обращаешься к свойству у undefined или null."},
                    "done": True,
                    "done_reason": "stop",
                }

        with patch.object(sam_qwen, "_stream_post", side_effect=fake_drift_then_ru):
            events = list(sam_qwen.generate_stream(
                "у меня ошибка TypeError cannot read property",
                language="ru",
                style="standard",
                history=[{"role": "assistant", "text": "Sure! Tell me more in English."}],
                task="english_tutor",
            ))

        self.assertEqual(len(seen_calls), 2)
        self.assertEqual(len(seen_calls[1]), 2)
        streamed_deltas = "".join(payload for ev, payload in events if ev == "delta")
        self.assertNotIn("Oh, that happens", streamed_deltas)
        self.assertIn("Ошибка".lower() if "ошибка" in streamed_deltas.lower() else "свойству", streamed_deltas.lower())

        # Mixed Russian grammar question + edgy mode must explain strictly in Russian without an English roast opener.
        edgy_msgs = sam_qwen._messages("почему he don't work", "ru", "edgy", [], "", "", "english_tutor", mistakes=["❌ he don't → ✅ he doesn't — нужен doesn't"])
        self.assertIn("ОТВЕЧАЙ СТРОГО НА РУССКОМ", edgy_msgs[0]["content"])

        # Pure English bad sentence with LLM echoing a roast prefix must not emit double roast.
        def fake_echo_stream(messages, **kwargs):
            yield {
                "message": {"content": "Fucking hell, what is this?! ❌ he don't → ✅ he doesn't. Fix the verb form."},
                "done": True,
                "done_reason": "stop",
            }

        with patch.object(sam_qwen, "_stream_post", side_effect=fake_echo_stream), \
             patch.object(sam_qwen, "tutor_roast", return_value="Holy shit, even a broken translator wouldn't drop that mess!"):
            edgy_events = list(sam_qwen.generate_stream(
                "he don't work",
                language="en",
                style="edgy",
                task="english_tutor",
            ))
        done_text = [payload["text"] for ev, payload in edgy_events if ev == "done"][-1]
        self.assertNotIn("Fucking hell, what is this", done_text)
        self.assertIn("he doesn't", done_text)

    def test_latency_optimizations_and_blended_bilingual_voice_preserve_native_english(self):
        import reasoning_engine

        # Prose questions containing "async", "await", "for", "class" must NOT block on hidden thinking passes.
        self.assertFalse(reasoning_engine.needs_deep_thinking("Привет, объясни кратко как работает async await"))
        self.assertFalse(reasoning_engine.needs_deep_thinking("I had to wait for my class while coding"))

        import neural_tts
        import sys
        from types import SimpleNamespace

        # Production server stays enabled even after torch/scipy transitively import unittest.
        self.assertTrue(neural_tts.is_test_runner())
        fake_prod_main = SimpleNamespace(__package__=None, __file__=str(local_voice_clone.ROOT / "server.py"))
        with patch.dict(sys.modules, {"__main__": fake_prod_main}), \
             patch.object(sys, "argv", ["server.py"]), \
             patch.dict(os.environ, {"SAM_ENGLISH_TTS": "auto", "SAM_ENGLISH_VOICE": ""}), \
             patch.object(local_voice_clone, "MODEL_V4", Path(__file__)), \
             patch.object(local_voice_clone, "_english_f5_available", return_value=True), \
             patch.object(local_voice_clone, "_pocket_tts_available", return_value=True):
            self.assertFalse(neural_tts.is_test_runner())
            self.assertTrue(local_voice_clone._kokoro_enabled())
            for preset in ("nurlan", "video2"):
                self.assertEqual(local_voice_clone._english_backend_and_voice(preset)[0], "f5_en")
                with patch.object(local_voice_clone, "_render_english_f5_chunk", return_value=b"same speaker") as render:
                    self.assertEqual(local_voice_clone._kokoro_english_pcm("Seriously, Sam?", tone="playful", preset=preset), b"same speaker")
                    render.assert_called_once_with("Seriously, Sam?", 10, "playful", preset)
            self.assertTrue(server._profile_persistence_enabled())
            self.assertTrue(sam_qwen._can_call_live_post(None))

        with patch.dict(sys.modules, {"__main__": fake_prod_main}), \
             patch.object(sys, "argv", ["server.py"]), \
             patch.object(local_voice_clone, "_english_f5_available", return_value=False), \
             patch.object(local_voice_clone, "_pocket_tts_available", return_value=True):
            self.assertEqual(local_voice_clone._english_backend_and_voice("nurlan"), ("f5", ""))

        # English F5 (F5TTS_v1_Base) uses Sam's English reference while keeping Russian F5 untouched.
        ref_path, ref_txt, _ = local_voice_clone._english_f5_reference("nurlan")
        self.assertEqual(ref_path, local_voice_clone.REF_AUDIO)
        self.assertTrue(bool(ref_txt))
        with patch.dict(os.environ, {"SAM_ENGLISH_TTS": "f5_en"}, clear=False), \
             patch.object(local_voice_clone, "_english_f5_available", return_value=True), \
             patch.object(local_voice_clone, "_render_english_f5_chunk", return_value=b"\x03\x00" * 120) as f5_en_chunk:
            self.assertEqual(local_voice_clone._english_backend_and_voice("nurlan")[0], "f5_en")
            pcm_en = local_voice_clone._kokoro_english_pcm("Honestly, your English sounds clean.", tone="neutral")
            f5_en_chunk.assert_called_once()
            self.assertEqual(pcm_en, b"\x03\x00" * 120)

            # A failed English model must not silently switch to another speaker.
            with patch.object(local_voice_clone, "_f5_english_pcm", side_effect=RuntimeError("model failed")), \
                 patch.object(local_voice_clone, "_render_ru_chunks", return_value=b"same voice") as fallback, \
                 patch.object(local_voice_clone, "_pocket_english_pcm") as pocket:
                self.assertEqual(local_voice_clone._kokoro_english_pcm("Hello there."), b"same voice")
                fallback.assert_called_once()
                pocket.assert_not_called()

        # English backend prefers Pocket-TTS human voices (bill_boerst/paul) and falls back cleanly to unblended Kokoro.
        self.assertEqual(local_voice_clone._POCKET_ENGLISH_VOICES, {"nurlan": "bill_boerst", "video2": "paul"})
        self.assertEqual(local_voice_clone._KOKORO_ENGLISH_VOICES, {"nurlan": "am_adam", "video2": "am_michael"})
        with patch.dict(os.environ, {"SAM_ENGLISH_TTS": "pocket"}, clear=False), \
             patch.object(local_voice_clone, "_pocket_tts_available", return_value=True):
            self.assertEqual(local_voice_clone._english_backend_and_voice("nurlan"), ("pocket", "bill_boerst"))
            self.assertEqual(local_voice_clone._english_backend_and_voice("video2"), ("pocket", "paul"))
            fake_tensor = Mock()
            fake_tensor.detach.return_value.cpu.return_value.numpy.return_value = np.sin(
                2 * np.pi * 120.0 * np.arange(12000) / 24000
            ).astype(np.float32) * 0.05
            fake_pocket = Mock()
            fake_pocket.sample_rate = 24000
            fake_pocket.generate_audio.return_value = fake_tensor
            with patch.object(local_voice_clone, "_load_pocket_tts", return_value=fake_pocket), \
                 patch.object(local_voice_clone, "_pocket_voice_state", return_value={"state": True}) as state_fn:
                pcm_bytes = local_voice_clone._kokoro_english_pcm("Wait, honestly that makes total sense.", tone="neutral")
                state_fn.assert_called_once_with("bill_boerst")
                fake_pocket.generate_audio.assert_called_once()
                self.assertGreater(len(pcm_bytes), 24000)
                pcm_i16 = np.frombuffer(pcm_bytes, "<i2")
                self.assertLessEqual(int(np.max(np.abs(pcm_i16))), 29000)

        with patch.dict(os.environ, {"SAM_ENGLISH_TTS": "auto"}, clear=False), \
             patch.object(local_voice_clone, "_pocket_tts_available", return_value=False), \
             patch.object(local_voice_clone, "_kokoro_available", return_value=True):
            self.assertIn(local_voice_clone._english_backend_and_voice("nurlan")[0], ("f5_en", "f5", "kokoro"))

        with patch.dict(os.environ, {"SAM_ENGLISH_TTS": "kokoro"}, clear=False), \
             patch.object(local_voice_clone, "_kokoro_available", return_value=True):
            self.assertEqual(local_voice_clone._english_backend_and_voice("nurlan"), ("kokoro", "am_adam"))
            self.assertEqual(local_voice_clone._english_backend_and_voice("video2"), ("kokoro", "am_michael"))

        # Blended Kokoro voice expression support remains intact when overridden via env.
        fake_kokoro = Mock()
        fake_kokoro.get_voice_style.side_effect = lambda name: np.full((2, 1, 4), 1.0 if name == "am_fenrir" else 5.0, dtype=np.float32)
        local_voice_clone._resolve_kokoro_voice.cache_clear()
        with patch.object(local_voice_clone, "_load_kokoro", return_value=fake_kokoro):
            vec = local_voice_clone._resolve_kokoro_voice("0.75*am_fenrir+0.25*am_liam")
            self.assertEqual(vec.shape, (2, 1, 4))
            self.assertAlmostEqual(float(vec[0, 0, 0]), 2.0, places=5)
        local_voice_clone._resolve_kokoro_voice.cache_clear()

        # synthesize() with Kokoro enabled must NOT transliterate mixed English spans to Cyrillic before routing!
        class _DirectPool:
            def submit(self, fn, *a, **kw):
                fut = Mock()
                fut.result.return_value = fn(*a, **kw)
                return fut

        with patch.dict(os.environ, {"SAM_ENGLISH_TTS": "pocket"}, clear=False), \
             patch.object(local_voice_clone, "_pocket_tts_available", return_value=True), \
             patch.object(local_voice_clone, "_kokoro_enabled", return_value=True), \
             patch.object(local_voice_clone, "_disk_cache_enabled", return_value=False), \
             patch.object(local_voice_clone, "_pool", return_value=_DirectPool()) as f5_pool, \
             patch.object(local_voice_clone, "_kokoro_pool", return_value=_DirectPool()) as kokoro_pool, \
             patch.object(local_voice_clone, "_kokoro_english_pcm", return_value=b"\x01\x00" * 100) as kokoro_fn, \
             patch.object(local_voice_clone, "_render_chunk", return_value=b"\x02\x00" * 100) as f5_fn:
            wav_mixed = local_voice_clone.synthesize("Скажи так: «I'm really excited about it» и попробуй повторить.")
            self.assertTrue(wav_mixed.startswith(b"RIFF"))
            kokoro_fn.assert_called_once()
            self.assertIn("I'm really excited about it", kokoro_fn.call_args.args[0])
            self.assertEqual(f5_fn.call_count, 2)

            kokoro_fn.reset_mock()
            f5_fn.reset_mock()
            wav_en = local_voice_clone.synthesize("ChatGPT grew up fast in English.")
            self.assertTrue(wav_en.startswith(b"RIFF"))
            kokoro_pool.assert_called()
            kokoro_fn.assert_called_once()
            f5_fn.assert_not_called()
            self.assertIn("grew up", kokoro_fn.call_args.args[0])

            # With F5 English enabled, synthesis shares the GPU/F5 worker process pool cleanly.
            with patch.dict(os.environ, {"SAM_ENGLISH_TTS": "f5_en"}, clear=False), \
                 patch.object(local_voice_clone, "_english_f5_available", return_value=True):
                kokoro_fn.reset_mock()
                f5_pool.reset_mock()
                kokoro_pool.reset_mock()
                wav_f5_en = local_voice_clone.synthesize("Keep your voice steady and natural.")
                self.assertTrue(wav_f5_en.startswith(b"RIFF"))
                f5_pool.assert_called()
                kokoro_pool.assert_not_called()
                kokoro_fn.assert_called_once()
                f5_fn.assert_not_called()

    def test_russian_edgy_mode_jokes_profanity_and_anti_preachy_guard(self):
        self.assertFalse(sam_qwen._needs_structured_answer("Блядь, почему ты не материшься?"))
        self.assertIn("отсоси у тракториста", sam_qwen.generate("скажи 300", language="ru", style="edgy", task="english_tutor").lower())

        events_300 = list(server.coach_stream_events(
            "скажи 300",
            None,
            server.ielts_practice.start("ru")[1],
            "ru",
            coach_style="edgy",
            chat_mode="tutor",
        ))
        self.assertIn("отсоси у тракториста", dict(events_300)["done"]["text"].lower())

        def fake_preachy_stream(messages, **kwargs):
            yield {
                "message": {
                    "content": (
                        '{"tone": "neutral", "reply": "Я запрограммирован на вежливое общение. '
                        'Использование ненормативной лексики неприемлемо. Поищи другого помощника."}'
                    )
                },
                "done": True,
                "done_reason": "stop",
            }

        with patch.object(sam_qwen, "_stream_post", side_effect=fake_preachy_stream):
            ev = list(sam_qwen.generate_stream(
                "Блядь, почему ты не материшься?",
                language="ru",
                style="edgy",
                task="english_tutor",
            ))
        done = [payload for kind, payload in ev if kind == "done"][-1]
        self.assertEqual(done["tone"], "angry")
        self.assertNotIn("запрограммирован на вежливое", done["text"].lower())
        self.assertTrue(sam_qwen.has_profanity(done["text"]))

        # ALL-CAPS Russian screaming is normalized to normal case in both streaming deltas and F5 speech.
        self.assertEqual(
            local_voice_clone._normalize_russian_f5_case("ПОЧЕМУ ТЫ СИЕ ПИТАЕШЬ?! БЛЯДЬ! Я НЕ ИИ!"),
            "Почему ты сие питаешь?! Блядь! Я не ИИ!",
        )
        self.assertEqual(
            local_voice_clone._normalize_russian_f5_case("Что такое МГУ и ИИ?"),
            "Что такое МГУ и ИИ?",
        )

        def fake_caps_stream(messages, **kwargs):
            for part in ('{"tone": "angry", "reply": "', "ПО", "ЧЕМУ ", "ТЫ ", "ОРЁШЬ?! ", "БЛЯДЬ!\"}"):
                yield {"message": {"content": part}, "done": False}
            yield {"message": {"content": ""}, "done": True, "done_reason": "stop"}

        with patch.object(sam_qwen, "_stream_post", side_effect=fake_caps_stream):
            caps_ev = list(sam_qwen.generate_stream(
                "Блядь, почему ты не материшься?",
                language="ru",
                style="edgy",
                task="english_tutor",
            ))
        caps_deltas = "".join(p for k, p in caps_ev if k == "delta")
        caps_done = [p for k, p in caps_ev if k == "done"][-1]
        self.assertNotIn("ПОЧЕМУ", caps_deltas)
        self.assertNotIn("БЛЯДЬ", caps_deltas)
        self.assertEqual(caps_done["text"], "Почему ты орёшь?! Блядь!")

    def test_thinking_phase_always_uses_thinking_emotion_instead_of_stale_angry_tone(self):
        root = Path(__file__).resolve().parent.parent
        talk_js = (root / "static" / "talk.js").read_text(encoding="utf-8")
        app_js = (root / "static" / "app.js").read_text(encoding="utf-8")
        self.assertIn('phase("thinking", "neutral"', talk_js)
        self.assertNotIn('phase("thinking", undefined', talk_js)
        self.assertNotIn('phase("thinking", payload)', talk_js)
        self.assertNotIn('TalkPane.phase("thinking");', app_js)
        self.assertIn('TalkPane.phase("thinking", "neutral")', app_js)

    def test_pronunciation_bank_drill_mastery_slow_rate_and_lookup_api(self):
        import english_trainer
        import pronunciation as _pron
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"SAM_DB_PATH": str(Path(tmp) / "db.sqlite")}):
            user_profiles.record_turn(
                "local_default",
                user_text="I think weather changes quickly.",
                pronunciation={
                    "overallScore": 62,
                    "weakWords": [{"word": "think", "score": 55, "ipa": "/θɪŋk/", "ruGuide": "θИНК", "issueType": "th"}],
                },
            )
            prof = user_profiles.get_profile("local_default")
            self.assertEqual(prof["weakSounds"][0]["word"], "think")
            self.assertEqual(prof["weakSounds"][0]["masteredStreak"], 0)
            plan = english_trainer.daily_study_plan(prof)
            self.assertTrue(any(t["id"] == "plan_pronunciation" for t in plan["tasks"]))

            # Practice drill with >= 82% score twice marks the word mastered in weakSounds.
            wav = coach_audio.wave_bytes(np.ones(16000, dtype=np.float32) * 0.05)
            h1 = _make_handler("/api/coach/pronunciation/drill?target=think")
            h1._body = lambda ct, mx: wav
            with patch.object(server.coach_audio, "assess_drill", return_value={
                "target": "think", "recognizedText": "think",
                "pronunciationReport": {"overallScore": 88, "words": [{"word": "think", "score": 88}], "weakWords": []},
            }):
                server.TutorHandler._dispatch(h1, True)
                server.TutorHandler._dispatch(h1, True)
            res = h1._json.call_args.args[0]
            self.assertGreaterEqual(res["weakSounds"][0]["masteredStreak"], 2)
            self.assertEqual(english_trainer.daily_study_plan(user_profiles.get_profile("local_default"))["weakSoundsCount"], 0)

            # /api/english/pronounce endpoint returns articulation card.
            h_pron = _make_handler("/api/english/pronounce?word=environment")
            server.TutorHandler._dispatch(h_pron, False)
            card = h_pron._json.call_args.args[0]
            self.assertEqual(card["word"], "environment")
            self.assertEqual(card, _pron.articulation_card("environment"))

            # /api/coach/voice supports rate=0.72 slow articulation playback.
            h_voice = _make_handler("/api/coach/voice?rate=0.72", {"text": "think", "tone": "encouraging"})
            with patch.object(local_voice_clone, "synthesize", return_value=b"wav"), \
                 patch.object(local_voice_clone, "has_reference_timing", return_value=False), \
                 patch("voice_profile.change_tempo", return_value=b"slow72") as tempo:
                server.TutorHandler._dispatch(h_voice, True)
            tempo.assert_called_once_with(b"wav", 0.72)

        talk_js = (Path(__file__).resolve().parent.parent / "static" / "talk.js").read_text(encoding="utf-8")
        self.assertIn("0.72x", talk_js)
        self.assertIn("pron-word-card", talk_js)
        self.assertIn("pron-suggest-box", talk_js)


if __name__ == "__main__":
    unittest.main()
