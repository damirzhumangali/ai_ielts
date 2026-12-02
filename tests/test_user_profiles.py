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
        weak = [w["word"].lower() for w in report["weakWords"]]
        self.assertIn("think", weak)
        think_item = next(w for w in report["weakWords"] if w["word"].lower() == "think")
        self.assertEqual(think_item["phonemeHint"], "th / θ-ð")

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
        with patch.dict(os.environ, {"SAM_RATE_LIMIT_RPM": "2"}), \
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


if __name__ == "__main__":
    unittest.main()
