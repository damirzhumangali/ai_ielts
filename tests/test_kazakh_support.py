import io
import json
import sys
import tempfile
import wave
from pathlib import Path
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import coach_audio
import coach_language
import lesson_session
import local_voice_clone
import local_whisper
import reference_pronunciation
import sam_qwen
import server


def _fake_wav():
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(b"\x01\x00" * 3200)
    return buf.getvalue()


class KazakhRoutingAndSTTTests(unittest.TestCase):
    def test_examples_do_not_select_the_explanation_language(self):
        for text, expected in [
            ("I went деген не?", "kk"),
            ("I went что значит?", "ru"),
            ("Explain what рақмет means.", "en"),
            ("Present Perfect деген не?", "kk"),
            ("Объясни разницу между «went» и «gone».", "ru"),
        ]:
            with self.subTest(text=text):
                self.assertEqual(coach_language.turn_language(text, "en"), expected)

    def test_turn_language_and_switch_support_kazakh(self):
        self.assertEqual(coach_language.turn_language("Сәлем! Қалың қалай?", "ru"), "kk")
        self.assertEqual(coach_language.turn_language("Неге Yesterday I go деуге болмайды?", "en"), "kk")
        # Shared-Cyrillic follow-up stays kk when prior conversation was kk without RU markers
        self.assertEqual(coach_language.turn_language("Кеше мен кинода болдым.", "kk"), "kk")
        # Clear Russian markers still route to ru even if greeted cleanly
        self.assertEqual(coach_language.turn_language("Привет, почему he don't work?", "kk"), "ru")
        self.assertEqual(coach_language.turn_language("How do I say «Мен Алматыда тұрамын»?", "kk"), "en")

        self.assertEqual(coach_language.request("Қазақша сөйлесейік"), ("kk", "switch"))
        self.assertEqual(coach_language.request("Давай говорить по-казахски"), ("kk", "switch"))
        self.assertEqual(coach_language.request("Can we speak Kazakh?"), ("kk", "switch"))
        self.assertIn("қазақша", coach_language.reply(("kk", "switch"), "kk").lower())
        # Legacy test_coach_flow contract preserved for unsupported third languages in Russian mode
        self.assertIn("с русским и английским", coach_language.reply(("it", "ability"), "ru"))

    def test_local_whisper_routes_kazakh_straight_to_turbo_and_accepts_kazakh_label(self):
        decode_calls = []

        def fake_decode(model, wav, language, *, bilingual, prompt=""):
            decode_calls.append((model, language, bilingual, prompt))
            return {
                "text": "Сәлем, мен бүгін жұмысқа бардым.",
                "confidence": 0.91,
                "firstPass": True,
                "confirm": False,
                "heardLanguage": "kk",
                "source": "local-whisper-turbo" if model == local_whisper.TURBO_MODEL else local_whisper.SOURCE,
            }

        parsed = local_whisper._reading(
            {
                "language": "kazakh",
                "segments": [{"text": "Қайырлы таң!", "avg_logprob": -0.2, "no_speech_prob": 0.01}],
            },
            "local-whisper-turbo",
        )
        self.assertEqual(parsed["heardLanguage"], "kk")

        with patch("local_whisper._decode", side_effect=fake_decode):
            out = local_whisper.recognize(_fake_wav(), "kk", bilingual=True, prompt="Алматы")

        self.assertEqual(out["heardLanguage"], "kk")
        self.assertEqual(decode_calls[0][0], local_whisper.TURBO_MODEL)
        self.assertEqual(decode_calls[0][1], "kk")

        kk_prompt = coach_audio._whisper_prompt({"topic": "Ауа райы", "speechPrompt": "Бүгін күн жылы."}, "kk")
        self.assertIn("Қазақша", kk_prompt)
        self.assertIn("Ауа райы", kk_prompt)


class KazakhLLMLessonAndTTSTests(unittest.TestCase):
    def test_kk_esl_corrections_and_all_sam_qwen_prompt_paths(self):
        fixes = sam_qwen.find_english_corrections("I student and I didn't went home yesterday.", explain_lang="kk")
        joined = " ".join(f["rule"] for f in fixes)
        self.assertIn("am / is / are", joined)
        self.assertIn("V1", joined)

        for style in ("standard", "edgy"):
            for task in ("assistant", "english_tutor", "conversation", "spoken", "question", "recall"):
                msgs = sam_qwen._messages(
                    "Неге Yesterday I go қате?", "kk", style, [], "Where do you live?", "", task
                )
                self.assertTrue(msgs[0]["content"], (style, task))
        tutor_msgs = sam_qwen._messages(
            "Неге Yesterday I go қате?", "kk", "standard", [], "", "", "english_tutor"
        )
        self.assertIn("Өткен шақ", tutor_msgs[0]["content"])
        started = server.start_coach("kk", chat_mode="tutor")
        self.assertEqual(started["language"], "kk")
        self.assertIn("қазақша", started["text"].lower())

    def test_lesson_session_supports_kazakh_explanations_and_5_turn_summary(self):
        gid = "cccccccccccccccccccccccccccccccc"
        sid = "dddddddddddddddddddddddddddddddd"
        prompts = []

        def fake_post(messages, _timeout, **_kwargs):
            prompts.append(messages[0]["content"])
            idx = len(prompts)
            return {"message": {"content": json.dumps({
                "reaction": f"Jaqsy {idx}!",
                "task": f"Next question {idx}?",
                "topic": "Work",
                "corrections": [{"wrong": "I goed", "right": "I went", "rule": "Өткен шақта went қолданылады."}] if idx == 1 else [],
                "words": [{"term": f"word{idx}", "meaning": "мағына"}],
                "casual": "I went to work early.",
                "advanced": "I headed into the office early.",
                "note": "Өткен шақ дұрысталды.",
            })}}

        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "lessons.sqlite"
            opened = lesson_session.handle("open", {"guestId": gid, "supportLanguage": "kk", "level": "B1"}, db_path=db)
            self.assertIn("Ағылшын тілінде", opened["text"])
            pron = {"overallScore": 65, "wpm": 100, "pauseCount": 0, "weakWords": [{"word": "office", "score": 50}], "tip": "tip"}
            with patch("lesson_session.sam_qwen._post", side_effect=fake_post):
                last = None
                for i in range(5):
                    last = lesson_session.handle(
                        "turn",
                        {
                            "guestId": gid,
                            "sessionId": sid,
                            "turnId": f"{i + 1:032x}",
                            "supportLanguage": "kk",
                            "level": "B1",
                            "microphone": i == 0,
                            **({"pronunciationReport": pron} if i == 0 else {}),
                            "text": "I goed to office yesterday." if i == 0 else f"I worked at office number {i}.",
                        },
                        db_path=db,
                    )
                    if i == 0:
                        self.assertIn("Айтылымы", last["text"])

        self.assertIn("Kazakh grammar terms", prompts[0])
        self.assertEqual(last["criteria"]["fluencyCoherence"]["label"], "Ағын")
        self.assertEqual(last["criteria"]["lexicalResource"]["label"], "Сөздік қоры")
        self.assertEqual(last["criteria"]["grammarAccuracy"]["label"], "Грамматика")
        self.assertEqual(last["criteria"]["pronunciation"]["label"], "Айтылым")

    def test_kazakh_numbers_dates_and_tts_bypass_russian_f5(self):
        spoken = reference_pronunciation.for_speech("07.12.2026 жылы 25% және 7.5 болды, 2 + 2 = 4.")
        self.assertIn("жеті желтоқсан екі мың жиырма алты", spoken)
        self.assertIn("жиырма бес пайыз", spoken)
        self.assertIn("жеті бүтін бес", spoken)
        self.assertIn("екі қосу екі тең төрт", spoken)

        local_voice_clone._recent_kk_clip.cache_clear()
        with patch.object(local_voice_clone, "_pool") as f5_pool, \
             patch.object(local_voice_clone, "_disk_cache_enabled", return_value=False), \
             patch.object(local_voice_clone, "_kazakh_edge_tts_pcm", side_effect=RuntimeError("offline")), \
             patch.object(local_voice_clone, "_kazakh_say_pcm", return_value=b"\x01\x00" * 1200) as say_mock:
            wav = local_voice_clone.synthesize("Сәлем! Бүгін 15% жеңілдік және 2026 жыл.")
        f5_pool.assert_not_called()
        say_mock.assert_called_once()
        self.assertIn("он бес пайыз", say_mock.call_args.args[0])
        self.assertIn("екі мың жиырма алты", say_mock.call_args.args[0])
        self.assertTrue(wav.startswith(b"RIFF"))

    def test_kazakh_phonetic_whisper_rescue_no_diacritic_tts_and_early_stream_sentence(self):
        self.assertTrue(local_voice_clone._has_kazakh_text("Жарайды, мен дайынмын."))
        self.assertFalse(local_voice_clone._has_kazakh_text("Хорошо, я готов!"))

        def fake_decode(model, _wav, language, *, bilingual=False, prompt=""):
            if model == local_whisper.MODEL:
                return {"text": "Селим, калын калай?", "confidence": 0.74, "firstPass": True, "confirm": False, "heardLanguage": "ru", "source": "local-whisper-small"}
            if language == "kk" and not bilingual:
                return {"text": "Сәлем, қалың қалай?", "confidence": 0.91, "firstPass": True, "confirm": False, "heardLanguage": "kk", "source": "local-whisper-turbo"}
            return {"text": "Селим, халын-халай!", "confidence": 0.74, "firstPass": True, "confirm": False, "heardLanguage": "ru", "source": "local-whisper-turbo"}

        with patch.object(local_whisper, "_decode", side_effect=fake_decode):
            rescued = local_whisper.recognize(b"RIFF" + b"\x00" * 40, "ru", bilingual=True)
        self.assertEqual(rescued["heardLanguage"], "kk")
        self.assertEqual(rescued["text"], "Сәлем, қалың қалай?")

        class FakeSmallService:
            def transcribe(self, _wav, _lang, prompt=""):
                return {"language": "russian", "segments": [{"text": "Селим калай?", "avg_logprob": -0.35}]}

        with patch.object(local_whisper, "_get_service", return_value=FakeSmallService()):
            self.assertIsNone(local_whisper.preview_language(b"RIFF" + b"\x00" * 40))

        ready, cursor = sam_qwen._extract_spoken_sentences("Жараймын, рақмет! ", 0, read_aloud=True)
        self.assertEqual(ready, ["Жараймын, рақмет!"])
        self.assertGreater(cursor, 0)

        def fake_turkish_drift(model, _wav, language, *, bilingual=False, prompt=""):
            if model == local_whisper.MODEL:
                return {"text": "Bugun is", "confidence": 0.72, "firstPass": True, "confirm": False, "heardLanguage": "en", "source": "local-whisper-small"}
            if language == "kk" and not bilingual:
                return {"text": "Бүгін не істейміз?", "confidence": 0.61, "firstPass": True, "confirm": False, "heardLanguage": "kk", "source": "local-whisper-turbo"}
            return {"text": "Bugün is teams.", "confidence": 0.95, "firstPass": True, "confirm": False, "heardLanguage": "en", "source": "local-whisper-turbo"}

        with patch.object(local_whisper, "_decode", side_effect=fake_turkish_drift):
            rescued_tr = local_whisper.recognize(b"RIFF" + b"\x00" * 40, "ru", bilingual=True)
        self.assertEqual(rescued_tr["heardLanguage"], "kk")
        self.assertEqual(rescued_tr["text"], "Бүгін не істейміз?")
        self.assertIn("Сәлем", coach_audio._whisper_prompt({}, "kk"))

    def test_kazakh_tiktok_memes_and_banter_profanity_with_standard_safety(self):
        import coach_banter
        import coach_comebacks

        # 1. TikTok viral memes & Kaznet baits in instant_joke_reply (edgy + standard)
        meme_edgy, tone_edgy = sam_qwen.instant_joke_reply("Мен зарядкамды қайда қойдым?", language="kk", style="edgy")
        self.assertIn("Қойшы", meme_edgy)
        self.assertEqual(tone_edgy, "playful")

        meme_std, tone_std = sam_qwen.instant_joke_reply("Мен зарядкамды қайда қойдым?", language="kk", style="standard")
        self.assertIn("Қойшы", meme_std)
        self.assertEqual(tone_std, "encouraging")

        for phrase, expected_sub in (
            ("Қазахи, вы тут?", "Camry"),
            ("Базар жоқ!", "той"),
            ("Аш-аш!", "аш-аш"),
            ("Пакетпен пакет", "пакет"),
            ("Айтшы 300", "Үш жүз"),
            ("Қайда?", "Қарағанды"),
        ):
            out = sam_qwen.instant_joke_reply(phrase, language="kk", style="edgy")
            self.assertIsNotNone(out, phrase)
            self.assertIn(expected_sub.lower(), out[0].lower(), phrase)
            self.assertEqual(out[1], "playful")

        # Non-diacritic slang routes properly to kk
        self.assertEqual(coach_language.turn_language("базар жок жардын", "ru"), "kk")
        self.assertTrue(local_voice_clone._has_kazakh_text("маскара базар жок"))

        # 2. 18+ Kazakh profanity & hostility detection vs harmless livestock noun "мал"
        self.assertTrue(sam_qwen.has_profanity("Қотағымды жемеші!"))
        self.assertTrue(sam_qwen.has_profanity("Көтіңді қыс, малсың ба?!"))
        self.assertFalse(sam_qwen.has_profanity("Көңіл көтер, бүгін ауылда мал бақтым."))
        self.assertFalse(sam_qwen._has_standard_profanity("Бүгін ауылда мал бақтым."))
        self.assertFalse(sam_qwen._STANDARD_HARSH_RE.search("Бүгін ауылда мал бақтым."))
        self.assertTrue(sam_qwen.is_hostile("Сен топассың ба, көтіңді қыс!"))
        self.assertTrue(sam_qwen._BANTER_PROVOKE_RE.search("Қазақша боқташы!"))

        # Edgy polish handles Kazakh preachy AI refusal and escalates to 18+ angry
        depolished, tone = sam_qwen._polish_edgy_reply(
            "Мен сыпайы болуға бағдарланғанмын.", "neutral", "Неге мұнша сыпайысың?", "kk"
        )
        self.assertEqual(tone, "angry")
        self.assertNotIn("бағдарланғанмын", depolished)

        # Standard streaming strictly blocks Kazakh profanity input & leaked profanity via kk boundary
        direct_std = list(sam_qwen.generate_stream("Қотағымды жеме!", language="kk", style="standard", task="assistant"))
        self.assertEqual(direct_std[-1][1]["text"], sam_qwen._CALM_STANDARD_BOUNDARY["kk"])

        def fake_profane_stream(*_a, **_kw):
            yield {"message": {"content": "Қотағымды жеме!"}, "done": False}
            yield {"message": {"content": ""}, "done": True, "done_reason": "stop"}

        with patch("sam_qwen._stream_post", side_effect=fake_profane_stream):
            ev = list(sam_qwen.generate_stream("Қазақша боқташы!", language="kk", style="standard", task="assistant"))
        done = next(payload for kind, payload in ev if kind == "done")
        self.assertEqual(done["text"], sam_qwen._CALM_STANDARD_BOUNDARY["kk"])

        # Coach comebacks & banter support Kazakh natively
        mem = server.start_coach("kk", chat_mode="tutor", coach_style="edgy")["memory"]
        kk_comeback = coach_comebacks.reply(mem, language="kk", topic="generic", image="", previous_image="", firm=True, wording="Малсың ба")
        self.assertTrue(any(ch in kk_comeback for ch in "әғқңөұүһі"))
        tease_reply, tease_tone = coach_banter.react("Ей, малсың ба?", mem, "kk", "edgy")
        self.assertTrue(tease_reply)
        self.assertIn(tease_tone, ("playful", "angry"))

    def test_kazakh_tts_prosody_shaping_and_intonation_contour(self):
        import numpy as np

        self.assertEqual(local_voice_clone._kk_edge_prosody("Сәлем!", "neutral"), ("+12%", "+5Hz"))
        self.assertEqual(local_voice_clone._kk_edge_prosody("Қумашы, ей!", "angry"), ("+17%", "+6Hz"))
        self.assertEqual(local_voice_clone._kk_edge_prosody("Базар жоқ!", "playful"), ("+15%", "+9Hz"))
        self.assertEqual(local_voice_clone._prepare_kk_edge_text("Қойшы-ы-ы 😂 ТикТок!"), "Қойшыы ТикТок!")

        # Synthetic voiced speech with crashing question tail (155Hz -> 92Hz): shaper lifts interrogative tail
        rate = 24000
        dur = 0.9
        t = np.arange(int(rate * dur), dtype=np.float64) / rate
        f0_in = 155.0 - 63.0 * np.clip((t - 0.35) / 0.55, 0.0, 1.0)
        phase = 2.0 * np.pi * np.cumsum(f0_in) / rate
        sig = (0.28 * np.sin(phase) + 0.14 * np.sin(2 * phase) + 0.06 * np.sin(3 * phase)).astype(np.float32)
        env = np.minimum(1.0, np.minimum(t / 0.04, (dur - t) / 0.04)).astype(np.float32)
        pcm_in = (np.clip(sig * env, -1.0, 1.0) * 32767).round().astype("<i2").tobytes()

        pcm_out = local_voice_clone._shape_kazakh_delivery(pcm_in, rate, tone="playful", text="Шын айтып тұрсың ба?")
        s_out = np.frombuffer(pcm_out, "<i2").astype(np.float32) / 32768.0
        self.assertTrue(np.isfinite(s_out).all())
        self.assertLessEqual(float(np.max(np.abs(s_out))), 0.87)
        hop = round(rate * 0.011)
        f0_out, voiced_out, _ = local_voice_clone._yin_f0_track(s_out, rate, hop)
        v_idx = np.flatnonzero(voiced_out)
        self.assertGreater(len(v_idx), 12)
        tail_hz = float(np.median(f0_out[v_idx[-max(4, len(v_idx) // 4):]]))
        self.assertGreater(tail_hz, 102.0)


if __name__ == "__main__":
    unittest.main()
