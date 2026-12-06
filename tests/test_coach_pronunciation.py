import io
import unittest
import wave
from unittest.mock import patch

import numpy as np

import coach_pronunciation as pronunciation


def acoustic_frames(sounds):
    ids = pronunciation._phone_ids()
    frames = np.full((len(sounds) * 6, len(ids)), -8., dtype=np.float32)
    for i, phone in enumerate(sounds):
        frames[i * 6:(i + 1) * 6, ids[phone]] = -0.02
    return frames


class ClientVowelTest(unittest.TestCase):
    def test_button_timing_does_not_change_the_single_word_analysis_grid(self):
        t = np.arange(7040) / 16000
        voiced = (.3 * np.sin(np.pi * t / t[-1]) ** 2 * np.sin(2 * np.pi * (125 * t + 35 * t * t))).astype("f")
        original = np.pad(voiced, (180, 510))
        expected = pronunciation._isolated_word(original)
        self.assertIsNotNone(expected)
        for lead, tail in ((79, 4800), (161, 8001), (7923, 18000)):
            actual = pronunciation._isolated_word(np.pad(original, (lead, tail)))
            np.testing.assert_allclose(actual, expected, atol=1e-7)

    def test_alignment_contrasts_vowels_in_the_same_consonant_frame(self):
        for vowels, expected in ((["ay", "ax"], "has_glide"), (["iy", "y", "eh"], "needs_glide")):
            frames = acoustic_frames(["pau", "k", "l", *vowels, "n", "t", "pau"])
            decision, miss, margin, _, _, _ = pronunciation._measure(frames)
            self.assertEqual(decision, expected)
            self.assertLess(miss, .01)
            self.assertGreater(margin, .25)

    def test_spelling_and_silence_do_not_reveal_how_a_learner_said_client(self):
        data = io.BytesIO()
        with wave.open(data, "wb") as wav:
            wav.setparams((1, 2, 16000, 0, "NONE", "NONE"))
            wav.writeframes(bytes(16000))
        for transcript in ("client", "клиент", "клайнт", "My client took the train"):
            self.assertIsNone(pronunciation.assess_client(data.getvalue(), transcript))
            self.assertIsNone(pronunciation.assess_client(b"broken recording", transcript))

    def test_only_one_target_in_an_english_answer_is_eligible(self):
        with patch.object(pronunciation.starter, "read_wav", side_effect=AssertionError("unexpected audio analysis")):
            for text in ("Клиент ушёл домой", "my clientele", "my clients", "client or client?", None):
                self.assertIsNone(pronunciation.assess_client(b"", text))

    def test_articulation_card_word_recovery_mixed_ru_en_and_single_word(self):
        import coach_audio
        import english_word_recovery
        import ielts_support
        import pronunciation as word_pron

        env = word_pron.articulation_card("environment")
        self.assertTrue(env["ipa"].startswith("/") and "vaɪ" in env["ipa"])
        self.assertEqual(env["syllableCount"], 4)
        self.assertEqual(env["stressedSyllable"], 2)
        self.assertIn("-", env["ruGuide"])

        castle = word_pron.articulation_card("castle")
        self.assertTrue(any("не читается" in tip or "немая" in tip for tip in castle["soundTips"]))

        # Phonetic recovery catches classic th->s substitution ("I sink so" -> "think") without touching clean words.
        recovered = english_word_recovery.suggest_words(
            [
                {"word": "I", "score": 92, "isFunction": True},
                {"word": "sink", "score": 68, "isFunction": False},
                {"word": "so", "score": 90, "isFunction": False},
            ],
            whisper_words=[
                {"word": "I", "confidence": 0.98},
                {"word": "sink", "confidence": 0.52},
                {"word": "so", "confidence": 0.94},
            ],
            question="What do you think about remote work?",
        )
        self.assertTrue(recovered)
        self.assertEqual(recovered[0]["spoken"], "sink")
        self.assertEqual(recovered[0]["suggested"], "think")
        self.assertIn("θ", recovered[0]["ipa"])

        # Mixed RU+EN fallback still diagnoses English target words even when Whisper includes Russian framing.
        mixed = pronunciation.assess_utterance(
            np.zeros(24000, dtype=np.float32),
            "Как произнести слово thoroughly",
            whisper_words=[
                {"word": "Как", "confidence": 0.95},
                {"word": "произнести", "confidence": 0.92},
                {"word": "слово", "confidence": 0.93},
                {"word": "thoroughly", "confidence": 0.44},
            ],
        )
        self.assertIsNotNone(mixed)
        self.assertEqual(mixed["weakWords"][0]["word"], "thoroughly")
        self.assertIn("θ", mixed["weakWords"][0]["ipa"])

        # Single English word assessment works when acoustic frames are present (no Cyrillic confusion).
        labels = list(pronunciation.word_dictation._acoustic_model()["labels"])
        ids = {p: i for i, p in enumerate(labels)}
        seq = ["s", "ih", "ng", "k"]
        frames = np.full((len(seq) * 6, len(labels)), -6.0, dtype=np.float32)
        for i, phone in enumerate(seq):
            frames[i * 6:(i + 1) * 6, ids[phone]] = -0.05
        single = pronunciation.assess_utterance(np.zeros(16000, dtype=np.float32), "think", frames=frames)
        self.assertIsNotNone(single)
        self.assertEqual(single["weakWords"][0]["issueType"], "th")
        self.assertTrue(single["weakWords"][0]["ipa"])

        # Uncertain Whisper transcript (confirm=True) still yields pronunciation guidance inside listen().
        wav = coach_audio.wave_bytes((.05 * np.sin(2 * np.pi * 220 * (np.arange(24000) / 16000))).astype("f"))
        with patch.object(coach_audio, "_whisper_reading", return_value={
            "text": "I sink it works", "confirm": True, "firstPass": False, "confidence": .55, "heardLanguage": "en",
        }), patch.object(coach_audio.coach_pronunciation, "assess_utterance", return_value={"overallScore": 64, "weakWords": []}) as assess_fn:
            res = coach_audio.listen(wav, "en", {"question": "What do you think?"}, recognizer=lambda *a, **kw: None)
            assess_fn.assert_called_once()
            self.assertEqual(res["pronunciationReport"]["overallScore"], 64)

        tip = ielts_support._pronunciation_tip("environment", True)
        self.assertIn("/ɪn", tip)
        self.assertIn("ударение", tip)
