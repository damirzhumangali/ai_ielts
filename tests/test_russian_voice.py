from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import wave

import numpy as np

import russian_voice as ru
import starter


def pcm(samples):
    data = BytesIO()
    with wave.open(data, "wb") as writer:
        writer.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        writer.writeframes(np.clip(samples * 32768, -32768, 32767).astype("<i2").tobytes())
    return data.getvalue()


class RussianVoiceTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        env = patch.dict(os.environ, {"VOICE_DATA_DIR": directory.name})
        env.start()
        self.addCleanup(env.stop)
        self.demo = (Path(__file__).resolve().parents[1] / "static/voice-demo.wav").read_bytes()

    def test_model_and_phrase_scoring(self):
        model = ru._model()
        self.assertIn("Слушай, а как стать богатым?", ru.phrases())
        index = 18
        scores = ru._scores(model["frames"][index], model["seconds"][index], model)
        self.assertEqual(np.argmin(scores), model["labels"][index])
        self.assertLess(np.min(scores), .00001)
        self.assertEqual(ru.recognize(self.demo)["text"], "")

    def test_silence_noise_and_invalid_inputs(self):
        self.assertEqual(ru.recognize(pcm(np.zeros(8000)))["reason"], "silence")
        noise = pcm(np.random.default_rng(48).normal(0, .01, 16000))
        self.assertEqual(ru.recognize(noise)["text"], "")
        for wav in (b"not a wav", pcm(np.zeros(160009)), noise):
            with self.assertRaises(ValueError):
                ru.enroll("Да", wav)
        for text in ("../куда", "Hello", "слово\nслово", "А" * 121):
            with self.assertRaises(ValueError):
                ru.enroll(text, self.demo)
        self.assertEqual(ru.enrolled_phrases(), [])

    def test_personal_sample_confirmation_and_forget(self):
        self.assertEqual(ru.enrolled_phrases(), [])
        result = ru.enroll("Новая фраза!", self.demo)
        self.assertEqual(result, {"text": "Новая фраза!", "samples": 1})
        self.assertEqual(ru.enroll("новая фраза", self.demo), result)
        with self.assertRaises(ValueError):
            ru.enroll("Совсем другая фраза", self.demo)
        self.assertEqual(ru.enrolled_phrases(), ["Новая фраза!"])
        self.assertTrue(ru.recognize(self.demo)["confirm"])
        self.assertEqual(ru.recognize(self.demo)["text"], "Новая фраза!")
        self.assertTrue(ru.forget("НОВАЯ ФРАЗА"))
        self.assertFalse(ru.forget("Новая фраза"))
        self.assertEqual(ru.recognize(self.demo)["text"], "")
        self.assertIn("Да.", ru.phrases())

    def test_duplicate_concurrent_uploads_are_idempotent(self):
        with ThreadPoolExecutor(max_workers=4) as pool:
            counts = list(pool.map(lambda _: ru.enroll("Тест.", self.demo)["samples"], range(8)))
        self.assertEqual(counts, [1] * 8)
        self.assertEqual(ru.enrolled_phrases(), ["Тест."])

    def test_three_distinct_samples_per_phrase(self):
        source = starter.read_wav(self.demo)
        with patch.object(ru, "MAX_PHRASES", 1):
            for count in range(1, 4):
                result = ru.enroll("Тест", pcm(source[100 * count:]))
                self.assertEqual(result["samples"], count)
            with self.assertRaisesRegex(ValueError, "три"):
                ru.enroll("Тест", pcm(source[450:]))
            with self.assertRaisesRegex(ValueError, "фраз"):
                ru.enroll("Другая", self.demo)
