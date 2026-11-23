import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import teacher_pack
import voice


class TeacherPackTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)
        self.store = self.folder / "local"
        self.env = patch.dict(os.environ, {"VOICE_DATA_DIR": str(self.store)})
        self.env.start()
        self.addCleanup(self.env.stop)

    def record_fixture(self, lesson="cafe", folder="speaker", speaker="Test actor"):
        manifest = teacher_pack.prepare(lesson, speaker, self.folder / folder)
        for i, row in enumerate(json.loads(manifest.read_text())["lines"]):
            # Synthetic tones only test byte preservation and the WAV container.
            time = np.arange(8000) / 16000
            wav = voice._wav(.1 * np.sin(2 * np.pi * (200 + i * 30) * time))
            (manifest.parent / row["audio"]).write_bytes(wav)
        return manifest

    def test_builtin_cafe_is_complete_and_exposes_actual_transcripts(self):
        status = teacher_pack.status("cafe")
        self.assertTrue(status["builtIn"])
        self.assertEqual(status["speaker"], "Charles Kelly (CK)")
        self.assertEqual(status["lineCount"], len(teacher_pack.required_lines("cafe")))
        text = "Hello! What would you like to drink?"
        self.assertEqual(status["transcripts"][text], "What would you like to drink?")
        data, mime = teacher_pack.lookup("cafe", text)
        self.assertEqual(mime, "audio/mpeg")
        self.assertGreater(len(data), 1000)
        self.assertIsNone(teacher_pack.lookup("shop", text))
        self.assertIsNone(teacher_pack.lookup("cafe", "unknown line"))

    def test_install_replacement_and_failed_validation_preserve_complete_pack(self):
        original = self.record_fixture("shop")
        teacher_pack.install(original)
        first = teacher_pack.required_lines("shop")[0]
        self.assertEqual(teacher_pack.lookup("shop", first), ((original.parent / "01.wav").read_bytes(), "audio/wav"))
        self.assertEqual(teacher_pack.status("shop")["speaker"], "Test actor")
        updated = self.record_fixture("shop", "another", "Second actor")
        with self.assertRaises(ValueError):
            teacher_pack.install(updated)
        teacher_pack.install(updated, replace=True)
        self.assertEqual(teacher_pack.status("shop")["speaker"], "Second actor")
        (original.parent / "01.wav").write_bytes(voice._wav(np.zeros(8000)))
        with self.assertRaises(ValueError):
            teacher_pack.install(original, replace=True)
        self.assertEqual(teacher_pack.status("shop")["speaker"], "Second actor")
        self.assertFalse((self.store / "recordings").exists())

    def test_invalid_partial_packs_and_duplicate_files(self):
        manifest = self.record_fixture()
        doc = json.loads(manifest.read_text())
        second = doc["lines"][1]["audio"]
        doc["lines"][1]["audio"] = doc["lines"][0]["audio"]
        manifest.write_text(json.dumps(doc))
        with self.assertRaisesRegex(ValueError, "разным репликам"):
            teacher_pack.read_manifest(manifest)
        doc["lines"][1]["audio"] = second
        doc["lines"] = doc["lines"][:-1]
        manifest.write_text(json.dumps(doc))
        with self.assertRaisesRegex(ValueError, "Нужны записи"):
            teacher_pack.read_manifest(manifest)
        self.assertFalse((self.store / "models").exists())

    def test_corrupt_archive_never_returns_a_substitute_voice(self):
        manifest = self.record_fixture()
        teacher_pack.install(manifest)
        path = next((self.store / "models").glob("*.npz"))
        path.write_bytes(b"invalid")
        self.assertFalse(teacher_pack.status("cafe")["available"])
        self.assertIsNone(teacher_pack.lookup("cafe", teacher_pack.required_lines("cafe")[0]))
