import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch
import wave

import numpy as np

from scripts import teacher_pack as cli
import teacher_pack


class TeacherRecorderTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.manifest = teacher_pack.prepare("shop", "Test speaker", self.folder / "pack")

    def test_no_permission_or_finished_pack_never_opens_a_microphone(self):
        with patch.dict(sys.modules, {"pyaudio": None}), patch("builtins.input", return_value="нет"), patch("builtins.print"):
            cli.record(self.manifest, 2)
        self.assertFalse(list(self.manifest.parent.glob("*.wav")))
        _, _, paths = teacher_pack.recording_plan(self.manifest)
        for i, path in enumerate(paths.values()):
            tone = np.sin(2 * np.pi * (300 + i * 100) * np.arange(16000) / 16000)
            path.write_bytes(cli.voice._wav(.1 * tone))
        with patch.dict(sys.modules, {"pyaudio": None}), patch("builtins.input", side_effect=AssertionError), patch("builtins.print"):
            cli.record(self.manifest, 2)

    def test_preview_retake_quit_and_resume_preserve_other_files(self):
        count = 0
        output = Mock()
        def open_stream(**options):
            nonlocal count
            if options.get("output"):
                return output
            count += 1
            take = np.zeros(32000)
            take[8000:24000] = 2400 * np.sin(np.arange(16000) * (.07 * count))
            stream = io.BytesIO(take.astype("<i2").tobytes())
            return Mock(read=lambda frames: stream.read(2 * frames), close=stream.close)
        device = Mock()
        device.open.side_effect = open_stream
        module = Mock(paInt16=8)
        module.PyAudio.return_value = device
        with patch.dict(sys.modules, {"pyaudio": module}), patch("builtins.print"):
            with patch("builtins.input", side_effect=["да", "", "r", "", "p", "s", "q"]):
                cli.record(self.manifest, 2)
            first = self.manifest.parent / "01.wav"
            blob = first.read_bytes()
            self.assertEqual(len(list(first.parent.glob("*.wav"))), 1)
            with wave.open(io.BytesIO(blob)) as saved:
                self.assertLess(saved.getnframes(), 32000)
                self.assertEqual(saved.readframes(saved.getnframes()), output.write.call_args.args[0])
            with patch("builtins.input", side_effect=["да", "", "s", "q"]):
                cli.record(self.manifest, 2)
            self.assertEqual(count, 3)
            self.assertEqual(first.read_bytes(), blob)
            self.assertTrue((first.parent / "02.wav").is_file())
            self.assertEqual(device.terminate.call_count, 2)

    def test_paths_cannot_escape_the_manifest_directory(self):
        doc = json.loads(self.manifest.read_text())
        (self.manifest.parent / "outside").symlink_to(self.folder, target_is_directory=True)
        for escape in ("../other.wav", str(self.folder / "absolute.wav"), "outside/other.wav"):
            with self.subTest(escape=escape):
                doc["lines"][0]["audio"] = escape
                self.manifest.write_text(json.dumps(doc))
                with patch("builtins.input", side_effect=AssertionError), self.assertRaisesRegex(ValueError, "папк"):
                    cli.record(self.manifest, 2)
                with self.assertRaisesRegex(ValueError, "папк"):
                    teacher_pack.read_manifest(self.manifest)
        self.assertFalse((self.folder / "other.wav").exists())
