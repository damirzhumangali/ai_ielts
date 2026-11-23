import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch
import wave

from scripts import evaluate_speech, record_pilot


class PilotCollection(unittest.TestCase):
    def test_confirmed_takes_resume_with_the_same_held_out_speaker(self):
        device = Mock()
        source = device.open.return_value
        source.read.side_effect = lambda n: bytes(2 * n)
        with tempfile.TemporaryDirectory() as temp, patch("builtins.print"):
            root = Path(temp)
            for condition in ("quiet", "noise"):
                with patch("builtins.input", side_effect=["", "r", "", "s", "q"]):
                    record_pilot.collect(root, "P09", condition, 2, device, 8)
            rows = evaluate_speech.load_manifest(root / "manifest.json")
            self.assertEqual(len(rows), 2)
            self.assertEqual({r["condition"] for r in rows}, {"quiet", "noise"})
            self.assertEqual({r["split"] for r in rows}, {"test"})
            for row in rows:
                with wave.open(io.BytesIO((root / row["audio"]).read_bytes())) as audio:
                    self.assertEqual((audio.getnchannels(), audio.getframerate(), audio.getnframes()), (1, 16000, 32000))
            with patch("builtins.input", side_effect=["q"]):
                record_pilot.collect(root, "P09", "quiet", 2, device, 8)
            self.assertEqual(rows, evaluate_speech.load_manifest(root / "manifest.json"))
            self.assertEqual(source.close.call_count, 4)
