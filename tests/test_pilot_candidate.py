import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import starter_tts
import voice
from scripts import fit_pilot


class PilotCandidateTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.personal = self.root / "original-studio"
        self.personal.mkdir()
        (self.personal / "keep").write_bytes(b"original studio")
        env = patch.dict(os.environ, {"VOICE_DATA_DIR": str(self.personal)})
        env.start()
        self.addCleanup(env.stop)
        self.manifest = self.root / "manifest.json"
        self.candidate = self.root / "candidate"

    def fixtures(self):
        rows = []
        for text, expected in (("Yes, please.", "yes"), ("No milk, please.", "no")):
            base = voice._decode(starter_tts.synthesize(text))
            for split, repeats, offset in (("train", 3, 0), ("dev", 1, 3), ("test", 1, 4)):
                for i in range(repeats):
                    # Vary speed for each artificial take. No physical voice is used.
                    ratio = .96 + .017 * (offset + i)
                    sample = np.interp(np.arange(0, len(base), ratio), np.arange(len(base)), base)
                    audio = f"{split}-{expected}-{i}.wav"
                    (self.root / audio).write_bytes(voice._wav(sample))
                    rows.append(dict(audio=audio, split=split, speaker=split + "-fixture", condition="synthetic",
                                     transcript=text, expected={"milk": expected}, state="cafe_milk"))
        for split in ("dev", "test"):
            file = split + "-silence.wav"
            (self.root / file).write_bytes(voice._wav(np.zeros(8000)))
            rows.append(dict(audio=file, split=split, speaker=split + "-fixture", condition="silence",
                             expected=None, state="cafe_milk"))
        self.manifest.write_text(json.dumps(rows))
        return rows

    def test_training_dev_and_frozen_test_are_isolated(self):
        rows = self.fixtures()
        # Withholding all test audio during fit must have no effect.
        withheld = {self.root / r["audio"]: (self.root / r["audio"]).read_bytes()
                    for r in rows if r["split"] == "test"}
        for path in withheld:
            path.unlink()
        report = fit_pilot.fit(self.manifest, self.candidate)
        self.assertEqual(report["split"], "dev")
        self.assertEqual(report["candidate"]["answers"], 2)
        self.assertEqual(report["candidate"]["controls"], 1)
        self.assertEqual(report["candidate"]["inversions"], 0)
        meta = json.loads((self.candidate / fit_pilot.METADATA).read_text())
        self.assertEqual(meta["train_files"], 6)
        self.assertEqual(meta["train"]["speakers"], ["train-fixture"])
        self.assertEqual(meta["dev"]["speakers"], ["dev-fixture"])
        self.assertFalse(any(self.candidate.rglob("*.wav")))
        self.assertEqual(list(self.personal.iterdir()), [self.personal / "keep"])
        self.assertEqual(os.environ["VOICE_DATA_DIR"], str(self.personal))
        for path, blob in withheld.items():
            path.write_bytes(blob)
        final = fit_pilot.evaluate(self.manifest, self.candidate, "test")
        self.assertEqual(final["candidate"]["controls"], 1)
        self.assertEqual(final["candidate"]["inversions"], 0)
        audio = next(r for r in rows if r["split"] == "train")
        independent = next(r for r in rows if r["split"] == "test")
        (self.root / independent["audio"]).write_bytes((self.root / audio["audio"]).read_bytes())
        with self.assertRaisesRegex(ValueError, "уже использовано"):
            fit_pilot.evaluate(self.manifest, self.candidate, "test")
        with self.assertRaisesRegex(ValueError, "уже существует"):
            fit_pilot.fit(self.manifest, self.personal)
        (self.candidate / fit_pilot.MODEL).write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "изменилась"):
            fit_pilot.evaluate(self.manifest, self.candidate, "test")

    def test_too_few_samples_fail_before_creating_candidate(self):
        rows = self.fixtures()
        self.manifest.write_text(json.dumps([r for r in rows if r["split"] != "train" or r["audio"].endswith("-0.wav")]))
        with self.assertRaisesRegex(ValueError, "трёх"):
            fit_pilot.fit(self.manifest, self.candidate)
        self.assertFalse(self.candidate.exists())
