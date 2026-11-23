import contextlib
import io
import tempfile
import unittest
from pathlib import Path

import numpy as np

import ru_acoustic_confidence as confidence
import ru_letter_beam as beam
import ru_letters
from scripts import train_ru_acoustic_confidence as training


class AcousticConfidenceTests(unittest.TestCase):
    def test_training_rebuilds_packaged_scores(self):
        with tempfile.TemporaryDirectory() as root:
            output = Path(root) / "verifier.npz"
            with contextlib.redirect_stdout(io.StringIO()):
                training.train(training.DEFAULT_DATA, output)
            with np.load(output) as actual, np.load(confidence.MODEL) as bundled:
                self.assertEqual(set(actual.files), set(bundled.files))
                for key in actual.files:
                    np.testing.assert_allclose(actual[key], bundled[key], atol=1.e-7)

    def test_uncorroborated_empty_or_impossible_transcript_is_rejected(self):
        frames = np.zeros((2, len(ru_letters.ALPHABET)), np.float32)
        self.assertIsNone(confidence.vector([frames] * 3, [], "недостаточно звуков"))
        self.assertFalse(confidence.supported(None))

    def test_per_word_fit_penalizes_dropped_negation(self):
        spelling = "я не хочу чай"
        labels = [label for char in spelling for label in (0, beam.SYMBOLS[char], beam.SYMBOLS[char])]
        frames = np.full((len(labels), len(beam.ALPHABET)), -10., dtype=np.float32)
        frames[np.arange(len(labels)), labels] = 0.
        clean = confidence._view(frames, spelling)
        omitted = confidence._view(frames, "я хочу чай")
        self.assertLess(clean[0], omitted[0])
        self.assertLess(clean[1], omitted[1])
