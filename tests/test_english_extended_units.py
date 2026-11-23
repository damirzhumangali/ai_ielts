"""Regression checks for the mixed English word/subword CTC training targets."""

from pathlib import Path
import sys
import unittest

import numpy as np

# The local neural stack is optional in installations that run just the NumPy tutor.
try:
    import torch
except ImportError:
    torch = None


@unittest.skipUnless(torch, "requires project acoustic training dependencies")
class MixedUnitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/english-spontaneous"))
        import english_extended_units as units
        from net import BPE
        cls.module = units
        cls.vocabulary = units.WordUnits(BPE(merges=[]), ["speaking"])

    def test_unseen_word_preserves_its_spelling(self):
        phrase = "speaking spontaneously"
        units = self.vocabulary.encode(phrase)
        self.assertEqual(self.vocabulary.decode(units), phrase)
        self.assertEqual(units[0], self.vocabulary.ids["speaking"])

    def test_repeated_word_requires_boundary_blank_and_padding_is_ignored(self):
        scores = np.array([[[0., 3.], [3., 0.], [0., 3.], [0., 7.]],
                           [[0., 3.], [0., 7.], [0., 7.], [0., 7.]]], dtype="f")
        repeats, impossible = self.module.batch_token_peaks(scores, [[1, 1], [1, 1]], [3, 2])
        self.assertEqual(list(repeats), [0, 2])
        self.assertIsNone(impossible)

    def test_long_utterance_has_more_than_127_alignment_states(self):
        ids = [1, 2] * 45
        scores = np.full((len(ids), 3), -10., dtype="f")
        scores[np.arange(len(ids)), ids] = 0.
        self.assertEqual(list(self.module.token_peaks(scores, ids)), list(range(len(ids))))

    def test_dense_response_can_exceed_learned_position_table(self):
        from net import Network

        network = Network(32, width=16, layers=1).eval()
        with torch.inference_mode():
            scores = network.score(torch.zeros(1, 3, 16), torch.ones(1, 3, dtype=torch.bool),
                                   torch.zeros(1, 266, dtype=torch.long))
        self.assertEqual(tuple(scores.shape), (1, 266, 34))
        self.assertTrue(torch.isfinite(scores).all())
