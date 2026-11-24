from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import english_phone_ctc as phones
import english_short_acoustics as short
from scripts.train_short_acoustics import publish


def phone_frames(text):
    # Known labels and explicit blanks model a clearly pronounced utterance.
    sequence = [0]
    for symbol in phones.encode(text):
        sequence.extend([symbol, symbol, 0])
    frames = np.full((len(sequence), len(phones.LABELS)), -12., dtype=np.float32)
    frames[np.arange(len(sequence)), sequence] = 0.
    return frames


class ShortAcousticsTests(unittest.TestCase):
    def test_stranded_preposition_can_be_a_complete_answer(self):
        for answer in ("i can live without", "the people i work with"):
            with self.subTest(answer=answer):
                self.assertTrue(short.ending_supported(tuple(answer.split()), phone_frames(answer)))

    def test_weak_ending_requires_readback_when_the_recording_continues(self):
        answer = "i went home with my sister"
        self.assertFalse(short.ending_supported(("i", "went", "home", "with"), phone_frames(answer)))

    def test_shipped_short_selector_uses_both_acoustic_heads(self):
        model = short.weights()
        self.assertEqual(model["rank"].shape, (11,))
        self.assertEqual(model["gcenter"].shape, (14,))
        self.assertEqual(model["supported_cost"].shape, (2,))

    def test_incompatible_fit_keeps_previously_published_weights(self):
        model = short.weights()
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "selector.npz"
            publish(output, model)
            before = output.read_bytes()
            with self.assertRaisesRegex(ValueError, "rank"):
                publish(output, {**model, "rank": np.zeros(26)})
            self.assertEqual(output.read_bytes(), before)
            self.assertEqual(list(output.parent.iterdir()), [output])

    def test_live_reader_skips_a_broken_snapshot_and_loads_its_replacement(self):
        model = short.weights()
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "selector.npz"
            output.write_bytes(b"PK\x03\x04")
            with patch.object(short, "MODEL", output):
                self.assertIsNone(short.weights())
                np.savez_compressed(output, **{**model, "rank": np.zeros(26)})
                self.assertIsNone(short.weights())
                publish(output, model)
                np.testing.assert_array_equal(short.weights()["rank"], model["rank"])
