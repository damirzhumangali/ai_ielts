import tempfile
import unittest
from pathlib import Path

import numpy as np

import ru_letters


class RussianLetterTests(unittest.TestCase):
    def test_ctc_repeats_and_blank_can_change_a_word(self):
        # Distinguish a sustained "с" from two letters separated by a CTC blank.
        ids = {c: i for i, c in enumerate(ru_letters.ALPHABET)}
        symbols = ("к", "л", "л", "", "а", "с", "", "с")
        scores = np.eye(len(ids))[tuple(ids[c] for c in symbols), :]
        self.assertEqual(ru_letters.greedy(scores), "класс")
        self.assertEqual(ru_letters.greedy(scores[[0, 1, 2, 3, 4, 5, 7]]), "клас")

    def test_text_split_and_acoustic_labels_share_spelling(self):
        self.assertEqual(ru_letters.normalize_text("Ещё, ещё!"), "еще еще")
        self.assertEqual(ru_letters.ALPHABET[:2], ("", " "))

    def test_empty_and_malformed_acoustic_frames(self):
        empty = ru_letters.log_probabilities(np.empty((0, 70)), {"mean": np.zeros(70)})
        self.assertEqual(ru_letters.greedy(empty), "")
        with self.assertRaises(ValueError):
            ru_letters.log_probabilities(np.empty((70, 0)), {"mean": np.zeros(70)})

    def test_acoustic_context_reads_both_sides_using_relative_positions(self):
        # Zero queries and keys isolate the four learned heads' distance prior.
        width = 8
        weights = {}
        rng = np.random.default_rng(923)
        frames = rng.normal(size=(8, width)).astype("f")
        for name in ("norm", "ff_norm"):
            weights[name + ".weight"] = np.ones(width, "f")
            weights[name + ".bias"] = np.zeros(width, "f")
        for name, rows, cols in (("query", width, width), ("key_value", 2*width, width),
                                 ("output", width, width), ("expand", 2*width, width),
                                 ("contract", width, 2*width)):
            weights[name + ".weight"] = np.zeros((rows, cols), "f")
            weights[name + ".bias"] = np.zeros(rows, "f")
        weights["key_value.weight"][width:] = np.eye(width)
        weights["output.weight"] = np.eye(width, dtype="f")
        centered = frames - frames.mean(axis=1, keepdims=True)
        unit = centered / np.sqrt((centered ** 2).mean(axis=1, keepdims=True) + 1.e-5)
        keys = np.arange(0, len(frames), ru_letters.KEY_STRIDE)
        expected = frames.copy()
        for t in range(len(frames)):
            for head, slope in enumerate(ru_letters.HEAD_SLOPES):
                probabilities = np.exp(-slope * np.abs(t - keys))
                block = slice(2*head, 2*head+2)
                expected[t, block] += probabilities @ unit[keys, block] / probabilities.sum()
        np.testing.assert_allclose(ru_letters._context(frames, weights, ""), expected, atol=1.e-6)

    def test_joint_readout_shares_frame_clock_and_keeps_letter_scores(self):
        import ru_word_acoustic
        weights = ru_letters.load()
        count = len(ru_word_acoustic.LABELS)
        joint = {**weights, "phone_head.weight": weights["head.weight"][:count],
                 "phone_head.bias": weights["head.bias"][:count]}
        for n in (0, 7):
            frames = np.tile(weights["mean"], (n, 1))
            letters, phones = ru_letters.both_scores(frames, joint)
            np.testing.assert_allclose(letters, ru_letters.log_probabilities(frames, weights))
            self.assertEqual(phones.shape, (n, count))
            np.testing.assert_allclose(np.exp(phones).sum(axis=1), 1., atol=1.e-6)

    def test_readout_rejects_incompatible_phoneme_inventory(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "unordered.npz"
            np.savez(path, alphabet=ru_letters.ALPHABET, dilations=ru_letters.DILATIONS,
                     phone_alphabet=("а", "_"))
            with self.assertRaisesRegex(ValueError, "phoneme"):
                ru_letters.load(path)

    def test_short_utterance_uses_the_same_alphabet_at_every_frame(self):
        # A single short utterance can have fewer frames than the last dilation.
        weights = ru_letters.load()
        frames = np.tile(weights["mean"], (4, 1))
        scores = ru_letters.log_probabilities(frames, weights)
        self.assertEqual(scores.shape, (4, len(ru_letters.ALPHABET)))
        np.testing.assert_allclose(np.exp(scores).sum(axis=1), 1., atol=1.e-6)
