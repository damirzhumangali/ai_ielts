import itertools
import unittest

import numpy as np

import english_spelling as spelling


class EnglishSpellingTests(unittest.TestCase):
    def test_ctc_sums_paths_and_requires_blank_between_equal_letters(self):
        ids = [0, spelling.SYMBOLS['a'], spelling.SYMBOLS['b']]
        p = np.array([[.1,.8,.1],[.7,.2,.1],[.1,.8,.1]], dtype='f')
        frames = np.full((3,len(spelling.ALPHABET)), -np.inf, dtype='f')
        frames[:, ids] = np.log(p)
        words = ['', 'a', 'aa', 'ab', 'bb', 'aaa']
        totals = dict.fromkeys(words, 0.)
        for sequence in itertools.product(range(3), repeat=3):
            line = ''.join(spelling.ALPHABET[ids[k]] for k,_ in itertools.groupby(sequence))
            if line in totals:
                totals[line] += np.prod(p[np.arange(3),np.array(sequence)])
        scores = spelling.sequence_costs(frames, words)
        np.testing.assert_allclose(np.exp(-3*scores), [totals[k] for k in words], atol=1e-6)

    def test_checkpoint_runs_offline_and_produces_normalized_frames(self):
        rng = np.random.default_rng(8)
        frames = spelling.log_probabilities(rng.normal(size=(34,70)).astype('f'), spelling.model())
        self.assertEqual(frames.shape, (34,len(spelling.ALPHABET)))
        np.testing.assert_allclose(np.exp(frames).sum(1), np.ones(34), atol=1e-5)
