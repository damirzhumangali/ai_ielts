from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

import ru_letter_beam as beam
import ru_neural_lm
import ru_neural_search
import ru_open_decoder
import russian_voice


def scores(labels, count):
    emissions = np.full((len(labels) * 2 + 1, count), -14., dtype="f")
    emissions[::2, 0] = 0.
    emissions[np.arange(len(labels)) * 2 + 1, labels] = 0.
    return emissions


class NeuralContextTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        words = ['где', 'как', 'ты', 'это']
        z = lambda *s: np.zeros(s, dtype='f')
        slots = np.arange(6).reshape(2, 3)
        np.savez(root/'network.npz', words=words, slots=slots, **{
            'word.weight':z(6, 3), 'direction.weight':z(2, 2), 'hidden.weight':z(4, 17),
            'hidden.bias':z(4), 'classes.weight':z(2, 4), 'classes.bias':z(2),
            'projection.weight':z(3, 4), 'projection.bias':z(3), 'local.weight':z(6, 3), 'bias':z(6)})
        # Numeric IDs represent the same words in both directions. The ordered
        # pair and triple contain only "ты где". Search must compose "ты это".
        np.savez(root/'counts.npz', words=words, unigrams=[12, 11, 8, 6, 12],
                 pair_ids=[2 * 5], pair_counts=[5], tri_ids=[(4 * 5 + 2) * 5], tri_counts=[4])
        self.network = ru_neural_lm.WordContext(root/'network.npz')
        self.reverse = ru_open_decoder.ContextLexicon(root/'counts.npz', reverse=True)

    def test_each_direction_counts_one_boundary_and_unknown_word(self):
        result = self.network.scores(['ты где', 'ты нечто'])
        np.testing.assert_allclose(result, -3 * np.log(6), atol=1.e-6)
        self.assertEqual(len(self.network.scores([])), 0)

    def test_reverse_search_can_build_an_unseen_sequence(self):
        self.assertEqual(self.reverse._bigram(0)[0], {2:5})
        self.assertEqual(self.reverse.distribution((0, 2))[1], {4:4})
        lex = ru_neural_search.DirectedLexicon(self.reverse, self.network, True)
        text = 'ты это'
        stream = scores([beam.SYMBOLS[x] for x in text], len(beam.ALPHABET))
        self.assertEqual(beam.decode(stream[::-1], lex, width=24)[0][0][::-1], text)

    def test_only_acoustically_verified_conflict_can_be_sent(self):
        earlier = {'text':'Кто вы?', 'confirm':True}
        single = {'text':'Где вы?', 'firstPass':True, 'confirm':False}
        self.assertTrue(russian_voice._merge_open_result(earlier, single)['confirm'])
        strong = dict(single, verifiedWords=True)
        self.assertEqual(russian_voice._merge_open_result(earlier, strong), single)
        self.assertTrue(strong['verifiedWords'])
