from collections import Counter
import unittest

import numpy as np

import word_dictation


class ReverseWordSearch(unittest.TestCase):
    def test_reverse_ngram_counts_rebuild_sentence_boundaries(self):
        sentences = [[1, 2, 3], [1, 2, 3, 4], [1, 4], [4]] * 3

        def trained(rows):
            counts = {order: Counter() for order in (2, 3, 4)}
            for words in rows:
                sequence = [0, 0, *words, 0]
                for index in range(2, len(sequence)):
                    for order in counts:
                        if index + 1 >= order:
                            counts[order][tuple(sequence[index + 1 - order:index + 1])] += 1
            return {name: [[*words, count] for words, count in counts[order].items()]
                    for order, name in ((2, "bi"), (3, "tri"), (4, "four"))}

        forward = trained(sentences)
        backward = trained([words[::-1] for words in sentences])
        for order in ("bi", "tri", "four"):
            derived = list(word_dictation.WordTransitions._grams(forward, order, reverse=True))
            self.assertCountEqual(map(tuple, derived), map(tuple, backward[order]))

    def test_phonemes_reverse_within_each_word_pronunciation(self):
        normal = word_dictation._graph()
        reverse = word_dictation._reverse_graph()
        self.assertIs(normal[0], reverse[0])
        labels, starts, ends = normal[3:6]
        for i in np.linspace(0, len(starts) - 1, 20, dtype=int):
            span = slice(starts[i], ends[i] + 1)
            np.testing.assert_array_equal(labels[span][::-1], reverse[3][span])
