import tempfile
import unittest
from pathlib import Path

import numpy as np

import ru_letters
import ru_open_decoder
import ru_subwords


class RussianSubwordTests(unittest.TestCase):
    def test_encodes_new_words_and_keeps_boundaries(self):
        lex = ru_subwords.learn(["ты читаешь", "мы читаем", "кто читает"] * 8, 56)
        sentence = "Кто перечитывает?"
        ids = lex.encode(sentence)
        self.assertEqual("".join(lex.symbols[i] for i in ids).strip(), "кто перечитывает")
        self.assertLess(len(lex.encode("ты читаешь")), len(" ты читаешь"))
        self.assertNotIn(0, ids)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "local.npz"
            np.savez(path, piece_symbols=lex.symbols, piece_merges=lex.merges,
                     alphabet=ru_letters.ALPHABET, dilations=ru_letters.DILATIONS, mean=np.ones(2))
            self.assertEqual(ru_subwords.load(path).encode(sentence), ids)
            self.assertEqual(set(ru_letters.load(path)), {"mean"})

    def test_ctc_preserves_repeated_adjacent_tokens_separated_by_blank(self):
        lex = ru_subwords.learn(["да да да"] * 6, 44)
        word = lex.encode("да")
        labels = [part for i in word + word for part in (i, i, 0)]
        frames = np.eye(len(lex.symbols), dtype="f")[labels]
        self.assertEqual(lex.greedy(frames), "да да")

    def test_subword_search_combines_words_from_different_examples(self):
        vocabulary = ru_subwords.learn(["мама тут", "кот там"] * 10, 50)
        text = "мама там"
        labels = [i for label in vocabulary.encode(text) for i in (0, label, label, 0)]
        frames = np.full((len(labels), len(vocabulary.symbols)), -14., dtype="f")
        frames[np.arange(len(labels)), labels] = 0.
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "lexicon.npz"
            empty = np.array([], dtype="i8")
            np.savez(path, words=["кот", "мама", "там", "тут"], unigrams=[20, 20, 20, 20, 80],
                     pair_ids=empty, pair_counts=empty, tri_ids=empty, tri_counts=empty)
            lm = ru_open_decoder.ContextLexicon(path)
            self.assertEqual(ru_subwords.decode(frames, lm, vocabulary)[0][0], text)
