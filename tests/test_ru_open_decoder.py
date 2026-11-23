from pathlib import Path
from dataclasses import replace
import tempfile
import unittest

import numpy as np

import ru_letter_beam
import ru_letters
import ru_open_decoder as speech
import ru_phone_beam
import ru_word_acoustic


def acoustic_fixture(alphabet_size, labels):
    path = [0]
    for label in labels:
        path.extend((label, label, 0))
    scores = np.full((len(path), alphabet_size), -16., dtype=np.float32)
    scores[np.arange(len(path)), path] = 0.
    return scores


class FreeRussianSpeechTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        path = Path(folder.name) / "words.npz"
        # No training bigram or trigram contains the test sequence.
        np.savez(path, words=["кот", "там", "том"], unigrams=[100, 90, 90, 130],
                 pair_ids=np.array([], dtype="i8"), pair_counts=np.array([], dtype="i4"),
                 tri_ids=np.array([], dtype="i8"), tri_counts=np.array([], dtype="i4"))
        self.lex = speech.ContextLexicon(path)

    def test_new_sequence_is_possible_in_both_acoustic_alphabets(self):
        text = "кот там"
        characters = [ru_letters.ALPHABET.index(char) for char in text]
        letters = acoustic_fixture(len(ru_letters.ALPHABET), characters)
        self.assertEqual(ru_letter_beam.decode(letters, self.lex)[0][0], text)
        # The final and initial /т/ need a blank across the inferred word boundary.
        sounds = [phone for word in text.split() for phone in ru_word_acoustic.phones(word)]
        phones = acoustic_fixture(len(ru_word_acoustic.LABELS), sounds)
        self.assertEqual(ru_phone_beam.decode(phones, ru_phone_beam.Pronunciations(self.lex))[0][0], text)

    def test_unseen_continuations_have_a_finite_score(self):
        self.assertTrue(np.isfinite(self.lex.prior("там кот")))
        self.assertEqual(self.lex.prior("гамак"), -np.inf)

    def test_short_conversation_turn_requires_matching_independent_searches(self):
        match = speech.Search("кот там", gap=1.5, acoustic_gap=.6, best_on_both=True,
                              letter_error=.2, other_error=.2, worst_word=.5, other_worst=.8,
                              cost=.25, other_cost=.3, mean_peak=-.4, phone_error=.15, min_peak=-2.)
        words = (match.text,) * 3
        self.assertTrue(speech.decide(match, leaders=words)["firstPass"])
        self.assertTrue(speech.decide(match, leaders=(match.text, match.text, "кот том"))["confirm"])
        self.assertTrue(speech.decide(replace(match, min_peak=-6.), leaders=words)["confirm"])

    def test_rescoring_disagreement_can_require_confirmation(self):
        match = speech.Search("кот там том", gap=3., acoustic_gap=-1., best_on_both=True,
                              letter_error=.2, other_error=.25, worst_word=.5, other_worst=.8,
                              cost=.25, other_cost=.3, mean_peak=-.4, phone_error=.15, min_peak=-2.)
        self.assertTrue(speech.decide(match, leaders=(match.text, match.text, "кот там кот"))["confirm"])

    def test_polite_and_negative_questions_keep_their_content(self):
        self.assertEqual(speech.display("вы можете читать по французски"), "Вы можете читать по-французски?")
        self.assertEqual(speech.display("разве ты не читаешь"), "Разве ты не читаешь?")


if __name__ == "__main__":
    unittest.main()
