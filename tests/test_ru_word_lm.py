import unittest

import numpy as np

import ru_word_acoustic as acoustic
import ru_word_lm as lm
import ru_question_language


def phone_frames(seq, ctc):
    path = [acoustic.SILENCE] * 3
    for word in seq:
        for phone in acoustic.phones(word):
            path.extend([acoustic.SILENCE, phone, phone] if ctc else [phone] * 4)
        path.extend([acoustic.SILENCE] * 2)
    matrix = np.full((len(path), len(acoustic.LABELS)), -12., "f")
    matrix[np.arange(len(path)), path] = -.01
    return matrix


class RussianStatisticalDecoderTests(unittest.TestCase):
    def test_unseen_word_path_uses_audio_across_the_whole_utterance(self):
        words = "где твоя мама".split()
        self.assertFalse(ru_question_language.accepts(words))
        for temporal in (False, True):
            scores = phone_frames(words, temporal)
            lex = lm._lexicon(ctc=temporal)
            _, path, _ = lm._search(scores, lex, .58 if temporal else 3.2, ctc=temporal)
            self.assertEqual([lex.words[i] for _, i in path], words)
        self.assertTrue(lm.propose(phone_frames(words, False))["firstPass"])

    def test_different_word_and_source_signals_can_disagree(self):
        scores = phone_frames(["сколько", "тебе", "лет"], True)
        self.assertGreater(lm._ctc_probability(scores, ["сколько", "тебе", "лет"]),
                           lm._ctc_probability(scores, ["сколько", "тебе", "нет"]) + 8)
        # Strong, consistent word-pair priors cannot manufacture a question
        # in a recording with just blank emissions.
        for size in (20, 110):
            blank = np.full((size, len(acoustic.LABELS)), -18., "f")
            blank[:, acoustic.SILENCE] = 0.
            self.assertIsNone(lm.propose(blank, blank[::2]))
        self.assertIsNone(lm.propose(None))

    def test_switching_off_the_second_recognizer_preserves_confirmations(self):
        uncertain = dict(words=["кто", "хочет", "чай"], agreement=True,
                         loss=.2, fit=-.5, worst=.30, margin=.10)
        result = lm._combine(uncertain, None)
        self.assertTrue(result["confirm"])
        self.assertFalse(result["firstPass"])
