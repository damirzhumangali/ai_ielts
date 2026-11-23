import unittest
from dataclasses import replace
from unittest.mock import patch

import numpy as np

import ru_letter_beam as beam
import ru_lesson_consensus as lesson


class LessonConsensusTests(unittest.TestCase):
    def test_content_removes_addresses_but_preserves_polarity_and_quantities(self):
        phrase = "можешь подсказать а я не хочу два билета".split()
        self.assertEqual(lesson.content(phrase), ("я", "не", "хочу", "два", "билета"))
        self.assertNotEqual(lesson.content(phrase), lesson.content("я хочу два билета".split()))

    def test_alternatives_include_an_unmodeled_negation_and_competing_slot(self):
        alternatives = dict(lesson._alternatives(("скажи", "как", "мне", "стать", "пилотом")))
        self.assertEqual(alternatives[("скажи", "как", "не", "стать", "пилотом")], "polarity")
        self.assertIn(("скажи", "как", "мне", "стать", "врачом"), alternatives)

    def test_supported_words_still_need_to_beat_a_nearer_negative_reading(self):
        clear = lesson.Fit(.1, .2, .2, .8, .6, .1, .2, .3, 3.,
                           {"word": 8., "short insertion": 20., "polarity": 3.}, 4)
        self.assertTrue(lesson._supported(clear, clear))
        negative = replace(clear, rival_margins={**clear.rival_margins, "polarity": -4.})
        self.assertFalse(lesson._supported(clear, negative))

    def test_disagreement_on_a_content_word_cannot_submit(self):
        observed = np.zeros((64, 70), dtype="f")
        phones = np.zeros((32, 29), dtype="f")
        with (patch.object(lesson.ru_letters, "log_probabilities", return_value=phones),
              patch.object(beam, "_weights", return_value={}),
              patch.object(beam, "_verification_weights", return_value={}),
              patch.object(lesson.ru_ctc, "best_path",
                           side_effect=[("я хочу чай".split(), 0), ("я не хочу чай".split(), 0)])):
            self.assertIsNone(lesson.propose(observed, phones))

    def test_ctc_trace_keeps_the_lexical_boundary_after_a_vocative(self):
        spelling = "скажи как"
        symbols = [beam.SYMBOLS[c] for c in spelling]
        labels = [v for label in symbols for v in (0, label, label)]
        scores = np.full((len(labels), len(beam.ALPHABET)), -20., dtype="f")
        scores[np.arange(len(labels)), labels] = 0.
        tokens, chain, states = beam.aligned_states(scores, spelling)
        self.assertEqual(tokens.tolist(), symbols)
        self.assertEqual(chain[states].tolist(), labels)

    def test_a_well_heard_content_word_cannot_be_discarded_as_an_address(self):
        def scores(sequence, count):
            ids = [label for symbol in sequence for label in (0, symbol, symbol)]
            value = np.full((len(ids), count), -10., dtype="f")
            value[np.arange(len(ids)), ids] = 0.
            return np.pad(value, ((0, 32 - len(ids)), (0, 0)), constant_values=-10.)

        for word, discarded in (("шахматы", True), ("кстати", False)):
            letters = scores(lesson._spelling((word,)), len(beam.ALPHABET))
            phones = scores(lesson._pronunciation((word,)), len(lesson.acoustic.LABELS))
            self.assertEqual(lesson.prefix_has_content([letters, letters], letters, phones, 32), discarded)

    def test_opposite_preference_must_be_distinguishable_by_sound(self):
        negative = ("мы", "не", "хотим", "кофе")
        sequence = [label for symbol in lesson._pronunciation(negative) for label in (0, symbol, symbol)]
        phones = np.full((len(sequence), len(lesson.acoustic.LABELS)), -8., dtype="f")
        phones[np.arange(len(sequence)), sequence] = 0.
        self.assertTrue(lesson.polarity_supported(negative, phones))
        self.assertFalse(lesson.polarity_supported(("мы", "хотим", "кофе"), phones))
