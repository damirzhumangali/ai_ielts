import unittest

import numpy as np

import english_answer_lattice as lattice
import english_word_evidence as evidence


class EnglishAnswerLatticeTests(unittest.TestCase):
    def test_content_contrasts_survive_the_word_search_vocabulary(self):
        self.assertIn("county", lattice.consonant_rivals("country"))
        self.assertIn("country", lattice.consonant_rivals("county"))
        self.assertNotIn("country", lattice.consonant_rivals("country"))

    def test_word_paths_can_recover_an_interior_omission(self):
        heard = ("i", "like", "near", "the", "river")
        other = ("we", "like", "walking", "near", "the", "river")
        edit = (2, 2, ("walking",))
        self.assertIn(edit, lattice.segments(heard, other))
        self.assertEqual(
            lattice.apply(heard, edit), ("i", "like", "walking", "near", "the", "river")
        )

    def test_polarity_rivals_cover_reduced_positive_and_negative_modals(self):
        positive = ("i", "should've", "visited", "yesterday")
        self.assertIn(
            ("i", "shouldn't", "have", "visited", "yesterday"),
            evidence.alternatives(positive),
        )

    def test_optional_excerpt_contains_only_consecutive_supported_words(self):
        chosen = ("last", "weekend", "i", "went", "horse", "riding", "with", "friends")
        good = np.full(len(chosen), 0.98)
        local = np.ones((len(chosen), 42))
        good[:3] = 0.25
        local[-2:, 38] = -1
        self.assertEqual(
            lattice.excerpt_candidate(chosen, good, local), "went horse riding"
        )

    def test_negated_answer_is_ineligible_for_the_optional_excerpt(self):
        chosen = ("i", "don't", "like", "horse", "riding")
        self.assertEqual(
            lattice.excerpt_candidate(chosen, np.ones(5), np.ones((5, 42))), ""
        )

    def test_model_dimensions_match_sentence_and_word_features(self):
        model = lattice.weights()
        self.assertEqual(model["rank"].shape, (36,))
        self.assertEqual(model["wrank"].shape, (80,))
        self.assertEqual(model["wcenter"].shape, (42,))
