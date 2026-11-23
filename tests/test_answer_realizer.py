import unittest
from unittest.mock import patch

import numpy as np

from answer_realizer import Fact, RELATIONS, _distribution, _model, realize


class SurfaceGeneration(unittest.TestCase):
    def test_new_names_and_quantities_are_copied_into_distinct_sentences(self):
        # Deliberately invented arguments absent from the training vocabulary.
        facts = (Fact("capital", "Polvenne", "Sta. Qorai"),
                 Fact("larger", "741.678 quibits", "210.077 quibits"),
                 Fact("part_of", "a lomdrit", "a zensor"),
                 Fact("causes", "thimbling", "argelization"))
        for fact in facts:
            with self.subTest(fact=fact):
                responses = [realize(fact, variant=i) for i in range(3)]
                self.assertEqual(len(set(responses)), 3)
                for response in responses:
                    self.assertIn(fact.subject.lower(), response.lower())
                    self.assertIn(fact.object.lower(), response.lower())

    def test_every_relation_handles_explicit_negation_without_asserting_the_converse(self):
        for relation in RELATIONS:
            verb = ("discover", "discovered", "discovered") if relation == "action" else None
            fact = Fact(relation, "Maven", "Lorn", polarity=False, verb=verb)
            with self.subTest(relation=relation):
                for i in range(3):
                    answer = realize(fact, i)
                    self.assertTrue(answer.startswith("No, "))
                    self.assertRegex(answer.lower(), r"not\b|n't\b")
                    self.assertIn("Maven", answer)
                    self.assertIn("Lorn", answer)

    def test_question_polarity_and_number_agreement(self):
        self.assertTrue(realize(Fact("capital", "Polvenne", "Sta. Qorai", True)).startswith("Yes, "))
        for i in range(4):
            self.assertNotIn(" is ", realize(Fact("common_kind", "a dax and a fimp", "plivs"), i))
        currency = Fact("uses_currency", "the Netherlands", "the euro")
        for i in range(3):
            self.assertNotIn("Netherlands use ", realize(currency, i))

    def test_arguments_are_opaque_to_grammar_and_preserve_punctuation(self):
        answer = realize(Fact("before", "Aero-31.7", "Lot No. 6"))
        self.assertIn("Aero-31.7", answer)
        self.assertIn("Lot No. 6", answer)
        self.assertIn("U.S.", realize(Fact("located_in", "Toledo", "the U.S.")))

    def test_emission_is_grounded_even_if_language_model_rank_changes(self):
        ids, _ = _model()
        scores = _distribution(0, 0)
        self.assertAlmostEqual(float(np.exp(scores).sum()), 1., places=5)
        self.assertGreater(float(scores.max()-scores.min()), 1.)
        flipped = np.zeros(len(ids), dtype="f")
        flipped[ids["city"]] = 8.
        with patch("answer_realizer._distribution", return_value=flipped):
            answer = realize(Fact("capital", "Lyra", "Keld"))
        self.assertIn("Lyra", answer)
        self.assertIn("Keld", answer)
        self.assertIn("city", answer)
        self.assertIn("capital", answer)
