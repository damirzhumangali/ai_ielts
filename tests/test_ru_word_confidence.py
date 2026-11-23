import unittest
from types import SimpleNamespace
from unittest.mock import patch
from pathlib import Path

import numpy as np

import ru_dialogue_search as dialogue
import ru_open_decoder as decoder
import ru_rate_verification as rates
import ru_second_reading as second
import ru_word_confidence as confidence


class WordEvidenceTests(unittest.TestCase):
    def test_unheard_word_invalidates_its_boundary(self):
        self.assertEqual(confidence.matching_words("я люблю чай".split(), "я не люблю чай".split()).tolist(),
                         [True, False, True])
        self.assertEqual(confidence.matching_words("здесь красиво".split(), "здесь красиво сегодня".split()).tolist(),
                         [True, False])

    def test_polarity_alternatives_cross_word_boundaries(self):
        readings = dialogue._polarity_alternatives("мы решили поехать")
        self.assertIn("мы не решили поехать", readings)
        self.assertIn("мы решили не поехать", readings)
        self.assertIn("у меня есть время", dialogue._polarity_alternatives("у меня не есть время"))

    def test_close_polarity_requires_confirmation_even_with_agreement(self):
        text = "мы решили поехать"
        match = decoder.Search(text=text, gap=8., acoustic_gap=4., best_on_both=True, letter_error=.1,
                               other_error=.1, worst_word=.2, other_worst=.2, cost=.1, other_cost=.1,
                               mean_peak=-.2, min_peak=-1., phone_error=.1)
        agreed = (text,) * 7
        confident = dialogue.decide(dialogue.Evidence(match, agreed, .95, .90, np.inf), "")
        self.assertTrue(confident["verifiedWords"])
        uncertain = dialogue.decide(dialogue.Evidence(match, agreed, .95, .90, 0.), "")
        self.assertTrue(uncertain["confirm"])
        self.assertFalse(uncertain.get("verifiedWords"))
        uncertain = dialogue.decide(dialogue.Evidence(match, agreed, .30, .20, 0., rate_supported=True), "")
        self.assertTrue(uncertain["confirm"])

    def test_both_rates_and_each_acoustic_alphabet_must_support_same_words(self):
        text, rival = "можно поехать", "можно не поехать"
        frames = np.zeros((18, 70), dtype="f")
        lm = SimpleNamespace(indices={word: i for i, word in enumerate(text.split())})

        def checked(readings):
            with patch.object(rates, "_reading", side_effect=readings):
                return rates.supports(text, frames, None, None, lm)

        first = (text, (text, rival, text))
        self.assertTrue(checked([first, (text, (rival, text, rival))]))
        self.assertFalse(checked([first, first]))
        self.assertFalse(checked([first, (rival, (text, text, text))]))
        self.assertFalse(checked([(rival, (text, text, text))]))

    def test_second_encoder_preserves_clear_turns_and_challenges_missing_words(self):
        class SmallLexicon:
            indices = {"она": 0, "они": 1, "там": 2, "же": 3}

        options = second._alternatives("она там", SmallLexicon(), ("же",))
        self.assertIn("они там", options)
        self.assertIn("она же там", options)
        self.assertIn("там", options)
        accepted = {"text": "Она там.", "firstPass": True, "confirm": False}
        with patch.object(dialogue, "decide", return_value=accepted), patch.object(dialogue, "search") as search:
            self.assertIs(second.refine(None, "", None, None, None), accepted)
            search.assert_not_called()

    def test_reverse_disagreement_or_an_acoustic_rival_keeps_readback(self):
        text = "она там"
        evidence = SimpleNamespace(match=SimpleNamespace(text=text), leaders=(text,) * 7)
        original = {"text": "Она там.", "confirm": True, "firstPass": False}
        approved = {"text": "Она там.", "confirm": False, "firstPass": True}
        for backward, clear, expected in ((text, True, True), (text, False, False), ("они там", True, False)):
            peers = SimpleNamespace(match=evidence.match, leaders=(text,) * 5 + (backward, text))
            with self.subTest(backward=backward, clear=clear), patch.object(second, "model"), \
                    patch.object(dialogue, "search", return_value=peers), \
                    patch.object(dialogue, "decide", side_effect=[original, approved]), \
                    patch.object(second, "_unchallenged", return_value=clear):
                result = second.refine(evidence, "", None, None, None, secondary=Path(__file__))
                self.assertEqual(result["firstPass"], expected)
                self.assertEqual(bool(result.get("verifiedWords")), expected)

    def test_numeric_evidence_retrains_bundled_threshold(self):
        from scripts.train_ru_word_confidence import ROOT, train
        with np.load(ROOT / "data" / "ru_word_confidence_training.npz", allow_pickle=False) as data:
            rebuilt = train(data)
        for key, value in confidence.model().items():
            np.testing.assert_allclose(rebuilt[key], value, atol=1.e-7)


if __name__ == "__main__":
    unittest.main()
