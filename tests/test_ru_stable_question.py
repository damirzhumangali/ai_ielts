import unittest
from unittest.mock import patch

import numpy as np

import ru_stable_question as stable


class StableQuestionTests(unittest.TestCase):
    def test_optional_address_only(self):
        common = ("сколько", "секунд", "в", "двух", "минутах")
        self.assertEqual(stable._central_agreement([("подскажи",) + common, ("ну",) + common]), common)
        for change in [("сколько", "секунд", "в", "пяти", "минутах"),
                       ("сколько", "минут", "в", "двух", "часах")]:
            self.assertFalse(stable._central_agreement([common, change]))
        self.assertFalse(stable._central_agreement([("я", "хочу", "кофе"), ("я", "не", "хочу", "кофе")]))

    def test_competing_transcripts_preserve_scope(self):
        words = ("скажи", "я", "хочу", "кофе")
        rivals = stable._rivals(words)
        self.assertIn(("скажи", "я", "не", "хочу", "кофе"), rivals)
        self.assertIn(("скажи", "я", "хочу", "чай"), rivals)
        self.assertIn(("япония", "я", "хочу", "кофе"), rivals)
        self.assertIn(words + ("сегодня",), rivals)

    def test_one_speed_view_with_different_country_blocks_send(self):
        base = ("какая", "столица", "китая")
        changed = ("какая", "столица", "канады")
        scores = np.zeros((50, 34), dtype="f")
        with (patch.object(stable, "_path", side_effect=[base] * 5 + [changed]),
              patch.object(stable, "_margin", return_value=15.),
              patch.object(stable.ru_letters, "log_probabilities", return_value=scores),
              patch.object(stable.ru_letters, "both_scores", return_value=(scores, scores))):
            self.assertIsNone(stable.propose(scores, scores, scores, {}))
