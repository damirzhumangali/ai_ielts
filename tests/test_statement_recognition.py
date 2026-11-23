import unittest
from unittest.mock import patch

import numpy as np

import statement_recognition as recognizer


class EnglishStatementTests(unittest.TestCase):
    def test_incompatible_optional_calibration_preserves_previous_transcript(self):
        old = {'text':'I go walking.', 'confirm':True, 'confidence':.6}
        with patch.object(recognizer,'policy',return_value=None), patch.object(recognizer,'readings') as word_search:
            self.assertIs(recognizer.review(np.zeros(16000),old,{}),old)
            word_search.assert_not_called()

    def test_already_verified_question_does_not_enter_statement_search(self):
        old = {'text':'What time is it?', 'firstPass':True, 'confirm':False, 'confidence':.91}
        with patch.object(recognizer,'readings') as word_search:
            self.assertIs(recognizer.review(np.zeros(16000),old,{}),old)
            word_search.assert_not_called()

    def test_negation_and_tense_are_acoustic_competitors_for_novel_phrases(self):
        choices = recognizer.rivals(('i','want','to','go','skating'))
        self.assertIn(('i',"won't",'go','skating'),choices)
        self.assertIn(('i','wanted','to','go','skating'),choices)

    def test_shipped_calibration_matches_acoustic_and_spelling_features(self):
        weights = recognizer.policy()
        self.assertIsNotNone(weights)
        self.assertEqual(weights['rank'].shape, (23,))
        self.assertEqual(weights['gate'].shape, (24,))
        self.assertTrue(np.all(weights['scale'] > 0))
