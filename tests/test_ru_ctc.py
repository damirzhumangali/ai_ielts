import unittest
from unittest.mock import patch

import numpy as np

import ru_ctc
import ru_question_language
import ru_word_acoustic
import russian_voice


class RussianTemporalTests(unittest.TestCase):
    def test_blank_timing_preserves_a_new_combination_of_words(self):
        words = ["я", "не", "хочу", "играть", "в", "шахматы"]
        labels = [0, 0]
        for word in words:
            for phone in ru_word_acoustic.phones(word):
                labels.extend((phone, phone, 0))
        labels.extend((0, 0))
        frames = np.full((len(labels), len(ru_word_acoustic.LABELS)), -9., dtype="f")
        frames[np.arange(len(labels)), labels] = 0.
        result = ru_ctc.propose(frames)
        self.assertEqual(result["text"], ru_question_language.display(words))
        self.assertTrue(result["firstPass"])

    def test_no_transcript_for_only_blanks(self):
        frames = np.full((80, len(ru_word_acoustic.LABELS)), -20., dtype="f")
        frames[:, 0] = 0.
        self.assertIsNone(ru_ctc.propose(frames))

    def test_conflicting_country_or_negation_is_read_back(self):
        left = {"text":"Я хочу чай.", "confidence":.96, "firstPass":True, "confirm":False}
        right = {**left, "text":"Я не хочу чай."}
        result = russian_voice._select_words([left, right])
        self.assertTrue(result["confirm"])
        self.assertFalse(result["firstPass"])

    def test_agreement_between_two_uncertain_transcripts_keeps_confirmation(self):
        tentative = {"text":"Мне нравится читать.", "confidence":.84, "confirm":True, "firstPass":False}
        with (patch.object(russian_voice.starter, "read_wav", return_value=np.zeros(3000)),
              patch.object(russian_voice, "_extract", return_value=(None, .2)),
              patch.object(russian_voice, "_template_result", return_value={"text":""}),
              patch.object(ru_word_acoustic, "analysis", return_value=(None, None)),
              patch.object(ru_word_acoustic, "recognize_from_scores", return_value=tentative),
              patch.object(ru_ctc, "propose", return_value=tentative)):
            answer = russian_voice.recognize(b"fixture")
        self.assertTrue(answer["confirm"])
        self.assertFalse(answer["firstPass"])
