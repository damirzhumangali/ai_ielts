import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import ru_letter_beam as beam
import ru_letters
import russian_voice


def spelling(text):
    labels = [0]
    for char in text:
        index = ru_letters.ALPHABET.index(char)
        labels.extend((index, index, 0))
    frames = np.full((len(labels), len(ru_letters.ALPHABET)), -13., np.float32)
    frames[np.arange(len(labels)), labels] = 0.
    return frames


class LetterBeamTests(unittest.TestCase):
    def test_recognizes_an_unseen_word_pair_and_a_double_letter(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "words.npz"
            np.savez(path, words=["расскажи", "маме"], unigrams=[20, 15, 30],
                     pair_ids=[], pair_counts=[])
            frames = spelling("расскажи маме")
            choices = beam.decode(frames, beam.Lexicon(path))
            self.assertEqual(choices[0][0], "расскажи маме")
            self.assertEqual(beam.alignment(frames, choices[0][0])[:2], (0., 0.))

    def test_long_alignment_can_visit_more_than_127_states(self):
        text = " ".join(["расскажи"] * 10)
        self.assertEqual(beam.alignment(spelling(text), text)[:2], (0., 0.))

    def test_short_unconfirmed_spelling_always_needs_readback(self):
        evidence = beam.Evidence("он поет", 8., .1, .1, 0., 0., 0., -.3)
        self.assertTrue(beam.decision(evidence)["confirm"])
        self.assertFalse(beam.decision(evidence)["firstPass"])

    def test_borderline_spelling_requires_both_networks_to_hear_every_word(self):
        primary = beam.Evidence("ты будешь дома", 1.5, .2, .7, .2, .4, .8, -.7)
        conflict = beam.Evidence("вы будете дома", 1.8, .2, .7, .2, .4, .8, -.7)
        for other, expected_first in [(primary, True), (conflict, False), (None, False)]:
            with (self.subTest(other=other), patch.object(beam, "evidence", side_effect=[primary, other]),
                  patch.object(beam, "_weights"), patch.object(beam, "_verification_weights"),
                  patch.object(ru_letters, "log_probabilities")):
                result = beam.propose(np.zeros((20, 70)), np.zeros((10, 30)))
                self.assertEqual(result["firstPass"], expected_first)
                self.assertEqual(result["confirm"], not expected_first)

    def test_conflicting_word_and_letter_hypotheses_are_read_back(self):
        known = {"text": "Ты хотел чай?", "confidence": .85, "confirm": True}
        letters = {"text": "Ты хотела чай?", "confidence": .96, "firstPass": True, "confirm": False}
        with (patch.object(russian_voice.starter, "read_wav", return_value=np.zeros(3000)),
              patch.object(russian_voice, "_extract", return_value=(None, .2)),
              patch.object(russian_voice, "_template_result", return_value={"text": ""}),
              patch.object(russian_voice.ru_word_acoustic, "analysis", return_value=(None, None)),
              patch.object(russian_voice, "_word_result", return_value=known),
              patch.object(beam, "propose", return_value=letters)):
            heard = russian_voice.recognize(b"wav")
        self.assertTrue(heard["confirm"])
        self.assertFalse(heard["firstPass"])
