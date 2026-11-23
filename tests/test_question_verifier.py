import unittest
from unittest.mock import patch

import numpy as np

import question_verifier as verifier
import talk_recognition
import word_dictation


class AcousticQuestionVerification(unittest.TestCase):
    def test_competing_word_orders_are_scored_against_the_same_audio(self):
        labels = ["pau", "a", "b", "c"]
        frames = np.full((6, len(labels)), -8., dtype="f")
        frames[np.arange(6), [1, 1, 2, 2, 3, 3]] = 0.
        forms = {"first": (("a",),), "second": (("c",), ("b",)), "third": (("c",),)}
        with patch.object(verifier, "_word_forms", side_effect=forms.__getitem__):
            costs = verifier.alignment_costs(frames, ["first second third?", "third second first?"], labels)
        self.assertEqual(costs[0], 0.)
        self.assertGreater(costs[1], 1.)

    def test_alternative_subjects_and_polarities_compete(self):
        variants = set(verifier._contrast_words(("can", "you", "swim")))
        self.assertIn(("can", "i", "swim"), variants)
        self.assertIn(("can't", "you", "swim"), variants)

    def test_spectral_consensus_requires_clear_polarity_and_possessive(self):
        target = "Can you find my dog?"
        words = verifier.wording(target)
        frames = np.tile([-2., 0.], (30, 1)).astype("f")
        model = {"labels": np.array(["pau", "a"])}
        for competing in ("can you find your dog", "can't you find my dog", None):
            with self.subTest(competing=competing):
                def costs(_, forms, labels):
                    self.assertIn("can you find your dog", forms)
                    self.assertIn("can't you find my dog", forms)
                    return np.array([0. if i == 0 else .04 if text == competing else .20
                                     for i, text in enumerate(forms)])

                with (patch.object(verifier.starter, "_spectrum", return_value=frames),
                      patch.object(verifier.multispeaker_acoustic, "scores", return_value=frames),
                      patch.object(word_dictation, "_acoustic_frames", return_value=frames),
                      patch.object(word_dictation, "_search", return_value=words),
                      patch.object(verifier, "candidates", return_value=[(target, .25)]),
                      patch.object(verifier, "alignment_costs", side_effect=costs),
                      patch.object(verifier, "_prior", return_value=0.)):
                    accepted = verifier._multispeaker_confirmation(None, words, [words], [target], len(frames), model)
                self.assertEqual(accepted, competing is None)

    def test_spoken_requests_and_statements_keep_distinct_punctuation(self):
        self.assertTrue(word_dictation.asks_question(["i", "was", "wondering", "where", "you", "live"]))
        self.assertFalse(word_dictation.asks_question(["i'd", "like", "to", "travel"]))

    def test_tentative_accented_reading_stays_in_readback_after_review(self):
        def fallback(sound, recognized, vocabulary, awaiting, evidence):
            evidence["multispeakerFallback"] = ("where", "is", "it")
            return {"text": "Where is it?", "confirm": True}

        with (patch.object(talk_recognition, "_recognize_prepared", side_effect=fallback),
              patch.object(talk_recognition.starter, "read_wav", return_value=np.ones(16000)),
              patch.object(talk_recognition.starter, "prepare_mic", return_value=np.ones(16000)),
              patch.object(verifier, "review", return_value={"text": "Where is it?", "firstPass": True, "confirm": False})):
            result = talk_recognition.recognize(b"")
        self.assertTrue(result["confirm"])
        self.assertFalse(result.get("firstPass"))
