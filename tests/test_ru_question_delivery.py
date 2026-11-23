import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import coach_bridge
import ru_conversation_intent
import ru_question_delivery as delivery
import ru_second_reading


class DeliveryTests(unittest.TestCase):
    def test_marks_question_without_changing_confirmation_or_words(self):
        utterance = {"text": "С тобой пойдёт сестра.", "confirm": True, "firstPass": False, "confidence": .85}
        time = np.arange(12000) / 16000
        voiced = np.sin(2 * np.pi * 140 * time) * np.sin(np.pi * time / .75) ** 2
        raw = np.pad(voiced.astype("f"), (4000, 4000))
        contour = delivery.pitch_contour(raw)
        self.assertEqual(contour.shape, (70,))
        self.assertTrue(np.isfinite(contour).all())
        weights = dict(pitch_center=contour, pitch_scale=np.ones(70), pitch_weights=np.r_[np.zeros(70), 1.])
        with patch.object(delivery, "model", return_value=weights), patch.object(delivery, "lexical_logit", return_value=2.):
            result = delivery.restore(utterance, raw)
            self.assertEqual(result, {**utterance, "text": "С тобой пойдёт сестра?"})
            self.assertIs(delivery.restore(utterance, np.zeros(16000, dtype="f")), utterance)
        self.assertTrue(utterance["text"].endswith("."))

    def test_preserves_explicit_punctuation_and_single_word_controls(self):
        with patch.object(delivery, "model", side_effect=AssertionError("unexpected classifier call")):
            for text in ("Где ты живёшь?", "Да.", "Повтори!", ""):
                item = {"text": text}
                self.assertIs(delivery.restore(item, np.zeros(1600, dtype="f")), item)

    def test_personal_experience_uses_variable_activity_and_place(self):
        example = ru_conversation_intent.answer("А вы когда-нибудь ездили в Выборг?")
        self.assertIn("Я не ездил в Выборг", example)
        reply = ru_conversation_intent.answer("Ты катался на велосипеде?")
        self.assertIn("не катался на велосипеде", reply)
        self.assertIsNone(ru_conversation_intent.answer("Мой брат катался на велосипеде."))
        self.assertIsNone(ru_conversation_intent.answer("Ты катался на велосипеде."))

    def test_unknown_question_with_an_unresolved_place(self):
        answer = coach_bridge.ask("Что там происходило?", None)
        self.assertFalse(answer["understood"])
        self.assertIn("место", answer["text"])
        self.assertEqual(answer["memory"]["unanswered"], "Что там происходило?")

    def test_secondary_hypothesis_requires_spoken_confirmation(self):
        hypothesis = SimpleNamespace(match=SimpleNamespace(text="там растут деревья"), leaders=())
        first = {"text": "Там растут деревья.", "firstPass": True, "confidence": .98}
        with patch.object(ru_second_reading, "model", return_value=object()), \
                patch.object(ru_second_reading.dialogue, "search", return_value=hypothesis), \
                patch.object(ru_second_reading.dialogue, "decide", return_value=first):
            result = ru_second_reading.readback(None, "", None, None, None)
        self.assertEqual(result["text"], first["text"])
        self.assertTrue(result["confirm"])
        self.assertFalse(result["firstPass"])
