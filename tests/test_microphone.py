"""Local capture regressions; run python3 -m unittest discover -s tests."""
import json
import unittest
from unittest.mock import patch

import numpy as np

import server
import starter
import starter_tts
import voice


class MicrophoneRecognitionTests(unittest.TestCase):
    def test_confirmation_commands_and_readback_are_distinct(self):
        for speaker in ("slt", "bdl"):
            for line in (*starter.CONFIRM_COMMANDS, "Is that right?", "No milk, please. Is that right?", "Turn right."):
                with self.subTest(speaker=speaker, line=line):
                    result = server.recognize_reply(starter_tts.synthesize(line, speaker=speaker), "voice_confirm")
                    if line in starter.CONFIRM_COMMANDS:
                        self.assertEqual(result["text"], line)
                        self.assertGreaterEqual(result["confidence"], .82)
                    else:
                        self.assertEqual(result["text"], "")

    def test_cashiers_question_does_not_fill_the_place_slot(self):
        for speaker in ("slt", "bdl"):
            wav = starter_tts.synthesize("For here or to go?", speaker=speaker)
            with self.subTest(speaker=speaker), patch.object(
                    voice, "recognize", return_value={"text": "For here, please.", "confidence": .98}):
                reply = server.recognize_reply(wav, "cafe_place")
                self.assertEqual((reply["text"], reply["reason"]), ("", "teacher_echo"))

    def test_opposite_order_choices_from_two_recognizers_require_confirmation(self):
        for state, spoken, personal_guess in (
                ("cafe_milk", "No, thanks.", "Yes, please."),
                ("cafe_milk_last", "Milk, please.", "Without milk, please."),
                ("cafe_order", "Coffee, please.", "Tea, please."),
                ("cafe_place", "To go, please.", "For here, please.")):
            with self.subTest(spoken=spoken), patch.object(
                    voice, "recognize", return_value={"text": personal_guess, "confidence": .96}):
                reply = server.recognize_reply(starter_tts.synthesize(spoken), state)
                self.assertEqual(reply, {"text": "", "confidence": 0.0, "reason": "unrecognized"})

    def test_equivalent_wording_keeps_the_personal_transcript(self):
        personal = {"text": "No, thank you.", "confidence": .96}
        with patch.object(voice, "recognize", return_value=personal):
            reply = server.recognize_reply(starter_tts.synthesize("Without milk, please."), "cafe_milk")
        self.assertEqual(reply, personal)

    def test_quiet_supported_phrase_after_long_wait_reaches_decoder(self):
        # No personal recording or microphone permission is needed for this fixture.
        original = starter.read_wav(starter_tts.synthesize("Goodbye!"))
        reply = starter.recognize(voice._wav(original))
        self.assertEqual(reply["text"], "Goodbye!")
        quiet = np.pad(original * .004, (16000, 32000))
        self.assertEqual(starter.recognize(voice._wav(quiet))["text"], reply["text"])

    def test_flat_mic_and_click_are_reported_before_recognition(self):
        constant = np.full(3 * 16000, .02)
        click = constant.copy()
        click[18000:18002] = .8
        noise = np.random.default_rng(11).normal(0, .002, len(constant))
        with patch.object(starter, "match_audio", side_effect=AssertionError("unexpected recognition")):
            for x in (constant, click, noise):
                result = starter.recognize(voice._wav(x))
                self.assertEqual(result.get("reason"), "silence")
                self.assertFalse(result["text"])
                self.assertNotIn("suggestion", result)

    def test_background_estimated_from_margins_preserves_phrase(self):
        original = starter.read_wav(starter_tts.synthesize("Goodbye!"))
        capture = np.pad(original * .25, (22000, 20000))
        capture += np.random.default_rng(91).normal(.003, .0007, len(capture))
        self.assertEqual(starter.recognize(voice._wav(capture))["text"], "Goodbye!")

    def test_rejected_proposal_never_becomes_an_automatic_answer(self):
        raw = starter_tts.synthesize("Goodbye!")
        settings = json.loads((starter.BASE / "models/starter_gate.json").read_text())
        near = ("Goodbye!", settings["max_cost"] * 1.04, max(.9, 4 * settings["min_margin"]))
        with patch.object(starter, "match_audio", return_value=near):
            result = starter.recognize(raw)
        self.assertEqual(result["text"], "")
        self.assertEqual(result["suggestion"], "Goodbye!")
        self.assertEqual(result["reason"], "unrecognized")
        distant = ("Goodbye!", settings["max_cost"] * 3.0, .01)
        with patch.object(starter, "match_audio", return_value=distant):
            self.assertNotIn("suggestion", starter.recognize(raw))


if __name__ == "__main__":
    unittest.main()
