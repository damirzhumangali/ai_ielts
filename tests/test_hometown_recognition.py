import unittest
from unittest.mock import patch

import numpy as np

import coach_audio
import hometown_recognition as hometown


class HometownVerificationTests(unittest.TestCase):
    def test_only_the_first_home_interview_question_enables_verification(self):
        wav = coach_audio.wave_bytes(np.zeros(16000))
        state = {"topic": "home", "move": "opening", "phase": "interview"}
        with patch.object(coach_audio, "_one", return_value={}) as recognize:
            for change, should_check in (({}, True), ({"phase": "discussion"}, False), ({"phase": "longTurn"}, False),
                                         ({"goal_type": "career"}, False), ({"move": "reason"}, False)):
                coach_audio.listen(wav, "en", {**state, **change})
                self.assertEqual(recognize.call_args.kwargs["verify_origin"], should_check)

    def test_never_converts_questions_or_ordinary_nouns_into_place_names(self):
        with patch.object(hometown.word_dictation, "_search", side_effect=AssertionError("unexpected decode")):
            for text in ("Do I come from Scotland?", "I come from a small family.", "I grew up in a flat.",
                         "I don't live in Warsaw.", "He lives in Santiago.", "I'm from Sofia, but I live in Prague."):
                original = {"text": text, "confirm": True}
                self.assertIs(hometown.review(b"", original, {}), original)

    def test_independent_path_disagreement_keeps_confirmation_even_for_known_places(self):
        frames = np.zeros((45, 41))
        original = {"text": "I live in Athens.", "confirm": True}
        evidence = {"frames": frames, "forward": (["i", "live", "in", "athens"], .3),
                    "reverse": (["i", "lived", "in", "athens"], .25)}
        with patch.object(hometown.multispeaker_acoustic, "scores", side_effect=AssertionError("already disagreed")):
            self.assertIs(hometown.review(b"", original, evidence), original)
