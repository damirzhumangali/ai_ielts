import unittest

import numpy as np

import coach_audio
import coach_listening
import server
import starter
import voice_profile


def next_turn(previous, text, **kwargs):
    return server.coach_turn(text, previous["memory"], previous["coachState"], previous["language"],
                             coach_style="edgy", **kwargs)


class VoiceFeedbackTests(unittest.TestCase):
    def test_pitch_and_intensity_within_an_utterance_are_independent_of_mic_gain(self):
        t = np.arange(2 * 16000) / 16000
        envelope = .12 + .075 * np.sin(4 * np.pi * t)
        for excursion, expected in [(0, False), (6, True)]:
            f0 = 150 * 2 ** (excursion * np.sin(3 * np.pi * t) / 12)
            x = np.pad(envelope * np.sin(np.cumsum(2 * np.pi * f0 / 16000)), (3200, 3200))
            for gain in (1, .1):
                self.assertEqual(coach_listening.animated_delivery(x * gain), expected)
        rng = np.random.default_rng(311)
        self.assertFalse(coach_listening.animated_delivery(rng.normal(0, .04, len(t))))

    def test_pronunciation_trial_does_not_make_up_an_ielts_answer(self):
        initial = server.start_coach("en", coach_style="edgy")
        practice = next_turn(initial, "Проверь произношение client")
        self.assertEqual(practice["coachState"]["practice"]["pronunciationWord"], "client")
        for assessment in ("unscored", "has_glide", "needs_glide"):
            result = next_turn(practice, "", spoken_answer=True, pronunciation_trial=assessment)
            state = result["coachState"]["practice"]
            self.assertNotIn("pronunciationWord", state)
            self.assertEqual(state["samples"], [])
            self.assertEqual(state["turn"], 0)
            self.assertTrue(result["text"].endswith("Where are you from?"))
            self.assertRegex(result["text"], "[а-я]")
        with self.assertRaises(ValueError):
            next_turn(initial, "", spoken_answer=True, pronunciation_trial="needs_glide")
        self.assertNotIn("pronunciationWord", next_turn(practice, "I'm from Wellington.")["coachState"]["practice"])

    def test_automatic_correction_requires_audio_and_the_matching_word(self):
        initial = server.start_coach("en", coach_style="edgy")
        text = "I work with a client in London."
        self.assertNotIn("vowel", next_turn(initial, text)["text"])
        evidence = {"client": "needs_glide"}
        reply = next_turn(initial, text, spoken_answer=True, voice_cues=evidence)
        self.assertIn("vowel", reply["text"])
        self.assertNotIn("vowel", next_turn(initial, "I work at a school.", spoken_answer=True, voice_cues=evidence)["text"])
        with self.assertRaises(ValueError):
            next_turn(initial, text, voice_cues=evidence)

    def test_a_lively_delivery_alone_does_not_trigger_a_roast(self):
        initial = server.start_coach("en", coach_style="edgy")
        reply = next_turn(initial, "My grandmother passed away.", spoken_answer=True, voice_cues={"delivery": "animated"})
        self.assertEqual(reply["tone"], "encouraging")
        self.assertFalse(reply.get("aside"))

    def test_playful_voice_lifts_the_ending_without_getting_louder(self):
        t = np.arange(32000) / 16000
        x = np.sin(2 * np.pi * 200 * t) * .2
        sound = voice_profile.change_tempo(coach_audio.wave_bytes(x), tone="playful")
        y = starter.read_wav(sound)
        segment = y[round(.85 * len(y)):round(.95 * len(y))]
        spectrum = abs(np.fft.rfft(segment * np.hanning(len(segment)), n=16000))
        self.assertGreater(spectrum.argmax(), 210)
        self.assertLess(abs(np.std(x) - np.std(y)), .01)
