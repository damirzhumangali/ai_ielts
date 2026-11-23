import io
import unittest
from unittest.mock import patch
import wave

import numpy as np

import native_lines
import ru_teacher_voice
import starter_tts
from voice_profile import _pitch_hz


def samples(blob):
    with wave.open(io.BytesIO(blob)) as source:
        assert source.getparams()[:3] == (1, 2, starter_tts.RATE)
        return np.frombuffer(source.readframes(source.getnframes()), "<i2")


class CoachVoiceTests(unittest.TestCase):
    def test_complete_recordings_require_the_exact_transcript(self):
        english = native_lines.exact_recording("Where are you from?")
        self.assertEqual(english.audio(), (native_lines.ROOT / "data/native_lines/370703.mp3").read_bytes())
        self.assertIsNone(native_lines.exact_recording("Where are you from next?"))
        self.assertIsNone(native_lines.exact_recording("Nice to meet you. Where are you from?"))
        russian = ru_teacher_voice._whole_recording(466968)
        greeting = samples(starter_tts.synthesize_coach("Привет! Откуда ты?", russian="own"))
        np.testing.assert_array_equal(greeting[:len(russian)], russian)
        self.assertGreater(len(greeting), len(russian) + starter_tts.RATE // 2)

    def test_a_new_russian_question_uses_the_trained_local_units(self):
        with patch("russian_synthesis.render", side_effect=AssertionError("formant fallback")), \
             patch("subprocess.run", side_effect=AssertionError("external speech engine")):
            answer = samples(starter_tts.synthesize_coach("Как проводишь выходные в своём городе?", russian="own"))
        self.assertGreater(np.max(np.abs(answer.astype(int))), 4000)
        self.assertGreater(len(answer), starter_tts.RATE)

    def test_question_raises_pitch_on_the_same_words(self):
        def tail_pitch(mark):
            pcm = samples(starter_tts.synthesize_coach("You are ready" + mark))
            sound = pcm.astype(float) / 32768
            end = np.flatnonzero(abs(sound) > .006)[-1] + 1
            return _pitch_hz(sound[max(0, end - 3600):end])

        self.assertGreater(tail_pitch("?"), 1.06 * tail_pitch("."))

    def test_tone_changes_pace_and_punctuation_sets_the_pause(self):
        def silence_between_words(pcm):
            return np.max(np.diff(np.flatnonzero(pcm))) / starter_tts.RATE

        phrase = "Are you ready? Let us begin."
        playful = samples(starter_tts.synthesize_coach(phrase, "playful"))
        neutral = samples(starter_tts.synthesize_coach(phrase))
        warm = samples(starter_tts.synthesize_coach(phrase, "encouraging"))
        self.assertLess(len(playful), len(neutral))
        self.assertGreater(len(warm), 1.08 * len(neutral))
        with_comma = samples(starter_tts.synthesize_coach("Are you ready, let us begin."))
        self.assertGreater(silence_between_words(neutral) - silence_between_words(with_comma), .08)

    def test_mixed_turn_switches_in_both_directions(self):
        sample = np.arange(1, 641, dtype="<i2")
        with patch.object(starter_tts, "_russian_coach_clip", return_value=sample) as russian:
            result = samples(starter_tts.synthesize_coach("Скажи: «Are you ready?» И послушай."))
        self.assertEqual([call.args[0] for call in russian.call_args_list], ["Скажи: «", "И послушай."])
        np.testing.assert_array_equal(result[:len(sample)], sample)
        np.testing.assert_array_equal(result[-len(sample):], sample)
        self.assertGreater(len(result), 2 * len(sample) + .3 * starter_tts.RATE)

    def test_own_voice_does_not_require_system_tools_and_replaces_a_missing_voice(self):
        line = "Послушай: «Are you ready?» Теперь ответь."
        with patch("subprocess.run", side_effect=AssertionError("system voice called")):
            own = samples(starter_tts.synthesize_coach(line, russian="own"))
            self.assertGreater(len(own), 2 * starter_tts.RATE)
        with patch.object(starter_tts, "_russian_reader", side_effect=ValueError("Голос недоступен.")):
            np.testing.assert_array_equal(samples(starter_tts.synthesize_coach(line)), own)
            self.assertGreater(len(samples(starter_tts.synthesize_coach("Try again."))), 1600)

    def test_own_russian_articulation_and_prosody(self):
        def render(text, tone="neutral"):
            return samples(starter_tts.synthesize_coach(text, tone, russian="own"))

        first, second = render("шесть"), render("жесть")
        self.assertFalse(np.array_equal(first, second))
        self.assertTrue(np.max(abs(first)) > 5000)
        self.assertFalse(np.array_equal(render("рука́"), render("ру́ка")))
        self.assertFalse(np.array_equal(render("Ты готов."), render("Ты готов?")))
        self.assertGreater(len(render("Повтори вопрос.", "encouraging")),
                           len(render("Повтори вопрос.", "playful")))
        np.testing.assert_array_equal(render("Мне 12"), render("Мне двенадцать"))

    def test_invalid_tone_and_oversized_turn_fail_before_synthesis(self):
        with self.assertRaises(ValueError):
            starter_tts.synthesize_coach("Hello", "missing")
        with self.assertRaises(ValueError):
            starter_tts.synthesize_coach("word " * 700)
        with self.assertRaises(ValueError):
            starter_tts.synthesize_coach("...")


if __name__ == "__main__":
    unittest.main()
