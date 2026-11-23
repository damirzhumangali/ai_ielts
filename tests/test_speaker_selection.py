import unittest

import numpy as np

import dialog
import starter
import starter_tts


class LessonSpeakerTests(unittest.TestCase):
    def test_second_speaker_covers_teacher_and_comparison_lines(self):
        self.assertTrue(starter_tts.available("bdl"))
        for phrase in dict.fromkeys([*dialog.spoken_lines(), *starter.LEARNER_LINES]):
            with self.subTest(phrase=phrase):
                audio = starter.read_wav(starter_tts.synthesize(phrase, speaker="bdl"))
                self.assertGreater(len(audio), 1600)
                self.assertGreater(float(np.std(audio)), .005)

    def test_switching_speakers_keeps_the_profile_reference_stable(self):
        phrase = dialog.start("cafe")["text"]
        reference = starter_tts.synthesize(phrase)
        alternate = starter_tts.synthesize(phrase, speaker="bdl")
        self.assertNotEqual(alternate, reference)
        self.assertEqual(starter_tts.synthesize(phrase, speaker="slt"), reference)
        self.assertEqual(starter_tts.synthesize(phrase, speaker="bdl"), alternate)
        with self.assertRaises(ValueError):
            starter_tts.synthesize(phrase, speaker="missing")
