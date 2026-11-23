import json
import os
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import dialog
import starter_tts
import voice


class VoiceStudioStorageTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        store = patch.dict(os.environ, {"VOICE_DATA_DIR": temporary.name})
        store.start()
        self.addCleanup(store.stop)

    def test_training_enables_held_out_voice_and_keeps_natural_take(self):
        lines = dialog.spoken_lines()
        for index, line in enumerate(lines[:3]):
            # A controlled artificial speaker; never record from a personal device in tests.
            sample = voice._decode(starter_tts.synthesize(line))
            target = np.interp(np.arange(0, len(sample), .87), np.arange(len(sample)), sample)
            voice.save_example("teacher", line, voice._wav(target))
            if index == 0:
                self.assertFalse(voice.train("teacher")["profileReady"])
                self.assertIsNone(voice.synthesize_profile(lines[4]))
        self.assertTrue(voice.train("teacher")["profileReady"])
        sample = voice._decode(voice._groups("teacher")[lines[0]][0].read_bytes())
        self.assertEqual(voice.synthesize(lines[0]), voice._wav(voice._trim(sample)))
        self.assertIsNone(voice.synthesize(lines[4]))
        adapted = voice.synthesize_profile(lines[4])
        self.assertIsNotNone(adapted)
        self.assertGreater(len(voice._decode(adapted)), 8000)
        self.assertNotEqual(adapted, starter_tts.synthesize(lines[4]))

    def test_legacy_spectra_still_play_without_registering_a_profile(self):
        line = dialog.spoken_lines()[0]
        path = voice._model_path("teacher")
        path.parent.mkdir(parents=True)
        rng = np.random.default_rng(40)
        np.savez(path, labels=np.array([line]), time_0=rng.uniform(.3, .7, (50, 1)),
                 decoder_0=rng.uniform(.1, 1., (1, voice.FFT // 2+1)),
                 report=np.array(json.dumps({"train_clips":1, "phrases":1})))
        self.assertFalse(voice.profile_status()["ready"])
        self.assertGreater(len(voice._decode(voice.synthesize(line))), 1000)
