"""Speaker profile should generalize to an utterance excluded from training."""
import tempfile
from pathlib import Path
import unittest

import numpy as np

import starter_tts
import voice
import voice_profile as vp


TEACHER = ["Hi! What's your name?", "Nice to meet you. Where are you from?",
           "Nice talking with you. Goodbye!"]


def controlled_recording(blob):
    """Independent fixture: lower pitch, slower delivery and less treble."""
    x = voice._decode(blob)
    x = np.interp(np.arange(0, len(x), .82), np.arange(len(x)), x)
    x = np.convolve(np.pad(x, (1, 1)), [.20, .60, .20], mode="valid")
    return voice._wav(x * .65)


class VoiceProfileTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.groups = {}
        for i, label in enumerate(TEACHER):
            target = controlled_recording(starter_tts.synthesize(label))
            path = Path(cls.temp.name) / f"{i}.wav"
            path.write_bytes(target)
            cls.groups[label] = [path]
        cls.model, cls.report = vp.fit(cls.groups)

    def test_transforms_pitch_duration_and_color_on_unseen_sentence(self):
        source = starter_tts.synthesize("Now ask me my name or where I'm from.")
        target = voice._decode(controlled_recording(source))
        original = voice._decode(source)
        adapted = voice._decode(vp.apply(self.model, source))
        self.assertEqual(self.report["train_phrases"], 3)
        self.assertEqual(self.report["train_clips"], 3)
        self.assertLess(abs(len(adapted) - len(target)), abs(len(original) - len(target)) * .6)
        desired_f0 = vp._pitch_hz(target)
        self.assertLess(abs(vp._pitch_hz(adapted) - desired_f0),
                        abs(vp._pitch_hz(original) - desired_f0) * .7)
        color = vp._color(target)
        self.assertLess(np.linalg.norm(vp._color(adapted) - color),
                        np.linalg.norm(vp._color(original) - color))
        self.assertLessEqual(np.max(abs(adapted)), .961)

    def test_profile_is_small_numeric_and_survives_safe_npz_loading(self):
        self.assertLess(sum(a.nbytes for a in self.model.values()), 512)
        path = Path(self.temp.name) / "copy.npz"
        np.savez_compressed(path, **self.model)
        source = starter_tts.synthesize("Goodbye!")
        with np.load(path, allow_pickle=False) as restored:
            self.assertEqual(vp.apply(restored, source), vp.apply(self.model, source))

    def test_repeated_or_relabelled_recording_does_not_count_as_three_phrases(self):
        take = self.groups[TEACHER[0]][0]
        with self.assertRaises(vp.InsufficientProfileData):
            vp.fit({label:[take] for label in TEACHER})
        overlapping = ["Hi! What's your name?", "My name is Sam. Hi! What's your name?",
                       "I'm Sam. I'm from London. Hi! What's your name?"]
        with self.assertRaises(vp.InsufficientProfileData):
            vp.fit(dict(zip(overlapping, self.groups.values())))

    def test_corrupt_profile_and_io_failures_have_distinct_errors(self):
        with self.assertRaises(ValueError):
            vp.apply({**self.model, "vp_pitch":np.array(np.nan)}, starter_tts.synthesize("Goodbye!"))
        damaged = dict(self.groups)
        damaged[TEACHER[0]] = [Path(self.temp.name) / "deleted.wav"]
        with self.assertRaises(FileNotFoundError):
            vp.fit(damaged)


if __name__ == "__main__":
    unittest.main()
