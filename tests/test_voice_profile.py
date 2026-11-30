"""Speaker profile should generalize to an utterance excluded from training."""
import tempfile
import io
import wave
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
    def test_settled_ending_preserves_the_onset_and_finishes_the_vowel(self):
        rate = 24000
        tone = (.12 * np.sin(2 * np.pi * 180 * np.arange(2 * rate) / rate)).astype("float32")
        result = vp.settle_ending(tone, rate, 3.8)
        np.testing.assert_array_equal(result[:rate // 2], tone[:rate // 2])
        self.assertTrue(np.isfinite(result).all())
        tail = result[-rate // 4:-rate // 20]
        peak = abs(np.fft.rfft(tail * np.hanning(len(tail)), n=rate)).argmax()
        self.assertAlmostEqual(peak, 180 * 2 ** (-3.8 / 12), delta=2)
        silence = np.zeros(rate, np.float32)
        self.assertIs(vp.settle_ending(silence, rate, 3.8), silence)

    def test_angry_emphasis_does_not_amplify_the_background_after_a_word(self):
        t = np.arange(2 * vp.RATE) / vp.RATE
        background = 45 * np.sin(2 * np.pi * 1800 * t)
        source = background + 10000 * np.sin(2 * np.pi * 160 * t) * (t < 1.)
        rendered = vp._expressive_delivery(source.astype(np.float32), vp.RATE, "angry")
        tail = slice(-vp.RATE // 3, -vp.RATE // 12)
        self.assertLess(np.std(rendered[tail]), 1.10 * np.std(source[tail]))

    def test_angry_delivery_accents_then_lowers_pitch_at_both_playback_speeds(self):
        # A steady input makes the added pitch movement directly measurable.
        for sample_rate in (16000, 24000):
            x = 28000 * np.sin(2 * np.pi * 180 * np.arange(2 * sample_rate) / sample_rate)
            data = io.BytesIO()
            with wave.open(data, "wb") as dest:
                dest.setparams((1, 2, sample_rate, 0, "NONE", "not compressed"))
                dest.writeframes(x.round().astype("<i2").tobytes())
            source = data.getvalue()
            self.assertEqual(vp.change_tempo(source, 1, tone="neutral"), source)
            for rate in (1., .8):
                with self.subTest(sample_rate=sample_rate, rate=rate):
                    rendered = vp.change_tempo(source, rate, tone="angry")
                    with wave.open(io.BytesIO(rendered)) as reader:
                        self.assertEqual(reader.getparams()[:3], (1, 2, sample_rate))
                        y = np.frombuffer(reader.readframes(reader.getnframes()), "<i2").astype(float)
                    self.assertEqual(len(y), round(len(x) / (1.035 * rate)))
                    rms_ratio = np.sqrt(np.mean(y ** 2) / np.mean(x ** 2))
                    self.assertLess(abs(20 * np.log10(rms_ratio)), .5)
                    self.assertLess(np.max(np.abs(y)), 32767)
                    pitches = []
                    for start, end in ((.10, .27), (.81, .98)):
                        window = y[round(len(y) * start):round(len(y) * end)]
                        spectrum = abs(np.fft.rfft(window * np.hanning(len(window)), n=sample_rate))
                        pitches.append(spectrum.argmax())
                    self.assertGreater(pitches[0], 187)
                    self.assertLess(pitches[1], 172)

    def test_angry_delivery_tightens_interior_pauses_and_projects_the_voice_midrange(self):
        sr = vp.RATE
        t = np.arange(sr) / sr
        # An artificial voiced vowel with two broad resonances.
        harmonics = np.arange(120, 4200, 120)[:, None]
        envelope = np.exp(-((harmonics - 480) / 240) ** 2) + .18 * np.exp(-((harmonics - 1850) / 340) ** 2)
        syllables = ((120 / harmonics) ** .4 * envelope * np.sin(2 * np.pi * harmonics * t)).sum(axis=0)
        syllables *= .22 / np.max(abs(syllables)) * (.55 + .45 * np.cos(2 * np.pi * 2.5 * t) ** 2)
        source = np.r_[syllables, np.zeros(round(.4 * sr)), syllables]
        result = voice._decode(vp.change_tempo(voice._wav(source), tone="angry"))

        def presence_db(samples):
            power = abs(np.fft.rfft(samples)) ** 2
            hz = np.fft.rfftfreq(len(samples), 1 / sr)
            return 10 * np.log10(power[(hz > 1250) & (hz < 2500)].sum() / power[(hz > 220) & (hz < 900)].sum())

        def pause_fraction(samples):
            audible = np.flatnonzero(abs(samples) > .03)
            return np.diff(audible).max() / len(samples)

        self.assertGreater(presence_db(result) - presence_db(source), 2.5)
        self.assertLess(pause_fraction(result), .85 * pause_fraction(source))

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
