import unittest
from hashlib import sha256
import tempfile
import io
import wave
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

import local_voice_clone
import reference_pronunciation
import server


class ReferenceVoiceTests(unittest.TestCase):
    def test_russian_city_uses_its_checked_reading_within_speech_and_in_isolation(self):
        plan = local_voice_clone._sampling_inputs
        self.assertEqual(plan("АЛМАТЫ", 7), plan("Алматы.", 7))
        self.assertEqual(plan("Алматы", 7)[:2], ("Алматы.", 12))
        self.assertEqual(plan("Я вырос в алматы.", 18)[:2], ("Я вырос в Алматы.", 18))
        for text in ("I grew up in Almaty.", "Алматынский", "алматылык",
                     local_voice_clone._spoken_form("Алматы", {"Алматы": "Алма ты"})):
            original_seed = int.from_bytes(sha256(text.encode()).digest()[:4], "big")
            self.assertEqual(plan(text, 7), (text, 7, original_seed))

    def test_phrase_rules_respect_original_lines_after_markdown_cleanup(self):
        with patch.object(reference_pronunciation, "entries", return_value={"grew up": "pair"}), \
             patch.object(local_voice_clone, "_recent_clip", side_effect=lambda words: words):
            self.assertEqual(local_voice_clone.synthesize("I **grew** up here.\nThey grew\nup too."),
                             "I pair here. They grew up too.")
            self.assertEqual(local_voice_clone.synthesize("I grew. Up the hill."), "I grew. Up the hill.")

    def test_corrected_words_skip_only_affected_audio_and_use_the_new_spoken_form(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict("os.environ", VOICE_DATA_DIR=tmp), \
             patch.object(local_voice_clone, "GREETINGS", Path(tmp)), \
             patch.object(local_voice_clone, "REF_AUDIO", Path(__file__)), \
             patch.object(local_voice_clone, "_reference_id", return_value=b"test-reference"), \
             patch.object(local_voice_clone, "_recent_clip", side_effect=lambda words: words.encode()) as render:
            original = "What about SQL?"
            local_voice_clone.greeting_path(original).write_bytes(b"original")
            reference_pronunciation.save("Almaty", "Al mah tee")
            self.assertEqual(local_voice_clone.synthesize(original), b"original")
            render.assert_not_called()
            reference_pronunciation.save("sql", "sequel")
            self.assertEqual(local_voice_clone.synthesize(original), b"What about sequel?")
            reference_pronunciation.save("SQL", "ess cue el")
            self.assertEqual(local_voice_clone.synthesize(original), b"What about ess cue el?")
            reference_pronunciation.forget("sql")
            self.assertEqual(local_voice_clone.synthesize(original), b"original")

    def test_bundled_opening_plays_while_the_model_is_busy(self):
        self.addCleanup(local_voice_clone._recent_clip.cache_clear)
        with tempfile.TemporaryDirectory() as tmp, patch.object(local_voice_clone, "GREETINGS", Path(tmp)), \
             patch.object(local_voice_clone, "_reference_id", return_value=b"test-reference"), \
             patch.object(local_voice_clone, "REF_AUDIO", Path(__file__)), patch.object(local_voice_clone, "_pool") as pool:
            opening = "Where are you from?"
            local_voice_clone.greeting_path(opening).write_bytes(b"opening")
            self.assertEqual(local_voice_clone.synthesize(opening), b"opening")
            pool.assert_not_called()
            pool.return_value.submit.return_value.result.return_value = b"new question"
            self.assertEqual(local_voice_clone.synthesize(opening + " Tell me more."), b"new question")
            pool.return_value.submit.assert_called_once()

    def test_prepare_does_not_wait_or_queue_a_second_load(self):
        with patch.object(local_voice_clone, "_warmup", None), patch.object(local_voice_clone, "_pool") as pool:
            future = pool.return_value.submit.return_value
            future.done.return_value = False
            local_voice_clone.prepare()
            local_voice_clone.prepare()
            future.done.return_value = True
            future.exception.return_value = None
            local_voice_clone.prepare()
            pool.return_value.submit.assert_called_once_with(local_voice_clone._prepare_worker)
            future.result.assert_not_called()

    def handler(self):
        handler = Mock(path="/api/coach/voice?preset=nurlan")
        handler._fields.return_value = {"text": "Where are you from?", "tone": "neutral"}
        return handler

    def test_reference_voice_also_speaks_stock_questions(self):
        handler = self.handler()
        with patch.object(local_voice_clone, "synthesize", return_value=b"audio") as synth:
            server.TutorHandler._dispatch(handler, True)
        synth.assert_called_once_with("Where are you from?")
        handler._send.assert_called_once_with(200, b"audio", "audio/wav", voice_engine="local-f5-reference")

    def test_angry_stock_question_uses_the_selected_voice_and_speed(self):
        for rate in ("1", "0.8"):
            with self.subTest(rate=rate):
                handler = self.handler()
                handler.path += "&rate=" + rate
                handler._fields.return_value["tone"] = "angry"
                with patch.object(local_voice_clone, "synthesize", return_value=b"expressive") as synth, \
                     patch("voice_profile.change_tempo", return_value=b"slower") as shape:
                    server.TutorHandler._dispatch(handler, True)
                synth.assert_called_once_with("Where are you from?", tone="angry")
                if rate == "1":
                    shape.assert_not_called()
                else:
                    shape.assert_called_once_with(b"expressive", .8)
                handler._send.assert_called_once_with(200, b"expressive" if rate == "1" else b"slower",
                                                      "audio/wav", voice_engine="local-f5-reference")

    def test_angry_reference_bypasses_recorded_neutral_openings_and_uses_corrected_words(self):
        with patch.object(local_voice_clone, "ANGRY_REFERENCE", Path(__file__)), \
             patch.object(reference_pronunciation, "entries", return_value={"SQL": "sequel"}), \
             patch.object(local_voice_clone, "greeting_path") as greeting, \
             patch.object(local_voice_clone, "_recent_clip", return_value=b"expressive") as render:
            sound = local_voice_clone.synthesize("What about SQL?", tone="angry")
        greeting.assert_not_called()
        render.assert_called_once_with("What about sequel?", "angry")
        self.assertEqual(sound, b"expressive")

    def test_slow_reference_keeps_its_pitch_at_the_original_sample_rate(self):
        sample_rate, pitch = 24000, 125
        tone = np.sin(2 * np.pi * pitch * np.arange(sample_rate) / sample_rate)
        source = io.BytesIO()
        with wave.open(source, "wb") as wav:
            wav.setparams((1, 2, sample_rate, 0, "NONE", "not compressed"))
            wav.writeframes((tone * 16000).round().astype("<i2").tobytes())
        handler = self.handler()
        handler.path += "&rate=0.8"
        with patch.object(local_voice_clone, "synthesize", return_value=source.getvalue()):
            server.TutorHandler._dispatch(handler, True)
        with wave.open(io.BytesIO(handler._send.call_args.args[1])) as wav:
            self.assertEqual(wav.getframerate(), sample_rate)
            self.assertEqual(wav.getnframes(), round(sample_rate / .8))
            pcm = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2")
        sustained = pcm[sample_rate // 8:sample_rate * 9 // 8]
        spectrum = abs(np.fft.rfft(sustained * np.hanning(len(sustained))))
        self.assertEqual(int(spectrum.argmax()), pitch)

    def test_failure_keeps_the_selected_voice_local(self):
        handler = self.handler()
        error = local_voice_clone.VoiceUnavailable("Модель недоступна.")
        with patch.object(local_voice_clone, "synthesize", side_effect=error), \
             patch.object(server.neural_tts, "synthesize") as online, \
             self.assertRaises(server.RequestError) as result:
            server.TutorHandler._dispatch(handler, True)
        self.assertEqual(result.exception.status, 503)
        handler._send.assert_not_called()
        online.assert_not_called()
