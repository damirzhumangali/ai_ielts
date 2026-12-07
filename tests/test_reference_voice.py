import unittest
from hashlib import sha256
from importlib.util import find_spec
import tempfile
import io
import struct
import wave
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

import local_voice_clone
import reference_pronunciation
import server


class ReferenceVoiceTests(unittest.TestCase):
    def test_tony_question_keeps_one_pause_and_one_connected_ending(self):
        voice = local_voice_clone
        variant = "А ты никогда не подумал насчет... ну ты понял?"
        self.assertTrue(voice._tony_question(variant))
        self.assertFalse(voice._tony_question(variant + " Или нет?"))
        take = np.full(4800, 3200, dtype="<i2").tobytes()
        with patch.object(voice, "_render_chunk", return_value=take) as render:
            wav = voice._render_spoken(variant, preset="video2")
            self.assertEqual([call.args[0] for call in render.call_args_list],
                             ["А ты никогда не подумал насчёт.", "Ну, ты понял."])
            self.assertTrue(voice.has_reference_timing(wav))
            self.assertEqual(struct.unpack_from("<I", wav, 4)[0], len(wav) - 8)
            start, end = (struct.unpack_from("<I", wav, pos)[0] for pos in (len(wav) - 28, len(wav) - 4))
            with wave.open(io.BytesIO(wav)) as audio:
                samples = np.frombuffer(audio.readframes(audio.getnframes()), "<i2")
                self.assertEqual(end - start, round(1.29 * audio.getframerate()))
                self.assertTrue(samples[:start].any() and samples[end:].any())
                self.assertFalse(samples[start:end].any())
            self.assertFalse(voice.has_reference_timing(voice._render_spoken(variant, preset="nurlan")))
        handler = self.handler("/api/coach/voice?preset=video2&rate=0.8")
        handler._fields.return_value = {"text": variant, "tone": "neutral"}
        with patch.object(voice, "synthesize", return_value=wav):
            server.TutorHandler._dispatch(handler, True)
        self.assertEqual(handler._send.call_args.kwargs["prosody"], "reference-timing")

    @unittest.skipUnless(find_spec("scipy"), "reference synthesis uses SciPy")
    def test_stressed_vowel_hold_keeps_consonants_and_other_vowels(self):
        import ru_ctc
        import ru_word_acoustic

        rate = 24000
        audio = np.random.default_rng(12).normal(0., .02, rate).astype("float32")
        vowel = slice(round(.38 * rate), round(.54 * rate))
        audio[vowel] = .12 * np.sin(2 * np.pi * 210 * np.arange(len(audio[vowel])) / rate)
        labels = ru_word_acoustic.LABELS
        scores = np.zeros((50, len(labels)))
        for index, phone in zip((9, 12, 15, 20, 27, 30), "кусочк"):
            scores[index, labels.index(phone)] = 1
        with patch.object(ru_word_acoustic, "observations", return_value=(None, None)), \
             patch.object(ru_ctc, "scores", return_value=scores):
            result = local_voice_clone._hold_stressed_o(audio, rate)
            extra = len(result) - len(audio)
            self.assertTrue(round(.040 * rate) <= extra <= round(.050 * rate))
            np.testing.assert_array_equal(result[:vowel.start], audio[:vowel.start])
            np.testing.assert_array_equal(result[vowel.stop + extra:], audio[vowel.stop:])
            scores[20] = 0
            self.assertIs(local_voice_clone._hold_stressed_o(audio, rate), audio)

    def test_acted_readings_keep_captions_and_regular_voice_cache_separate(self):
        voice = local_voice_clone
        opening = '«Слышь, ты, сука охуевшая!'
        ending = "Тебе повезёт, если я расхурячу старый шкаф."
        middle = "Всё, беседа закончена. Кончено."
        with patch.object(voice, "_reference_id", return_value=b"same"):
            with patch.object(voice, "_using_video", False):
                older = [voice.greeting_path(line, "angry") for line in (opening, ending, middle)]
                self.assertIsNone(voice._acted_reading(voice._spoken_form(opening), "angry"))
            with patch.object(voice, "_using_video", True):
                spoken = voice._spoken_form(opening)
                take = voice._acted_reading(spoken, "angry")
                self.assertEqual(take.timing_text, spoken)
                self.assertIn("охуе́вшая", take.model_text)
                self.assertIsNone(voice._acted_reading(spoken, "neutral"))
                corrected = voice._spoken_form(ending, {"расхурячу": "сломаю"})
                self.assertIsNone(voice._acted_reading(corrected, "angry"))
                for line, key in zip((opening, ending), older):
                    self.assertNotEqual(voice.greeting_path(line, "angry"), key)
                self.assertEqual(voice.greeting_path(middle, "angry"), older[-1])

    def test_short_emphasis_uses_a_complete_sample_and_its_own_cache(self):
        voice = local_voice_clone
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            steady, sharp = folder / "angry.wav", folder / "emphasis.wav"
            with patch.object(voice, "ANGRY_REFERENCE", steady), patch.object(voice, "VIDEO_VOICE", folder), \
                 patch.object(voice, "EMPHATIC_REFERENCE", sharp), patch.object(voice, "_reference_id", return_value=b"id"):
                text = "«Ты серьёзно?»"
                steady_key = voice.greeting_path(text, "angry")
                sharp.write_bytes(b"sample")
                self.assertEqual(voice._angry_reference_for(text), steady)
                sharp.with_suffix(".txt").write_text("Точно.", encoding="utf-8")
                self.assertEqual(voice._angry_reference_for(text), sharp)
                self.assertNotEqual(voice.greeting_path(text, "angry"), steady_key)
                self.assertEqual(voice._angry_reference_for("Are you serious?"), sharp)
                for other in ("Куда.", "Уже всё. Точно?", "Ты сказал what?", "Одно!"):
                    self.assertEqual(voice._angry_reference_for(other), steady, other)

    def test_emphatic_echo_is_rendered_together_with_enough_frames_for_the_last_word(self):
        first, last = "Я тебе доверил одно дело.", "Одно!"
        line = first + " " + last
        next_line = "Расскажи, что случилось дальше."
        self.assertEqual(list(local_voice_clone._voice_chunks(line + " " + next_line, "angry")), [line, next_line])
        self.assertEqual(list(local_voice_clone._voice_chunks(line, "neutral")), [first, last])
        sample, duration = "Я не понимаю, как это вышло.", 1.75
        old_budget = local_voice_clone._spoken_seconds(line, duration, sample) * 1.08 + .23
        seconds, boundary = local_voice_clone._render_timing(line, duration, sample, "angry")
        self.assertGreater(seconds, old_budget)
        self.assertTrue(0 < boundary < 1)
        self.assertIsNone(local_voice_clone._render_timing("One job. One!", duration, sample, "angry")[1])

    def test_echo_pause_keeps_quiet_vowels_and_fricatives_and_both_words_intact(self):
        rate = 24000
        t = np.arange(rate // 2) / rate
        word = .15 * np.sin(2 * np.pi * 155 * t)
        for freq in (150, 4500):
            gap = .00035 * np.sin(2 * np.pi * freq * t)
            audio = np.concatenate((word, gap, word))
            self.assertIs(local_voice_clone._shorten_echo_pause(audio, rate, .5), audio)
        audio = np.concatenate((word, np.zeros_like(word), word))
        clipped = local_voice_clone._shorten_echo_pause(audio, rate, .5)
        self.assertEqual(len(audio) - len(clipped), round(.20 * rate))
        np.testing.assert_array_equal(clipped[:len(word)], word)
        np.testing.assert_array_equal(clipped[-len(word):], word)

    def test_video_samples_keep_each_tone_paired_with_its_own_transcript_and_cache(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(local_voice_clone, "VIDEO_VOICE", Path(tmp)):
            neutral, angry = (Path(tmp) / name for name in ("neutral.wav", "angry.wav"))
            for path, words in ((neutral, "Всё хорошо."), (angry, "Сколько можно?")):
                path.write_bytes(b"sample")
                path.with_suffix(".txt").write_text(words + "\n", encoding="utf-8")
                self.assertEqual(local_voice_clone._reference_text(path), words)
            self.assertNotEqual(local_voice_clone._reference_id(neutral), local_voice_clone._reference_id(angry))
            with self.assertRaises(local_voice_clone.VoiceUnavailable):
                local_voice_clone._reference_text(Path(tmp) / "missing.wav")

    @unittest.skipUnless(find_spec("scipy"), "stage reference cleanup uses the F5 environment")
    def test_reference_cleanup_suppresses_a_room_bed_and_keeps_voiced_accents(self):
        rate = 24000
        t = np.arange(2 * rate) / rate
        voiced = ((t > .30) & (t < .70)) | ((t > 1.1) & (t < 1.6))
        speech = (.10 * np.sin(2 * np.pi * 190 * t) + .04 * np.sin(2 * np.pi * 380 * t)) * voiced
        room = np.random.default_rng(42).normal(0., .015, len(t))
        source = (room + speech).astype(np.float32)
        clean = local_voice_clone._clean_stage_reference(source)
        self.assertEqual(source.shape, clean.shape)
        gap = (t > .80) & (t < 1.)
        self.assertLess(np.std(clean[gap]), .35 * np.std(source[gap]))
        middle = (t > .37) & (t < .63)
        self.assertGreater(np.dot(clean[middle], speech[middle]), .85 * np.dot(speech[middle], speech[middle]))
        quiet_take = speech.astype(np.float32)
        np.testing.assert_array_equal(local_voice_clone._clean_stage_reference(quiet_take), quiet_take)

    def test_old_russian_pack_is_invalidated_only_for_angry_lines(self):
        with patch.object(local_voice_clone, "_reference_id", return_value=b"reference"):
            text = "Послушай."
            for previous in (b"angry", b"angry-clean-stage-v1"):
                old_angry = sha256(b"reference\0" + previous + b"\0reference" + text.encode()).hexdigest()
                self.assertNotEqual(local_voice_clone.greeting_path(text, "angry").stem, old_angry)
            self.assertEqual(local_voice_clone.greeting_path(text).stem,
                             sha256(b"reference" + text.encode()).hexdigest())
            self.assertNotEqual(local_voice_clone.greeting_path("Please listen.").stem,
                                sha256(b"referencePlease listen.").hexdigest())

    def test_english_expressive_reference_pairs_only_the_second_speakers_words_with_the_cut(self):
        with tempfile.TemporaryDirectory() as tmp:
            neutral = Path(tmp) / "neutral.wav"
            expressive = neutral.with_name("expressive.wav")
            expressive.touch()
            expressive.with_suffix(".txt").write_text("Вступление. " + local_voice_clone._EXPRESSIVE_TAIL_TEXT)
            with patch.object(local_voice_clone, "EXTRA_REFERENCE", neutral):
                sample, transcript, start = local_voice_clone._english_f5_reference("video2", "angry")
            self.assertEqual(sample, expressive)
            self.assertEqual(start, local_voice_clone._EXPRESSIVE_TAIL_START)
            self.assertTrue(transcript.startswith("predstavlyaesh"))

    def test_server_restarts_in_installed_voice_environment_with_original_arguments(self):
        argv = ["python", "-u", "server.py", "--port", "9876"]
        with patch.object(server.sys, "prefix", "/another/environment"), \
             patch.object(server.sys, "orig_argv", argv), patch.object(server.os, "access", return_value=True), \
             patch.object(server.importlib.util, "find_spec", return_value=None), \
             patch.object(server.subprocess, "run") as probe, patch.object(server.os, "execv") as restart:
            probe.return_value.returncode = 1
            server._use_voice_python()
            restart.assert_not_called()
            probe.return_value.returncode = 0
            server._use_voice_python()
            target = Path(server.__file__).resolve().parent / ".venv311" / "bin" / "python"
            restart.assert_called_once_with(target, [str(target), *argv[1:]])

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
             patch.object(local_voice_clone, "_recent_clip", side_effect=lambda words, tone, preset: words):
            self.assertEqual(local_voice_clone.synthesize("I **grew** up here.\nThey grew\nup too."),
                             "I pair here. They grew up too.")
            self.assertEqual(local_voice_clone.synthesize("I grew. Up the hill."), "I grew. Up the hill.")

    def test_corrected_words_skip_only_affected_audio_and_use_the_new_spoken_form(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict("os.environ", VOICE_DATA_DIR=tmp), \
             patch.object(local_voice_clone, "GREETINGS", Path(tmp)), \
             patch.object(local_voice_clone, "REF_AUDIO", Path(__file__)), \
             patch.object(local_voice_clone, "_reference_id", return_value=b"test-reference"), \
             patch.object(local_voice_clone, "_recent_clip", side_effect=lambda words, tone, preset: words.encode()) as render:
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

    def handler(self, path="/api/coach/voice?preset=nurlan"):
        handler = Mock(path=path)
        handler._fields.return_value = {"text": "Where are you from?", "tone": "neutral"}
        return handler

    def test_stock_questions_use_the_reference_with_every_saved_voice_choice(self):
        for query in ("", "?preset=nurlan", "?preset=unified", "?preset=andrew", "?preset=dmitry",
                      "?preset=ryan", "?preset=classic", "?russian=own", "?russian=system"):
            with self.subTest(query=query):
                handler = self.handler("/api/coach/voice" + query)
                with patch.object(local_voice_clone, "synthesize", return_value=b"audio") as synth:
                    server.TutorHandler._dispatch(handler, True)
                synth.assert_called_once_with("Where are you from?")
                handler._send.assert_called_once_with(200, b"audio", "audio/wav", voice_engine="local-f5-reference")

    def test_second_video_selects_its_own_takes_and_does_not_share_the_first_voice_cache(self):
        voice = local_voice_clone
        with tempfile.TemporaryDirectory() as tmp:
            neutral = Path(tmp) / "neutral.wav"
            expressive = Path(tmp) / "expressive.wav"
            text = "Where are you from?"
            for sample, transcript in ((neutral, "Пассажир."), (expressive, "Водитель!")):
                sample.write_bytes(b"reference")
                sample.with_suffix(".txt").write_text(transcript, encoding="utf-8")
            with patch.object(voice, "EXTRA_REFERENCE", neutral), patch.object(voice, "GREETINGS", Path(tmp)), \
                 patch.object(voice, "REF_AUDIO", Path(__file__)), patch.object(voice, "_pool") as pool:
                self.assertEqual(voice._sample_for(text, "neutral", "video2"), (neutral, 0., None))
                self.assertEqual(voice._sample_for(text, "angry", "video2"), (expressive, 0., None))
                self.assertEqual(voice._reference_text(expressive), "Водитель!")
                self.assertNotEqual(voice._reference_id(expressive), voice._reference_id(neutral))
                for tone, data in (("neutral", b"passenger"), ("angry", b"driver")):
                    path = voice.greeting_path(text, tone, preset="video2")
                    path.write_bytes(data)
                    self.assertEqual(voice.synthesize(text, tone=tone, preset="video2"), data)
                voice.greeting_path(text).write_bytes(b"sam")
                self.assertEqual(voice.synthesize(text), b"sam")
                pool.assert_not_called()
                missing = "This is a new sentence."
                for preset, tone in (("video2", "neutral"), ("nurlan", "neutral"), ("video2", "angry")):
                    voice.synthesize(missing, preset=preset, tone=tone)
                    pool.return_value.submit.assert_called_with(voice._render_spoken, missing, 10, tone, preset)
                self.addCleanup(voice._recent_clip.cache_clear)
                expressive.unlink()
                with patch("voice_profile.change_tempo", return_value=b"shaped") as shape:
                    self.assertEqual(voice.synthesize(text, tone="angry", preset="video2"), b"shaped")
                    shape.assert_called_once_with(b"passenger", tone="angry")
                neutral.unlink()
                with self.assertRaises(voice.VoiceUnavailable):
                    voice.synthesize(text, preset="video2")

    def test_fast_dialogue_uses_the_pruned_schedule_only_for_a_fresh_neutral_take(self):
        voice = local_voice_clone
        text = "How did the ferry driver help?"
        with tempfile.TemporaryDirectory() as tmp:
            ref = Path(tmp) / "neutral.wav"
            ref.touch()
            with patch.object(voice, "EXTRA_REFERENCE", ref), patch.object(voice, "GREETINGS", Path(tmp)), \
                    patch.object(voice, "_reference_id", return_value=b"id"), \
                    patch.object(reference_pronunciation, "entries", return_value={}), patch.object(voice, "_recent_clip") as render:
                voice.synthesize(text, preset="video2", fast_dialogue=True)
                render.assert_called_once_with(text, "neutral", "video2", 10)
                voice.synthesize("Куда приплыл паром?", preset="video2", fast_dialogue=True)
                render.assert_called_with("Куда приплыл паром?", "neutral", "video2", 10)
                voice.synthesize(text, preset="video2")
                render.assert_called_with(text, "neutral", "video2")
                voice.greeting_path(text, preset="video2").write_bytes(b"opening")
                self.assertEqual(voice.synthesize(text, preset="video2", fast_dialogue=True), b"opening")
                self.assertEqual(render.call_count, 3)

    def test_second_video_route_passes_preset_tone_and_speed(self):
        handler = self.handler("/api/coach/voice?preset=video2&rate=0.8")
        handler._fields.return_value["tone"] = "angry"
        with patch.object(local_voice_clone, "synthesize", return_value=b"driver") as synth, \
             patch("voice_profile.change_tempo", return_value=b"slow") as tempo:
            server.TutorHandler._dispatch(handler, True)
        synth.assert_called_once_with("Where are you from?", tone="angry", preset="video2")
        tempo.assert_called_once_with(b"driver", .8)
        handler._send.assert_called_once_with(200, b"slow", "audio/wav", voice_engine="local-f5-reference-video2")

    def test_legacy_talk_route_uses_the_same_voice_with_its_text_only_payload(self):
        for words in ("Откуда ты?", "Where are you from?"):
            with self.subTest(words=words):
                handler = self.handler("/api/talk/voice")
                handler._fields.return_value = {"text": words}
                with patch.object(local_voice_clone, "synthesize", return_value=b"audio") as synth, \
                     patch("neural_tts.synthesize", side_effect=AssertionError("alternate speaker")):
                    server.TutorHandler._dispatch(handler, True)
                synth.assert_called_once_with(words)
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
        render.assert_called_once_with("What about sequel?", "angry", "nurlan")
        self.assertEqual(sound, b"expressive")

    def test_fixed_ending_uses_its_own_angry_recording(self):
        with tempfile.TemporaryDirectory() as tmp, \
             patch.object(local_voice_clone, "GREETINGS", Path(tmp)), \
             patch.object(local_voice_clone, "REF_AUDIO", Path(__file__)), \
             patch.object(local_voice_clone, "ANGRY_REFERENCE", Path(__file__)), \
             patch.object(reference_pronunciation, "entries", return_value={}), \
             patch.object(local_voice_clone, "_recent_clip", return_value=b"fresh") as render:
            line = "What are we selling, boss?"
            neutral = local_voice_clone.greeting_path(line)
            neutral.write_bytes(b"flat")
            self.assertEqual(local_voice_clone.synthesize(line, tone="angry"), b"fresh")
            render.assert_called_once_with(line, "angry", "nurlan")
            local_voice_clone.greeting_path(line, "angry").write_bytes(b"fire")
            self.assertEqual(local_voice_clone.synthesize(line, tone="angry"), b"fire")
            self.assertEqual(local_voice_clone.synthesize(line), b"flat")
            self.assertEqual(render.call_count, 1)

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
        handler = self.handler("/api/coach/voice?preset=andrew")
        error = local_voice_clone.VoiceUnavailable("Модель недоступна.")
        with patch.object(local_voice_clone, "synthesize", side_effect=error), \
             patch("neural_tts.synthesize") as online, \
             self.assertRaises(server.RequestError) as result:
            server.TutorHandler._dispatch(handler, True)
        self.assertEqual(result.exception.status, 503)
        self.assertIn(str(error), str(result.exception))
        handler._send.assert_not_called()
        online.assert_not_called()

    def test_shape_angry_delivery_adds_punch_without_clipping(self):
        import numpy as np

        rate = 24000
        t = np.linspace(0., 1.2, int(rate * 1.2), endpoint=False, dtype=np.float32)
        low_level = (.05 * np.sin(2 * np.pi * 160 * t) + .025 * np.sin(2 * np.pi * 320 * t)).astype(np.float32)
        shaped = local_voice_clone._shape_angry_delivery(low_level, rate)

        rms_before = float(np.sqrt(np.mean(low_level * low_level)))
        rms_after = float(np.sqrt(np.mean(shaped * shaped)))
        self.assertTrue(np.isfinite(shaped).all())
        self.assertGreater(rms_after, rms_before * 1.3)
        self.assertLessEqual(float(np.max(np.abs(shaped))), .925)
        self.assertEqual(len(shaped), len(low_level))

        pause_bed = np.full(int(rate * .4), .004, dtype=np.float32) * np.sin(2 * np.pi * 900 * t[: int(rate * .4)])
        mixed = np.concatenate((pause_bed, low_level))
        cleaned = local_voice_clone._shape_angry_delivery(mixed, rate)
        pause_rms_before = float(np.sqrt(np.mean(pause_bed * pause_bed)))
        pause_rms_after = float(np.sqrt(np.mean(cleaned[: int(rate * .3)] ** 2)))
        self.assertLess(pause_rms_after, pause_rms_before)

        short = low_level[:200]
        self.assertEqual(len(local_voice_clone._shape_angry_delivery(short, rate)), 200)

    def test_stretch_exclamations_articulates_long_vowels(self):
        self.assertEqual(
            local_voice_clone._spoken_form("Аааааааа, ты что говоришь?!"),
            "А-а-а-а, ты что говоришь?!",
        )
        self.assertEqual(local_voice_clone._spoken_form("Зоопарк работает до шести."), "Зоопарк работает до шести.")

    def test_fast_dialogue_prunes_nurlan_calm_steps(self):
        voice = local_voice_clone
        text = "Привет, всё хорошо?"
        with tempfile.TemporaryDirectory() as tmp:
            ref = Path(tmp) / "neutral.wav"
            angry_ref = Path(tmp) / "angry.wav"
            ref.touch()
            angry_ref.touch()
            with patch.object(voice, "REF_AUDIO", ref), patch.object(voice, "ANGRY_REFERENCE", angry_ref), \
                    patch.object(voice, "GREETINGS", Path(tmp)), \
                    patch.object(voice, "_reference_id", return_value=b"id"), \
                    patch.object(reference_pronunciation, "entries", return_value={}), \
                    patch.object(voice, "_recent_clip", return_value=b"wav") as render:
                self.assertEqual(voice.synthesize(text, tone="encouraging", preset="nurlan", fast_dialogue=True), b"wav")
                render.assert_called_with(text, "encouraging", "nurlan", 10)
                self.assertEqual(voice.synthesize("А-а-а-а, ты что говоришь?!", tone="angry", preset="nurlan", fast_dialogue=True), b"wav")
                render.assert_called_with("А-а-а-а, ты что говоришь?!", "angry", "nurlan", 12)

    def test_shape_delivery_enhances_all_tones_cleanly(self):
        rate = 24000
        t = np.linspace(0., .9, int(rate * .9), endpoint=False, dtype=np.float32)
        base = (.022 * np.sin(2 * np.pi * 165 * t) + .011 * np.sin(2 * np.pi * 330 * t)).astype(np.float32)
        rms_in = float(np.sqrt(np.mean(base * base)))
        for tone in ("neutral", "encouraging", "playful", "angry"):
            shaped = local_voice_clone._shape_delivery(base, rate, tone)
            self.assertTrue(len(base) * .85 <= len(shaped) <= len(base) * 1.1)
            self.assertTrue(np.isfinite(shaped).all())
            self.assertGreater(float(np.sqrt(np.mean(shaped * shaped))), rms_in * 1.4)

    def test_coalesced_chunks_merges_compatible_adjacent_sentences(self):
        paired = local_voice_clone._coalesced_chunks(
            "Лондон — столица Великобритании. У Германии столица Берлин.",
            "encouraging",
            "nurlan",
        )
        self.assertEqual(paired, ["Лондон — столица Великобритании. У Германии столица Берлин."])
        english_greeting = local_voice_clone._coalesced_chunks(
            "Hello! How can I help you today?",
            "encouraging",
            "nurlan",
        )
        self.assertEqual(english_greeting, ["Hello! How can I help you today?"])
        split_question = local_voice_clone._coalesced_chunks(
            "Как дела? Всё хорошо.",
            "neutral",
            "nurlan",
        )
        self.assertEqual(split_question, ["Как дела?", "Всё хорошо."])

    def test_trim_chunk_silence_cuts_long_dead_edges_without_chopping_speech(self):
        rate = 24000
        lead_sil = np.zeros(int(rate * .35), dtype=np.float32)
        speech = (.12 * np.sin(2 * np.pi * 180 * np.arange(int(rate * .4)) / rate)).astype(np.float32)
        tail_sil = np.zeros(int(rate * .30), dtype=np.float32)
        raw = np.concatenate((lead_sil, speech, tail_sil))
        trimmed = local_voice_clone._trim_chunk_silence(raw, rate)
        self.assertLess(len(trimmed), len(raw) - int(rate * .45))
        self.assertGreaterEqual(len(trimmed), len(speech))

    def test_spoken_form_handles_mixed_russian_numbers_and_english(self):
        self.assertEqual(
            local_voice_clone._spoken_form("Нужно сказать didn't go, а не went — и 2 + 2 = 4!"),
            "Нужно сказать дидэнт гоу, а не уэнт, и два плюс два равно четыре!",
        )
        self.assertEqual(
            local_voice_clone._spoken_form("3 + 4 = 7! Check the API."),
            "three plus four equals seven! Check the A P I.",
        )

    def test_unified_bilingual_tts_smooths_quotes_strips_list_markers_and_keeps_timing(self):
        import neural_tts
        import sam_qwen

        raw = '1. Исправляем: Ты написал "Hello, my name is English". Это ошибка!\n2. Фраза "I want to practice." была плохой.\n3) А вот 3 + 4 = 7 остаётся.'
        cleaned = local_voice_clone._normalize_raw_for_tts(raw)
        self.assertTrue(cleaned.startswith("Исправляем: Ты написал Hello"))
        self.assertNotIn("В первую очередь", cleaned)
        self.assertNotIn("Во вторую очередь", cleaned)
        self.assertIn("Фраза I want to practice, была плохой.", cleaned)
        self.assertIn("А вот 3 + 4 = 7 остаётся.", cleaned)
        self.assertNotIn('"', cleaned)
        self.assertEqual(neural_tts.clean_text_for_speech("1.\n2.\n3."), "")
        self.assertEqual(
            local_voice_clone._spoken_form("1.\nПроверь звук.\n2.\nПовтори фразу."),
            "Проверь звук. Повтори фразу.",
        )
        self.assertEqual(
            sam_qwen._strip_markdown_for_speech("1. Первый шаг.\n2. Второй шаг.\n3) Третий шаг."),
            "Первый шаг. Второй шаг. Третий шаг.",
        )
        dur, _ = local_voice_clone._render_timing(
            "Фраза I want to practice English, была твоя ошибка.",
            4.2, local_voice_clone.REF_TEXT, "neutral",
        )
        self.assertGreaterEqual(dur, 4.1)

    def test_checkpoint_and_accentizer_handle_english_and_cached_stress_safely(self):
        with patch.object(local_voice_clone, "_accentizer") as accent:
            accent.return_value.process_all.side_effect = lambda s: s.replace("привет", "прив+ет")
            local_voice_clone._accent_ru.cache_clear()
            self.assertEqual(local_voice_clone._accent_ru("Hello world!"), "Hello world!")
            accent.assert_not_called()
            self.assertEqual(local_voice_clone._accent_ru("Скажи привет"), "Скажи прив+ет")
            self.assertEqual(local_voice_clone._accent_ru("Уже с уда+рением"), "Уже с уда+рением")
            accent.return_value.process_all.assert_called_once_with("Скажи привет")
            local_voice_clone._accent_ru.cache_clear()

    def test_fix_slang_stress_corrects_misplaced_accents_and_yo_roots(self):
        fixed = local_voice_clone._fix_slang_stress("Ты п+издишь, долбо+еб и в+ыебывайся, what the f+ак -> +эсхол!")
        self.assertEqual(fixed, "Ты пизд+ишь, долбоёб и выёбывайся, what the f+ак -> +эсхол!")
        self.assertEqual(local_voice_clone._fix_slang_stress("П+издишь, блять, фюк?"), "Пизд+ишь, бл+ять, фюк?")
        self.assertEqual(local_voice_clone._fix_slang_stress("Ты п+издишь ф+ак буллшит."), "Ты пизд+ишь ф+ак буллшит.")
        self.assertEqual(local_voice_clone._fix_slang_stress("Своей х+ернью от консультанта хрен+ов."), "Своей хернь+ю от консультанта хр+енов.")

    def test_tighten_angry_cadence_removes_excess_internal_gaps_without_clipping(self):
        rate = 24000
        t = np.arange(int(rate * .35)) / rate
        word = (.18 * np.sin(2 * np.pi * 190 * t)).astype(np.float32)
        long_gap = np.zeros(int(rate * .30), dtype=np.float32)
        raw = np.concatenate((word, long_gap, word))
        tightened = local_voice_clone._tighten_angry_cadence(raw, rate)
        self.assertLess(len(tightened), len(raw) - int(rate * .22))
        self.assertGreater(len(tightened), int(len(word) * 1.6))
        self.assertGreater(float(np.max(np.abs(tightened))), .12)

    def test_normal_angry_timing_avoids_slow_drawl_budget(self):
        line = "Ты вообще понимаешь что несёшь и зачем лезешь!"
        sample = "И теперь, блядь, все остальные должны за тобой убирать."
        seconds, boundary = local_voice_clone._render_timing(line, 2.68, sample, "angry")
        self.assertIsNone(boundary)
        slow_legacy = local_voice_clone._spoken_seconds(line, 2.68, sample) * 1.08 + .23
        self.assertLess(seconds, slow_legacy)
        with_comma, _ = local_voice_clone._render_timing("Хватит нести хрень, займись молчанием!", 2.77, sample, "angry")
        self.assertGreater(with_comma, seconds * .72)

    def test_shape_and_trim_keep_steady_volume_across_spikes_and_preserve_soft_onsets(self):
        rate = 24000
        soft_nu = (.005 * np.sin(2 * np.pi * 170 * np.arange(int(rate * .08)) / rate)).astype(np.float32)
        main = (.12 * np.sin(2 * np.pi * 180 * np.arange(int(rate * .60)) / rate)).astype(np.float32)
        quiet_tail = (.035 * np.sin(2 * np.pi * 160 * np.arange(int(rate * .45)) / rate)).astype(np.float32)
        spike = (.85 * np.sin(2 * np.pi * 220 * np.arange(int(rate * .01)) / rate)).astype(np.float32)
        raw = np.concatenate((np.zeros(int(rate * .25), dtype=np.float32), soft_nu, main, quiet_tail, np.zeros(int(rate * .25), dtype=np.float32)))
        shaped = local_voice_clone._shape_delivery(raw, rate, "playful")
        # Loudness stays even between main body and softer tail (no dramatic drop-off)
        body_rms = float(np.sqrt(np.mean(shaped[int(rate * .35):int(rate * .85)] ** 2)))
        tail_rms = float(np.sqrt(np.mean(shaped[int(rate * .95):int(rate * 1.25)] ** 2)))
        self.assertGreater(tail_rms, body_rms * .42)
        # Soft initial word survives silence trim even when a later spike peaks at 0.85
        with_spike = np.concatenate((np.zeros(int(rate * .25), dtype=np.float32), soft_nu, spike, main, np.zeros(int(rate * .25), dtype=np.float32)))
        trimmed = local_voice_clone._trim_chunk_silence(with_spike, rate)
        self.assertGreaterEqual(len(trimmed), len(soft_nu) + len(spike) + len(main))

    def test_angry_coalescing_and_cadence_preserve_consistent_tone_without_wsola_buzz(self):
        paired = local_voice_clone._coalesced_chunks(
            "Твои советы мне нужны! Ты думать пробовал?",
            "angry",
            "nurlan",
        )
        self.assertEqual(paired, ["Твои советы мне нужны! Ты думать пробовал?"])
        t = np.arange(int(24000 * .8)) / 24000
        pure = (.18 * np.sin(2 * np.pi * 190 * t)).astype(np.float32)
        tight = local_voice_clone._tighten_angry_cadence(pure, 24000)
        self.assertEqual(len(tight), len(pure))
        # No WSOLA high-frequency buzz injected into voiced audio
        freqs = np.fft.rfftfreq(len(tight), 1 / 24000)
        pwr = np.abs(np.fft.rfft(tight * np.hanning(len(tight)))) ** 2
        self.assertLess(float(pwr[freqs > 6000].sum() / max(1e-12, pwr.sum())), .01)

    def test_nurlan_neutral_keeps_full_unclarified_reference_and_short_phrase_steps(self):
        from types import SimpleNamespace
        import torch

        rate = 24000
        t = np.linspace(0., .9, int(rate * .9), endpoint=False, dtype=np.float32)
        wave_out = torch.from_numpy((0.18 * np.sin(2.0 * np.pi * 120.0 * t)).astype(np.float32)).unsqueeze(0)
        sampled_calls = []

        def fake_sample(**kwargs):
            sampled_calls.append(kwargs)
            return torch.zeros((1, 400, 100), dtype=torch.float32), None

        fake_model = SimpleNamespace(sample=fake_sample)
        fake_vocoder = SimpleNamespace(decode=lambda spec: wave_out)
        with tempfile.TemporaryDirectory() as tmp:
            video_dir = Path(tmp)
            ref = video_dir / "neutral.wav"
            ref.write_bytes(b"RIFF")
            ref.with_suffix(".txt").write_text("Полный чистый эталон.", encoding="utf-8")
            cond = (torch.zeros((1, 100, 100)), 24000 * 5, torch.tensor(0.15))
            local_voice_clone._render_chunk.cache_clear()
            try:
                with patch.object(local_voice_clone, "VIDEO_VOICE", video_dir), \
                     patch.object(local_voice_clone, "REF_AUDIO", ref), \
                     patch.object(local_voice_clone, "_using_video", True), \
                     patch.object(local_voice_clone, "_load", return_value=(fake_model, fake_vocoder, "cpu", rate, 256)), \
                     patch.object(local_voice_clone, "_conditioning", return_value=cond) as cond_mock, \
                     patch.object(local_voice_clone, "_accent_ru", side_effect=lambda s: s), \
                     patch("f5_tts.model.utils.convert_char_to_pinyin", side_effect=lambda x: x):
                    local_voice_clone._render_chunk("Это ошибка.", 10, "neutral", "nurlan")
                    local_voice_clone._render_chunk(
                        "Теперь скажи это спокойным голосом и постарайся не торопиться.",
                        10,
                        "encouraging",
                        "nurlan",
                    )
                self.assertEqual([c.args for c in cond_mock.call_args_list],
                                 [(ref, "cpu", 0., None), (ref, "cpu", 0., None)])
                for c in cond_mock.call_args_list:
                    self.assertFalse(c.kwargs.get("clarify", False))
                self.assertGreaterEqual(sampled_calls[0]["steps"], 12)
                self.assertEqual(sampled_calls[1]["steps"], 10)
            finally:
                local_voice_clone._render_chunk.cache_clear()
