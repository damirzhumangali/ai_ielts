import json
import unittest
from unittest.mock import Mock, patch

import numpy as np

import coach_audio
import local_whisper as whisper


class WhisperTests(unittest.TestCase):
    def output(self, text="I worked in a bakery.", language="en", logprob=-.18, silence=.02):
        return {"language": language, "segments": [
            {"text": text, "avg_logprob": logprob, "no_speech_prob": silence}]}

    def test_opening_starts_both_recognizers_even_if_one_is_unavailable(self):
        for first in (Mock(), OSError(), None):
            with self.subTest(first=first), patch.object(whisper, "_get_service", side_effect=[first, Mock()]) as get:
                self.assertTrue(whisper.prewarm())
                self.assertEqual([call.args[0] for call in get.call_args_list], [whisper.MODEL, whisper.TURBO_MODEL])

    def test_clear_developed_english_turn_is_read_in_one_pass(self):
        wav = coach_audio.wave_bytes(np.ones(5 * 16000, dtype=np.float32) * .02)
        accurate = whisper._reading(self.output("Instead, my sister brought her own lunch."), "local-whisper-turbo")
        with patch.object(whisper.coach_language_id, "developed_probability", return_value=.03), \
                patch.object(whisper, "_decode", return_value=accurate) as decode:
            self.assertIs(whisper.recognize(wav, "en", bilingual=True), accurate)
            decode.assert_called_once_with(whisper.TURBO_MODEL, wav, "en", bilingual=False)

    def test_weak_english_reading_rechecks_language_and_keeps_a_russian_answer(self):
        wav = coach_audio.wave_bytes(np.ones(5 * 16000, dtype=np.float32) * .02)
        weak = whisper._reading(self.output("The weather.", logprob=-.7), "local-whisper-turbo")
        russian = whisper._reading(self.output("Я работаю здесь по субботам.", language="ru", logprob=-.1))
        with patch.object(whisper.coach_language_id, "developed_probability", return_value=.05), \
                patch.object(whisper, "_decode", side_effect=[weak, russian]) as decode:
            self.assertIs(whisper.recognize(wav, "en", bilingual=True), russian)
            self.assertTrue(decode.call_args.kwargs["bilingual"])

    def test_preview_language_must_be_detected_and_never_blocks_a_recording(self):
        service = Mock()
        service.transcribe.side_effect = [self.output(), self.output(language="french"), self.output(logprob=-.9)]
        with patch.object(whisper, "_get_service", return_value=service):
            self.assertEqual(whisper.preview_language(b"early"), "en")
            self.assertIsNone(whisper.preview_language(b"other language"))
            self.assertIsNone(whisper.preview_language(b"uncertain speech"))
            with whisper._LOCK:
                self.assertIsNone(whisper.preview_language(b"decoder already busy"))
        self.assertEqual(service.transcribe.call_count, 3)

    def test_early_english_hint_requires_agreement_with_the_full_take(self):
        wav = coach_audio.wave_bytes(np.zeros(5 * 16000, dtype=np.float32))
        with patch.object(whisper.coach_language_id, "developed_probability", return_value=.3):
            self.assertTrue(whisper._long_english_turn(wav, "ru", True, "en"))
            self.assertFalse(whisper._long_english_turn(wav, "en", True, None))
        with patch.object(whisper.coach_language_id, "developed_probability", return_value=.97):
            self.assertFalse(whisper._long_english_turn(wav, "en", True, "en"))

    def test_full_recording_with_uncertain_final_clause_stays_editable(self):
        raw = self.output()
        raw["segments"] += self.output("Until April.", logprob=-1.1)["segments"]
        heard = whisper._reading(raw)
        self.assertEqual(heard["text"], "I worked in a bakery. Until April.")
        self.assertTrue(heard["confirm"])
        self.assertFalse(heard["firstPass"])
        self.assertEqual(whisper._reading(self.output(" [Music] "))["text"], "")
        self.assertFalse(whisper._reading(self.output(silence=.90, logprob=-.65))["firstPass"])
        with self.assertRaises(ValueError):
            whisper._reading(self.output(logprob=float("nan")))

    def test_model_transcribes_russian_directly_or_retries_an_unsupported_language(self):
        service = Mock()
        service.transcribe.side_effect = [self.output("Я вырос в деревне.", language="russian", logprob=-.08),
                                          self.output("Bonjour", language="fr"), self.output(logprob=-.12)]
        with patch.object(whisper, "_get_service", return_value=service):
            russian = whisper.recognize(b"wav1", "en", bilingual=True)
            self.assertEqual((russian["text"], russian["heardLanguage"]), ("Я вырос в деревне.", "ru"))
            english = whisper.recognize(b"wav2", "en", bilingual=True)
        self.assertEqual(english["source"], "local-whisper-small")
        self.assertTrue(english["firstPass"])
        self.assertEqual([c.args for c in service.transcribe.call_args_list],
                         [(b"wav1", "auto"), (b"wav2", "auto"), (b"wav2", "en")])

    def test_audio_gate_preserves_internal_pause_and_never_calls_decoder_on_silence(self):
        recognizer = Mock(return_value=whisper._reading(self.output()))
        quiet = np.zeros(32_000, np.float32)
        self.assertEqual(coach_audio.listen(coach_audio.wave_bytes(quiet), "en", {},
                                           recognizer=recognizer)["reason"], "silence")
        recognizer.assert_not_called()
        # Two speech islands separated by one second of thinking time.
        samples = np.zeros(56_000, np.float32)
        rng = np.random.default_rng(10)
        samples[4000:11_000] = rng.normal(0, .04, 7000)
        samples[27_000:34_000] = rng.normal(0, .04, 7000)
        result = coach_audio.listen(coach_audio.wave_bytes(samples), "en", {}, recognizer=recognizer)
        self.assertEqual(result["source"], "local-whisper-small")
        submitted = coach_audio.starter.read_wav(recognizer.call_args.args[0])
        self.assertGreater(len(submitted), 30_000)
        self.assertLess(len(submitted), 48_000)
        self.assertGreater(np.count_nonzero(submitted), 13_000)

    def test_unavailable_daemon_returns_control_to_project_reader(self):
        with patch.object(whisper, "_get_service", return_value=None):
            self.assertIsNone(whisper.recognize(b"wav", "en", bilingual=True))
        service = Mock()
        service.transcribe.side_effect = ConnectionResetError()
        with patch.object(whisper, "_get_service", return_value=service), patch.object(whisper, "_close"), \
                patch.object(whisper, "_retry_after", {}):
            self.assertIsNone(whisper.recognize(b"wav", "en", bilingual=True))

    def test_uncertain_audio_is_reread_in_the_detected_language(self):
        quick, accurate = Mock(), Mock()
        quick.transcribe.return_value = self.output("Мы подождали.", language="ru", logprob=-.55)
        accurate.transcribe.return_value = self.output("Мы подождали сестру.", language="ru")
        with patch.object(whisper, "_get_service", side_effect=[quick, accurate]):
            heard = whisper.recognize(b"same wav", "en", bilingual=True)
        accurate.transcribe.assert_called_once_with(b"same wav", "ru")
        self.assertEqual((heard["text"], heard["source"]), ("Мы подождали сестру.", "local-whisper-turbo"))

    def test_failed_second_read_keeps_the_first_transcript(self):
        small = Mock()
        small.transcribe.return_value = self.output("I work on the morning ferry.", logprob=-.50)
        with patch.object(whisper, "_get_service", side_effect=[small, None]):
            result = whisper.recognize(b"original", "en", bilingual=True)
        self.assertEqual(result["text"], "I work on the morning ferry.")

    def test_private_worker_posts_original_pcm_without_an_external_request(self):
        server = whisper._WhisperServer.__new__(whisper._WhisperServer)
        server.ready, server.port, server.prefix = True, 29150, "/unique"
        packet = b"RIFF\x00\n\xffWAVE"
        with patch.object(whisper.http.client, "HTTPConnection") as connection:
            conn = connection.return_value
            conn.getresponse.return_value.status = 200
            conn.getresponse.return_value.read.return_value = json.dumps(self.output()).encode()
            self.assertEqual(server.transcribe(packet, "ru")["language"], "en")
            connection.assert_called_once_with("127.0.0.1", 29150, timeout=10)
            method, path = conn.request.call_args.args
            self.assertEqual((method, path), ("POST", "/unique/inference"))
            body = conn.request.call_args.kwargs["body"]
            self.assertIn(b'name="language"\r\n\r\nru\r\n', body)
            self.assertIn(packet, body)
            conn.close.assert_called_once()

    def test_cyrillic_mislabel_retries_in_russian_when_bilingual(self):
        service = Mock()
        service.transcribe.side_effect = [
            self.output("Ти вообще тупий.", language="uk", logprob=-.2),
            self.output("Ты вообще тупой.", language="ru", logprob=-.12),
        ]
        with patch.object(whisper, "_get_service", return_value=service):
            heard = whisper.recognize(b"wav_cyr", "en", bilingual=True)
        self.assertEqual((heard["text"], heard["heardLanguage"]), ("Ты вообще тупой.", "ru"))
        self.assertEqual([c.args for c in service.transcribe.call_args_list],
                         [(b"wav_cyr", "auto"), (b"wav_cyr", "ru")])

    def test_weak_per_word_probability_escalates_to_turbo_and_forwards_context_prompt(self):
        small_raw = {
            "language": "en",
            "segments": [{
                "text": "I sink about it.",
                "avg_logprob": -0.10,
                "no_speech_prob": 0.01,
                "words": [
                    {"word": " I", "start": 0.0, "end": 0.1, "probability": 0.99},
                    {"word": " sink", "start": 0.1, "end": 0.35, "probability": 0.41},
                    {"word": " about", "start": 0.35, "end": 0.55, "probability": 0.95},
                    {"word": " it.", "start": 0.55, "end": 0.7, "probability": 0.97},
                ],
            }],
        }
        turbo_raw = self.output("I think about it.", language="en", logprob=-0.09)
        small_svc, turbo_svc = Mock(), Mock()
        small_svc.transcribe.return_value = small_raw
        turbo_svc.transcribe.return_value = turbo_raw
        with patch.object(whisper, "_get_service", side_effect=[small_svc, turbo_svc]):
            heard = whisper.recognize(b"short_wav", "en", bilingual=True, prompt="IELTS question: Why?")
        self.assertEqual(heard["text"], "I think about it.")
        self.assertEqual(heard["source"], "local-whisper-turbo")
        self.assertEqual(small_svc.transcribe.call_args.kwargs.get("prompt"), "IELTS question: Why?")
        self.assertEqual(turbo_svc.transcribe.call_args.kwargs.get("prompt"), "IELTS question: Why?")

        # Confirm _WhisperServer sends prompt in multipart body only when non-empty.
        srv = whisper._WhisperServer.__new__(whisper._WhisperServer)
        srv.ready, srv.port, srv.prefix = True, 29150, "/unique"
        with patch.object(whisper.http.client, "HTTPConnection") as connection:
            conn = connection.return_value
            conn.getresponse.return_value.status = 200
            conn.getresponse.return_value.read.return_value = json.dumps(self.output()).encode()
            srv.transcribe(b"WAV", "en", prompt="Topic: travel")
            body = conn.request.call_args.kwargs["body"]
            self.assertIn(b'name="prompt"\r\n\r\nTopic: travel\r\n', body)
