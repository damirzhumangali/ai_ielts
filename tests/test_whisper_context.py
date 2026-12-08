import sys
from pathlib import Path
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import coach_audio
import local_whisper


class WhisperContextTests(unittest.TestCase):
    def test_whisper_server_uses_higher_beam_for_turbo_only(self):
        commands = []

        class FakeProc:
            def poll(self):
                return None

        def fake_popen(cmd, **_kwargs):
            commands.append(cmd)
            return FakeProc()

        with patch("local_whisper.subprocess.Popen", side_effect=fake_popen):
            s1 = local_whisper._WhisperServer("/usr/local/bin/whisper-server", local_whisper.MODEL)
            s2 = local_whisper._WhisperServer("/usr/local/bin/whisper-server", local_whisper.TURBO_MODEL)
            s1.public.cleanup()
            s2.public.cleanup()

        self.assertEqual(commands[0][commands[0].index("--best-of") + 1], "1")
        self.assertEqual(commands[0][commands[0].index("--beam-size") + 1], "1")
        self.assertEqual(commands[1][commands[1].index("--best-of") + 1], "2")
        self.assertEqual(commands[1][commands[1].index("--beam-size") + 1], "3")

    def test_whisper_server_transcribe_keeps_up_to_420_char_prompt(self):
        captured = {}
        srv = local_whisper._WhisperServer.__new__(local_whisper._WhisperServer)
        srv.port = 9101
        srv.prefix = "/turbo"
        srv.await_ready = lambda: None

        class FakeResp:
            status = 200

            def read(self, _n=-1):
                return b'{"text": "hello world"}'

        class FakeConn:
            def __init__(self, *_args, **_kwargs):
                pass

            def request(self, _method, _path, body=None, headers=None):
                captured["body"] = body

            def getresponse(self):
                return FakeResp()

            def close(self):
                pass

        long_prompt = "word " * 120
        with patch("local_whisper.http.client.HTTPConnection", FakeConn):
            out = srv.transcribe(b"RIFFdata", "ru", prompt=long_prompt)

        self.assertEqual(out["text"], "hello world")
        body_text = captured["body"].decode("latin1")
        marker = 'name="prompt"\r\n\r\n'
        sent_prompt = body_text.split(marker, 1)[1].split("\r\n--SamWav", 1)[0]
        self.assertEqual(len(sent_prompt), 420)

    def test_whisper_prompt_includes_recent_context_without_question(self):
        prompt = coach_audio._whisper_prompt(
            {
                "speechPrompt": "Я сегодня готовился к deadline. Vocab: deadline, deploy",
            },
            "ru",
        )
        self.assertIn("bilingual English-Russian tutor", prompt)
        self.assertIn("deadline", prompt)
        self.assertIn("deploy", prompt)

    def test_whisper_prompt_filters_cyrillic_in_en_mode_and_dedups_lesson(self):
        prompt = coach_audio._whisper_prompt(
            {
                "topic": "Travel",
                "question": "Where did you go?",
                "lessonPrompt": "Travel. Where did you go?. itinerary",
                "speechPrompt": "Вчера я ездил в airport. Vocab: itinerary, boarding pass",
            },
            "en",
        )
        self.assertIn("itinerary", prompt)
        self.assertIn("airport.", prompt)
        self.assertIn("boarding pass", prompt)
        self.assertNotRegex(prompt, r"[а-яёА-ЯЁ]")
        self.assertEqual(prompt.lower().count("where did you go?"), 1)


if __name__ == "__main__":
    unittest.main()
