import unittest
from unittest.mock import patch

import dialog
import native_lines
import server
import starter_tts
import voice


class LessonVoiceTests(unittest.TestCase):
    def test_default_order_conversation_plays_its_displayed_recordings(self):
        reply = dialog.start("cafe")
        for answer in ("Tea, please.", "No milk, please.", "To go, please.", None):
            with self.subTest(state=reply["state"]):
                recording = native_lines.lookup(reply["text"])
                self.assertIsNotNone(recording)
                self.assertEqual(server.lesson_reply(reply)["nativeLine"]["text"], recording.text)
                self.assertEqual(server.teacher_audio(reply["text"]), (recording.audio(), "audio/mpeg"))
            if answer:
                reply = dialog.turn(reply["state"], answer, reply["order"])

    def test_only_explicit_studio_mode_can_play_a_personal_take(self):
        line = dialog.start("cafe")["text"]
        with patch.object(native_lines, "lookup", return_value=None), \
             patch.object(voice, "synthesize", return_value=b"personal") as takes, \
             patch.object(voice, "synthesize_profile") as profile:
            self.assertEqual(server.teacher_audio(line), (starter_tts.synthesize(line, speaker="bdl"), "audio/wav"))
            self.assertEqual(server.teacher_audio(line, "starter"), (starter_tts.synthesize(line), "audio/wav"))
            takes.assert_not_called()
            profile.assert_not_called()
            self.assertEqual(server.teacher_audio(line, "lesson"), (b"personal", "audio/wav"))
