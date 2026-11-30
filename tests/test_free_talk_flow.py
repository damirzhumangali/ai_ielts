import json
import os
import tempfile
import unittest
from unittest.mock import Mock, patch

import conversation
import dialog
import learned_dialogue
import pronunciation
import server
import starter_tts


class FreeTalkFlow(unittest.TestCase):
    @patch("sam_qwen.prewarm")
    @patch("sam_qwen.generate", return_value="Who else works at the university?")
    def test_legacy_http_chat_accepts_its_old_payload_and_continues_an_ielts_session(self, generate, _warm):
        handler = server.TutorHandler.__new__(server.TutorHandler)
        handler.path = "/api/talk"
        handler._check_origin = Mock()
        handler._json = Mock()
        server.TutorHandler._dispatch(handler, False)
        start = handler._json.call_args.args[0]
        self.assertEqual(start["practice"]["phase"], "interview")
        handler._body = Mock(return_value=json.dumps({
            "text": "What is the capital of Peru?", "memory": start["memory"],
        }).encode())
        server.TutorHandler._dispatch(handler, True)
        redirect = handler._json.call_args.args[0]
        self.assertIn("IELTS", redirect["voiceText"])
        self.assertNotIn("Lima", redirect["text"])
        generate.assert_not_called()
        self.assertEqual(redirect["coachState"], start["coachState"])
        answer = "I live in Lima because I work at the university."
        handler._body.return_value = json.dumps({
            "text": answer, "memory": redirect["memory"], "coachState": redirect["coachState"],
            "language": "en", "chatMode": "free",
        }).encode()
        server.TutorHandler._dispatch(handler, True)
        self.assertEqual(handler._json.call_args.args[0]["coachState"]["practice"]["samples"], [answer])
        generate.assert_called_once()

    def test_unknown_question_can_be_taught_in_the_conversation(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"CHAT_DATA_DIR": tmp}):
            question = "When does the Riverside library close?"
            reply = server.talk_turn(question)
            self.assertFalse(reply["understood"])
            self.assertEqual(reply["memory"]["unanswered"], question)
            self.assertIsNone(learned_dialogue.lookup(question))
            saved = server.talk_turn("Запомни ответ: It closes at seven.", reply["memory"])
            self.assertEqual((saved["text"], saved["source"]), ("It closes at seven.", "learned"))
            self.assertFalse(saved["memory"]["unanswered"])
            fresh = server.talk_turn("Could you tell me when the Riverside library closes?",
                                     conversation.start()["memory"])
            self.assertEqual(fresh["text"], "It closes at seven.")
            # An ordinary answer or a save command without a pending question cannot overwrite it.
            server.talk_turn("Remember this answer: Eight.", fresh["memory"])
            self.assertEqual(learned_dialogue.lookup(question)["answer"], "It closes at seven.")

    def test_off_topic_question_in_a_lesson_keeps_the_order_and_the_step(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"CHAT_DATA_DIR": tmp}):
            body = {"state": "cafe_milk", "text": "Why is the sky blue?", "order": {"drink": "tea"}, "attempts": 1}
            reply = server.lesson_conversation(body, dialog.turn(body["state"], body["text"], body["order"]))
            self.assertIn("IELTS", reply["hint"])
            self.assertNotIn("aside", reply)
            self.assertEqual((reply["action"], reply["state"], reply["order"], reply["attempts"]),
                             ("clarify", "cafe_milk", {"drink": "tea"}, 1))

    def test_voice_teaching_can_pause_between_command_and_answer_or_cancel(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"CHAT_DATA_DIR": tmp}):
            question = "Where is locker forty?"
            unknown = server.talk_turn(question)
            def begin():
                prompt = server.talk_turn("Remember this answer.", unknown["memory"])
                self.assertEqual(prompt["memory"]["awaiting"], "teach_answer")
                self.assertIsNone(learned_dialogue.lookup(question))
                return prompt["memory"]
            server.talk_turn("Cancel.", begin())
            result = server.talk_turn("Next to the stairs.", begin())
            self.assertEqual(result["source"], "learned")
            fresh = server.talk_turn("Do you happen to know where locker forty is?")
            self.assertEqual(fresh["text"], "Next to the stairs.")

    def test_arbitrary_english_answers_are_spoken_with_numbers_and_names(self):
        text = pronunciation.speech_text("Damir, 17 plus 8 is 25. Can't Alice help John?")
        self.assertIn("twenty five", text)
        for voice in ("slt", "bdl"):
            wav = starter_tts.synthesize(text, speaker=voice, flexible=True)
            self.assertEqual(wav[:4], b"RIFF")
            self.assertGreater(len(wav), 10000)
        self.assertFalse(pronunciation.speech_text("Ответ на русском"))
