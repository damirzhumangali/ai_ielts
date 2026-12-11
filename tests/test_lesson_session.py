import json
import tempfile
import unittest
import uuid
from pathlib import Path
from unittest.mock import patch

import lesson_session as lessons


class GuestLessonTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.db = Path(temp.name) / "lessons.db"
        self.ids = {key: str(uuid.uuid4()) for key in ("guestId", "sessionId", "turnId")}
        self.feedback = {"reaction": "A walk sounds nice.", "task": "Who went with you?",
                         "topic": "A walk", "words": [{"term": "park", "meaning": "парк"}],
                         "corrections": [{"wrong": "go", "right": "went", "rule": "Past Simple"}]}

    def call(self, action, **fields):
        return lessons.handle(action, {**self.ids, **fields}, self.db)

    def test_retry_then_late_dispute_preserves_other_answers_and_guests(self):
        empty = self.call("progress")
        self.assertEqual(self.call("open", level="A1")["lesson"]["task"], "Where do you live?")
        with patch.object(lessons, "_teach", return_value=self.feedback) as teach:
            def turn(**fields):
                return self.call("turn", text="Yesterday I go to the park.", microphone=True, **fields)
            first = turn()["progress"]
            self.assertEqual(first, turn()["progress"])
            teach.assert_called_once()
            turn(turnId=str(uuid.uuid4()))
            other = str(uuid.uuid4())
            self.assertEqual(self.call("progress", guestId=other), empty)
            with self.assertRaises(ValueError):
                self.call("dispute", guestId=other)
            turn(guestId=other)
            self.assertEqual(self.call("dispute"), first)
            self.assertEqual(self.call("dispute"), first)
            self.assertEqual(self.call("progress", guestId=other), first)
            with self.assertRaises(ValueError):
                turn()
            self.assertEqual(first["mistakes"][0]["count"], 1)

    def test_chat_does_not_trigger_unsolicited_grammar_correction(self):
        state = lessons.sam_qwen._prepare_prose_turn("I didn't went yesterday", "en", "assistant", [])
        self.assertEqual(state[1], [])
        self.assertIsNone(state[2])

    def test_typed_answer_cannot_be_removed_as_microphone_error(self):
        with patch.object(lessons, "_teach", return_value=self.feedback):
            self.call("turn", text="Yesterday I go to the park.")
        with self.assertRaises(ValueError):
            self.call("dispute")
        self.assertEqual(self.call("progress")["answers"], 1)

    def test_unavailable_model_does_not_record_a_turn(self):
        with patch.object(lessons.sam_qwen, "_post", return_value=None), self.assertRaises(RuntimeError):
            self.call("turn", text="Yesterday I went to the park.")
        self.assertEqual(self.call("progress")["answers"], 0)

    def test_suggested_topics_custom_topic_and_ielts_card_open(self):
        opened = self.call("open", level="B1")
        topics = opened["lesson"].get("suggestedTopics") or []
        self.assertEqual([t["id"] for t in topics], ["daily_coffee", "personal_weekend", "work_study", "ielts_mock"])
        self.assertTrue(topics[3].get("ieltsCard", {}).get("prompt"))

        ielts = self.call("open", level="B2", topicId="ielts_mock")
        self.assertTrue(ielts["lesson"].get("ieltsCard"))
        self.assertIn("IELTS", ielts["lesson"]["topic"])

        custom = self.call("open", level="B1", customTopic="Python Backend Interview")
        self.assertEqual(custom["lesson"]["topic"], "Python Backend Interview")
        self.assertIn("Python Backend Interview", custom["lesson"]["task"])

        captured = []
        def fake_post(messages, _timeout, **_kwargs):
            captured.append(messages[0]["content"])
            return {"message": {"content": json.dumps({
                "reaction": "Great start!",
                "task": "How did you prepare for coding questions?",
                "topic": "Python Backend Interview",
                "corrections": [],
                "words": [],
                "casual": "I practiced algorithms every evening.",
                "advanced": "I honed my algorithmic problem-solving nightly.",
                "note": "Добавлена более точная лексика.",
            })}}

        with patch("lesson_session.sam_qwen._post", side_effect=fake_post):
            self.call("turn", text="I prepared well for the Python interview.", topic="Python Backend Interview", scenarioPrompt="Roleplay interview")
        self.assertIn("Roleplay interview", captured[0])
