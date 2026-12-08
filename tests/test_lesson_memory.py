import json
import sys
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import lesson_session


class LessonMemoryTests(unittest.TestCase):
    def test_teach_injects_top_mistakes_and_recent_vocab_across_turns(self):
        prompts = []

        def fake_post(messages, _timeout, **_kwargs):
            prompts.append(messages[0]["content"])
            idx = len(prompts)
            if idx == 1:
                return {"message": {"content": json.dumps({
                    "reaction": "Good start!",
                    "task": "What did you eat yesterday?",
                    "topic": "Daily routine",
                    "corrections": [{"wrong": "I goed", "right": "I went", "rule": "Past Simple of go is went."}],
                    "words": [{"term": "commute", "meaning": "поездка на работу"}],
                })}}
            return {"message": {"content": json.dumps({
                "reaction": "Nice, much cleaner!",
                "task": "Where will you commute tomorrow?",
                "topic": "Daily routine",
                "corrections": [],
                "words": [{"term": "schedule", "meaning": "расписание"}],
            })}}

        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "lessons.sqlite"
            with patch("lesson_session.sam_qwen._post", side_effect=fake_post):
                lesson_session.handle("open", {"guestId": "1234567890abcdef1234567890abcdef", "level": "A2"}, db_path=db_path)
                sid = "fedcba9876543210fedcba9876543210"
                lesson_session.handle(
                    "turn",
                    {"guestId": "1234567890abcdef1234567890abcdef", "sessionId": sid, "turnId": "abcdef1234567890abcdef1234567890", "text": "I goed to work."},
                    db_path=db_path,
                )
                turn2 = lesson_session.handle(
                    "turn",
                    {"guestId": "1234567890abcdef1234567890abcdef", "sessionId": sid, "turnId": "fedcba0987654321fedcba0987654321", "text": "I went to work early."},
                    db_path=db_path,
                )

        self.assertEqual(len(prompts), 2)
        self.assertNotIn("recurring past mistakes", prompts[0])
        self.assertIn("goed -> went", prompts[1])
        self.assertIn("commute", prompts[1])
        self.assertEqual(turn2["progress"]["answers"], 2)

    def test_memory_cue_orders_mistakes_by_count_descending(self):
        cue = lesson_session._memory_cue({
            "mistakes": [
                {"wrong": "a", "right": "b", "count": 1},
                {"wrong": "c", "right": "d", "count": 5},
                {"wrong": "e", "right": "f", "count": 3},
                {"wrong": "g", "right": "h", "count": 2},
            ],
            "words": [{"term": f"word{i}", "meaning": "m"} for i in range(7)],
        })
        self.assertLess(cue.index("c -> d"), cue.index("e -> f"))
        self.assertLess(cue.index("e -> f"), cue.index("g -> h"))
        self.assertNotIn("a -> b", cue)
        self.assertIn("word4", cue)
        self.assertNotIn("word5", cue)


if __name__ == "__main__":
    unittest.main()
