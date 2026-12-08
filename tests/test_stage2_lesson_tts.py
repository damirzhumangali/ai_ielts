import json
import sys
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import lesson_session
import local_voice_clone
import sam_qwen


class Stage2LessonAndTTSTests(unittest.TestCase):
    def _post_json(self, turns):
        def fake_post(messages, _timeout, **_kwargs):
            idx = len(turns)
            turns.append(messages[0]["content"])
            return {"message": {"content": json.dumps({
                "reaction": f"Nice detail on turn {idx + 1}!",
                "task": f"Follow-up question {idx + 1}?",
                "topic": "Everyday work",
                "corrections": (
                    [{"wrong": "I goed", "right": "I went", "rule": "После yesterday нужен Past Simple: went."}]
                    if "I goed" in messages[-1]["content"]
                    else []
                ),
                "words": [{"term": f"term{idx + 1}", "meaning": f"слово {idx + 1}"}],
                "casual": "I usually grab a coffee before heading to work." if idx % 2 == 0 else "",
                "advanced": "I tend to pick up a coffee prior to commuting." if idx % 2 == 0 else "",
                "note": "Добавлена естественная разговорная и C1 лексика." if idx % 2 == 0 else "",
            })}}
        return fake_post

    def test_lesson_turn_returns_native_upgrade_even_for_correct_schoolbook_answer(self):
        prompts = []
        gid = "1234567890abcdef1234567890abcdef"
        sid = "fedcba9876543210fedcba9876543210"
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "lessons.sqlite"
            with patch("lesson_session.sam_qwen._post", side_effect=self._post_json(prompts)):
                lesson_session.handle("open", {"guestId": gid, "level": "B1"}, db_path=db_path)
                res = lesson_session.handle(
                    "turn",
                    {
                        "guestId": gid,
                        "sessionId": sid,
                        "turnId": "11111111111111111111111111111111",
                        "text": "I always go to work after drinking coffee.",
                    },
                    db_path=db_path,
                )

        self.assertIn("nativeUpgrade", res)
        self.assertEqual(res["nativeUpgrade"]["casual"], "I usually grab a coffee before heading to work.")
        self.assertEqual(res["nativeUpgrade"]["advanced"], "I tend to pick up a coffee prior to commuting.")
        self.assertIn("Как сказать естественнее", res["text"])
        self.assertNotIn("Как сказать естественнее", res["voiceText"])

    def test_build_lesson_upgrade_merges_corrections_and_falls_back_cleanly(self):
        up = sam_qwen.build_lesson_upgrade(
            "I think this book is very good.",
            corrections=[{"wrong": "very good", "right": "really good", "rule": "Сильнее звучит really good."}],
        )
        self.assertEqual(up["engine"], "deterministic-fallback")
        self.assertTrue(up["casual"])
        self.assertTrue(up["advanced"])
        self.assertTrue(any(c["wrong"] == "very good" for c in up["corrections"]))
        self.assertIsNone(sam_qwen.build_lesson_upgrade("Привет, как дела?"))

    def test_lesson_turn_uses_pronunciation_report_and_emits_5_turn_summary(self):
        prompts = []
        gid = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
        sid = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"
        pron_rep = {
            "overallScore": 64,
            "wpm": 108,
            "pauseCount": 1,
            "weakWords": [{"word": "schedule", "score": 52, "ruGuide": "четче [ʃɛdʒuːl]", "tip": "Чётче [ʃ] в начале слова."}],
            "tip": "Следи за звуком [ʃ].",
        }
        texts = [
            "I goed to work at nine and started answering emails right away.",
            "Normally I review our schedule before talking to the team.",
            "Sometimes I prefer working quietly because I concentrate much faster.",
            "After lunch I check pending tasks and write short notes for tomorrow.",
            "Finally I shut down my laptop and go for a brisk walk in the park.",
        ]
        results = []
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "lessons.sqlite"
            with patch("lesson_session.sam_qwen._post", side_effect=self._post_json(prompts)):
                lesson_session.handle("open", {"guestId": gid, "level": "B1"}, db_path=db_path)
                for idx, txt in enumerate(texts):
                    tid = f"{idx:032x}"
                    res = lesson_session.handle(
                        "turn",
                        {
                            "guestId": gid,
                            "sessionId": sid,
                            "turnId": tid,
                            "text": txt,
                            "microphone": idx == 1,
                            **({"pronunciationReport": pron_rep} if idx == 1 else {}),
                        },
                        db_path=db_path,
                    )
                    results.append(res)
                # Idempotent retry of turn 5 keeps identical 5-turn summary without recomputing LLM
                retry5 = lesson_session.handle(
                    "turn",
                    {"guestId": gid, "sessionId": sid, "turnId": f"{4:032x}", "text": texts[4]},
                    db_path=db_path,
                )

        # Turn 2 has pronunciation feedback in Sam's text & voice + weakWords cue forwarded into subsequent prompt
        self.assertIn("schedule", results[1]["text"])
        self.assertIn("schedule", results[1]["voiceText"])
        self.assertIn("schedule", results[1]["pronunciationReport"]["weakWords"][0]["word"])
        self.assertIn("schedule", prompts[1])
        # Turns 1..4 do not show 5-turn criteria yet
        self.assertNotIn("criteria", results[3])
        # Turn 5 returns 4-criteria summary integrating measured pronunciation from turn 2
        turn5 = results[4]
        self.assertIn("criteria", turn5)
        self.assertEqual(set(turn5["criteria"].keys()), {"fluencyCoherence", "lexicalResource", "grammarAccuracy", "pronunciation"})
        self.assertEqual(turn5["criteria"]["fluencyCoherence"]["label"], "Беглость")
        self.assertEqual(turn5["criteria"]["lexicalResource"]["label"], "Лексика")
        self.assertEqual(turn5["criteria"]["grammarAccuracy"]["label"], "Грамматика")
        self.assertEqual(turn5["criteria"]["pronunciation"]["label"], "Произношение")
        self.assertIn("schedule", turn5["criteria"]["pronunciation"]["note"])
        self.assertEqual(turn5["criteria"], retry5["criteria"])

    def test_bilingual_spoken_form_and_synthesize_expand_numbers_and_symbols(self):
        sample = 'У тебя 18% и скажи: "I walked 20 minutes and paid $25.50 for 2 items!" А потом 2 + 2 = 4.'
        spoken = local_voice_clone._bilingual_spoken_form(sample)
        self.assertIn("восемнадцать процентов", spoken)
        self.assertIn("I walked twenty minutes and paid twenty five dollars fifty cents for two items!", spoken)
        self.assertIn("два плюс два равно четыре", spoken)

        captured = []
        with patch.object(local_voice_clone, "_kokoro_enabled", return_value=True), \
             patch.object(local_voice_clone, "_english_backend_and_voice", return_value=("f5", "")), \
             patch.object(local_voice_clone, "_recent_clip", side_effect=lambda s, *a, **kw: (captured.append(s), b"RIFF")[1]), \
             patch.object(local_voice_clone, "_render_in_worker", side_effect=lambda s, *a, **kw: (captured.append(s), b"RIFF")[1]), \
             patch("local_voice_clone.reference_pronunciation.entries", return_value={}):
            out = local_voice_clone.synthesize("Ты сказал I paid $15 and got 95% — круто!")
        self.assertEqual(out, b"RIFF")
        self.assertIn("I paid fifteen dollars and got ninety five percent", captured[0])
        self.assertIn("круто", captured[0])
        self.assertNotRegex(captured[0], r"\d")

    def test_teach_repairs_fenced_json_and_retries_cleanly_on_truncated_json(self):
        calls = []

        def flaky_post(messages, _timeout, **_kwargs):
            calls.append(_kwargs.get("response_format"))
            if len(calls) == 1:
                return {"message": {"content": '{"reaction": "broken'}}
            return {"message": {"content": '```json\n{"reaction": "Good!", "task": "What next?", "topic": "Work", "corrections": [], "words": [], "casual": "Nice one.", "advanced": "Quite impressive.", "note": "Чисто."}\n```'}}

        with patch("lesson_session.sam_qwen._post", side_effect=flaky_post):
            out = lesson_session._teach("I work every day.", [], "B1")

        self.assertEqual(len(calls), 2)
        self.assertEqual(out["reaction"], "Good!")
        self.assertEqual(out["nativeUpgrade"]["casual"], "Nice one.")


if __name__ == "__main__":
    unittest.main()
