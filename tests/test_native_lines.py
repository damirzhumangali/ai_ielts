import unittest
import csv

import dialog
import native_lines


class NativeTeacherRecordings(unittest.TestCase):
    def test_each_cafe_reply_has_a_whole_recording_and_credits(self):
        credits = native_lines.CREDITS.read_text(encoding="utf-8")
        for prompt in dialog.spoken_lines("cafe"):
            with self.subTest(prompt=prompt):
                clip = native_lines.lookup(prompt)
                self.assertIsNotNone(clip)
                self.assertEqual(clip.speaker, "Charles Kelly (CK)")
                self.assertIn(clip.text, credits)
                self.assertIn(clip.url, credits)
                data = clip.audio()
                self.assertGreater(len(data), 2000)
                self.assertTrue(data.startswith(b"ID3") or data[:1] == b"\xff")

    def test_display_transcribes_actual_question_and_unknown_has_no_clip(self):
        milk = native_lines.lookup("Would you like milk?")
        self.assertEqual(milk.text, "Do you want some milk?")
        self.assertIsNone(native_lines.lookup("My name is Sam. Hi! What's your name?"))

    def test_practice_examples_match_the_written_answer_exactly(self):
        credits = native_lines.CREDITS.read_text(encoding="utf-8")
        for text in ("Tea, please.", "Coffee, please.", "Where are you from?", "Goodbye!"):
            with self.subTest(text=text):
                clip = native_lines.practice_recording(text)
                self.assertIsNotNone(clip)
                self.assertEqual(clip.text, text)
                self.assertIn(clip.url, credits)
                self.assertGreater(len(clip.audio()), 2000)
        for text in ("I would like a coffee.", "No milk, please.", "No, thank you."):
            self.assertIsNone(native_lines.practice_recording(text))

    def test_ielts_audio_matches_each_entry_in_the_speaker_credits(self):
        with native_lines.IELTS_CREDITS.open(encoding="utf-8") as source:
            rows = list(csv.DictReader(source, delimiter="\t"))
        self.assertEqual(len({row["audio_id"] for row in rows}), len(rows))
        for row in rows:
            with self.subTest(text=row["text"]):
                audio = native_lines.exact_recording(row["text"])
                self.assertEqual(audio.sentence_id, int(row["sentence_id"]))
                self.assertIn(row["text"], native_lines.recorded_sentences())
                self.assertTrue(row["text_author"] and int(row["audio_id"]) > 0)
                self.assertGreater(len(audio.audio()), 2000)

    def test_successful_answers_have_a_complete_spoken_followup(self):
        for text, spoken in [
            ("What do you like most about living in boston?", "What do you like most about Boston?"),
            ("What do you like most about living in Almaty?", "What do you like about it?"),
            ("What do you enjoy most about building instruments?", "What do you like about it?"),
        ]:
            self.assertEqual(native_lines.coach_wording(text), spoken)
            self.assertIsNotNone(native_lines.exact_recording(spoken))
        dynamic = 'You said “I commute by ferry”. How has that changed since last year?'
        self.assertEqual(native_lines.coach_wording(dynamic), dynamic)
        quoted = 'You said “First I asked. Why? Then I asked again.”'
        self.assertEqual(native_lines.coach_wording(quoted), quoted)
