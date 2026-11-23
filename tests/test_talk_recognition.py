from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

import numpy as np

import native_lines
import pronunciation
import starter
import starter_tts
import talk_recognition
import voice
import word_dictation


class ConversationMicrophoneTests(unittest.TestCase):
    examples = ("Where do you live?", "I like football.")
    learned = ("When does the Riverside library close?", "Where is locker 24?", "Can Alice help John?")

    def hear(self, phrase, speaker="slt"):
        wav = starter_tts.synthesize(pronunciation.speech_text(phrase), speaker=speaker, flexible=True)
        return talk_recognition.recognize(wav, self.examples, self.learned)["text"]

    def test_composes_unlisted_personal_replies_and_preserves_negation(self):
        for phrase in ("I live in Berlin and I like chess.", "I live in Astana and I like reading.",
                       "I don't like chess.", "I don't live in London."):
            self.assertNotIn(phrase, self.examples)
            for speaker in ("slt", "bdl"):
                with self.subTest(phrase=phrase, speaker=speaker):
                    self.assertEqual(self.hear(phrase, speaker), phrase)

    def test_dynamic_questions_and_their_distinctions(self):
        paraphrase = "Could you tell me when the Riverside library closes?"
        self.assertNotIn(paraphrase, self.learned)
        for phrase in (self.learned[0], paraphrase, self.learned[1]):
            for speaker in ("slt", "bdl"):
                with self.subTest(phrase=phrase, speaker=speaker):
                    self.assertEqual(self.hear(phrase, speaker), phrase)
        for phrase in ("Could you tell me when the Riverside library opens?", "Where is locker 25?",
                       "Can't Alice help John?", "Can Sam help John?"):
            with self.subTest(phrase=phrase):
                self.assertEqual(self.hear(phrase), "")

    def test_silence_and_unrelated_lesson_answer_are_rejected(self):
        result = talk_recognition.recognize(voice._wav(np.zeros(16000)), self.examples, self.learned)
        self.assertEqual((result["text"], result["reason"]), ("", "silence"))
        self.assertEqual(self.hear("Coffee, please."), "")

    def test_a_learner_can_ask_a_question_also_used_by_the_teacher(self):
        phrase = "What would you like to drink?"
        self.assertEqual(self.hear(phrase), phrase)

    def test_new_question_survives_a_similar_catalog_question(self):
        phrase = "How far is the train station?"
        self.assertNotIn(phrase, talk_recognition.voice_phrases())
        wav = starter_tts.synthesize(phrase, flexible=True)
        result = talk_recognition.recognize(wav)
        self.assertEqual(result["text"], phrase)
        self.assertEqual(result["source"], "dictation")
        self.assertEqual(result["confirm"], not result.get("firstPass", False))

    def test_single_word_response_is_enabled_by_the_dialogue_context(self):
        wav = starter_tts.synthesize("Blue.", flexible=True)
        sample = starter.prepare_mic(starter.read_wav(wav))
        self.assertEqual(word_dictation.decode(sample)["text"], "")
        result = talk_recognition.recognize(wav, awaiting="color")
        self.assertEqual((result["text"], result["confirm"]), ("Blue.", True))
        tone = np.pad(.08 * np.sin(np.arange(10000) * .2), (3000, 4000))
        self.assertFalse(talk_recognition.recognize(voice._wav(tone), awaiting="color")["text"])

    @unittest.skipUnless(shutil.which("mpg123"), "extracting the bundled human recording needs mpg123")
    def test_actual_speakers_name_question(self):
        clip = native_lines.lookup("Hi! What's your name?")
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "speaker.wav"
            subprocess.run(["mpg123", "-q", "-m", "-r", "16000", "-w", str(path), str(clip.path)], check=True)
            reply = talk_recognition.recognize(path.read_bytes(), self.examples, self.learned)
        self.assertEqual(reply["text"], "What's your name?")
