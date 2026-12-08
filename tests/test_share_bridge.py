import io
import json
import sys
import threading
import wave
from pathlib import Path
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "share"))

import bridge as share_bridge


def _make_wav_bytes(frames=4000):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(b"\x01\x00" * frames)
    return buf.getvalue()


def _invoke(route, payload, method="POST"):
    if isinstance(payload, (dict, list)):
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    else:
        raw = payload
    out = io.BytesIO()

    class DummyHandler(share_bridge.Handler):
        def __init__(self):
            self.path = route
            self.headers = {"Content-Length": str(len(raw))} if method == "POST" else {}
            self.rfile = io.BytesIO(raw)
            self.wfile = out
            self.close_connection = False
            self.responses = []
            self.sent_headers = []

        def send_response(self, code, _message=None):
            self.responses.append(code)

        def send_header(self, key, value):
            self.sent_headers.append((key, value))

        def end_headers(self):
            pass

        def send_error(self, code, message=None, explain=None):
            self.responses.append(code)

        def log_message(self, *_args):
            pass

    handler = DummyHandler()
    if method == "GET":
        handler.do_GET()
    else:
        handler.do_POST()
    return handler.responses[0], dict(handler.sent_headers), out.getvalue()


class ShareBridgeTests(unittest.TestCase):
    def test_chat_and_room_route_through_full_generate_with_tutor_and_auto_language(self):
        captured = {}

        def fake_generate(text, **kwargs):
            captured["text"] = text
            captured["kwargs"] = kwargs
            return "Nice try! **Keep** going."

        with patch("bridge.sam_qwen.generate", side_effect=fake_generate), \
             patch("bridge.sam_qwen.take_tone", return_value="angry"), \
             patch("bridge.sam_qwen.proofread_english", return_value=[]):
            code, _hdrs, raw = _invoke(
                "/room",
                {
                    "text": "I like python.",
                    "language": "en",
                    "autoLanguage": False,
                    "coachStyle": "standard",
                    "chatMode": "tutor",
                    "spokenAnswer": True,
                    "history": [{"role": "user", "text": "Hi"}, {"role": "assistant", "content": "Hello!"}],
                },
            )

        self.assertEqual(code, 200)
        body = json.loads(raw.decode("utf-8"))
        self.assertEqual(captured["kwargs"]["task"], "english_tutor")
        self.assertEqual(captured["kwargs"]["language"], "en")
        self.assertEqual(captured["kwargs"]["style"], "standard")
        self.assertTrue(captured["kwargs"]["spoken_answer"])
        self.assertEqual(captured["kwargs"]["history"], [
            {"role": "user", "text": "Hi"},
            {"role": "assistant", "text": "Hello!"},
        ])
        self.assertEqual(body["tone"], "encouraging")
        self.assertEqual(body["voiceText"], "Nice try! Keep going.")
        self.assertIn("coachState", body)
        self.assertEqual(body["corrections"], [])

    def test_chat_stream_emits_sse_events_including_sentence_voicetext_and_done(self):
        events_in = [
            ("tone", "playful"),
            ("delta", "One. "),
            ("sentence", "One."),
            ("delta", "Two."),
            ("sentence", "Two."),
            ("done", {"text": "One. Two.", "tone": "playful", "doneReason": "stop"}),
        ]
        with patch("bridge.sam_qwen.generate_stream", return_value=iter(events_in)):
            code, hdrs, raw = _invoke(
                "/chat/stream",
                {"text": "Привет", "language": "ru", "coachStyle": "edgy", "chatMode": "assistant", "history": []},
            )

        self.assertEqual(code, 200)
        self.assertIn("text/event-stream", hdrs["Content-Type"])
        text = raw.decode("utf-8")
        self.assertIn('event: tone\ndata: "playful"\n\n', text)
        self.assertIn('event: delta\ndata: "One. "\n\n', text)
        self.assertIn('event: sentence\ndata: {"text": "One.", "voiceText": "One."}\n\n', text)
        self.assertIn("event: done\ndata: ", text)
        done_json = json.loads(text.split("event: done\ndata: ", 1)[1].split("\n\n", 1)[0])
        self.assertEqual(done_json["text"], "One. Two.")
        self.assertEqual(done_json["tone"], "playful")
        self.assertEqual(done_json["coachStyle"], "edgy")
        self.assertIn("coachState", done_json)

    def test_voice_slots_do_not_starve_chat_or_listen(self):
        acquired = [share_bridge.VOICE_SLOTS.acquire(blocking=False) for _ in range(6)]
        self.assertTrue(all(acquired))
        try:
            voice_code, _, _ = _invoke("/voice", {"text": "Hi"})
            self.assertEqual(voice_code, 429)
            with patch("bridge.sam_qwen.generate", return_value="Still available!"), \
                 patch("bridge.sam_qwen.take_tone", return_value="encouraging"):
                chat_code, _, chat_raw = _invoke("/chat", {"text": "Hello", "language": "en", "history": []})
            self.assertEqual(chat_code, 200)
            self.assertEqual(json.loads(chat_raw)["text"], "Still available!")
        finally:
            for _ in acquired:
                share_bridge.VOICE_SLOTS.release()

    def test_listen_forwards_combined_dialogue_vocab_and_language_hint(self):
        wav = _make_wav_bytes()
        captured = {}

        def fake_recognize(raw_wav, language, **kwargs):
            captured["language"] = language
            captured["kwargs"] = kwargs
            return {"text": "I had a deadline", "confidence": 0.9, "wordScores": [{"word": "deadline", "confidence": 0.55}]}

        pron_sample = {"overallScore": 72, "wpm": 115, "pauseCount": 0, "weakWords": [{"word": "deadline", "score": 55, "tip": "Чётче согласные."}]}
        with patch("bridge.coach_audio.activity", return_value=[(0, 3200)]), \
             patch("bridge.coach_audio.coach_pronunciation.assess_utterance", return_value=pron_sample), \
             patch("bridge.local_whisper.recognize", side_effect=fake_recognize):
            code, _, raw = _invoke(
                "/listen?language=ru&languageHint=en&speechPrompt=Yesterday%20deadline&lessonPrompt=Work.%20Vocab%20deadline",
                wav,
            )

        self.assertEqual(code, 200)
        parsed = json.loads(raw)
        self.assertEqual(parsed["text"], "I had a deadline")
        self.assertEqual(parsed["pronunciationReport"], pron_sample)
        self.assertEqual(captured["language"], "ru")
        self.assertEqual(captured["kwargs"]["language_hint"], "en")
        self.assertIn("Work. Vocab deadline", captured["kwargs"]["prompt"])
        self.assertIn("Yesterday deadline", captured["kwargs"]["prompt"])

        with patch("bridge.coach_audio.assess_drill", return_value={"target": "deadline", "recognizedText": "deadline", "pronunciationReport": pron_sample}):
            d_code, _, d_raw = _invoke("/pronunciation/drill?target=deadline", wav)
        self.assertEqual(d_code, 200)
        self.assertEqual(json.loads(d_raw)["target"], "deadline")

    def test_chat_stream_falls_back_to_generate_when_stream_finishes_empty(self):
        with patch("bridge.sam_qwen.generate_stream", return_value=iter([("done", None)])), \
             patch("bridge.sam_qwen.generate", return_value="Fallback reply."), \
             patch("bridge.sam_qwen.take_tone", return_value="encouraging"):
            code, _hdrs, raw = _invoke(
                "/chat/stream",
                {"text": "Hello", "language": "en", "chatMode": "assistant", "history": []},
            )

        self.assertEqual(code, 200)
        text = raw.decode("utf-8")
        self.assertIn('event: delta\ndata: "Fallback reply."\n\n', text)
        self.assertIn('event: sentence\ndata: {"text": "Fallback reply.", "voiceText": "Fallback reply."}\n\n', text)
        done_json = json.loads(text.split("event: done\ndata: ", 1)[1].split("\n\n", 1)[0])
        self.assertEqual(done_json["text"], "Fallback reply.")


if __name__ == "__main__":
    unittest.main()
