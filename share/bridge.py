"""Public demo API. Only text generation, transcription and synthesis are exposed."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import http.client
import io
import json
import sys
import threading
import wave
from urllib.parse import parse_qs, urlsplit, urlencode

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import lesson_session
import coach_language
import coach_audio
import local_whisper
import sam_qwen
import starter
from server import start_coach

slots = threading.BoundedSemaphore(3)
LIMITS = {"/chat": 24000, "/voice": 6000, "/listen": 1440044, "/language": 1440044, "/room": 640000, "/prepare": 2048, "/native-upgrade": 12000}


for action in ("open", "turn", "dispute", "progress"):
    LIMITS["/lesson/" + action] = 640000


class Handler(BaseHTTPRequestHandler):
    timeout = 15

    def reply(self, code, data, mime="application/json"):
        if mime == "application/json":
            data = json.dumps(data, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        target = urlsplit(self.path)
        if target.path == "/health":
            return self.reply(200, {"online": True})
        if target.path == "/room":
            params = parse_qs(target.query)
            language = "en" if params.get("language") == ["en"] else "ru"
            style = "edgy" if params.get("coachStyle") == ["edgy"] else "standard"
            return self.reply(200, start_coach(language, "assistant", coach_style=style))
        self.send_error(404)

    def do_POST(self):
        target = urlsplit(self.path)
        route = target.path
        if route not in LIMITS:
            return self.send_error(404)
        if not slots.acquire(blocking=False):
            return self.reply(429, {"error": "Сэм сейчас занят. Попробуй через несколько секунд."})
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= LIMITS[route]:
                return self.send_error(413)
            raw = self.rfile.read(size)
            if len(raw) != size:
                return self.send_error(400)
            if route.startswith("/lesson/"):
                return self.reply(200, lesson_session.handle(route.rsplit("/", 1)[1], json.loads(raw)))
            if route == "/prepare":
                sam_qwen.prewarm()
                return self.reply(200, {"preparing": True})
            if route in ("/listen", "/language"):
                with wave.open(io.BytesIO(raw)) as wav:
                    if wav.getparams()[:3] != (1, 2, 16000) or not 2000 <= wav.getnframes() <= 720000:
                        raise ValueError()
                if not coach_audio.activity(starter.read_wav(raw, max_seconds=45)):
                    empty = {"language": None} if route == "/language" else {"text": "", "reason": "no_speech"}
                    return self.reply(200, empty)
                if route == "/language":
                    return self.reply(200, {"language": local_whisper.preview_language(raw)})
                params = parse_qs(target.query)
                prompt = params.get("lessonPrompt", [""])[0][:240]
                language = "en" if params.get("language") == ["en"] else "ru"
                return self.reply(200, local_whisper.recognize(raw, language, bilingual=True, prompt=prompt) or {"text": ""})
            body = json.loads(raw)
            if not isinstance(body, dict) or not isinstance(body.get("text"), str):
                raise ValueError()
            text = body["text"].strip()
            if not 0 < len(text) <= (2400 if route == "/voice" else 4000):
                raise ValueError()
            if route == "/native-upgrade":
                return self.reply(200, sam_qwen.native_upgrade(text))
            if route == "/voice":
                tone = body.get("tone", "neutral")
                if tone not in ("neutral", "encouraging", "angry", "playful"):
                    raise ValueError()
                conn = http.client.HTTPConnection("127.0.0.1", 8765, timeout=90)
                try:
                    params = parse_qs(target.query)
                    voice = {"dialogue": "yes", "preset": "video2" if params.get("preset") == ["video2"] else "nurlan",
                             "rate": "0.8" if params.get("rate") == ["0.8"] else "1"}
                    conn.request("POST", "/api/coach/voice?" + urlencode(voice), json.dumps({"text": text, "tone": tone}), {"Content-Type": "application/json"})
                    response = conn.getresponse()
                    audio = response.read()
                    if response.status != 200 or not audio.startswith(b"RIFF"):
                        raise RuntimeError("voice")
                    return self.reply(200, audio, "audio/wav")
                finally:
                    conn.close()
            history = body.get("history", [])
            if not isinstance(history, list) or len(history) > 512:
                raise ValueError()
            hint = "en" if body.get("language") == "en" else "ru"
            language = coach_language.turn_language(text, hint)
            edgy = body.get("edgy") is True or body.get("coachStyle") == "edgy"
            style = "edgy" if edgy else "standard"
            prompt = (sam_qwen._ASSISTANT_EDGY_SYSTEM if edgy else sam_qwen._ASSISTANT_SYSTEM)[language]
            messages = [{"role": "system", "content": prompt + " In casual conversation, respond to meaning. Only assess grammar when explicitly asked. Use the conversation for follow-up questions. Match the level of detail the user requests."}]
            context = []
            remaining = 5000
            for item in reversed(history[-24:]):
                if not isinstance(item, dict) or item.get("role") not in ("user", "assistant"):
                    raise ValueError()
                previous = item.get("text", item.get("content"))
                if not isinstance(previous, str):
                    raise ValueError()
                if not remaining:
                    break
                previous = previous[:min(remaining, 2000)]
                remaining -= len(previous)
                context.append({"role": item["role"], "content": previous})
            joke_history = [{"role": m["role"], "text": m["content"]} for m in reversed(context)]
            if joke := sam_qwen.instant_joke_reply(text, language=language, style=style, history=joke_history):
                answer, tone = joke
            else:
                messages.extend(reversed(context))
                messages.append({"role": "user", "content": text})
                result = sam_qwen._post(messages, 80, num_ctx=4096, num_predict=sam_qwen._assistant_token_budget(text, bool(body.get("spokenAnswer"))))
                answer = ((result or {}).get("message") or {}).get("content", "").strip()
                if not answer:
                    raise RuntimeError("chat")
                tone = sam_qwen.take_tone(answer, user_text=text, style=style)
            reply = start_coach(language, "assistant", coach_style=style) if route == "/room" else {}
            reply.update(text=answer, tone=tone, voiceText=sam_qwen._strip_markdown_for_speech(answer), dialogueEngine=sam_qwen.MODEL)
            self.reply(200, reply)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except (ValueError, EOFError, wave.Error):
            self.reply(400, {"error": "Проверь текст или запись и попробуй ещё раз."})
        except Exception:
            self.reply(503, {"error": "Сэм сейчас недоступен. Попробуй ещё раз чуть позже."})
        finally:
            slots.release()


if __name__ == "__main__":
    ThreadingHTTPServer(("127.0.0.1", 8877), Handler).serve_forever()
