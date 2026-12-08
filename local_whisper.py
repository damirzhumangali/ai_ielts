"""Persistent bilingual whisper.cpp recognition on this computer."""
import atexit
import http.client
import json
import math
import os
from pathlib import Path
import re
import secrets
import shutil
import socket
import subprocess
import tempfile
import threading
import time

import coach_language_id
import starter


MODEL = Path(__file__).resolve().parent / "models" / "whisper" / "ggml-small-q5_1.bin"
TURBO_MODEL = MODEL.with_name("ggml-large-v3-turbo-q5_0.bin")
SOURCE = "local-whisper-small"
_LANGUAGES = {"english": "en", "russian": "ru", "kazakh": "kk", "en": "en", "ru": "ru", "kk": "kk"}
_KK_SCRIPT_RE = re.compile(r"[әғқңөұүһі]", re.I)
_TR_SCRIPT_RE = re.compile(r"[üöşçğəÜÖŞÇĞƏ\u0130\u0131]")
_RU_TO_KK_PHONETIC_RE = re.compile(
    r"\b(?:селим|салем|салям|калын|халын|калай|халай|жаксы|жумыс\w*|барамын|бардым|"
    r"казак\w*|агылшын\w*|тусиндир\w*|тусинбед\w*|тусин\w*|комек\w*|истей\w*|турады|канша|"
    r"билмей\w*|билем\w*|берши|сойле\w*|китап|уйрен\w*|келди\w*|отыр\w*|жатыр\w*|турм\w*|журм\w*|"
    r"кушти|рахмет|иа|жок|бугин|ертен|кеше|кайда\w*|кашан|кандай|менин|сенин|ауа\s+рай\w*|bugun|bugün|salem|kalay)\b",
    re.I,
)
_RU_DISTINCT_RE = re.compile(
    r"[ёъьэ]|\b(?:привет|здравствуй\w*|как|дела|почему|зачем|что|это|просто|давай|скажи|объясни|"
    r"переведи|меня|хорошо|можно|очень|сегодня|завтра|вчера|спасибо|хочу|буду|нужно|надо|тебе|тебя|"
    r"если|когда|потому|чтобы|мы|вы|они|она|его|её|их|был[аио]?)\b|"
    r"[а-я]{2,}(?:ться|тся|ого|его|ому|ему|ыми|ими|али|ала|ать|ять)\b",
    re.I,
)
_LOCK = threading.Lock()
_services = {}
_retry_after = {}


class _WhisperServer:
    def __init__(self, binary, model):
        # A private URL distinguishes this specific child from other local
        # services, including a process which wins the ephemeral-port race.
        self.prefix = "/sam-" + secrets.token_hex(20)
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", 0))
            self.port = sock.getsockname()[1]
        self.public = tempfile.TemporaryDirectory(prefix="sam-whisper-empty-")
        try:
            is_turbo = model == TURBO_MODEL or str(model) == str(TURBO_MODEL)
            best_of, beam_size = ("2", "3") if is_turbo else ("1", "1")
            self.process = subprocess.Popen(
                [binary, "-m", str(model), "--host", "127.0.0.1", "--port", str(self.port),
                 "--request-path", self.prefix, "--public", self.public.name, "-t", "6",
                 "--no-language-probabilities", "--best-of", best_of, "--beam-size", beam_size, "-sns"],
                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
        except OSError:
            self.public.cleanup()
            raise
        self.ready = False

    def request(self, method, path, timeout, body=None, headers=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)
        try:
            conn.request(method, self.prefix + path, body=body, headers=headers or {})
            response = conn.getresponse()
            if response.status != 200:
                raise OSError(f"Local whisper.cpp returned {response.status}")
            return json.loads(response.read(2_000_000))
        finally:
            conn.close()

    def await_ready(self):
        if self.ready:
            return
        deadline = time.monotonic() + 12
        while self.process.poll() is None and time.monotonic() < deadline:
            try:
                status = self.request("GET", "/health", .3)
                if isinstance(status, dict) and status.get("status") == "ok":
                    self.ready = True
                    return
            except (OSError, ValueError, http.client.HTTPException):
                pass
            time.sleep(.06)
        raise OSError("Local whisper.cpp did not start")

    def transcribe(self, wav, language, prompt=""):
        self.await_ready()
        boundary = "SamWav" + secrets.token_hex(16)
        fields = {"language": language, "response_format": "verbose_json"}
        clean_prompt = " ".join(str(prompt or "").split())[:420]
        if clean_prompt:
            fields["prompt"] = clean_prompt
        chunks = [
            (f'--{boundary}\r\nContent-Disposition: form-data; name="{key}"\r\n\r\n{value}\r\n').encode()
            for key, value in fields.items()
        ]
        chunks += [(f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="answer.wav"\r\n'
                    'Content-Type: audio/wav\r\n\r\n').encode(), wav, f"\r\n--{boundary}--\r\n".encode()]
        return self.request("POST", "/inference", max(10, len(wav) / 32_000),
                            b"".join(chunks), {"Content-Type": "multipart/form-data; boundary=" + boundary})

    def close(self):
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        self.public.cleanup()


def _get_service(model):
    service = _services.get(model)
    if service is not None and service.process.poll() is None:
        return service
    _close(model)
    if time.monotonic() < _retry_after.get(model, 0) or not model.is_file():
        return None
    binary = shutil.which("whisper-server") or "/opt/homebrew/bin/whisper-server"
    if not os.access(binary, os.X_OK):
        return None
    _services[model] = _WhisperServer(binary, model)
    return _services[model]


def _close(model):
    service = _services.pop(model, None)
    if service is not None:
        service.close()


@atexit.register
def _close_all():
    for model in list(_services):
        _close(model)


def prewarm():
    """Start loading weights while Sam speaks. Actual requests wait for readiness."""
    if not _LOCK.acquire(blocking=False):
        return True
    try:
        # Loading the second encoder on the learner's first difficult answer
        # used to add seconds. Both child processes load their weights asynchronously.
        available = False
        for model in (MODEL, TURBO_MODEL):
            try:
                available |= _get_service(model) is not None
            except OSError:
                continue
        return available
    finally:
        _LOCK.release()


def _extract_whisper_words(segments):
    """Aggregate BPE token probabilities into per-word confidence items."""
    raw_groups = []
    for segment in segments:
        words = segment.get("words") if isinstance(segment, dict) else None
        if not isinstance(words, list):
            continue
        cur = None
        for entry in words:
            if not isinstance(entry, dict) or not isinstance(entry.get("word"), str):
                continue
            piece = entry["word"]
            try:
                prob = float(entry.get("probability", 1.0))
                start_t = float(entry.get("start", 0.0))
                end_t = float(entry.get("end", start_t))
            except (TypeError, ValueError):
                continue
            if not math.isfinite(prob):
                continue
            prob = max(0.0, min(1.0, prob))
            starts_new = cur is None or piece[:1].isspace()
            if starts_new and re.fullmatch(r"\s*[.,!?;:\"”»)]+\s*", piece):
                continue
            if starts_new:
                if cur is not None:
                    raw_groups.append(cur)
                cur = {"raw": piece, "probs": [prob], "start": start_t, "end": end_t}
            else:
                cur["raw"] += piece
                cur["probs"].append(prob)
                cur["end"] = max(cur["end"], end_t)
        if cur is not None:
            raw_groups.append(cur)

    word_scores = []
    for group in raw_groups:
        tokens = re.findall(r"[A-Za-z]+(?:['’][A-Za-z]+)?", group["raw"].replace("’", "'"))
        conf = round(min(group["probs"]), 3)
        for tok in tokens:
            word_scores.append({
                "word": tok,
                "confidence": conf,
                "start": round(group["start"], 3),
                "end": round(group["end"], 3),
            })
    return word_scores


def _reading(body, source=SOURCE):
    if not isinstance(body, dict) or not isinstance(body.get("segments"), list):
        raise ValueError("Malformed local transcription")
    language = _LANGUAGES.get(body.get("language"))
    parts = []
    scores = []
    uncertain = False
    for segment in body["segments"]:
        text = " ".join(segment["text"].split())
        if not text or not any(c.isalpha() or c.isdigit() for c in text):
            continue
        if re.fullmatch(r"\s*(?:\[[^\]]*\]|\([^()]*\)|♪+)\s*", text):
            continue
        logprob = float(segment["avg_logprob"])
        no_speech = float(segment.get("no_speech_prob", 0))
        if not math.isfinite(logprob) or not math.isfinite(no_speech):
            raise ValueError("Invalid local acoustic score")
        scores.append(math.exp(min(0., logprob)))
        uncertain |= logprob < -1.0 or (no_speech > .65 and logprob < -.40)
        parts.append(text)
    line = " ".join(parts)
    words = re.findall(r"[\w’']+", line.lower())
    # Decoder loops sometimes survive VAD when a recording contains music.
    if len(words) >= 12 and len(set(words)) <= len(words) / 4:
        uncertain = True
    if not line or language not in ("en", "ru", "kk"):
        return {"text": "", "confidence": 0., "source": source, "reason": "unrecognized"}
    result = {"text": line, "confidence": round(min(scores), 3), "firstPass": not uncertain,
              "confirm": uncertain, "heardLanguage": language, "source": source}
    if language == "en":
        word_scores = _extract_whisper_words(body["segments"])
        if word_scores:
            result["wordScores"] = word_scores
    return result


def _has_weak_words(result, threshold=0.72):
    """Return True when Whisper per-word confidence indicates accented or ambiguous speech."""
    if not isinstance(result, dict):
        return False
    scores = result.get("wordScores")
    if not isinstance(scores, list) or not scores:
        return False
    return any(
        isinstance(item, dict) and float(item.get("confidence", 1.0)) < threshold
        and len(re.sub(r"[^A-Za-z]", "", str(item.get("word") or ""))) >= 2
        for item in scores
    )


def _decode(model, wav, language, *, bilingual, prompt=""):
    try:
        service = _get_service(model)
        if service is None:
            return None
        lang = "auto" if bilingual else language
        body = service.transcribe(wav, lang, prompt=prompt) if prompt else service.transcribe(wav, lang)
        if bilingual and isinstance(body, dict) and body.get("segments") and body.get("language") not in _LANGUAGES:
            joined = " ".join(seg.get("text", "") for seg in body["segments"] if isinstance(seg, dict))
            retry_lang = (
                "kk" if _KK_SCRIPT_RE.search(joined)
                else ("ru" if re.search(r"[а-яё]", joined, re.I) else language)
            )
            body = service.transcribe(wav, retry_lang, prompt=prompt) if prompt else service.transcribe(wav, retry_lang)
        return _reading(body, SOURCE if model == MODEL else "local-whisper-turbo")
    except (OSError, ValueError, TypeError, KeyError, http.client.HTTPException):
        _close(model)
        _retry_after[model] = time.monotonic() + 15
        return None


def preview_language(wav):
    """Identify the language while the mic is open. Never queue behind a full turn."""
    if not _LOCK.acquire(blocking=False):
        return None
    try:
        service = _get_service(MODEL)
        if service is not None:
            heard = _reading(service.transcribe(wav, "auto"))
            if heard.get("firstPass") and heard["confidence"] >= .55 and len(heard["text"].split()) >= 2:
                if heard["heardLanguage"] == "ru" and (
                    heard["confidence"] < .80 or not _RU_DISTINCT_RE.search(heard["text"])
                ):
                    return None
                return heard["heardLanguage"]
    except (OSError, ValueError, TypeError, KeyError, http.client.HTTPException):
        pass
    finally:
        _LOCK.release()
    return None


def _long_english_turn(wav, language, bilingual, language_hint):
    # Our recorder sends mono 16 kHz PCM16. Preserve the light decoder for
    # short clips, including lesson controls and one-word answers.
    if len(wav) < 44 + 4 * 32_000 or language_hint == "ru" or (language != "en" and language_hint != "en"):
        return False
    if not bilingual:
        return True
    try:
        samples = starter.read_wav(wav, max_seconds=125)
        russian = coach_language_id.developed_probability(samples)
    except (ValueError, OSError):
        return False
    # An English preview comes from Whisper on this take. The acoustic
    # classifier still checks the *whole* turn, including a change of language.
    return russian is not None and russian <= (.6 if language_hint == "en" else .1)


def recognize(wav, language, *, bilingual, language_hint=None, prompt=""):
    """Read spoken turns cleanly, escalating to Turbo for kk, long English, or accented/unclear speech."""
    decode_kw = {"prompt": prompt} if prompt else {}
    with _LOCK:
        if language == "kk" or language_hint == "kk":
            turbo_kk = _decode(TURBO_MODEL, wav, "kk", bilingual=False, **decode_kw)
            if turbo_kk and turbo_kk.get("text") and (turbo_kk.get("firstPass") or turbo_kk.get("confidence", 0) >= .45):
                return turbo_kk
            if bilingual:
                auto_turbo = _decode(TURBO_MODEL, wav, "auto", bilingual=True, **decode_kw)
                if auto_turbo and auto_turbo.get("text") and auto_turbo.get("confidence", 0) > (turbo_kk or {}).get("confidence", 0):
                    return auto_turbo
            if turbo_kk and turbo_kk.get("text"):
                return turbo_kk
        accurate = None
        direct_english = _long_english_turn(wav, language, bilingual, language_hint)
        if direct_english:
            accurate = _decode(TURBO_MODEL, wav, "en", bilingual=False, **decode_kw)
            if accurate and accurate.get("firstPass") and accurate["confidence"] >= .70 and not _has_weak_words(accurate):
                return accurate
        # If the language hint or transcript is uncertain, let Whisper detect
        # the language freely. This also handles a Russian/Kazakh answer in an English lesson.
        first = _decode(MODEL, wav, language, bilingual=bilingual, **decode_kw)
        if first and first.get("heardLanguage") == "ru" and bilingual and language != "ru":
            try:
                samples = starter.read_wav(wav)
            except Exception:
                samples = None
            p_ru = coach_language_id.probability(samples) if samples is not None else None
            if p_ru is not None and p_ru <= 0.48:
                en_rescue = _decode(TURBO_MODEL, wav, "en", bilingual=False, **decode_kw)
                if en_rescue and en_rescue.get("text") and en_rescue.get("confidence", 0) >= 0.50 and re.search(r"[A-Za-z]{2,}", en_rescue["text"]):
                    return en_rescue
        first_text = (first or {}).get("text") or ""
        first_kk = bool(first and (_KK_SCRIPT_RE.search(first_text) or first.get("heardLanguage") == "kk"))
        phonetic_kk = bool(
            bilingual
            and first
            and (
                (first.get("heardLanguage") == "ru"
                 and _RU_TO_KK_PHONETIC_RE.search(first_text)
                 and not _RU_DISTINCT_RE.search(first_text))
                or (first.get("heardLanguage") == "en"
                    and (_TR_SCRIPT_RE.search(first_text) or (language != "en" and _RU_TO_KK_PHONETIC_RE.search(first_text))))
            )
        )
        if phonetic_kk:
            kk_probe = _decode(TURBO_MODEL, wav, "kk", bilingual=False, **decode_kw)
            if kk_probe and kk_probe.get("text") and (
                _KK_SCRIPT_RE.search(kk_probe["text"])
                or kk_probe.get("confidence", 0) >= first.get("confidence", 0)
            ):
                return kk_probe
        if first and first.get("firstPass") and first["confidence"] >= .86 and not _has_weak_words(first) and not first_kk and not phonetic_kk:
            return first
        heard_language = "kk" if first_kk else (first and first.get("heardLanguage"))
        reuse_english = direct_english and (heard_language == "en" or not bilingual) and accurate is not None
        turbo_bilingual = bilingual and (
            not heard_language
            or (language == "ru" and heard_language == "ru" and not _RU_DISTINCT_RE.search(first_text))
        )
        second = accurate if reuse_english else _decode(
            TURBO_MODEL, wav, heard_language or language, bilingual=turbo_bilingual, **decode_kw)
        second_text = (second or {}).get("text") or ""
        second_tr_kk = bool(
            second
            and (_TR_SCRIPT_RE.search(second_text) or (language != "en" and second.get("heardLanguage") == "en" and _RU_TO_KK_PHONETIC_RE.search(second_text)))
        )
        if (
            bilingual
            and second
            and (
                second_tr_kk
                or (
                    second.get("heardLanguage") == "ru"
                    and not _KK_SCRIPT_RE.search(second_text)
                    and not _RU_DISTINCT_RE.search(second_text)
                    and (language == "ru" or _RU_TO_KK_PHONETIC_RE.search(first_text) or _RU_TO_KK_PHONETIC_RE.search(second_text))
                    and len(second_text.split()) <= 12
                    and (second.get("confidence", 0) < .86 or _RU_TO_KK_PHONETIC_RE.search(second_text))
                )
            )
        ):
            kk_probe = _decode(TURBO_MODEL, wav, "kk", bilingual=False, **decode_kw)
            if (
                kk_probe
                and kk_probe.get("text")
                and _KK_SCRIPT_RE.search(kk_probe["text"])
                and (second_tr_kk or kk_probe.get("confidence", 0) >= second.get("confidence", 0))
            ):
                return kk_probe
        if not first or not first.get("text"):
            return second or accurate or first
        if second and second.get("firstPass"):
            # A much shorter reading can lose a clause even if its few words
            # are clear. Preserve the longer reading for review in that case.
            if len(second["text"].split()) * 2 >= len(first["text"].split()):
                return second
        if second and second.get("text") and _has_weak_words(first) and not _has_weak_words(second):
            if len(second["text"].split()) * 2 >= len(first["text"].split()):
                return second
        return first
