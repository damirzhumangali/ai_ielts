"""Generate Sam's speech locally from the supplied recording and installed F5 weights."""
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from functools import lru_cache
from hashlib import sha256
from importlib.resources import files
import io
import multiprocessing
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import textwrap
from typing import NamedTuple
import wave

import numpy as np
from neural_tts import clean_text_for_speech, is_test_runner, strip_list_markers
from pronunciation import syllable_count
import reference_pronunciation

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "models" / "f5_russian" / "F5TTS_v1_Base"
MODEL_V4 = ROOT / "models" / "f5_russian" / "F5TTS_v1_Base_v4_winter" / "model_212000.safetensors"
RUACCENT_DIR = ROOT / "models" / "ruaccent"
VIDEO_VOICE = ROOT / "data" / "sam-video-voice"
EXTRA_REFERENCE = ROOT / "data" / "sam-extra-voice" / "neutral.wav"
ENGLISH_REFERENCE = VIDEO_VOICE / "english-ref.wav"
_EXPRESSIVE_TAIL_START = 3.04
_EXPRESSIVE_TAIL_TEXT = "Представляешь ебанутых неудачников, которые разносят череп по всей ванной?"
_EMPHATIC_TAIL_START = 3.04
_EMPHATIC_TAIL_TEXT = "Ты хоть на секунду включи мозги и подумай!"
_NEUTRAL_TRIM_START = 0.
_NEUTRAL_TRIM_SECONDS = 2.16
_NEUTRAL_TRIM_TEXT = "Всё хорошо. Давай спокойно обсудим."
_LIVELY_TRIM_START = 0.
_LIVELY_TRIM_SECONDS = None
_LIVELY_TRIM_TEXT = _NEUTRAL_TRIM_TEXT
_using_video = (VIDEO_VOICE / "neutral.wav").is_file()
REF_AUDIO = VIDEO_VOICE / "neutral.wav" if _using_video else ROOT / "nurlan_ref.wav"
REF_TEXT = "Мы год в Москве живём, и вот она весь этот год сидела дома с ребёнком."
ANGRY_REFERENCE = VIDEO_VOICE / "angry.wav" if _using_video else ROOT / "data" / "sam-angry-reference.wav"
EMPHATIC_REFERENCE = VIDEO_VOICE / "angry-emphasis.wav"
# The first complete thought ends before the speaker raises his voice to a shout.
ANGRY_REF_SECONDS = 2.58
ANGRY_REF_TEXT = "Ничего. Сука, ненавижу вот это «ничего»."
GREETINGS = ROOT / "data" / "reference-greetings"
VOICE_CACHE_DIR = ROOT / "data" / "voice-cache"
KOKORO_DIR = ROOT / "models" / "kokoro"
KOKORO_MODEL = KOKORO_DIR / "kokoro-v1.0.onnx"
KOKORO_VOICES = KOKORO_DIR / "voices-v1.0.bin"
_ENGLISH_F5_REPO = "SWivid/F5-TTS"
_ENGLISH_F5_CKPT = "F5TTS_v1_Base/model_1250000.safetensors"
_ENGLISH_F5_VOCAB = "F5TTS_v1_Base/vocab.txt"
_POCKET_ENGLISH_VOICES = {"nurlan": "bill_boerst", "video2": "paul"}
_KOKORO_ENGLISH_VOICES = {"nurlan": "am_adam", "video2": "am_michael"}
TONY_QUESTION = "А ты никогда не подумал насчёт… Ну, ты понял."
_ALMATY_RU = re.compile(r"\bалматы\b", re.IGNORECASE)
_SENTENCE_BREAK = re.compile(r"(?<=[.!?…])\s+|(?<=[.!?…][\"'’”»)])\s+")
_SHORT_FOLLOWUP = re.compile(r"(?:[^\W\d_]+(?:['’-][^\W\d_]+)*\s+)?[^\W\d_]+(?:['’-][^\W\d_]+)*[.!?…]+[\"'’”»)]*")
_LOCK = threading.Lock()
_worker = None
_kokoro_worker = None
_warmup = None


class VoiceUnavailable(RuntimeError):
    pass


def _tony_question(text):
    words = re.findall(r"\w+", text.casefold().replace("ё", "е"))
    return words == ["а", "ты", "никогда", "не", "подумал", "насчет", "ну", "ты", "понял"]


def _vocoder_path():
    local = MODEL.parent / "vocos"
    cache = Path(os.environ.get("HF_HUB_CACHE") or
                 Path(os.environ.get("HF_HOME") or Path.home() / ".cache" / "huggingface") / "hub")
    snapshots = cache / "models--charactr--vocos-mel-24khz" / "snapshots"
    for path in (local, *sorted(snapshots.glob("*"))):
        if (path / "config.yaml").is_file() and (path / "pytorch_model.bin").is_file():
            return path
    raise VoiceUnavailable("Для голоса из записи нужен локальный вокодер Vocos.")


@lru_cache(maxsize=5)
def _reference_text(path):
    if path.parent not in (VIDEO_VOICE, EXTRA_REFERENCE.parent):
        return ANGRY_REF_TEXT if path == ANGRY_REFERENCE else REF_TEXT
    try:
        text = path.with_suffix(".txt").read_text(encoding="utf-8").strip()
    except (OSError, UnicodeError):
        text = ""
    if not text:
        raise VoiceUnavailable(f"Для образца {path.name} нужна точная расшифровка в {path.stem}.txt.")
    return text


@lru_cache(maxsize=5)
def _reference_id(path):
    digest = sha256(path.read_bytes())
    if path.parent in (VIDEO_VOICE, EXTRA_REFERENCE.parent):
        digest.update(_reference_text(path).encode("utf-8"))
        if path == REF_AUDIO and _using_video:
            digest.update(f"\0trim:{_NEUTRAL_TRIM_START}:{_NEUTRAL_TRIM_SECONDS}:{_NEUTRAL_TRIM_TEXT}".encode("utf-8"))
    return digest.digest()


def _angry_reference_for(chunk):
    if (ANGRY_REFERENCE.parent == VIDEO_VOICE and _is_english_speech(chunk)
            and EMPHATIC_REFERENCE.is_file() and EMPHATIC_REFERENCE.with_suffix(".txt").is_file()):
        return EMPHATIC_REFERENCE
    # This sample has a sharp attack. Longer thoughts and their echoes use
    # the steadier take, which reliably finishes the repeated word.
    if ANGRY_REFERENCE.parent == VIDEO_VOICE and chunk.rstrip('"»”’\')').endswith(("!", "?")):
        words = re.findall(r"[^\W\d_]+", chunk)
        if (2 <= len(words) <= 4 and all(re.fullmatch(r"[а-яё]+", w, re.I) for w in words)
                and not _SENTENCE_BREAK.search(chunk) and EMPHATIC_REFERENCE.is_file()
                and EMPHATIC_REFERENCE.with_suffix(".txt").is_file()):
            return EMPHATIC_REFERENCE
    return ANGRY_REFERENCE


class _ActedReading(NamedTuple):
    model_text: str
    timing_text: str  # Also selects the deterministic F5 seed.
    min_steps: int = 16
    extra_seconds: float = 0.
    ending_drop: float = 0.  # Semitones

    @property
    def hold_o(self):
        return " тысяч кусочков," in self.model_text and self.ending_drop > 0


def _acted_reading(text, tone):
    if tone != "angry" or not _using_video:
        return None
    # Keep the short line's emphatic reference, timing and seed. Only the
    # model sees the written stress on е, with room to finish the last vowel.
    if text.strip('"«»') == "Слышь, ты, сука охуевшая!":
        return _ActedReading(text.replace("охуевшая", "охуе́вшая"), text, min_steps=20, extra_seconds=.12)
    if text.startswith("Тебе повезёт, если я расхурячу "):
        articulated = text.replace("расхурячу", "рас-ху-ря-чу", 1)
        return _ActedReading(articulated, articulated, ending_drop=3.8)
    return None


def greeting_path(text, tone="neutral", *, preset="nurlan"):
    if _is_english_speech(text) or _has_bilingual_english(text):
        # Only reuse an English opening packaged for this synthesis version and voice.
        return GREETINGS / _disk_cache_path(text, tone, preset, 12).name
    if preset == "video2":
        sample = _extra_sample(tone)
        reference = b"sam-video2-v9\0" + sample.name.encode() + b"\0" + _reference_id(sample) + b"\0" + tone.encode() + b"\0"
        if tone == "neutral" and _tony_question(text):
            reference += b"acted-question-v1\0"
            text = TONY_QUESTION
        return GREETINGS / (sha256(reference + text.strip().encode()).hexdigest() + ".wav")
    reference = _reference_id(REF_AUDIO)
    if tone in ("encouraging", "playful"):
        reference += f"\0lively-{tone}-v11".encode()
    if tone == "angry":
        reference += b"\0angry-firm-v18\0" + _reference_id(ANGRY_REFERENCE)
        chunks = list(_voice_chunks(_spoken_form(text), tone))
        if any(_SENTENCE_BREAK.search(chunk) for chunk in chunks):
            reference += b"\0connected-followup-v1"
        if (any(_angry_reference_for(chunk) == EMPHATIC_REFERENCE for chunk in chunks)
                or (ANGRY_REFERENCE.parent == VIDEO_VOICE and re.search(r"[а-яё]", text, re.I)
                    and EMPHATIC_REFERENCE.is_file() and EMPHATIC_REFERENCE.with_suffix(".txt").is_file())):
            reference += b"\0short-emphasis-v1\0" + _reference_id(EMPHATIC_REFERENCE)
        for chunk in chunks:
            reading = _acted_reading(chunk, tone)
            if reading:
                reference += b"\0acted-reading\0" + repr(tuple(reading)).encode()
                if reading.hold_o:
                    reference += b"\0stressed-o-hold-v1"
    key = sha256(reference + text.strip().encode()).hexdigest()
    return GREETINGS / (key + ".wav")


def _clean_stage_reference(samples):
    """Remove the room bed from the acted 24 kHz reference before F5 learns its sound."""
    from scipy.ndimage import gaussian_filter, gaussian_filter1d, maximum_filter1d
    from scipy.signal import istft, stft

    rate = 24000
    if len(samples) < rate // 2:
        return samples
    _, times, spectrum = stft(samples, fs=rate, nperseg=768, noverlap=576)
    power = np.abs(spectrum) ** 2
    level = np.sqrt(power.sum(axis=0))
    # The fades at the edges are digital silence, not examples of the room.
    interior = (times > .11) & (times < len(samples) / rate - .11)
    quiet_level, speech_level = np.percentile(level[interior], [22, 90])
    if quiet_level <= max(1.e-5, .08 * speech_level):
        return samples
    quiet = interior & (level <= quiet_level)
    noise = gaussian_filter1d(np.median(power[:, quiet], axis=1) / np.log(2.), 1.1)
    local_power = gaussian_filter(power, (.7, 1.))
    mask = np.maximum(.065, 1 - 3 * noise[:, None] / np.maximum(local_power, 1.e-12))
    _, clean = istft(spectrum * gaussian_filter(mask, (.9, .7)), fs=rate, nperseg=768, noverlap=576)
    clean = clean[:len(samples)]

    # Ease down lingering audience sound between words. Surrounding speech
    # holds the gain open across consonant attacks and short closures.
    hop = 120
    windows = np.lib.stride_tricks.sliding_window_view(np.pad(clean, 240), 480)[::hop]
    rms = np.sqrt(np.mean(windows ** 2, axis=1))
    open_level = max(.39 * np.percentile(rms, 90), 1.e-6)
    gain = np.clip((maximum_filter1d(rms, 9, mode='nearest') / open_level) ** 1.3, .095, 1.)
    envelope = np.interp(np.arange(len(clean)), np.arange(len(gain)) * hop, gaussian_filter1d(gain, 2))
    return (clean * envelope).astype(np.float32)


def _clarify_reference(samples, rate=24000, *, p_gain=.60, a_gain=.65):
    """Remove sub-85 Hz rumble and restore dark-mic vocal presence and air before F5 mel extraction."""
    if rate <= 12000 or len(samples) <= 48:
        return samples.astype("float32", copy=False)
    from scipy.signal import butter, sosfiltfilt

    hp = sosfiltfilt(butter(2, 85., btype="high", fs=rate, output="sos"), samples).astype("float32")
    pres = sosfiltfilt(butter(2, [1400., 5200.], btype="bandpass", fs=rate, output="sos"), hp)
    air = sosfiltfilt(butter(2, [5200., min(10200., rate * .44)], btype="bandpass", fs=rate, output="sos"), hp)
    return (hp + p_gain * pres + a_gain * air).astype("float32")


@lru_cache(maxsize=6)
def _conditioning(path, device, start=0., seconds=None, clean=False, *, clarify=False):
    import torch

    if not path.is_file():
        raise VoiceUnavailable("Не найден образец выбранного голоса Сэма.")
    with wave.open(str(path), "rb") as src:
        if (src.getnchannels(), src.getsampwidth(), src.getframerate()) != (1, 2, 24000):
            raise VoiceUnavailable("Образец голоса должен быть моно WAV PCM16 с частотой 24 кГц.")
        src.setpos(round(start * 24000))
        raw = src.readframes(src.getnframes() if seconds is None else round(seconds * 24000))
    samples = np.frombuffer(raw, "<i2").astype("float32") / 32768
    if clean or (path == ANGRY_REFERENCE and path.parent != VIDEO_VOICE):
        samples = _clean_stage_reference(samples)
    if len(samples) > 48 and path.parent in (VIDEO_VOICE, EXTRA_REFERENCE.parent):
        auto_clarify = clarify or (
            path == REF_AUDIO and seconds is not None and path.parent == VIDEO_VOICE and not is_test_runner()
        )
        if auto_clarify and path.parent == VIDEO_VOICE:
            samples = _clarify_reference(samples, 24000, p_gain=.48, a_gain=.52)
        else:
            from scipy.signal import butter, sosfiltfilt
            samples = sosfiltfilt(butter(2, 85., btype="high", fs=24000, output="sos"), samples).astype("float32")
    reference = torch.from_numpy(samples).unsqueeze(0)
    rms = reference.square().mean().sqrt()
    if not len(raw) or not 0 < rms:
        raise VoiceUnavailable("В образце Сэма отсутствует звук.")
    if rms < .1:
        reference = reference * .1 / rms
    # Every utterance with this reference has identical conditioning. F5
    # accepts these mel frames directly, so compute the STFT once per sample.
    model = _load()[0]
    with torch.inference_mode():
        mel = model.mel_spec(reference.to(device)).transpose(1, 2)
    return mel, reference.shape[-1], rms


def _checkpoint_path():
    return MODEL_V4 if MODEL_V4.is_file() else MODEL / "model_240000_inference.safetensors"


@lru_cache(maxsize=1)
def _accentizer():
    if _checkpoint_path() != MODEL_V4 or not RUACCENT_DIR.is_dir():
        return None
    try:
        from ruaccent import RUAccent
        accent = RUAccent()
        accent.load(omograph_model_size="tiny2", use_dictionary=True, tiny_mode=False, workdir=str(RUACCENT_DIR))
        return accent
    except Exception:
        return None


_SLANG_STRESS_FIXES = {
    "пиздишь": "пизд+ишь", "пиздит": "пизд+ит", "пиздят": "пизд+ят", "пиздел": "пизд+ел", "пизди": "пизд+и",
    "блядь": "бл+ядь", "блять": "бл+ять", "пиздец": "пизд+ец", "пиздабол": "пиздаб+ол", "пиздобол": "пиздоб+ол",
    "нахуй": "н+ахуй", "похуй": "п+охуй", "нехуй": "н+ехуй", "нехер": "н+ехер",
    "нахуя": "наху+я", "нихуя": "ниху+я", "дохуя": "доху+я", "хуя": "ху+я", "хули": "х+ули",
    "охуеть": "оху+еть", "ахуеть": "аху+еть", "охуел": "оху+ел", "охуели": "оху+ели",
    "охуевшая": "оху+евшая", "охуевший": "оху+евший", "охуевает": "охуев+ает",
    "охуенно": "оху+енно", "охуенный": "оху+енный", "охуенная": "оху+енная", "охуительно": "оху+ительно",
    "ебать": "еб+ать", "ебаный": "еб+аный", "ебаная": "еб+аная", "ебаное": "еб+аное",
    "ебанутый": "ебан+утый", "ебанутая": "ебан+утая", "ебануться": "ебан+уться",
    "заебал": "заеб+ал", "заебала": "заеб+ала", "заебали": "заеб+али", "заебало": "заеб+ало", "заебись": "заеб+ись",
    "отъебись": "отъеб+ись", "съебись": "съеб+ись", "еблан": "ебл+ан", "мудак": "муд+ак", "мудила": "муд+ила",
    "гандон": "ганд+он", "пидор": "п+идор", "пидорас": "пидор+ас", "хуесос": "хуес+ос", "выблядок": "в+ыблядок",
    "хернью": "хернь+ю", "хрень": "хр+ень", "хренов": "хр+енов", "нахрен": "н+ахрен",
    "ебет": "ебёт", "ебешь": "ебёшь", "долбоеб": "долбоёб", "уебок": "уёбок", "уебище": "уёбище",
    "выебывайся": "выёбывайся", "выебываться": "выёбываться", "выебывается": "выёбывается",
    "фак": "ф+ак", "факинг": "ф+акинг", "булшит": "булш+ит", "шит": "ш+ит", "бич": "б+ич",
    "эсхол": "+эсхол", "мазерфакер": "мазерф+акер", "шат": "ш+ат",
}
_SLANG_STRESS_RE = re.compile(
    r"(?<![а-яё+])(" + "|".join(
        r"\+?" + r"\+?".join(re.escape(ch) for ch in word)
        for word in sorted(_SLANG_STRESS_FIXES, key=len, reverse=True)
    ) + r")(?![а-яё])",
    re.I,
)


def _preserve_word_case(source, target):
    if source.isupper():
        return target.upper()
    if source[0].isupper():
        return target[0].upper() + target[1:] if not target.startswith("+") else "+" + target[1].upper() + target[2:]
    return target


def _fix_slang_stress(text):
    def replace(match):
        bare = match.group(1).replace("+", "")
        fixed = _SLANG_STRESS_FIXES.get(bare.lower())
        return _preserve_word_case(bare, fixed) if fixed else match.group(0)
    return _SLANG_STRESS_RE.sub(replace, text)


_RU_UPPER_ACRONYMS = frozenset({
    "США", "СССР", "МГУ", "РФ", "МВД", "ФСБ", "ВУЗ", "ЕГЭ", "ДТП", "ЖКХ",
    "СМС", "ПДД", "НДС", "КПД", "ДНК", "НЛО", "СМИ", "ООН", "НАТО", "ЧП", "ТЗ", "ИП", "ООО", "ИИ",
})


def _normalize_russian_f5_case(text):
    """Normalize ALL-CAPS Russian shouting to sentence case so RUAccent and F5-TTS speak clearly."""
    if not text or not re.search(r"[А-ЯЁ]{2,}", text):
        return text

    def fix_sentence(match):
        sent = match.group(0)
        words = re.findall(r"[А-Яа-яЁё]+", sent)
        upper_runs = [w for w in words if len(w) >= 2 and w.isupper() and w not in _RU_UPPER_ACRONYMS]
        all_caps_sent = len(words) >= 2 and all(w.isupper() for w in words) and bool(upper_runs)
        if not all_caps_sent and len(upper_runs) < 2 and not any(len(w) >= 4 for w in upper_runs):
            return sent
        seen_first = False

        def repl_word(m):
            nonlocal seen_first
            w = m.group(0)
            if w.isupper() and w in _RU_UPPER_ACRONYMS:
                seen_first = True
                return w
            if (len(w) >= 2 and w.isupper()) or (w.isupper() and (all_caps_sent or len(upper_runs) >= 2)):
                out = w[0].upper() + w[1:].lower() if not seen_first else w.lower()
                seen_first = True
                return out
            seen_first = True
            return w

        return re.sub(r"[А-Яа-яЁё]+", repl_word, sent)

    return re.sub(r"[^.!?\n]+(?:[.!?…]+|\n|$)", fix_sentence, text)


@lru_cache(maxsize=256)
def _accent_ru(text):
    if not text or "+" in text or not re.search(r"[а-яё]", text, re.I):
        return text
    text = _normalize_russian_f5_case(text)
    accent = _accentizer()
    if accent is None:
        return text
    try:
        return _fix_slang_stress(accent.process_all(text))
    except Exception:
        return text


@lru_cache(maxsize=1)
def _load():
    checkpoint = _checkpoint_path()
    vocab = MODEL / "vocab.txt"
    if not all(path.is_file() for path in (checkpoint, vocab)):
        raise VoiceUnavailable("Не найдены локальные веса F5 или словарь синтезатора.")
    vocoder_path = _vocoder_path()
    try:
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
        import torch
        import yaml
        from accelerate import init_empty_weights
        from f5_tts.model import CFM, DiT
        from f5_tts.model.utils import get_tokenizer
        from safetensors.torch import load_file
        from vocos import Vocos
    except ImportError as error:
        component = error.name or "f5_tts"
        raise VoiceUnavailable(f"Не удалось загрузить компонент «{component}» для голоса из записи. "
                               "Проверь установку F5 и зависимостей в окружении .venv311.") from error

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    config = yaml.safe_load(files("f5_tts").joinpath("configs/F5TTS_v1_Base.yaml").read_text())["model"]
    mel = config["mel_spec"]
    tokens, size = get_tokenizer(str(vocab), "custom")
    # Allocate the learned parameters just once, at their inference precision.
    # Rotary position tables and other derived buffers still initialize normally.
    with init_empty_weights(include_buffers=False):
        transformer = DiT(**config["arch"], text_num_embeds=size, mel_dim=mel["n_mel_channels"])
        model = CFM(transformer=transformer, mel_spec_kwargs=mel,
                    odeint_kwargs={"method": "euler"}, vocab_char_map=tokens)
    state = {k.removeprefix("ema_model."): v for k, v in load_file(str(checkpoint)).items()
             if k.startswith("ema_model.")}
    model.load_state_dict(state, assign=True)
    del state
    transformer.to(device=device, dtype=torch.float16 if device == "mps" else torch.float32)
    model.to(device).eval()
    vocoder = Vocos.from_hparams(str(vocoder_path / "config.yaml"))
    vocoder.load_state_dict(torch.load(vocoder_path / "pytorch_model.bin", map_location="cpu", weights_only=True))
    vocoder.eval().to(device)
    return model, vocoder, device, mel["target_sample_rate"], mel["hop_length"]


def _pocket_tts_available():
    import importlib.util
    return importlib.util.find_spec("pocket_tts") is not None


@lru_cache(maxsize=1)
def _english_f5_paths():
    try:
        from huggingface_hub import hf_hub_download
        ckpt = hf_hub_download(_ENGLISH_F5_REPO, _ENGLISH_F5_CKPT, local_files_only=True)
        vocab = hf_hub_download(_ENGLISH_F5_REPO, _ENGLISH_F5_VOCAB, local_files_only=True)
        return Path(ckpt), Path(vocab)
    except Exception:
        return None


def _english_f5_available():
    return _english_f5_paths() is not None


@lru_cache(maxsize=1)
def _load_english_f5():
    import torch
    import yaml
    from accelerate import init_empty_weights
    from f5_tts.model import CFM, DiT
    from f5_tts.model.utils import get_tokenizer
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file

    _, vocoder, device, rate, hop = _load()
    cached = _english_f5_paths()
    if cached is not None:
        checkpoint, vocab = cached
    else:
        checkpoint = Path(hf_hub_download(_ENGLISH_F5_REPO, _ENGLISH_F5_CKPT))
        vocab = Path(hf_hub_download(_ENGLISH_F5_REPO, _ENGLISH_F5_VOCAB))
    config = yaml.safe_load(files("f5_tts").joinpath("configs/F5TTS_v1_Base.yaml").read_text())["model"]
    mel = config["mel_spec"]
    tokens, size = get_tokenizer(str(vocab), "custom")
    with init_empty_weights(include_buffers=False):
        transformer = DiT(**config["arch"], text_num_embeds=size, mel_dim=mel["n_mel_channels"])
        model = CFM(transformer=transformer, mel_spec_kwargs=mel,
                    odeint_kwargs={"method": "euler"}, vocab_char_map=tokens)
    state = {k.removeprefix("ema_model."): v for k, v in load_file(str(checkpoint)).items()
             if k.startswith("ema_model.")}
    model.load_state_dict(state, assign=True)
    del state
    transformer.to(device=device, dtype=torch.float16 if device == "mps" else torch.float32)
    model.to(device).eval()
    return model, vocoder, device, rate, hop


_F5_ROMAN = str.maketrans({
    **dict(zip("абвгдеёжзийклмнопрстуфхцчшщыэюя",
               "a b v g d e yo zh z i y k l m n o p r s t u f kh ts ch sh shch y e yu ya".split(), strict=True)),
    "ъ": "", "ь": "",
})


def _english_f5_reference(preset="nurlan", tone="neutral"):
    # Condition both languages on the same original speaker. An English
    # reference generated by another voice can transfer that voice instead.
    if preset == "video2":
        sample = _extra_sample(tone)
        if sample.is_file():
            transcript = _reference_text(sample)
            if sample != EXTRA_REFERENCE and transcript.endswith(_EXPRESSIVE_TAIL_TEXT):
                return sample, _EXPRESSIVE_TAIL_TEXT.lower().translate(_F5_ROMAN), _EXPRESSIVE_TAIL_START
            return sample, transcript.lower().translate(_F5_ROMAN), 0.
        raise VoiceUnavailable("Не найден образец второго голоса Сэма.")
    if tone == "angry" and _using_video and ANGRY_REFERENCE.is_file() and ANGRY_REFERENCE.with_suffix(".txt").is_file():
        return ANGRY_REFERENCE, _reference_text(ANGRY_REFERENCE).lower().translate(_F5_ROMAN), 0.
    if REF_AUDIO.is_file():
        if _using_video:
            full = "Vsyo khorosho. Davay spokoyno obsudim, chto nuzhno sdelat dalshe. Ya ryadom i pomogu, chem smogu."
            trimmed = _NEUTRAL_TRIM_TEXT.lower().translate(_F5_ROMAN) if _NEUTRAL_TRIM_SECONDS is not None and REF_AUDIO.stat().st_size > 100_000 else full
            return REF_AUDIO, trimmed, 0.
        return REF_AUDIO, "My god v Moskve zhivyom, i vot ona ves etot god sidela doma s rebyonkom.", 0.
    raise VoiceUnavailable("Не найден образец голоса Сэма для английской речи.")


@lru_cache(maxsize=4)
def _english_f5_conditioning(path, device, start=0., seconds=None):
    import torch

    if not path.is_file():
        raise VoiceUnavailable("Не найден образец выбранного голоса Сэма.")
    with wave.open(str(path), "rb") as src:
        if (src.getnchannels(), src.getsampwidth(), src.getframerate()) != (1, 2, 24000):
            raise VoiceUnavailable("Образец голоса должен быть моно WAV PCM16 с частотой 24 кГц.")
        src.setpos(round(start * 24000))
        raw = src.readframes(src.getnframes() if seconds is None else round(seconds * 24000))
    samples = np.frombuffer(raw, "<i2").astype("float32") / 32768
    # Preserve the recorded spectral balance. Boosting presence and hiss here
    # makes the vocoder reproduce that emphasis on every English consonant.
    if len(samples) > 48:
        from scipy.signal import butter, sosfiltfilt
        samples = sosfiltfilt(butter(2, 65., btype="high", fs=24000, output="sos"), samples).astype("float32")
    reference = torch.from_numpy(samples).unsqueeze(0)
    rms = reference.square().mean().sqrt()
    if not len(raw) or not 0 < rms:
        raise VoiceUnavailable("В образце Сэма отсутствует звук.")
    if rms < .1:
        reference = reference * .1 / rms
    model = _load_english_f5()[0]
    with torch.inference_mode():
        mel = model.mel_spec(reference.to(device)).transpose(1, 2)
    return mel, reference.shape[-1], rms


@lru_cache(maxsize=24)
def _render_english_f5_chunk(text, steps=10, tone="neutral", preset="nurlan"):
    import torch
    from f5_tts.model.utils import convert_char_to_pinyin

    model, vocoder, device, rate, hop = _load_english_f5()
    sample, ref_text, start = _english_f5_reference(preset, tone)
    trim_sec = (
        _NEUTRAL_TRIM_SECONDS
        if (preset == "nurlan" and tone != "angry" and sample == REF_AUDIO and _using_video and sample.is_file() and sample.stat().st_size > 100_000)
        else None
    )
    mel, ref_samples, rms = _english_f5_conditioning(sample, device, start, trim_sec)
    ref_seconds = ref_samples / rate
    clean = text.strip()
    spoken_seconds, _ = _render_timing(clean, ref_seconds, ref_text, tone)
    nfe_steps = max(15, min(17, steps + (5 if tone in ("angry", "playful") else 5)))
    seed = {"angry": 212, "playful": 202, "encouraging": 202, "neutral": 202}.get(tone, 202)
    cfg_strength = {"angry": 2.08, "playful": 2.02, "encouraging": 1.98}.get(tone, 1.96)
    torch.manual_seed(seed)
    with torch.inference_mode():
        generated, _ = model.sample(
            cond=mel,
            text=convert_char_to_pinyin([ref_text + " " + clean]),
            duration=int((ref_seconds + spoken_seconds) * rate / hop),
            steps=nfe_steps,
            cfg_strength=cfg_strength,
            sway_sampling_coef=-1.,
        )
        spectrogram = generated.float()[:, ref_samples // hop:, :].permute(0, 2, 1)
        waveform = vocoder.decode(spectrogram)
        if rms < .1:
            waveform = waveform * rms / .1
        audio = waveform.squeeze().cpu().numpy()
    if not len(audio) or not np.isfinite(audio).all() or np.max(np.abs(audio)) < .001:
        raise VoiceUnavailable("Локальный английский синтезатор вернул пустой звук.")
    # Keep the vocoder's own stress and quiet consonant releases. A second
    # syllable-level gain envelope makes the level pump between English words.
    audio = _trim_chunk_silence(audio, rate)
    audio = _polish_kokoro_english(audio, rate, tone)
    return (np.clip(audio, -1., 1.) * 32767).round().astype("<i2").tobytes()


def _f5_english_pcm(cleaned, steps=10, tone="neutral", preset="nurlan"):
    chunks = list(_voice_chunks(cleaned, tone))
    gap = bytes(2 * (1680 if tone == "angry" else 2400))
    frames = [_render_english_f5_chunk(chunk, steps, tone, preset) for chunk in chunks if chunk.strip()]
    if not frames:
        raise VoiceUnavailable("Локальный английский голос вернул пустой звук.")
    return gap.join(frames)


@lru_cache(maxsize=1)
def _load_kokoro():
    from kokoro_onnx import Kokoro
    return Kokoro(str(KOKORO_MODEL), str(KOKORO_VOICES))


@lru_cache(maxsize=1)
def _load_pocket_tts():
    from pocket_tts import TTSModel
    # Two sampler steps give cleaner articulation at lower temperature with ~0.5s CPU runtime.
    try:
        return TTSModel.load_model(language="english", temp=0.25, sampler_decode_steps=2)
    except Exception:
        return TTSModel.load_model(language="english")


@lru_cache(maxsize=4)
def _pocket_voice_state(voice_name):
    return _load_pocket_tts().get_state_for_audio_prompt(voice_name)


def _kokoro_available():
    return KOKORO_MODEL.is_file() and KOKORO_VOICES.is_file()


def _english_backend_and_voice(preset="nurlan"):
    mode = os.environ.get("SAM_ENGLISH_TTS", "auto").strip().lower()
    override = os.environ.get("SAM_ENGLISH_VOICE", "").strip()
    if mode == "f5":
        return ("f5", "")
    wants_kokoro = mode == "kokoro" or ("*" in override or "+" in override or override.startswith(("am_", "bm_", "af_", "bf_")))
    wants_pocket = mode == "pocket" or (override in _POCKET_ENGLISH_VOICES.values())
    # Prefer the native American/English F5 checkpoint conditioned on Sam's
    # clean Russian speaker reference so English keeps Sam's identity with US prosody.
    if not wants_kokoro and not wants_pocket and _english_f5_available() and (mode == "f5_en" or (mode == "auto" and not override) or not is_test_runner()):
        sample, _, _ = _english_f5_reference(preset)
        return ("f5_en", f"{preset}:{sample.name}")
    if mode == "auto" and not override and MODEL_V4.is_file():
        return ("f5", "")
    if wants_pocket and _pocket_tts_available():
        return ("pocket", override or _POCKET_ENGLISH_VOICES.get(preset, _POCKET_ENGLISH_VOICES["nurlan"]))
    if wants_kokoro and _kokoro_available():
        return ("kokoro", override or _KOKORO_ENGLISH_VOICES.get(preset, _KOKORO_ENGLISH_VOICES["nurlan"]))
    return ("f5", "")


def _kokoro_enabled():
    mode = os.environ.get("SAM_ENGLISH_TTS", "auto").strip().lower()
    if mode == "f5":
        return False
    if mode == "auto" and MODEL_V4.is_file() and not is_test_runner():
        return True
    if not (_english_f5_available() or _pocket_tts_available() or _kokoro_available()):
        return False
    if mode in ("f5_en", "kokoro", "pocket"):
        return True
    return not is_test_runner()


def _polish_kokoro_english(audio, rate, tone="neutral", *, remove_subbass=True):
    """Balance loudness cleanly across English TTS and Russian F5 without thin EQ or speed distortion."""
    pcm = np.nan_to_num(np.asarray(audio, dtype=np.float32), nan=0., posinf=1., neginf=-1.)
    if not len(pcm) or len(pcm) < max(1, rate // 10):
        return pcm
    pcm = pcm - float(np.mean(pcm))
    if remove_subbass and rate > 12000 and len(pcm) > 48:
        from scipy.signal import butter, sosfiltfilt
        pcm = sosfiltfilt(butter(2, 85., btype="high", fs=rate, output="sos"), pcm).astype(np.float32)
    win = max(1, int(round(rate * .020)))
    env = np.convolve(np.abs(pcm), np.ones(win, dtype=np.float32) / float(win), mode="same")
    ref = float(np.percentile(env, 92)) if len(env) else 0.
    active = pcm[env >= max(1e-4, ref * .18)] if ref > 1e-4 else pcm
    active_rms = float(np.sqrt(np.mean(active * active))) if len(active) else 0.
    target_rms = .072 if tone == "angry" else .066
    if active_rms > 1e-4:
        pcm = pcm * min(2.6, max(.35, target_rms / active_rms))
    fade = min(round(rate * .003), len(pcm) // 4)
    if fade > 1:
        ramp = np.linspace(0., 1., fade, dtype=np.float32)
        pcm[:fade] *= ramp
        pcm[-fade:] *= ramp[::-1]
    pad_tail = np.zeros(round(rate * .030), dtype=np.float32)
    pcm = np.concatenate((pcm, pad_tail))
    peak = float(np.max(np.abs(pcm))) if len(pcm) else 0.
    if peak > .88:
        pcm = pcm * (.88 / peak)
    return pcm.astype(np.float32)


@lru_cache(maxsize=8)
def _resolve_kokoro_voice(voice_spec):
    """Resolve a Kokoro voice name or weighted blend expression (`w1*v1+w2*v2`) to a reusable voice style."""
    kokoro = _load_kokoro()
    spec = (voice_spec or _KOKORO_ENGLISH_VOICES["nurlan"]).strip()
    if "+" not in spec and "*" not in spec:
        return spec
    blended = None
    total_w = 0.0
    for part in spec.split("+"):
        part = part.strip()
        if not part:
            continue
        if "*" in part:
            w_str, v_name = part.split("*", 1)
            weight = float(w_str.strip())
            name = v_name.strip()
        else:
            weight = 1.0
            name = part
        vec = kokoro.get_voice_style(name)
        blended = vec * weight if blended is None else (blended + vec * weight)
        total_w += weight
    if blended is None or total_w <= 0:
        return _KOKORO_ENGLISH_VOICES["nurlan"]
    return (blended / total_w).astype(np.float32)


def _pocket_english_pcm(cleaned, tone="neutral", preset="nurlan", voice_override=""):
    model = _load_pocket_tts()
    voice_name = (voice_override or os.environ.get("SAM_ENGLISH_VOICE", "").strip()
                  or _POCKET_ENGLISH_VOICES.get(preset, _POCKET_ENGLISH_VOICES["nurlan"]))
    state = _pocket_voice_state(voice_name)
    sr = int(getattr(model, "sample_rate", 24000) or 24000)
    chunks = list(_voice_chunks(cleaned, tone))
    gap = np.zeros(2400 if tone == "angry" else 3600, dtype=np.float32)
    pieces = []
    for chunk in chunks:
        audio_tensor = model.generate_audio(state, chunk)
        samples = audio_tensor.detach().cpu().numpy().astype(np.float32).reshape(-1)
        if sr != 24000 and len(samples):
            from scipy.signal import resample_poly
            samples = resample_poly(samples, 24000, sr).astype(np.float32)
        polished = _polish_kokoro_english(samples, 24000, tone, remove_subbass=False)
        if len(polished):
            if pieces:
                pieces.append(gap)
            pieces.append(polished)
    if not pieces:
        raise VoiceUnavailable("Локальный английский голос вернул пустой звук.")
    merged = np.concatenate(pieces) if len(pieces) > 1 else pieces[0]
    return (np.clip(merged, -1., 1.) * 32767).round().astype("<i2").tobytes()


def _kokoro_english_pcm(cleaned, tone="neutral", preset="nurlan", steps=10):
    backend, spec = _english_backend_and_voice(preset)
    if backend == "f5_en":
        try:
            return _f5_english_pcm(cleaned, steps=steps, tone=tone, preset=preset)
        except Exception:
            return _render_ru_chunks(_coalesced_chunks(cleaned, tone, preset), steps, tone, preset)
    if backend == "f5":
        return _render_ru_chunks(_coalesced_chunks(cleaned, tone, preset), steps, tone, preset)
    if backend == "pocket":
        try:
            return _pocket_english_pcm(cleaned, tone=tone, preset=preset, voice_override=spec)
        except Exception:
            if not _kokoro_available():
                raise
            spec = _KOKORO_ENGLISH_VOICES.get(preset, _KOKORO_ENGLISH_VOICES["nurlan"])
    kokoro = _load_kokoro()
    voice_spec = spec or _KOKORO_ENGLISH_VOICES.get(preset, _KOKORO_ENGLISH_VOICES["nurlan"])
    voice = _resolve_kokoro_voice(voice_spec)
    lang = "en-gb" if voice_spec.startswith("b") else "en-us"
    speed = 1.03 if tone == "angry" else 1.0
    chunks = list(_voice_chunks(cleaned, tone))
    gap = np.zeros(2400 if tone == "angry" else 3600, dtype=np.float32)
    pieces = []
    for chunk in chunks:
        samples, sr = kokoro.create(chunk, voice=voice, speed=speed, lang=lang)
        polished = _polish_kokoro_english(samples, sr, tone)
        if len(polished):
            if pieces:
                pieces.append(gap)
            pieces.append(polished)
    if not pieces:
        raise VoiceUnavailable("Локальный английский голос вернул пустой звук.")
    merged = np.concatenate(pieces) if len(pieces) > 1 else pieces[0]
    return (np.clip(merged, -1., 1.) * 32767).round().astype("<i2").tobytes()


def _prepare_worker():
    _accentizer()
    model, _, device, _, _ = _load()
    for preset in ("nurlan", "video2"):
        sample, start, seconds = _sample_for("", "neutral", preset)
        if sample.is_file():
            _conditioning(sample, device, start, seconds)
    if ANGRY_REFERENCE.is_file():
        _conditioning(ANGRY_REFERENCE, device, 0., None if _using_video else ANGRY_REF_SECONDS)
    if EMPHATIC_REFERENCE.is_file() and EMPHATIC_REFERENCE.with_suffix(".txt").is_file():
        _conditioning(EMPHATIC_REFERENCE, device, 0., None)
        _conditioning(EMPHATIC_REFERENCE, device, _EMPHATIC_TAIL_START, None)
    expressive = EXTRA_REFERENCE.with_name("expressive.wav")
    if expressive.is_file() and expressive.with_suffix(".txt").is_file():
        _conditioning(expressive, device, _EXPRESSIVE_TAIL_START, None, clean=True)
    if getattr(type(model), "__module__", "").startswith("f5_tts") and REF_AUDIO.is_file():
        try:
            _render_chunk("Привет.", 10, "neutral", "nurlan")
        except Exception:
            pass
    if _kokoro_enabled() and _english_backend_and_voice("nurlan")[0] == "f5_en":
        try:
            en_model, _, en_dev, _, _ = _load_english_f5()
            for preset in ("nurlan", "video2"):
                sample, _, start = _english_f5_reference(preset)
                if sample.is_file():
                    _english_f5_conditioning(sample, en_dev, start)
            if getattr(type(en_model), "__module__", "").startswith("f5_tts"):
                _render_english_f5_chunk("Ready.", 10, "neutral", "nurlan")
        except Exception:
            pass


def _tts_workers():
    raw = os.environ.get("SAM_TTS_WORKERS", "").strip()
    if raw.isdigit():
        return max(1, min(4, int(raw)))
    return 1


def _pool():
    # The caller holds _LOCK while selecting or installing a worker.
    global _worker
    if _worker is None:
        _worker = ProcessPoolExecutor(max_workers=_tts_workers(), mp_context=multiprocessing.get_context("spawn"))
    return _worker


def _kokoro_pool():
    """Dedicated lightweight executor for in-process Kokoro ONNX inference without F5 spawn stalls."""
    from concurrent.futures import ThreadPoolExecutor
    global _kokoro_worker
    if _kokoro_worker is None:
        _kokoro_worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="sam-kokoro")
    return _kokoro_worker


def _prepare_kokoro_warm():
    try:
        backend, _ = _english_backend_and_voice("nurlan")
        if backend == "pocket":
            model = _load_pocket_tts()
            for voice in _POCKET_ENGLISH_VOICES.values():
                _pocket_voice_state(voice)
            model.generate_audio(_pocket_voice_state(_POCKET_ENGLISH_VOICES["nurlan"]), "Ready.")
            return
        if backend == "kokoro":
            kokoro = _load_kokoro()
            for spec in _KOKORO_ENGLISH_VOICES.values():
                _resolve_kokoro_voice(spec)
            kokoro.create("Ready.", voice=_resolve_kokoro_voice(_KOKORO_ENGLISH_VOICES["nurlan"]), speed=1.0, lang="en-us")
    except Exception:
        pass


def prepare():
    """Load F5 while the user reads the prompt or speaks their first turn."""
    global _warmup
    with _LOCK:
        if _warmup is None or (_warmup.done() and _warmup.exception() is not None):
            pool = _pool()
            _warmup = pool.submit(_prepare_worker)
            for _ in range(1, _tts_workers()):
                pool.submit(_prepare_worker)
        if _kokoro_enabled() and _english_backend_and_voice("nurlan")[0] in ("pocket", "kokoro"):
            _kokoro_pool().submit(_prepare_kokoro_warm)


_BILINGUAL_EN_SPAN_RE = re.compile(
    r"[A-Za-z][A-Za-z0-9'’\-]*(?:[\s,;:/\-–—|+]+(?:\$?\d+(?:[.,]\d+)?%?(?!\w)|[A-Za-z][A-Za-z0-9'’\-]*|[+*=]))+[?!.]*"
)


_KK_NO_DIACRITIC_RE = re.compile(
    r"\b(?:жарайды|керемет|рахмет|рақмет|дайынмын|бастайық|бастай\s+бер\w*|салем|калай|жаксы|болды|кеттик|отырмын|барамын|"
    r"маскара|койшы|кума\w*|жардын|ойбай|аш-аш|котак\w*|котинд\w*)\b|\b(?:базар\s+жок|той\s+басталды)\b",
    re.I,
)


def _has_kazakh_text(text):
    clean = text or ""
    if re.search(r"[әғқңөұүһі]", clean, re.I):
        return True
    return bool(_KK_NO_DIACRITIC_RE.search(clean) and not re.search(r"[ёъьэ]", clean, re.I))


def _split_bilingual_segments(text):
    """Split mixed Cyrillic/English replies into clean ('ru'|'en', chunk) spans for hybrid TTS."""
    clean = (text or "").strip()
    if not clean or not re.search(r"[а-яёәғқңөұүһі]", clean, re.I):
        return [("en", clean)] if _is_english_speech(clean) else [("ru", clean)]
    segments = []
    pos = 0
    for match in _BILINGUAL_EN_SPAN_RE.finditer(clean):
        span = match.group(0).strip()
        words = re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", span)
        if len(words) < 2 or not any(len(w) >= 2 for w in words):
            continue
        # Do not hijack known transliterated/brand labels unless clearly a phrase.
        if len(words) == 2 and all(w.isupper() for w in words):
            continue
        before = re.sub(r'^[,.;:!?…)\]\s"«»\'\(]+', "", clean[pos:match.start()]).strip(' \t\r\n"«»\'(')
        if before and re.search(r"[а-яёәғқңөұүһі0-9]", before, re.I):
            segments.append(("ru", before))
        segments.append(("en", span))
        pos = match.end()
    tail = re.sub(r'^[,.;:!?…)\]\s"«»\'\(]+', "", clean[pos:]).strip(' \t\r\n"«»\'(')
    if tail and re.search(r"[а-яёәғқңөұүһі0-9]", tail, re.I):
        segments.append(("ru", tail))
    if not any(lang == "en" for lang, _ in segments):
        return [("ru", clean)]
    # Coalesce adjacent same-language segments if punctuation gaps stripped away between them.
    merged = []
    for lang, part in segments:
        if merged and merged[-1][0] == lang:
            merged[-1] = (lang, merged[-1][1] + ". " + part if not merged[-1][1].endswith((".", "!", "?", ":", ";")) else merged[-1][1] + " " + part)
        else:
            merged.append((lang, part))
    return merged


def _has_bilingual_english(text):
    return any(lang == "en" for lang, _ in _split_bilingual_segments(text)) and bool(re.search(r"[а-яёәғқңөұүһі]", text or "", re.I))


def _is_english_speech(text):
    clean = (text or "").strip()
    return bool(re.search(r"[a-z]{2,}", clean, re.I)) and not re.search(r"[а-яёәғқңөұүһі]", clean, re.I)


def _russian_syllable_count(word):
    """Count Russian vowel nuclei cleanly so polysyllabic words get full time."""
    return max(1, sum(char in "аеёиоуыэюя" for char in word.lower()))


def _spoken_seconds(text, ref_seconds, reference_text=REF_TEXT):
    # F5 estimates duration in UTF-8 bytes. With a Russian reference this
    # otherwise compresses an English question into about half its normal time.
    spoken_seconds = max(.7, ref_seconds * len(text) / len(reference_text))
    words = re.findall(r"[^\W\d_]+(?:['’][^\W\d_]+)*", text)
    # A short utterance still needs time for the onset, a vowel and the
    # release of its last consonant. Count comma pauses inside short lines.
    if words:
        short_phrase = .48 + .31 * min(5, len(words)) + .22 * min(2, text.count(","))
        spoken_seconds = max(spoken_seconds, short_phrase)
    if words and all(word.isascii() for word in words):
        spoken_seconds = max(spoken_seconds, .39 * len(words) + .30)
    if re.search(r"\b(?:gee pee tee|джи пи ти)\b", text, re.I):
        spoken_seconds = max(spoken_seconds, .34 * len(words) + .36)
    return spoken_seconds


def _render_timing(text, ref_seconds, reference_text, tone):
    if _is_english_speech(text):
        words = re.findall(r"[^\W\d_]+(?:['’][^\W\d_]+)*", text)
        n_words = len(words)
        commas = min(4, text.count(",") + text.count(";") + text.count(":"))
        sentence_breaks = max(0, len(_SENTENCE_BREAK.split(text)) - 1)
        base = .34 + .24 * n_words + .09 * commas + .14 * sentence_breaks
        ratio_est = max(.75, ref_seconds * len(text) / max(1, len(reference_text)))
        seconds = max(base, .60 * base + .40 * ratio_est + .08)
        seconds = min(seconds, .48 + .29 * n_words + .11 * commas + .16 * sentence_breaks)
        if text.rstrip(" \"'”»)").endswith(("?", "?!", "!?")):
            seconds += .08
        if tone == "angry":
            seconds *= .96
        elif tone == "playful":
            seconds *= .97
        # The word-count cap can squeeze "responsibilities" into the time
        # assigned to "day". Give the model room to finish each vowel.
        syllables = [syllable_count(word) for word in words]
        if max(syllables, default=0) >= 3:
            seconds = max(seconds, .19 * sum(syllables) + .085 * n_words + .26)
        return max(.88, seconds), None
    seconds = _spoken_seconds(text, ref_seconds, reference_text)
    boundary = None
    sentence_breaks = max(0, len(_SENTENCE_BREAK.split(text)) - 1)
    commas = min(4, text.count(",") + text.count(";") + text.count(":"))
    if tone == "angry":
        sentences = _SENTENCE_BREAK.split(text, maxsplit=1)
        short_echo = False
        if len(sentences) == 2:
            first, last = (_spoken_seconds(part, ref_seconds, reference_text) for part in sentences)
            seconds = max(seconds, .97 * (first + last))
            if all(re.search(r"[а-яё]", part, re.I) for part in sentences):
                boundary = first / (first + last)
            short_echo = bool(_SHORT_FOLLOWUP.fullmatch(sentences[1]))
        if short_echo:
            seconds = seconds * 1.08 + .23
        else:
            # Give F5 comfortable frames for leading breath, commas, and complete final syllables.
            seconds = seconds * 1.05 + .22 + .12 * commas + (.20 * sentence_breaks if boundary is None else .16)
        if re.search(r"[а-яё]", text, re.I) and len(re.findall(r"[^\W\d_]+", text)) <= 4:
            seconds += .12 if short_echo else .12
    elif tone == "playful":
        seconds = max(seconds * 1.03 + .24 + .09 * commas + .16 * sentence_breaks, seconds)
    else:
        seconds = max(seconds, seconds * 1.05 + .26 + .11 * commas + .20 * sentence_breaks)
    ru_words = re.findall(r"[а-яё]+(?:-[а-яё]+)*", text, re.I)
    en_words = re.findall(r"[a-z]+(?:'[a-z]+)*", text, re.I)
    if ru_words:
        ru_syls = [_russian_syllable_count(word) for word in ru_words]
        if tone == "angry":
            if max(ru_syls, default=0) >= 5 or ru_syls[-1] >= 4:
                seconds = max(seconds, .155 * sum(ru_syls) + .05 * len(ru_words) + .18 + (.16 if ru_syls[-1] >= 4 else 0.))
        elif max(ru_syls, default=0) >= 4 or ru_syls[-1] >= 3:
            tail_guard = .22 if ru_syls[-1] >= 4 else (.12 if ru_syls[-1] >= 3 else 0.)
            seconds = max(
                seconds,
                .185 * sum(ru_syls) + .065 * len(ru_words) + .22 + tail_guard + .10 * commas + .16 * sentence_breaks,
            )
        if en_words:
            en_syls = sum(syllable_count(word) for word in en_words)
            switches = min(6, len(re.findall(r"[а-яё][\"'«»\s,:;-]+[a-z]|[a-z][\"'«»\s,:;-]+[а-яё]", text, re.I)))
            tail_word = ru_words[-1] if re.search(r"[а-яё][^.!?]*$", text, re.I) else ""
            mixed_tail = .32 if (tail_word and _russian_syllable_count(tail_word) >= 3) else .24
            mixed_floor = (
                .185 * sum(ru_syls) + .065 * len(ru_words)
                + .20 * en_syls + .09 * len(en_words)
                + .10 * switches + .11 * commas + .18 * sentence_breaks + mixed_tail
            )
            seconds = max(seconds, mixed_floor)
    return seconds, boundary


def _shorten_echo_pause(audio, rate, boundary):
    """Shorten an identifiable pause between two thoughts in a single F5 render."""
    hop = round(rate * .01)
    if len(audio) < 70 * hop:
        return audio
    frames = audio[:len(audio) // hop * hop].reshape(-1, hop)
    rms = np.sqrt(np.mean(frames ** 2, axis=1))
    speech = np.percentile(rms, 90)
    threshold = min(.0012, .015 * speech)
    quiet = (rms < threshold) & (np.max(np.abs(frames), axis=1) < 4 * threshold)
    intervals = np.flatnonzero(np.diff(np.r_[False, quiet, False])).reshape(-1, 2)
    candidates = []
    for start, end in intervals:
        if start == 0 or end == len(rms) or end - start < 32:
            continue
        if abs((start + end) / 2 - len(rms) * boundary) > 42:
            continue
        if min(max(rms[max(0, start - 36):start]), max(rms[end:end + 36])) > .16 * speech:
            candidates.append((start, end))
    if len(candidates) != 1:
        return audio
    start, end = candidates[0]
    remove = min(20, end - start - 18) * hop
    left = ((start + end) * hop - remove) // 2
    right = left + remove
    # A faint sustained vowel or fricative is speech even below the noise threshold.
    width = 4 * hop
    lags = np.arange(round(rate / 420), round(rate / 65))
    taper = np.hanning(width)
    high = np.fft.rfftfreq(width, 1 / rate) > 2500
    region = audio[left - 2 * hop:right + 2 * hop]
    for window in np.lib.stride_tricks.sliding_window_view(region, width)[::2 * hop]:
        frame = window.astype(float) - np.mean(window)
        energy = np.r_[0., np.cumsum(frame * frame)]
        overlap = np.sqrt(np.maximum(0., energy[-1 - lags] * (energy[-1] - energy[lags])))
        correlation = np.correlate(frame, frame, "full")[width - 1:]
        power = np.abs(np.fft.rfft(frame * taper)) ** 2
        if np.any(correlation[lags] > .65 * np.maximum(overlap, 1.e-15)) or power[high].sum() > .22 * power.sum():
            return audio
    fade = round(rate * .005)
    mix = np.linspace(0., 1., fade, endpoint=False, dtype=audio.dtype)
    join = audio[left:left + fade] * (1 - mix) + audio[right:right + fade] * mix
    return np.concatenate((audio[:left], join, audio[right + fade:]))


def _sampling_inputs(text, steps):
    seed_text = text
    if _ALMATY_RU.search(text):
        # The old noise seed produced an octave break inside the city name.
        # With this reference the new seed and 12 steps give a steadier vowel.
        text = _ALMATY_RU.sub("Алматы", text)
        if text == "Алматы":
            text += "."  # F5 otherwise tends to drop the final syllable in isolation.
        seed_text = text + "|neutral"
        steps = max(12, steps)
    return text, steps, int.from_bytes(sha256(seed_text.encode()).digest()[:4], "big")


def _hold_stressed_o(audio, rate):
    """Locate the о before чк in кусочков, and sustain only the voiced middle."""
    from math import gcd
    from scipy.signal import resample_poly
    import ru_ctc
    import ru_word_acoustic

    divisor = gcd(16000, rate)
    mono = resample_poly(audio, 16000 // divisor, rate // divisor).astype("float32")
    try:
        frames, _ = ru_word_acoustic.observations(mono)
        labels = ru_ctc.scores(frames).argmax(axis=1)
    except FileNotFoundError:
        return audio
    starts = np.flatnonzero(np.r_[True, labels[1:] != labels[:-1]] & (labels != 0))
    phones = "".join(ru_word_acoustic.LABELS[labels[start]] for start in starts)
    # The broad phone reader can hear the stop of ч as т. Require the whole
    # consonant context so the final unstressed vowel is never stretched.
    matches = list(re.finditer("кусо[чт]к", phones))
    if len(matches) != 1:
        return audio
    index = matches[0].start() + 3
    onset, consonant = starts[index:index + 2] * .020
    if not .085 <= consonant - onset <= .22:
        return audio
    left = round((onset + .026) * rate)
    width = round(.014 * rate)
    lo, hi = left + round(.040 * rate), left + round(.050 * rate)
    if hi + width > len(audio):
        return audio
    template = audio[left:left + width]
    windows = np.lib.stride_tricks.sliding_window_view(audio[lo:hi + width], width)
    norm = np.linalg.norm(windows, axis=1) * np.linalg.norm(template)
    correlation = (windows @ template) / np.maximum(norm, 1.e-12)
    offset = int(correlation.argmax())
    if correlation[offset] < .85:
        return audio
    right = lo + offset
    fade = .5 - .5 * np.cos(np.linspace(0., np.pi, width, dtype=audio.dtype))
    blended = audio[right:right + width] * (1 - fade) + template * fade
    return np.concatenate((audio[:right], blended, audio[left + width:]))


def _extra_sample(tone):
    expressive = EXTRA_REFERENCE.with_name("expressive.wav")
    if tone == "angry" and expressive.is_file() and expressive.with_suffix(".txt").is_file():
        return expressive
    return EXTRA_REFERENCE


def _sample_for(text, tone, preset):
    if preset == "video2":
        return _extra_sample(tone), 0., None
    if preset != "nurlan":
        raise ValueError("Неизвестный голос Сэма.")
    if tone == "angry":
        return _angry_reference_for(text), 0., None if _using_video else ANGRY_REF_SECONDS
    if not _using_video:
        return REF_AUDIO, .15, 4.32 - .15
    return REF_AUDIO, 0., None


@lru_cache(maxsize=32)
def _render_chunk(text, steps, tone="neutral", preset="nurlan"):
    model, vocoder, device, rate, hop = _load()
    import torch
    from f5_tts.model.utils import convert_char_to_pinyin

    sample, start, seconds = _sample_for(text, tone, preset)
    clean_ref = False
    reference_text = None
    is_english = _is_english_speech(text)
    if (preset == "nurlan" and tone != "angry" and sample == REF_AUDIO
            and REF_AUDIO.parent == VIDEO_VOICE and _using_video and _NEUTRAL_TRIM_SECONDS is not None
            and sample.is_file() and sample.stat().st_size > 100_000):
        start, seconds = _NEUTRAL_TRIM_START, _NEUTRAL_TRIM_SECONDS
        reference_text = _NEUTRAL_TRIM_TEXT
    if (preset == "nurlan" and tone == "angry" and sample == ANGRY_REFERENCE
            and ANGRY_REFERENCE.parent == VIDEO_VOICE and re.search(r"[а-яё]", text, re.I)
            and EMPHATIC_REFERENCE.is_file() and EMPHATIC_REFERENCE.with_suffix(".txt").is_file()):
        sample = EMPHATIC_REFERENCE
    if (preset == "nurlan" and tone == "angry" and sample == EMPHATIC_REFERENCE
            and EMPHATIC_REFERENCE.parent == VIDEO_VOICE):
        with wave.open(str(sample), "rb") as probe:
            if probe.getnframes() > round((_EMPHATIC_TAIL_START + 2.0) * probe.getframerate()):
                start, seconds = _EMPHATIC_TAIL_START, None
                reference_text = _EMPHATIC_TAIL_TEXT
    if (preset == "video2" and tone == "angry" and sample.name == "expressive.wav"
            and sample.parent == EXTRA_REFERENCE.parent and sample == EXTRA_REFERENCE.with_name("expressive.wav")):
        with wave.open(str(sample), "rb") as probe:
            if probe.getnframes() > round((_EXPRESSIVE_TAIL_START + 2.5) * probe.getframerate()):
                start, seconds, clean_ref = _EXPRESSIVE_TAIL_START, None, True
                reference_text = _EXPRESSIVE_TAIL_TEXT
    reference, ref_samples, rms = _conditioning(
        sample, device, start, seconds, clean=clean_ref,
    )
    if reference_text is None:
        reference_text = _reference_text(sample)
    reading = _acted_reading(text, tone) if preset == "nurlan" else None
    timing_text, steps, seed = _sampling_inputs(reading.timing_text if reading else text, steps)
    is_english = _is_english_speech(timing_text)
    ref_seconds = ref_samples / rate
    # data/sam-extra-voice/neutral.wav contains a long internal pause; pass active
    # speech duration to _render_timing while keeping full ref_seconds for buffer slicing.
    pacing_seconds = min(ref_seconds, 2.50) if preset == "video2" and (is_english or tone in ("neutral", "encouraging", "playful")) else ref_seconds
    spoken_seconds, boundary = _render_timing(timing_text, pacing_seconds, reference_text, tone)
    model_ref_text = _accent_ru(reference_text)
    if reading:
        text = reading.model_text
        if _checkpoint_path() == MODEL_V4 and "\u0301" in text:
            text = _accent_ru(text.replace("\u0301", ""))
        steps = max(steps, reading.min_steps)
        spoken_seconds += reading.extra_seconds
    else:
        text = _accent_ru(timing_text)
        if steps > 12:
            steps = max(steps, (15 if tone in ("angry", "playful") else 14) if is_english else (14 if tone in ("angry", "playful") else 13))
        elif len(timing_text) <= 45:
            # Short 1-3 word phrases need a few extra Euler steps to lock chest pitch cleanly.
            steps = max(steps, 12)
        if not _ALMATY_RU.search(timing_text):
            if is_english and preset == "nurlan":
                seed = {"angry": 212, "playful": 202, "encouraging": 202, "neutral": 202}.get(tone, 202)
            elif preset == "nurlan":
                # Seed 777 reliably stays in Sam's clean chest register without low-pitch drops.
                seed = 777
            else:
                seed = {"angry": 777, "playful": 505, "encouraging": 313, "neutral": 202}.get(tone, seed)
    cfg_strength = (2.16 if tone == "angry" else 2.08) if is_english else {"angry": 2.35, "playful": 1.90, "encouraging": 1.88}.get(tone, 1.88)
    sway = -1.
    torch.manual_seed(seed)
    # The reference is a complete transcribed mono 24 kHz clip. Run F5's
    # sampler and Vocos directly without initializing audio transcription.
    with torch.inference_mode():
        generated, _ = model.sample(cond=reference, text=convert_char_to_pinyin([model_ref_text + " " + text]),
                                    duration=int((ref_seconds + spoken_seconds) * rate / hop), steps=steps,
                                    cfg_strength=cfg_strength, sway_sampling_coef=sway)
        spectrogram = generated.float()[:, ref_samples // hop:, :].permute(0, 2, 1)
        waveform = vocoder.decode(spectrogram)
        if rms < .1:
            waveform = waveform * rms / .1
        audio = waveform.squeeze().cpu().numpy()
    if not len(audio) or not np.isfinite(audio).all() or np.max(np.abs(audio)) < .001:
        raise VoiceUnavailable("Локальный синтезатор вернул пустой звук.")
    if boundary is not None:
        audio = _shorten_echo_pause(audio, rate, boundary)
    if reading and reading.ending_drop:
        from voice_profile import settle_ending
        audio = settle_ending(audio, rate, reading.ending_drop)
    if reading and reading.hold_o:
        audio = _hold_stressed_o(audio, rate)
    if not reading:
        audio = _shape_delivery(audio, rate, tone, english=is_english, text=timing_text)
        if tone == "angry" and not is_english:
            audio = _tighten_angry_cadence(audio, rate)
        audio = _trim_chunk_silence(audio, rate)
    return (np.clip(audio, -1, 1) * 32767).round().astype("<i2").tobytes()


_TONE_EQ = {
    "angry": (.90, .10, .06, .01, .066, 9600.),
    "playful": (.92, .08, .09, .04, .066, 10200.),
    "encouraging": (.92, .08, .09, .04, .066, 10000.),
    "neutral": (.92, .08, .09, .04, .065, 9800.),
}


_EN_WH_LEAD = re.compile(
    r"^\s*(?:well|so|hey|wait|ok|okay|oh|uh|look|seriously|honestly|meanwhile)[,\s]+"
    r"(?:what|why|how|who|whom|whose|when|where|which)\b|"
    r"^\s*(?:what|why|how|who|whom|whose|when|where|which)\b",
    re.I,
)


def _yin_f0_track(pcm, rate, hop):
    """Estimate smooth voiced fundamental frequency using vectorized FFT YIN."""
    from scipy.ndimage import median_filter

    width = max(128, round(rate * .022))
    min_lag = max(4, round(rate / 245.))
    max_lag = min(width, round(rate / 78.))
    nfft = 1 << (width + max_lag).bit_length()
    total_win = width + max_lag
    n_frames = max(1, (len(pcm) + hop - 1) // hop)
    padded = np.pad(pcm.astype(np.float64), (width // 2, total_win))
    frames = np.lib.stride_tricks.sliding_window_view(padded, total_win)[::hop][:n_frames]
    a = frames[:, :width]
    rms = np.sqrt(np.mean(a * a, axis=1))
    e0 = np.sum(a * a, axis=1, keepdims=True)
    cs = np.concatenate((np.zeros((len(frames), 1)), np.cumsum(frames * frames, axis=1)), axis=1)
    etau = cs[:, width:width + max_lag + 1] - cs[:, :max_lag + 1]
    corr = np.fft.irfft(np.conj(np.fft.rfft(a, n=nfft, axis=1)) * np.fft.rfft(frames, n=nfft, axis=1),
                        n=nfft, axis=1)[:, :max_lag + 1]
    diff = np.maximum(0., e0 + etau - 2. * corr)
    cmndf = np.ones_like(diff)
    running = np.cumsum(diff[:, 1:], axis=1)
    lags = np.arange(1, max_lag + 1, dtype=np.float64)
    cmndf[:, 1:] = np.where(running > 1e-12, diff[:, 1:] * lags / np.maximum(running, 1e-12), 1.)
    seg = cmndf[:, min_lag:max_lag + 1]
    ref_rms = float(np.percentile(rms, 92)) if len(rms) else 0.
    f0 = np.full(len(frames), np.nan, dtype=np.float64)
    for idx in range(len(frames)):
        if rms[idx] < max(1e-4, .11 * ref_rms):
            continue
        row = seg[idx]
        below = np.flatnonzero(row < .24)
        if len(below):
            pos = int(below[0])
            while pos + 1 < len(row) and row[pos + 1] < row[pos]:
                pos += 1
        else:
            pos = int(np.argmin(row))
            if row[pos] > .34:
                continue
        tau = min_lag + pos
        if 1 <= tau < max_lag:
            s0, s1, s2 = cmndf[idx, tau - 1], cmndf[idx, tau], cmndf[idx, tau + 1]
            denom = s0 - 2. * s1 + s2
            delta = .5 * (s0 - s2) / denom if abs(denom) > 1e-12 else 0.
            tau = max(float(min_lag), tau + float(np.clip(delta, -.5, .5)))
        f0[idx] = rate / tau
    voiced = ~np.isnan(f0)
    if np.sum(voiced) >= 5:
        v_idx = np.flatnonzero(voiced)
        v_vals = median_filter(f0[v_idx], size=min(5, len(v_idx)), mode="nearest")
        return np.interp(np.arange(len(frames)), v_idx, v_vals), voiced, rms
    return None, voiced, rms


def _english_intonation_kind(phrase, tone, is_final):
    """Classify an English phrase or clause into its target intonation contour."""
    tail = phrase.rstrip(" \"'”»)")
    if "?!" in tail or "!?" in tail or (tail.endswith("?") and tone == "angry"):
        return "incredulous_q"
    if tail.endswith("?"):
        return "wh_question" if _EN_WH_LEAD.search(phrase) else "yesno_question"
    if tail.endswith("!"):
        return "exclamation"
    if tail.endswith("."):
        return "statement"
    return "continuation" if not is_final else "statement"


def _english_clause_spans(text, groups, rms):
    """Align punctuation clauses to acoustic phrase groups or local RMS dips."""
    clauses = [c.strip() for c in re.split(r"(?<=[.!?;,])\s+", (text or "").strip()) if c.strip()]
    if not clauses:
        clauses = [text.strip()]
    if len(groups) == len(clauses):
        return [(int(g[0]), int(g[-1]), clauses[i]) for i, g in enumerate(groups)]
    if len(groups) == 1 and len(clauses) > 1:
        lo, hi = int(groups[0][0]), int(groups[0][-1])
        if hi - lo >= 16:
            weights = [max(3., len(re.findall(r"[A-Za-z0-9]+", c)) * 3. + len(c) * .2) for c in clauses]
            total = sum(weights)
            span = hi - lo + 1
            boundaries = [lo]
            acc = 0.
            for idx in range(len(clauses) - 1):
                acc += weights[idx]
                est = lo + round(span * acc / max(1e-6, total))
                win_lo = max(boundaries[-1] + 5, est - max(3, round(.12 * span)))
                win_hi = min(hi - 5, est + max(3, round(.12 * span)))
                cut = win_lo + int(np.argmin(rms[win_lo:win_hi + 1])) if win_hi > win_lo else min(hi - 4, max(boundaries[-1] + 4, est))
                boundaries.append(cut)
            boundaries.append(hi + 1)
            return [(boundaries[i], max(boundaries[i] + 1, boundaries[i + 1] - 1), clauses[i]) for i in range(len(clauses))]
    return [(int(g[0]), int(g[-1]), clauses[min(len(clauses) - 1, round(i * (len(clauses) - 1) / max(1, len(groups) - 1)))])
            for i, g in enumerate(groups)]


_EN_FUNCTION_WORDS = frozenset({
    "a", "an", "the", "is", "am", "are", "was", "were", "be", "been", "being",
    "do", "does", "did", "have", "has", "had", "will", "would", "can", "could",
    "shall", "should", "may", "might", "must", "to", "of", "in", "on", "at",
    "for", "from", "with", "by", "as", "into", "about", "like", "through",
    "i", "you", "he", "she", "it", "we", "they", "me", "him", "her", "us",
    "them", "my", "your", "his", "its", "our", "their", "this", "that", "these",
    "those", "and", "or", "but", "if", "so", "than", "then", "just", "there",
})

_EN_FOCUS_WORDS = frozenset({
    "really", "actually", "literally", "seriously", "honestly", "definitely",
    "completely", "totally", "exactly", "always", "never", "nobody", "nothing",
    "everything", "everyone", "what", "why", "how", "who", "whom", "whose",
    "when", "where", "which", "not", "no", "dont", "didnt", "doesnt", "cant",
    "couldnt", "wont", "wouldnt", "shouldnt", "isnt", "arent", "wasnt",
    "werent", "havent", "hasnt", "wait", "awesome", "amazing", "brilliant",
    "impressive", "perfect", "wrong", "stupid", "ridiculous", "crazy",
    "insane", "fuck", "fucking", "shit", "hell", "damn", "bitch", "bullshit",
})


def _english_lexical_focus(clause, rms_slice, ref_rms):
    """Map lexical prominence of English content words onto local acoustic energy peaks."""
    from scipy.ndimage import gaussian_filter1d

    length = len(rms_slice)
    if length < 4:
        return np.zeros(length, dtype=np.float64)
    tokens = re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", clause or "")
    if tokens:
        weights = []
        n = len(tokens)
        for idx, tok in enumerate(tokens):
            low = tok.lower()
            bare = low.replace("'", "")
            if bare in _EN_FOCUS_WORDS or ("'" in low and bare.endswith("nt")):
                w = 1.45
            elif low in _EN_FUNCTION_WORDS:
                w = .85 if idx == n - 1 else -.30
            else:
                w = 1.05 if len(bare) >= 5 else .85
            if idx == n - 1 and low not in _EN_FUNCTION_WORDS:
                w = max(w, 1.25)
            weights.append(w)
    else:
        weights = [.5]

    x_grid = np.linspace(0., 1., length)
    word_centers = np.linspace(.08, .92, len(weights)) if len(weights) > 1 else np.array([.45])
    smooth_rms = gaussian_filter1d(rms_slice, sigma=1.8)
    snapped = word_centers.copy()
    search_rad = max(2, round(length / max(3, len(weights) * 2)))
    for wi, w in enumerate(weights):
        if w > .6:
            est = int(round(word_centers[wi] * (length - 1)))
            p_lo, p_hi = max(0, est - search_rad), min(length - 1, est + search_rad)
            if p_hi > p_lo:
                snapped[wi] = (p_lo + int(np.argmax(smooth_rms[p_lo:p_hi + 1]))) / max(1, length - 1)

    curve = np.zeros(length, dtype=np.float64)
    sigma = max(.045, .36 / max(2, len(weights)))
    for center, weight in zip(snapped, weights):
        curve += weight * np.exp(-.5 * ((x_grid - center) / sigma) ** 2)

    local_base = gaussian_filter1d(smooth_rms, sigma=max(3.5, length * .08))
    syl_mod = np.clip((smooth_rms - local_base) / np.maximum(.22 * ref_rms, local_base), -.32, .85)
    return gaussian_filter1d(.70 * (curve - np.mean(curve)) + .55 * syl_mod, sigma=1.6)


def _warp_pitch_preserving_formants(pcm, rate, centers, pitch_st):
    """Apply a local semitone contour while keeping vocal-tract formant resonances and high frequencies intact."""
    pitch_arr = np.asarray(pitch_st, dtype=np.float64)
    if not len(pitch_arr) or float(np.max(np.abs(pitch_arr))) < .35:
        return pcm
    from scipy.signal import resample_poly
    from voice_profile import _preserve_formants

    hop = max(2, int(round((centers[1] - centers[0]))) if len(centers) > 1 else max(1, round(rate * .011)))
    ratios = 2. ** (pitch_arr / 12.)
    restored = _preserve_formants(pcm * 32768., rate, centers, ratios) / 32768.
    source_edges = np.r_[np.arange(0, len(pcm), hop, dtype=np.float64), float(len(pcm))]
    mid_centers = .5 * (source_edges[:-1] + source_edges[1:])
    mid_ratios = np.interp(mid_centers, centers, ratios)
    out_edges = np.r_[0., np.cumsum(np.diff(source_edges) / mid_ratios)]
    positions = np.interp(np.arange(max(1, round(out_edges[-1]))), out_edges, source_edges)
    # 4x polyphase oversampling avoids linear-interp high-frequency roll-off above 3 kHz.
    upsampled = resample_poly(np.asarray(restored, dtype=np.float64), 4, 1)
    out = np.interp(positions * 4., np.arange(len(upsampled), dtype=np.float64), upsampled).astype(np.float32)
    return out if len(out) and np.isfinite(out).all() else pcm


def _shape_russian_expression(pcm, rate, tone="neutral", text=""):
    """Lift flat falling Russian questions and add subtle conversational syllable dynamics."""
    clean_txt = (text or "").strip().rstrip(" \"'”»)")
    wants_q_lift = clean_txt.endswith("?")
    wants_dynamics = tone in ("neutral", "playful", "encouraging") or clean_txt.endswith("!")
    if not (wants_q_lift or wants_dynamics) or len(pcm) < max(6, round(rate * .16)):
        return pcm
    from scipy.ndimage import gaussian_filter1d

    hop = max(1, round(rate * .011))
    if len(pcm) < 6 * hop:
        return pcm
    f0_smooth, voiced, rms = _yin_f0_track(pcm, rate, hop)
    n_frames = len(rms)
    centers = np.arange(n_frames, dtype=np.float64) * hop + hop * .5
    ref_rms = float(np.percentile(rms, 92)) if len(rms) else 0.
    if ref_rms <= 1e-4:
        return pcm

    out = pcm.astype(np.float32, copy=False)
    active = np.flatnonzero(rms >= max(1e-4, .08 * ref_rms))
    if wants_dynamics and len(active) >= 8:
        speech_weight = np.clip((rms - .04 * ref_rms) / max(1e-4, .18 * ref_rms), 0., 1.)
        slow = gaussian_filter1d(rms, sigma=max(6., n_frames * .09))
        peak_env = np.clip((rms - slow) / np.maximum(.20 * ref_rms, slow), -.15, .90)
        strength = .11 if tone == "playful" else (.09 if tone == "encouraging" else (.055 if tone == "neutral" else .07))
        dyn = np.clip(1. + strength * gaussian_filter1d(peak_env, sigma=1.8) * speech_weight, .97, 1.13)
        out = (out * np.interp(np.arange(len(out), dtype=np.float64), centers, dyn)).astype(np.float32)

    if wants_q_lift and f0_smooth is not None and np.sum(voiced) >= 12 and len(active) >= 14:
        a_lo, a_hi = int(active[0]), int(active[-1])
        span = a_hi - a_lo + 1
        split = a_lo + max(6, round(span * .58))
        frame_ids = np.arange(n_frames)
        tail_mask = voiced & (frame_ids >= split) & (frame_ids <= a_hi)
        body_mask = voiced & (frame_ids >= a_lo) & (frame_ids < split)
        if np.sum(tail_mask) >= 4 and np.sum(body_mask) >= 4:
            body_hz = float(np.median(f0_smooth[body_mask]))
            tail_hz = float(np.percentile(f0_smooth[tail_mask], 65))
            if tail_hz < body_hz * .88 and tail_hz < 138.:
                drop_st = 12. * np.log2(max(body_hz, 48.) / max(tail_hz, 48.))
                gain_scale = min(1.05, max(.55, (drop_st + 1.2) / 3.4))
                pitch_st = np.zeros(n_frames, dtype=np.float64)
                win_lo = max(a_lo, a_hi - max(12, round(span * .50)))
                x_q = np.linspace(0., 1., a_hi - win_lo + 1)
                q_arch = np.interp(x_q, [0., .20, .50, .80, 1.], [0., .45, 1.55, 2.35, 1.70]) * gain_scale
                pitch_st[win_lo:a_hi + 1] = q_arch
                if a_hi < n_frames - 1:
                    pitch_st[a_hi + 1:] = q_arch[-1] * .88
                pitch_st = np.clip(gaussian_filter1d(pitch_st, sigma=1.6), 0., 2.5)
                if float(np.max(pitch_st)) > .25:
                    out = _warp_pitch_preserving_formants(out, rate, centers, pitch_st)
    return out


def _apply_live_prosody(pcm, rate, tone, *, text="", english=False, warp_pitch=True):
    """Shape expressive formant-preserving English intonation while leaving Russian untouched."""
    if not english:
        return pcm
    from scipy.ndimage import gaussian_filter1d

    hop = max(1, round(rate * .011))
    if len(pcm) < 6 * hop:
        return pcm
    f0_smooth, voiced, rms = _yin_f0_track(pcm, rate, hop)
    n_frames = len(rms)
    centers = np.arange(n_frames, dtype=np.float64) * hop + hop * .5
    ref_rms = float(np.percentile(rms, 92)) if len(rms) else 0.
    active = np.flatnonzero(rms >= max(1e-4, .08 * ref_rms))
    if len(active) < 6:
        return pcm

    splits = np.flatnonzero(np.diff(active) * hop > .16 * rate) + 1
    groups = [g for g in np.split(active, splits) if len(g) >= 4]
    if not groups:
        return pcm

    spans = _english_clause_spans(text, groups, rms)
    knots_x = np.array([0., .15, .34, .52, .68, .82, .93, 1.])
    profiles = {
        "yesno_question": [-.4, .2, -.4, -.6, .7, 2.6, 4.5, 5.4],
        "wh_question":    [1.6, 2.8, 1.3, .2, -.5, -1.2, (.9 if tone == "playful" else -1.6), (1.2 if tone == "playful" else -1.8)],
        "incredulous_q":  [.7, 2.2, .5, -.6, 1.5, 3.3, 4.8, 5.1],
        "exclamation":    [.8, 2.1, 1., .3, .9, (1.7 if tone in ("encouraging", "playful") else .8), (1.4 if tone in ("encouraging", "playful") else .2), (1. if tone in ("encouraging", "playful") else -.3)],
        "continuation":   [.5, 1.4, .6, .1, .6, 1.2, 1.8, 1.7],
        "statement": (
            [.3, 1.2, .2, -.4, .1, .8, .2, -.3] if tone == "playful"
            else ([.4, 1.1, .3, -.1, -.3, .3, -.4, -.8] if tone == "encouraging"
                  else ([.8, 2., .8, -.2, -.9, -1.7, -2.4, -2.7] if tone == "angry"
                        else [1., 1.7, .8, .1, -.4, -1.1, -1.8, -2.1]))
        ),
    }

    # Anchor English speech in Sam's natural chest register (~118-136 Hz, or 126-146 Hz when angry).
    g_lo, g_hi = int(groups[0][0]), int(groups[-1][-1])
    final_kind = _english_intonation_kind(spans[-1][2], tone, True)
    rising_final = final_kind in ("yesno_question", "incredulous_q")
    max_chest = 148. if tone == "angry" else (142. if tone in ("playful", "encouraging") or rising_final else 140.)
    min_chest = 126. if tone == "angry" else 118.
    utterance_voiced = f0_smooth[g_lo:g_hi + 1] if (f0_smooth is not None and np.sum(voiced[g_lo:g_hi + 1]) >= 5) else None
    if utterance_voiced is not None:
        raw_p = float(np.percentile(utterance_voiced, 44 if rising_final else 52))
        utterance_anchor = min(max_chest, max(min_chest, raw_p))
    else:
        utterance_anchor = None

    accent_gain = {"neutral": 1.05, "encouraging": 1.25, "playful": 1.35, "angry": 1.30}.get(tone, 1.05)
    pitch_st = np.zeros(n_frames, dtype=np.float64)
    focus_map = np.zeros(n_frames, dtype=np.float64)

    for si, (lo, hi, clause) in enumerate(spans):
        lo = min(lo, n_frames - 1)
        hi = min(hi, n_frames - 1)
        if np.any(voiced[lo:hi + 1]):
            v_span = np.flatnonzero(voiced[lo:hi + 1]) + lo
            v_lo = max(lo, int(v_span[0]) - 2)
            v_hi = min(hi, int(v_span[-1]) + 2)
        else:
            v_lo, v_hi = lo, hi
        if v_hi <= v_lo:
            continue
        is_final = si == len(spans) - 1
        kind = _english_intonation_kind(clause, tone, is_final)
        x_span = np.linspace(0., 1., v_hi - v_lo + 1)
        target = np.interp(x_span, knots_x, profiles[kind])
        if kind == "continuation" and si > 0 and not rising_final:
            target = target - .30 * min(3, si)

        lex_curve = _english_lexical_focus(clause, rms[v_lo:v_hi + 1], ref_rms)
        if kind in ("yesno_question", "wh_question", "incredulous_q", "exclamation"):
            open_mask = x_span < .26
            lex_curve[open_mask] = np.maximum(0., lex_curve[open_mask])
        focus_map[v_lo:v_hi + 1] = lex_curve

        if f0_smooth is not None and np.sum(voiced[v_lo:v_hi + 1]) >= 4:
            grp_f0 = gaussian_filter1d(f0_smooth[v_lo:v_hi + 1], sigma=3.5)
            grp_p = float(np.percentile(grp_f0, 44 if kind in ("yesno_question", "incredulous_q") else 52))
            anchor = utterance_anchor if (len(groups) == 1 and utterance_anchor is not None) else min(max_chest, max(min_chest, grp_p))
            rel_st = 12. * np.log2(np.maximum(grp_f0, 48.) / max(anchor, 48.))
            if kind == "statement":
                lex_adj = lex_curve - float(np.mean(lex_curve))
                settle = 1. - .65 * np.clip((x_span - .74) / .26, 0., 1.)
                lex_adj = np.where(lex_adj > 0., lex_adj * settle, lex_adj)
                blend = .84 if tone == "neutral" else .88
            else:
                lex_adj = lex_curve
                blend = .90
            raw_shift = blend * (target - rel_st) + accent_gain * lex_adj
            if kind in ("yesno_question", "wh_question", "incredulous_q", "exclamation"):
                low_onset = (x_span < .26) & (grp_f0 < 126.)
                if np.any(low_onset):
                    lift_needed = 12. * np.log2(130. / np.maximum(grp_f0[low_onset], 60.))
                    raw_shift[low_onset] = np.maximum(raw_shift[low_onset], np.clip(lift_needed, .5, 3.6))
        else:
            lex_adj = (lex_curve - float(np.mean(lex_curve))) if kind == "statement" else lex_curve
            raw_shift = target + accent_gain * lex_adj
        pitch_st[v_lo:v_hi + 1] = raw_shift
        if v_hi < hi:
            pitch_st[v_hi + 1:hi + 1] = raw_shift[-1]

    speech_weight = np.clip((rms - .04 * ref_rms) / max(1e-4, .16 * ref_rms), 0., 1.)
    pitch_st = gaussian_filter1d(pitch_st, sigma=2.1) * (.68 + .32 * speech_weight)
    pitch_st = np.clip(pitch_st, -3.8, 6.)

    focus_smooth = gaussian_filter1d(focus_map, sigma=2.8)
    dyn_curve = np.clip(1. + .17 * np.maximum(0., focus_smooth) * speech_weight + .07 * np.minimum(0., focus_smooth) * speech_weight, .92, 1.19)
    shaped_in = (pcm * np.interp(np.arange(len(pcm), dtype=np.float64), centers, dyn_curve)).astype(np.float32)
    return _warp_pitch_preserving_formants(shaped_in, rate, centers, pitch_st) if warp_pitch else shaped_in


def _tighten_angry_cadence(audio, rate):
    """Trim only overly long dead F5 hangs with clean crossfades and zero WSOLA buzz."""
    pcm = _trim_chunk_silence(audio, rate)
    hop = max(1, round(rate * .01))
    n_frames = len(pcm) // hop
    if n_frames > 22:
        frames = pcm[:n_frames * hop].reshape(n_frames, hop)
        rms = np.sqrt(np.mean(frames * frames, axis=1))
        thresh = max(.0015, float(np.percentile(rms, 90)) * .035)
        edges = np.flatnonzero(np.diff(np.r_[False, rms < thresh, False])).reshape(-1, 2)
        pieces, cursor = [], 0
        fade = min(round(rate * .005), hop)
        mix = np.linspace(0., 1., fade, endpoint=False, dtype=np.float32) if fade > 0 else None
        for start, end in edges:
            if start == 0 or end == n_frames or (end - start) <= 18:
                continue
            left = (start + 3) * hop
            right = (end - 3) * hop
            pieces.append(pcm[cursor:left])
            if fade > 0 and left + fade <= right:
                pieces.append(pcm[left:left + fade] * (1. - mix) + pcm[right - fade:right] * mix)
            cursor = right
        pieces.append(pcm[cursor:])
        pcm = np.concatenate(pieces)
    return pcm


def _apply_eq_agc_gate(pcm, rate, tone, *, raw_mix, hi_mix, pres_mix, air_mix, target_rms, hi_cut, hi_order=2, english=False):
    """Apply sub-85Hz HPF, presence/air EQ, clause-level AGC, RMS targeting, and pause gating."""
    if rate > 12000 and len(pcm) > 48:
        from scipy.signal import butter, sosfiltfilt

        clean_hp = sosfiltfilt(butter(2, 85., btype="high", fs=rate, output="sos"), pcm)
        hi_b = sosfiltfilt(butter(hi_order, min(hi_cut, rate * .45), btype="low", fs=rate, output="sos"), clean_hp)
        shaped = (raw_mix * clean_hp + hi_mix * hi_b).astype(np.float32)
        if pres_mix > 0. and rate * .42 > 1800.:
            pres_hi = min(5200., rate * .42)
            pres = sosfiltfilt(butter(2, [1500., pres_hi], btype="bandpass", fs=rate, output="sos"), clean_hp)
            shaped = (shaped + pres_mix * pres).astype(np.float32)
        air_hi = min(10200., rate * .44)
        if air_mix > 0. and air_hi > 5600.:
            air = sosfiltfilt(butter(2, [5200., air_hi], btype="bandpass", fs=rate, output="sos"), clean_hp)
            shaped = (shaped + air_mix * air).astype(np.float32)
    else:
        shaped = pcm.copy()

    win = max(1, int(round(rate * .022)))
    env = np.convolve(np.abs(shaped), np.ones(win, dtype=np.float32) / float(win), mode="same")
    ref_env = float(np.percentile(env, 92)) if len(env) else 0.

    active_mask = env >= max(1e-4, ref_env * .20)
    if ref_env > 1e-4 and np.any(active_mask) and len(shaped) >= max(48, round(rate * .25)):
        slow_win = max(1, int(round(rate * .28)))
        slow_env = np.convolve(env, np.ones(slow_win, dtype=np.float32) / float(slow_win), mode="same")
        clause_ref = float(np.median(env[active_mask]))
        if clause_ref > 1e-4:
            speech_active = np.clip((env - ref_env * .10) / max(1e-4, ref_env * .16), 0., 1.).astype(np.float32)
            lo_r, hi_r, exp = (.80, 1.35, .45) if english else (.72, 2.25, .68)
            raw_ratio = np.clip(clause_ref / np.maximum(clause_ref * .28, slow_env), lo_r, hi_r)
            agc_gain = (1. - speech_active) + speech_active * (raw_ratio ** exp)
            shaped = shaped * agc_gain.astype(np.float32)

    active_samples = shaped[active_mask] if np.any(active_mask) else shaped
    active_rms = float(np.sqrt(np.mean(active_samples * active_samples))) if len(active_samples) else 0.
    if active_rms > 1e-4:
        max_gain = 1.55 if english else (2.2 if tone == "angry" else 2.1)
        shaped = shaped * min(max_gain, max(.25, target_rms / active_rms))

    if ref_env > 1e-4:
        gate_low = max(1e-4, ref_env * .05)
        gate_high = max(gate_low * 2.2, ref_env * .16)
        gate = np.clip((env - gate_low) / (gate_high - gate_low), 0., 1.)
        floor = .52 if tone != "angry" else .28
        shaped = shaped * (floor + (1. - floor) * gate).astype(np.float32)
    return shaped


def _shape_delivery(audio, rate, tone="neutral", *, english=False, text=""):
    """Remove sub-85Hz rumble, apply clean high smoothing, steady AGC leveling, pause gating, and English prosody."""
    pcm = np.nan_to_num(np.asarray(audio, dtype=np.float32), nan=0., posinf=1., neginf=-1.)
    if not len(pcm) or len(pcm) < max(1, rate // 10):
        return pcm

    pcm = _apply_live_prosody(pcm, rate, tone) if not english else pcm
    raw_mix, hi_mix, pres_mix, air_mix, target_rms, hi_cut = _TONE_EQ.get(tone, _TONE_EQ["neutral"])
    if english:
        if tone == "angry":
            raw_mix, hi_mix, pres_mix, air_mix, target_rms, hi_cut = .88, .12, .06, .02, .064, 9600.
        elif tone in ("playful", "encouraging"):
            raw_mix, hi_mix, pres_mix, air_mix, target_rms, hi_cut = .90, .10, .09, .04, .065, 10000.
        else:
            raw_mix, hi_mix, pres_mix, air_mix, target_rms, hi_cut = .90, .10, .08, .03, .064, 9800.

    shaped = _apply_eq_agc_gate(
        pcm, rate, tone,
        raw_mix=raw_mix, hi_mix=hi_mix, pres_mix=pres_mix, air_mix=air_mix,
        target_rms=target_rms, hi_cut=hi_cut, hi_order=(3 if english else 2), english=english,
    )

    if english:
        shaped = _apply_live_prosody(_trim_chunk_silence(shaped, rate), rate, tone, text=text, english=True, warp_pitch=False)
    else:
        shaped = _shape_russian_expression(shaped, rate, tone, text=text)

    peak = float(np.max(np.abs(shaped))) if len(shaped) else 0.
    if english:
        if peak > .82:
            shaped = shaped * (.82 / peak)
    elif peak > .90:
        headroom = .90 - .78
        over = np.maximum(0., np.abs(shaped) - .78)
        shaped = np.where(
            np.abs(shaped) <= .78,
            shaped,
            np.sign(shaped) * (.78 + headroom * np.tanh(over / headroom)),
        )
    return shaped.astype(np.float32)


def _shape_angry_delivery(audio, rate):
    """Preserve the speaker's true pitch and timbre while removing harsh highs and noise hiss."""
    return _shape_delivery(audio, rate, "angry")


def _trim_chunk_silence(audio, rate):
    """Trim dead leading/trailing F5 silence while keeping soft initial consonants and final releases."""
    pcm = np.asarray(audio, dtype=np.float32)
    if len(pcm) < max(1, rate // 4):
        return pcm
    win = max(1, round(rate * .012))
    env = np.convolve(np.abs(pcm), np.ones(win, dtype=np.float32) / float(win), mode="same")
    ref = float(np.percentile(env, 92))
    if ref < 1e-4:
        return pcm
    thresh = max(.00045, ref * .010)
    active = np.flatnonzero(env > thresh)
    if not len(active):
        return pcm
    start = max(0, int(active[0]) - round(rate * .060))
    end = min(len(pcm), int(active[-1]) + 1 + round(rate * .125))
    if end - start < max(1, rate // 8):
        return pcm
    trimmed = pcm[start:end].copy()
    fade = min(round(rate * .010), len(trimmed) // 8)
    if fade > 0:
        ramp = np.linspace(0., 1., fade, dtype=np.float32)
        if start > 0:
            trimmed[:fade] *= ramp
        if end < len(pcm):
            trimmed[-fade:] *= ramp[::-1]
    return trimmed


def _render(text, steps=10, tone="neutral", *, preset="nurlan"):
    """Build packaged lesson audio using the default pronunciation."""
    if _kokoro_enabled() and (_is_english_speech(text) or _has_bilingual_english(text)):
        return _render_spoken(_normalize_raw_for_tts(text), steps, tone, preset)
    return _render_spoken(_spoken_form(text), steps, tone, preset)


_STRETCHED_EXCLAMATION = re.compile(r"(?<![^\W\d_])([аоэ])\1{2,}(?![^\W\d_])", re.I)


def _stretch_exclamations(text):
    """Expand raw repeated exclamation vowels (e.g. 'Ааааа') into hyphenated F5 syllables ('А-а-а-а')."""
    return _STRETCHED_EXCLAMATION.sub(lambda m: f"{m[1]}-{m[1].lower()}-{m[1].lower()}-{m[1].lower()}", text)


def _spoken_form(text, rules=None):
    # Strip numbered/bulleted list markers across lines first so standalone '1.' lines never vocalize,
    # while keeping line-level whitespace cleanup so consecutive items stay distinct.
    prepared = strip_list_markers(text or "")
    lines = (
        reference_pronunciation.for_speech(
            _stretch_exclamations(_normalize_russian_f5_case(clean_text_for_speech(line))),
            rules,
        )
        for line in prepared.splitlines()
    )
    return " ".join(filter(None, lines))


def _bilingual_spoken_form(text, rules=None, *, f5_english_respell=True, kazakh=False):
    """Expand numbers, dates, math, symbols, and pronunciation rules across EN / RU+EN / KK+EN text."""
    prepared = strip_list_markers(text or "")
    lines = []
    for raw_line in prepared.splitlines():
        clean_line = _stretch_exclamations(
            _smooth_bilingual_quotes(_normalize_russian_f5_case(clean_text_for_speech(raw_line)))
        )
        if not clean_line:
            continue
        parts = []
        for lang, seg in _split_bilingual_segments(clean_line):
            expanded = (
                reference_pronunciation.for_speech(
                    seg, rules, english_numbers=True, f5_english_respell=f5_english_respell
                )
                if lang == "en"
                else reference_pronunciation.for_speech(
                    seg, rules, language=("kk" if (kazakh or _has_kazakh_text(seg)) else None)
                )
            )
            if expanded:
                parts.append(expanded)
        joined = " ".join(parts).strip()
        if joined:
            lines.append(joined)
    return " ".join(lines)


def _voice_chunks(text, tone):
    sentences = iter(_SENTENCE_BREAK.split(text) if tone == "angry" else re.split(r"(?<=[.!?])\s+", text))
    sentence = next(sentences, None)
    while sentence is not None:
        following = next(sentences, None)
        if (tone == "angry" and len(sentence) <= 72 and following and
                len(following) <= 16 and _SHORT_FOLLOWUP.fullmatch(following)):
            yield sentence + " " + following
            sentence = next(sentences, None)
        else:
            yield from textwrap.wrap(sentence, width=150, break_on_hyphens=False)
            sentence = following


def _tony_phrasing():
    """Render the two breath groups independently. Both waveforms come from F5."""
    from voice_profile import _preserve_formants, _stretch

    rate = 24000

    def take(text, fingerprint, start, end):
        # These edit points belong to the measured takes. A different device
        # or replacement reference may generate different phoneme boundaries.
        raw = _render_chunk(text, 7, "neutral", "video2")
        pcm = np.frombuffer(raw, "<i2").astype(np.float32) / 32768.
        measured = sha256(raw).hexdigest() == fingerprint
        if measured:
            pcm = pcm[round(start * rate):round(end * rate)]
        else:
            audible = np.flatnonzero(abs(pcm) > .001)
            if len(audible):
                margin = round(.025 * rate)
                pcm = pcm[max(0, audible[0] - margin):audible[-1] + 1 + margin]
        fade = min(round(.010 * rate), len(pcm) // 2)
        if fade:
            ramp = np.linspace(0., 1., fade)
            pcm[:fade] *= ramp
            pcm[-fade:] *= ramp[::-1]
        return pcm, measured

    lead, _ = take("А ты никогда не подумал насчёт.",
                   "2913c4f2dfdda8950d4b6d9020137efbc91430c30b0f25ce82ddc96f6ab9c4e0", .555, 2.50)
    tail, measured = take("Ну, ты понял.",
                          "0c63e230cd7a1b417a24d4f4413048f83fad5b56f94fb4bc6290ef91d936d4ea", .86, 1.6105)
    if measured:
        # Ease the first vowel, lift «ты», then let the pitch fall on «понял».
        times = [0., .07, .13, .165, .20, .24, .29, .35, .41, .51, .61, .66, .73]
        semitones = [0., 0., -.8, -1.4, -1.4, .7, 1., 0., -2.7, -3.7, -3.4, -2., 0.]
        positions = np.arange(len(tail))
        ratios = 2 ** (np.interp(positions / rate, times, semitones) / 12)
        shaped = _preserve_formants(tail, rate, positions, ratios)
        edges = np.r_[0., np.cumsum(1 / ratios)]
        tail = np.interp(np.arange(round(edges[-1])), edges[:-1], shaped)
        first_vowel = round(.218 * rate)
        tail = np.r_[_stretch(tail[:first_vowel], first_vowel - round(.046 * rate), rate), tail[first_vowel:]]
        # The word has already decayed here. Fade out the residual room sound.
        tail = tail[:round(.73 * rate)]
        fade = round(.018 * rate)
        tail[-fade:] *= np.linspace(1., 0., fade)
    pause = round(1.29 * rate)
    audio = np.r_[lead, np.zeros(pause), tail]
    pcm = (audio * 32768).round().clip(-32768, 32767).astype("<i2")
    return pcm.tobytes(), (len(lead), len(lead) + pause)


# Two standard RIFF cue points mark the beginning and end of the acted pause.
_PAUSE_CUES = struct.pack("<4sII", b"cue ", 52, 2)


def has_reference_timing(wav):
    return wav[-60:-48] == _PAUSE_CUES


def _coalesced_chunks(cleaned, tone, preset):
    chunks = list(_voice_chunks(cleaned, tone))
    if preset != "nurlan" or len(chunks) <= 1:
        return chunks
    merged = []
    for chunk in chunks:
        if not merged:
            merged.append(chunk)
            continue
        prev = merged[-1]
        prev_tail = prev.rstrip('"»”’\')')
        prev_expressive = tone in ("neutral", "encouraging") and (
            prev_tail.endswith("?") or (prev_tail.endswith("!") and len(prev_tail) > 32)
        )
        echo_split = tone == "angry" and (_SENTENCE_BREAK.search(prev) or _SENTENCE_BREAK.search(chunk))
        if (len(prev) + 1 + len(chunk) <= 155
                and not prev_expressive
                and not echo_split
                and _acted_reading(prev, tone) is None
                and _acted_reading(chunk, tone) is None
                and _angry_reference_for(prev) == _angry_reference_for(chunk)):
            merged[-1] = prev + " " + chunk
        else:
            merged.append(chunk)
    return merged


def _smooth_bilingual_quotes(text):
    """Turn inline quote/colon junctions into natural comma breaths so bilingual TTS speaks cleanly."""
    if not text or not (re.search(r"[а-яёәғқңөұүһі]", text, re.I) and re.search(r"[A-Za-z]{2,}", text)):
        return text
    # Colon directly before quoted English flows cleaner as a comma pause: `Ты написал: "Hello"` -> `Ты написал, Hello`
    out = re.sub(r':\s*"', ', ', text)
    # Period inside quotes before lowercase Cyrillic continuation becomes a comma breath.
    out = re.sub(r'([A-Za-z0-9])\."\s+(?=[а-яёәғқңөұүһі])', r'\1, ', out)
    # Strip remaining double quotes cleanly while preserving surrounding spacing/punctuation.
    out = out.replace('"', '')
    out = re.sub(r',\s*,', ',', out)
    out = re.sub(r'\s+([,.!?])', r'\1', out)
    return " ".join(out.split())


def _normalize_raw_for_tts(text):
    prepared = strip_list_markers(text or "")
    lines = (_stretch_exclamations(_smooth_bilingual_quotes(clean_text_for_speech(line))) for line in prepared.splitlines())
    return " ".join(filter(None, lines))


def _render_ru_chunks(chunks, steps=10, tone="neutral", preset="nurlan"):
    ru_gap = bytes(2 * 480) if tone == "angry" else bytes(2 * 600)
    frames = [_render_chunk(chunk, steps, tone, preset) for chunk in chunks]
    return ru_gap.join(frames)


def _render_bilingual_pcm(cleaned, steps=10, tone="neutral", preset="nurlan", *, ru_batch_fn=None):
    segments = _split_bilingual_segments(cleaned)
    ru_gap = bytes(2 * 840) if tone == "angry" else bytes(2 * 2160)
    switch_gap = bytes(2 * 2400)
    rules = reference_pronunciation.entries()
    render_ru = ru_batch_fn or (lambda chunks: _render_ru_chunks(chunks, steps, tone, preset))
    pieces = []
    for idx, (lang, part) in enumerate(segments):
        if lang == "en":
            f5_en_respell = _english_backend_and_voice(preset)[0] in ("f5", "f5_en")
            en_spoken = reference_pronunciation.for_speech(
                part, rules, english_numbers=True, f5_english_respell=f5_en_respell
            )
            seg_pcm = _kokoro_english_pcm(en_spoken, tone=tone, preset=preset)
        else:
            ru_spoken = _spoken_form(part, rules) if rules else _spoken_form(part)
            seg_pcm = render_ru(_coalesced_chunks(ru_spoken, tone, preset))
        if not seg_pcm:
            continue
        if pieces:
            pieces.append(switch_gap if segments[idx - 1][0] != lang else ru_gap)
        pieces.append(seg_pcm)
    if not pieces:
        ru_all = _spoken_form(cleaned, rules) if rules else _spoken_form(cleaned)
        return render_ru(_coalesced_chunks(ru_all, tone, preset))
    return b"".join(pieces)


def _render_spoken(cleaned, steps=10, tone="neutral", preset="nurlan", *, ru_batch_fn=None):
    if not cleaned or not re.search(r"\w", cleaned):
        raise ValueError("Для озвучки нужны слова.")
    pause = None
    eng_backend = _english_backend_and_voice(preset)[0] if _kokoro_enabled() else "f5"
    unified_f5_bilingual = (eng_backend == "f5" and not is_test_runner())
    if preset == "video2" and tone == "neutral" and _tony_question(cleaned):
        pcm, pause = _tony_phrasing()
    elif _is_english_speech(cleaned) and _kokoro_enabled():
        pcm = _kokoro_english_pcm(cleaned, tone=tone, preset=preset)
    elif _kokoro_enabled() and _has_bilingual_english(cleaned) and not unified_f5_bilingual:
        pcm = _render_bilingual_pcm(cleaned, steps=steps, tone=tone, preset=preset, ru_batch_fn=ru_batch_fn)
    else:
        frames = [_render_chunk(chunk, steps, tone, preset) for chunk in _coalesced_chunks(cleaned, tone, preset)]
        if _is_english_speech(cleaned):
            gap = bytes(2 * (960 if tone == "angry" else 1440))
        else:
            gap = bytes(2 * 480) if tone == "angry" else bytes(2 * 600)
        pcm = gap.join(frames)
    out = io.BytesIO()
    with wave.open(out, "wb") as dest:
        dest.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
        dest.writeframes(pcm)
    if pause:
        out.seek(0, io.SEEK_END)
        out.write(_PAUSE_CUES)
        for cue_id, offset in enumerate(pause, 1):
            out.write(struct.pack("<II4sIII", cue_id, offset, b"data", 0, 0, offset))
        size = out.tell()
        out.seek(4)
        out.write(struct.pack("<I", size - 8))
    return out.getvalue()


def _voice_cache_dir():
    raw = os.environ.get("SAM_VOICE_CACHE_DIR", "").strip()
    return Path(raw) if raw else VOICE_CACHE_DIR


def _disk_cache_enabled():
    raw = os.environ.get("SAM_VOICE_CACHE", "").strip()
    if raw == "0":
        return False
    if raw == "1" or "SAM_VOICE_CACHE_DIR" in os.environ:
        return True
    return not is_test_runner()


def _disk_cache_path(text, tone, preset, steps):
    if (_is_english_speech(text) or _has_bilingual_english(text)) and _kokoro_enabled():
        backend, voice = _english_backend_and_voice(preset)
        version = {"f5_en": 15, "f5": 18}.get(backend, 11)
        tag = f"{backend}{version}" if _is_english_speech(text) else f"biling{version}|{backend}|{preset}"
        sample = (_english_f5_reference(preset, tone) if backend == "f5_en" else _sample_for(text, tone, preset))[0]
        ref_tag = _reference_id(sample).hex() if sample.is_file() else "noref"
        key = sha256(f"{tag}|{voice}|{ref_tag}|{steps}|{tone}|{text}".encode("utf-8")).hexdigest()[:32]
        return _voice_cache_dir() / f"{key}.wav"
    sample, _, _ = _sample_for(text, tone, preset)
    try:
        ref_tag = _reference_id(sample).hex()[:16] if sample.is_file() else "noref"
    except OSError:
        ref_tag = "noref"
    version = "v14" if any(_is_english_speech(chunk) for chunk in _coalesced_chunks(text, tone, preset)) else "v13"
    key = sha256(f"{version}|{preset}|{tone}|{steps}|{ref_tag}|{text}".encode("utf-8")).hexdigest()[:32]
    return _voice_cache_dir() / f"{key}.wav"


def _write_disk_cache(target, data):
    try:
        cache_dir = target.parent
        cache_dir.mkdir(parents=True, exist_ok=True)
        tmp = cache_dir / f".{target.name}.{os.getpid()}.{threading.get_ident()}.tmp"
        tmp.write_bytes(data)
        os.replace(tmp, target)
        entries = list(cache_dir.glob("*.wav"))
        if len(entries) > 420:
            entries.sort(key=lambda p: p.stat().st_mtime)
            for stale in entries[:-350]:
                stale.unlink(missing_ok=True)
    except OSError:
        pass


def _render_in_worker(text, tone="neutral", preset="nurlan", steps=10):
    # Torch and F5 import and configure process-wide dependencies (including
    # unittest). Keep them out of the dialogue/recognition server and retain
    # the loaded weights between turns in a single inference process.
    global _worker, _warmup
    cache_path = _disk_cache_path(text, tone, preset, steps) if (_disk_cache_enabled() and len(text) <= 420) else None
    if cache_path is not None and cache_path.is_file():
        try:
            data = cache_path.read_bytes()
            if len(data) > 44:
                return data
        except OSError:
            pass
    eng_backend = _english_backend_and_voice(preset)[0] if _kokoro_enabled() else "f5"
    if _is_english_speech(text) and _kokoro_enabled() and eng_backend in ("pocket", "kokoro"):
        audio = _kokoro_pool().submit(_render_spoken, text, steps, tone, preset).result()
    else:
        with _LOCK:
            worker = _pool()
        try:
            if _has_bilingual_english(text) and _kokoro_enabled() and eng_backend in ("pocket", "kokoro"):
                audio = _kokoro_pool().submit(
                    _render_spoken, text, steps, tone, preset,
                    ru_batch_fn=lambda chunks: worker.submit(_render_ru_chunks, chunks, steps, tone, preset).result(),
                ).result()
            else:
                audio = worker.submit(_render_spoken, text, steps, tone, preset).result()
        except BrokenProcessPool as error:
            with _LOCK:
                if _worker is worker:
                    worker.shutdown(wait=False, cancel_futures=True)
                    _worker = _warmup = None
            raise VoiceUnavailable("Синтезатор остановился. Нажми «Слушать», чтобы запустить его снова.") from error
    if cache_path is not None and audio:
        _write_disk_cache(cache_path, audio)
    return audio


# Replaying a short clip can bypass a worker still synthesizing another answer.
_recent_clip = lru_cache(maxsize=24)(_render_in_worker)


def _read_pcm16_24k(wav_path):
    with wave.open(str(wav_path), "rb") as src:
        frames = src.readframes(src.getnframes())
    samples = np.frombuffer(frames, "<i2").astype(np.float32) / 32768.0
    if not len(samples):
        return b""
    samples = samples - float(np.mean(samples))
    peak = float(np.max(np.abs(samples)))
    if peak > 0.85:
        samples = samples * (0.85 / peak)
    return (np.clip(samples, -1.0, 1.0) * 32767).round().astype("<i2").tobytes()


_KK_EDGE_PROSODY = {
    "neutral": ("+10%", "+2Hz"),
    "encouraging": ("+12%", "+6Hz"),
    "playful": ("+15%", "+9Hz"),
    "angry": ("+17%", "+6Hz"),
}


def _kk_edge_prosody(text, tone="neutral"):
    """Select conversational Kazakh neural speaking rate and pitch per mood and punctuation."""
    clean = (text or "").strip().rstrip(" \"'”»)")
    rate_arg, pitch_arg = _KK_EDGE_PROSODY.get(tone, _KK_EDGE_PROSODY["neutral"])
    if tone == "neutral" and clean.endswith(("?!", "!?", "!")):
        return "+12%", "+5Hz"
    return rate_arg, pitch_arg


def _prepare_kk_edge_text(text):
    """Strip emojis and hyphen-stuttered interjections so Kazakh neural TTS reads smoothly."""
    cleaned = re.sub(r"[\U0001F300-\U0001FAFF\u2600-\u27BF]+", " ", text or "")
    cleaned = re.sub(r"([^\W\d_])-([^\W\d_])(?:-\2)+", lambda m: m[1] + m[2], cleaned)
    return " ".join(cleaned.split()).strip()


def _compress_kk_pauses(pcm, rate, tone="neutral"):
    """Trim dead padding and tighten stiff inter-sentence silence gaps in Kazakh neural audio."""
    trimmed = _trim_chunk_silence(pcm, rate)
    if len(trimmed) < round(rate * .35):
        return trimmed
    win = max(1, round(rate * .012))
    env = np.convolve(np.abs(trimmed), np.ones(win, dtype=np.float32) / float(win), mode="same")
    ref = float(np.percentile(env, 92))
    if ref <= 1e-4:
        return trimmed
    silent = env < max(3e-4, ref * .018)
    min_gap = round(rate * (.18 if tone == "angry" else .22))
    target_gap = round(rate * (.09 if tone == "angry" else .13))
    keep_edge = round(rate * .04)
    padded = np.concatenate(([False], silent, [False]))
    diff = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(diff == 1)
    ends = np.flatnonzero(diff == -1)
    long_gaps = [(int(s), int(e)) for s, e in zip(starts, ends) if (e - s) > min_gap and s > 0 and e < len(trimmed)]
    if not long_gaps:
        return trimmed
    out = []
    pos = 0
    fade = min(round(rate * .010), keep_edge // 2)
    for s, e in long_gaps:
        cut_lo = s + keep_edge
        cut_hi = e - keep_edge
        if cut_hi - cut_lo <= max(0, target_gap - 2 * keep_edge):
            continue
        left = trimmed[pos:cut_lo].copy()
        if fade > 0 and len(left) >= fade:
            left[-fade:] *= np.linspace(1., 0., fade, dtype=np.float32)
        out.append(left)
        mid_len = max(0, target_gap - 2 * keep_edge)
        if mid_len:
            out.append(np.zeros(mid_len, dtype=np.float32))
        pos = cut_hi
        if fade > 0 and len(trimmed) - pos >= fade:
            right_head = trimmed[pos:pos + fade].copy() * np.linspace(0., 1., fade, dtype=np.float32)
            out.append(right_head)
            pos += fade
    if pos < len(trimmed):
        out.append(trimmed[pos:])
    return np.concatenate(out) if out else trimmed


def _shape_kazakh_expression(pcm, rate, tone="neutral", text=""):
    """Enhance Kazakh conversational syllable punch, question rises, and emotional pitch liveliness."""
    if len(pcm) < round(rate * .22):
        return pcm
    from scipy.ndimage import gaussian_filter1d

    hop = max(1, round(rate * .011))
    if len(pcm) < 8 * hop:
        return pcm
    f0_smooth, voiced, rms = _yin_f0_track(pcm, rate, hop)
    n_frames = len(rms)
    centers = np.arange(n_frames, dtype=np.float64) * hop + hop * .5
    ref_rms = float(np.percentile(rms, 92)) if len(rms) else 0.
    if ref_rms <= 1e-4:
        return pcm

    out = pcm.astype(np.float32, copy=False)
    active = np.flatnonzero(rms >= max(1e-4, .08 * ref_rms))
    if len(active) < 8:
        return out

    speech_weight = np.clip((rms - .04 * ref_rms) / max(1e-4, .18 * ref_rms), 0., 1.)
    slow = gaussian_filter1d(rms, sigma=max(6., n_frames * .085))
    peak_env = np.clip((rms - slow) / np.maximum(.18 * ref_rms, slow), -.16, .92)
    dyn_strength = {"neutral": .065, "encouraging": .095, "playful": .125, "angry": .135}.get(tone, .07)
    if (text or "").strip().endswith(("!", "?!", "!?")):
        dyn_strength = min(.145, dyn_strength + .02)
    dyn = np.clip(1. + dyn_strength * gaussian_filter1d(peak_env, sigma=1.7) * speech_weight, .96, 1.15)
    out = (out * np.interp(np.arange(len(out), dtype=np.float64), centers, dyn)).astype(np.float32)

    if f0_smooth is None or np.sum(voiced) < 10:
        return out

    splits = np.flatnonzero(np.diff(active) * hop > .14 * rate) + 1
    groups = [g for g in np.split(active, splits) if len(g) >= 5]
    if not groups:
        groups = [active]

    text_clauses = [c.strip() for c in re.split(r"(?<=[.!?…])\s+", (text or "").strip()) if c.strip()]
    knots_x = np.array([0., .20, .45, .70, .86, 1.])
    pitch_st = np.zeros(n_frames, dtype=np.float64)
    frame_ids = np.arange(n_frames)

    for gi, grp in enumerate(groups):
        g_lo, g_hi = int(grp[0]), int(grp[-1])
        g_voiced = voiced & (frame_ids >= g_lo) & (frame_ids <= g_hi)
        n_v = int(np.sum(g_voiced))
        if n_v < 6:
            continue
        vf0 = f0_smooth[g_voiced]
        med_hz = float(np.median(vf0))
        iqr_hz = float(np.percentile(vf0, 75) - np.percentile(vf0, 25))

        clause = text_clauses[gi] if gi < len(text_clauses) else (text_clauses[-1] if (gi == len(groups) - 1 and text_clauses) else (text or ""))
        clause_end = clause.rstrip(" \"'”»)")
        is_q = clause_end.endswith("?")
        is_incredulous = clause_end.endswith(("?!", "!?"))
        is_excl = clause_end.endswith("!")

        split = g_lo + max(4, round((g_hi - g_lo + 1) * .56))
        body_m = g_voiced & (frame_ids < split)
        tail_m = g_voiced & (frame_ids >= split)
        body_hz = float(np.median(f0_smooth[body_m])) if np.sum(body_m) >= 3 else med_hz
        tail_hz = float(np.percentile(f0_smooth[tail_m], 65)) if np.sum(tail_m) >= 3 else med_hz

        if is_incredulous or (is_q and (tail_hz < body_hz * .92 or tail_hz < 128.0)):
            drop_st = 12. * np.log2(max(body_hz, 60.) / max(tail_hz, 60.))
            scale = min(1.05, max(.55, (drop_st + 1.4) / 4.2))
            curve = np.array([.8, 2.0, .9, 2.6, 3.1, 2.1] if is_incredulous else [.0, .4, 1.5, 2.5, 2.9, 2.1]) * scale
        else:
            flat_scale = min(1.08, max(.35, (40.0 - iqr_hz) / 18.0))
            if med_hz < 124.0:
                flat_scale = max(flat_scale, min(1.05, (130.0 - med_hz) / 18.0))
            if tone == "angry" or (is_excl and tone == "angry"):
                curve = np.array([1.7, 2.7, -.7, 2.0, -.2, -1.2]) * flat_scale
            elif tone == "playful":
                curve = np.array([.5, 2.5, -.5, 2.4, 1.3, .0]) * flat_scale
            elif tone == "encouraging":
                curve = np.array([.4, 1.8, -.2, 1.9, 1.1, .3]) * flat_scale
            elif is_excl or iqr_hz < 24.0:
                curve = np.array([.3, 1.4, -.2, 1.1, .2, -.4]) * max(.45, flat_scale)
            else:
                continue

        x_span = np.linspace(0., 1., g_hi - g_lo + 1)
        pitch_st[g_lo:g_hi + 1] = np.interp(x_span, knots_x, curve)

    pitch_st = np.clip(gaussian_filter1d(pitch_st, sigma=1.8), -2.4, 3.2)
    if float(np.max(np.abs(pitch_st))) > .25:
        out = _warp_pitch_preserving_formants(out, rate, centers, pitch_st)
    return out


def _shape_kazakh_delivery(pcm_bytes, rate=24000, tone="neutral", text=""):
    """Clean, tighten pauses, warm EQ, and shape natural expressive intonation on Kazakh PCM."""
    if not pcm_bytes:
        return b""
    samples = np.nan_to_num(np.frombuffer(pcm_bytes, "<i2").astype(np.float32) / 32768.0, nan=0., posinf=1., neginf=-1.)
    if len(samples) < round(rate * .20):
        return pcm_bytes
    samples = _compress_kk_pauses(samples, rate, tone=tone)
    raw_mix, hi_mix, pres_mix, air_mix, target_rms, hi_cut = _TONE_EQ.get(tone, _TONE_EQ["neutral"])
    if tone in ("playful", "encouraging"):
        target_rms = .070
        pres_mix = .10
    elif tone == "angry":
        target_rms = .072
        pres_mix = .08
    else:
        target_rms = .068
    shaped = _apply_eq_agc_gate(
        samples, rate, tone,
        raw_mix=raw_mix, hi_mix=hi_mix, pres_mix=pres_mix, air_mix=air_mix,
        target_rms=target_rms, hi_cut=hi_cut, hi_order=2, english=False,
    )
    shaped = _shape_kazakh_expression(shaped, rate, tone=tone, text=text)
    peak = float(np.max(np.abs(shaped))) if len(shaped) else 0.
    if peak > .86:
        shaped = shaped * (.86 / peak)
    return (np.clip(shaped, -1.0, 1.0) * 32767).round().astype("<i2").tobytes()


def _kazakh_edge_tts_pcm(text, *, tone="neutral", preset="nurlan"):
    voice_name = os.environ.get("SAM_KAZAKH_VOICE", "").strip() or (
        "kk-KZ-AigulNeural" if preset == "video2" else "kk-KZ-DauletNeural"
    )
    afconvert = shutil.which("afconvert") or "/usr/bin/afconvert"
    if not os.access(afconvert, os.X_OK):
        raise VoiceUnavailable("afconvert unavailable for Kazakh audio conversion.")
    spoken_text = _prepare_kk_edge_text(text) or text
    rate_arg, pitch_arg = _kk_edge_prosody(spoken_text, tone)
    with tempfile.TemporaryDirectory(prefix="sam-kk-edge-") as tmp:
        mp3_path = Path(tmp) / "kk.mp3"
        wav_path = Path(tmp) / "kk.wav"
        ran_inproc = False
        try:
            import asyncio
            import edge_tts

            err_box = [None]

            def _worker():
                try:
                    asyncio.run(
                        edge_tts.Communicate(
                            spoken_text, voice_name, rate=rate_arg, pitch=pitch_arg
                        ).save(str(mp3_path))
                    )
                except BaseException as exc:
                    err_box[0] = exc

            thread = threading.Thread(target=_worker, daemon=True)
            thread.start()
            thread.join(timeout=6.0)
            if thread.is_alive():
                raise TimeoutError("edge-tts timed out")
            if err_box[0] is not None:
                raise err_box[0]
            ran_inproc = mp3_path.is_file() and mp3_path.stat().st_size > 0
        except ImportError:
            pass
        if not ran_inproc:
            cmd = [
                sys.executable, "-m", "edge_tts",
                "--voice", voice_name,
                f"--rate={rate_arg}",
                f"--pitch={pitch_arg}",
                "--text", spoken_text,
                "--write-media", str(mp3_path),
            ]
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=8)
        subprocess.run(
            [afconvert, "-f", "WAVE", "-d", "LEI16@24000", str(mp3_path), str(wav_path)],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=8,
        )
        return _read_pcm16_24k(wav_path)


def _kazakh_say_pcm(text, *, tone="neutral"):
    say_bin = shutil.which("say") or "/usr/bin/say"
    if not os.access(say_bin, os.X_OK):
        raise VoiceUnavailable("Offline Kazakh voice 'say' unavailable.")
    voice_name = os.environ.get("SAM_KAZAKH_SAY_VOICE", "Aru").strip() or "Aru"
    say_rate = "212" if tone == "angry" else ("202" if tone in ("playful", "encouraging") else "192")
    with tempfile.TemporaryDirectory(prefix="sam-kk-say-") as tmp:
        wav_path = Path(tmp) / "kk.wav"
        subprocess.run(
            [say_bin, "-v", voice_name, "-r", say_rate, "-o", str(wav_path),
             "--data-format=LEI16@24000", "--file-format=WAVE", text],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=14,
        )
        return _read_pcm16_24k(wav_path)


def _kazakh_tts_pcm(text, *, tone="neutral", preset="nurlan"):
    """Synthesize Kazakh speech (F5 vocab lacks kk letters) via neural kk-KZ or offline macOS Aru."""
    mode = os.environ.get("SAM_KAZAKH_TTS", "auto").strip().lower()
    if mode in ("auto", "edge"):
        try:
            pcm = _kazakh_edge_tts_pcm(text, tone=tone, preset=preset)
            if pcm:
                return _shape_kazakh_delivery(pcm, 24000, tone=tone, text=text)
        except Exception:
            if mode == "edge":
                raise VoiceUnavailable("Қазақша онлайн дауыс синтезі қолжетімсіз.")
    if mode in ("auto", "say"):
        try:
            pcm = _kazakh_say_pcm(text)
            if pcm:
                return _shape_kazakh_delivery(pcm, 24000, tone=tone, text=text)
        except Exception as exc:
            raise VoiceUnavailable("Қазақша дауыс синтезі қолжетімсіз.") from exc
    raise VoiceUnavailable("Қазақша дауыс синтезі сөндірілген.")


def _render_kazakh_wav(spoken, tone="neutral", preset="nurlan"):
    cache_key = sha256(f"kk2|{preset}|{tone}|{spoken}".encode("utf-8")).hexdigest()[:32]
    cache_path = (_voice_cache_dir() / f"{cache_key}.wav") if (_disk_cache_enabled() and len(spoken) <= 420) else None
    if cache_path is not None and cache_path.is_file():
        try:
            data = cache_path.read_bytes()
            if len(data) > 44:
                return data
        except OSError:
            pass
    rules = reference_pronunciation.entries()
    segments = _split_bilingual_segments(spoken)
    has_en = any(lang == "en" for lang, _ in segments)
    can_split_en = has_en and _kokoro_enabled() and _english_backend_and_voice(preset)[0] in ("f5_en", "kokoro", "pocket") and not is_test_runner()
    if can_split_en:
        switch_gap = bytes(2 * 2400)
        pieces = []
        for lang, seg in segments:
            if lang == "en":
                f5_en_respell = _english_backend_and_voice(preset)[0] == "f5_en"
                en_spoken = reference_pronunciation.for_speech(seg, rules, english_numbers=True, f5_english_respell=f5_en_respell)
                seg_pcm = _kokoro_english_pcm(en_spoken, tone=tone, preset=preset)
            else:
                kk_spoken = reference_pronunciation.for_speech(seg, rules, language="kk")
                seg_pcm = _kazakh_tts_pcm(kk_spoken, tone=tone, preset=preset)
            if seg_pcm:
                if pieces:
                    pieces.append(switch_gap)
                pieces.append(seg_pcm)
        pcm = b"".join(pieces) if pieces else _kazakh_tts_pcm(spoken, tone=tone, preset=preset)
    else:
        pcm = _kazakh_tts_pcm(spoken, tone=tone, preset=preset)
    out = io.BytesIO()
    with wave.open(out, "wb") as dest:
        dest.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
        dest.writeframes(pcm)
    wav_bytes = out.getvalue()
    if cache_path is not None and wav_bytes:
        _write_disk_cache(cache_path, wav_bytes)
    return wav_bytes


_recent_kk_clip = lru_cache(maxsize=24)(_render_kazakh_wav)


def synthesize(text, *, tone="neutral", preset="nurlan", fast_dialogue=False, language=None):
    sample, _, _ = _sample_for(text, tone, preset)
    if preset == "video2" and not sample.is_file():
        raise VoiceUnavailable("Не найден образец второго голоса Сэма из ролика.")
    raw_clean = _normalize_raw_for_tts(text)
    kazakh = language == "kk" or _has_kazakh_text(raw_clean)
    rules = reference_pronunciation.entries()
    if kazakh:
        f5_en_respell = _kokoro_enabled() and _english_backend_and_voice(preset)[0] == "f5_en"
        spoken = _bilingual_spoken_form(text, rules, f5_english_respell=f5_en_respell, kazakh=True)
        if not spoken or not re.search(r"\w", spoken):
            raise ValueError("Для озвучки нужны слова.")
        kk_render = _recent_kk_clip if len(spoken) <= 240 else _render_kazakh_wav
        return kk_render(spoken, tone, preset)
    use_kokoro = _kokoro_enabled() and (_is_english_speech(raw_clean) or _has_bilingual_english(raw_clean))
    if use_kokoro:
        f5_en_respell = _english_backend_and_voice(preset)[0] in ("f5", "f5_en")
        defaults = _bilingual_spoken_form(text, f5_english_respell=f5_en_respell)
        spoken = _bilingual_spoken_form(text, rules, f5_english_respell=f5_en_respell) if rules else defaults
    else:
        defaults = _spoken_form(text)
        spoken = _spoken_form(text, rules) if rules else defaults
    # Packaged lines keep working when an unrelated word is edited. Dynamic
    # renders are keyed on what F5 will actually say, including any corrections.
    render = _recent_clip if len(spoken) <= 240 else _render_in_worker
    if tone == "angry" and (preset == "nurlan" and not ANGRY_REFERENCE.is_file()
                            or preset == "video2" and sample == EXTRA_REFERENCE):
        from voice_profile import change_tempo
        return change_tempo(synthesize(text, preset=preset), tone="angry")
    neutral = EXTRA_REFERENCE if preset == "video2" else REF_AUDIO
    if spoken == defaults and neutral.is_file():
        greeting = greeting_path(text, tone, preset=preset)
        if greeting.is_file():
            return greeting.read_bytes()
    if fast_dialogue and spoken == defaults and not _tony_question(spoken):
        if tone in ("neutral", "encouraging", "playful") and preset == "video2":
            return render(spoken, tone, preset, 10)
        if preset == "nurlan" and tone in ("neutral", "encouraging", "playful"):
            return render(spoken, tone, preset, 10)
        if tone == "angry":
            return render(spoken, tone, preset, 12)
    return render(spoken, tone, preset)
