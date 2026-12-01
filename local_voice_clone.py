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
import struct
import threading
import textwrap
from typing import NamedTuple
import wave

import numpy as np
from neural_tts import clean_text_for_speech
import reference_pronunciation

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "models" / "f5_russian" / "F5TTS_v1_Base"
MODEL_V4 = ROOT / "models" / "f5_russian" / "F5TTS_v1_Base_v4_winter" / "model_212000.safetensors"
RUACCENT_DIR = ROOT / "models" / "ruaccent"
VIDEO_VOICE = ROOT / "data" / "sam-video-voice"
EXTRA_REFERENCE = ROOT / "data" / "sam-extra-voice" / "neutral.wav"
_EXPRESSIVE_TAIL_START = 3.04
_EXPRESSIVE_TAIL_TEXT = "Представляешь ебанутых неудачников, которые разносят череп по всей ванной?"
_EMPHATIC_TAIL_START = 3.04
_EMPHATIC_TAIL_TEXT = "Ты хоть на секунду включи мозги и подумай!"
_NEUTRAL_TRIM_START = 4.20
_NEUTRAL_TRIM_SECONDS = None
_NEUTRAL_TRIM_TEXT = "Я рядом и помогу, чем смогу."
_using_video = (VIDEO_VOICE / "neutral.wav").is_file()
REF_AUDIO = VIDEO_VOICE / "neutral.wav" if _using_video else ROOT / "nurlan_ref.wav"
REF_TEXT = "Мы год в Москве живём, и вот она весь этот год сидела дома с ребёнком."
ANGRY_REFERENCE = VIDEO_VOICE / "angry.wav" if _using_video else ROOT / "data" / "sam-angry-reference.wav"
EMPHATIC_REFERENCE = VIDEO_VOICE / "angry-emphasis.wav"
# The first complete thought ends before the speaker raises his voice to a shout.
ANGRY_REF_SECONDS = 2.58
ANGRY_REF_TEXT = "Ничего. Сука, ненавижу вот это «ничего»."
GREETINGS = ROOT / "data" / "reference-greetings"
TONY_QUESTION = "А ты никогда не подумал насчёт… Ну, ты понял."
_ALMATY_RU = re.compile(r"\bалматы\b", re.IGNORECASE)
_SENTENCE_BREAK = re.compile(r"(?<=[.!?…])\s+|(?<=[.!?…][\"'’”»)])\s+")
_SHORT_FOLLOWUP = re.compile(r"(?:[^\W\d_]+(?:['’-][^\W\d_]+)*\s+)?[^\W\d_]+(?:['’-][^\W\d_]+)*[.!?…]+[\"'’”»)]*")
_LOCK = threading.Lock()
_worker = None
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
    if preset == "video2":
        sample = _extra_sample(tone)
        reference = b"sam-video2-v9\0" + sample.name.encode() + b"\0" + _reference_id(sample) + b"\0" + tone.encode() + b"\0"
        if tone == "neutral" and _tony_question(text):
            reference += b"acted-question-v1\0"
            text = TONY_QUESTION
        return GREETINGS / (sha256(reference + text.strip().encode()).hexdigest() + ".wav")
    reference = _reference_id(REF_AUDIO)
    if tone in ("encouraging", "playful"):
        reference += f"\0lively-{tone}-v10".encode()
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


@lru_cache(maxsize=6)
def _conditioning(path, device, start=0., seconds=None, clean=False):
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


@lru_cache(maxsize=256)
def _accent_ru(text):
    if not text or "+" in text or not re.search(r"[а-яё]", text, re.I):
        return text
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
        if _using_video:
            _conditioning(REF_AUDIO, device, _NEUTRAL_TRIM_START, _NEUTRAL_TRIM_SECONDS)
        try:
            _render_chunk("Привет.", 10, "neutral", "nurlan")
        except Exception:
            pass


def _pool():
    # The caller holds _LOCK while selecting or installing a worker.
    global _worker
    if _worker is None:
        _worker = ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn"))
    return _worker


def prepare():
    """Load F5 while the user reads the prompt or speaks their first turn."""
    global _warmup
    with _LOCK:
        if _warmup is None or (_warmup.done() and _warmup.exception() is not None):
            _warmup = _pool().submit(_prepare_worker)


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
        spoken_seconds = max(spoken_seconds, .34 * len(words) + .22)
    if re.search(r"\b(?:gee pee tee|джи пи ти)\b", text, re.I):
        spoken_seconds = max(spoken_seconds, .34 * len(words) + .36)
    return spoken_seconds


def _render_timing(text, ref_seconds, reference_text, tone):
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
    else:
        seconds = max(seconds, seconds * 1.03 + .22 + .11 * commas + .20 * sentence_breaks)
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
    if (preset == "nurlan" and tone != "angry" and sample == REF_AUDIO
            and REF_AUDIO.parent == VIDEO_VOICE and _using_video):
        with wave.open(str(sample), "rb") as probe:
            if probe.getnframes() > round((_NEUTRAL_TRIM_START + .8) * probe.getframerate()):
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
    reference, ref_samples, rms = _conditioning(sample, device, start, seconds, clean=clean_ref)
    if reference_text is None:
        reference_text = _reference_text(sample)
    reading = _acted_reading(text, tone) if preset == "nurlan" else None
    timing_text, steps, seed = _sampling_inputs(reading.timing_text if reading else text, steps)
    ref_seconds = ref_samples / rate
    # data/sam-extra-voice/neutral.wav contains a long internal pause; pass active
    # speech duration to _render_timing while keeping full ref_seconds for buffer slicing.
    pacing_seconds = min(ref_seconds, 2.75) if preset == "video2" and tone in ("neutral", "encouraging") else ref_seconds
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
        steps = max(steps, 12 if tone in ("angry", "playful") else 11)
        if not _ALMATY_RU.search(timing_text):
            seed = {"angry": 777, "playful": 505, "encouraging": 313, "neutral": 202}.get(tone, seed)
    cfg_strength = {"angry": 2.35, "playful": 2.15, "encouraging": 2.05}.get(tone, 2.)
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
        audio = _shape_delivery(audio, rate, tone)
        if tone == "angry":
            audio = _tighten_angry_cadence(audio, rate)
        audio = _trim_chunk_silence(audio, rate)
    return (np.clip(audio, -1, 1) * 32767).round().astype("<i2").tobytes()


_TONE_EQ = {
    "angry": (.82, .18, .00, .00, .064, 9500.),
    "playful": (.84, .16, .00, .00, .064, 9500.),
    "encouraging": (.86, .14, .00, .00, .064, 9600.),
    "neutral": (.86, .14, .00, .00, .064, 9600.),
}


def _apply_live_prosody(pcm, rate, tone):
    """Keep F5's natural Vocos pitch contour untouched instead of warping formants."""
    return pcm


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
            if start == 0 or end == n_frames or (end - start) <= 14:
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


def _shape_delivery(audio, rate, tone="neutral"):
    """Remove sub-85Hz rumble, apply clean high smoothing, steady AGC leveling, and pause gating."""
    pcm = np.nan_to_num(np.asarray(audio, dtype=np.float32), nan=0., posinf=1., neginf=-1.)
    if not len(pcm) or len(pcm) < max(1, rate // 10):
        return pcm

    pcm = _apply_live_prosody(pcm, rate, tone)
    raw_mix, hi_mix, _, _, target_rms, hi_cut = _TONE_EQ.get(tone, _TONE_EQ["neutral"])

    if rate > 12000 and len(pcm) > 48:
        from scipy.signal import butter, sosfiltfilt

        clean_hp = sosfiltfilt(butter(2, 85., btype="high", fs=rate, output="sos"), pcm)
        hi_b = sosfiltfilt(butter(2, min(hi_cut, rate * .45), btype="low", fs=rate, output="sos"), clean_hp)
        shaped = (raw_mix * clean_hp + hi_mix * hi_b).astype(np.float32)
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
            raw_ratio = np.clip(clause_ref / np.maximum(clause_ref * .28, slow_env), .65, 2.25)
            agc_gain = (1. - speech_active) + speech_active * (raw_ratio ** .70)
            shaped = shaped * agc_gain.astype(np.float32)

    active_samples = shaped[active_mask] if np.any(active_mask) else shaped
    active_rms = float(np.sqrt(np.mean(active_samples * active_samples))) if len(active_samples) else 0.
    if active_rms > 1e-4:
        max_gain = 2.2 if tone == "angry" else 2.1
        shaped = shaped * min(max_gain, max(.25, target_rms / active_rms))

    if ref_env > 1e-4:
        gate_low = max(1e-4, ref_env * .05)
        gate_high = max(gate_low * 2.2, ref_env * .16)
        gate = np.clip((env - gate_low) / (gate_high - gate_low), 0., 1.)
        floor = .26 if tone == "angry" else .38
        shaped = shaped * (floor + (1. - floor) * gate).astype(np.float32)

    peak = float(np.max(np.abs(shaped))) if len(shaped) else 0.
    if peak > .90:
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
    thresh = max(.0006, ref * .016)
    active = np.flatnonzero(env > thresh)
    if not len(active):
        return pcm
    start = max(0, int(active[0]) - round(rate * .045))
    end = min(len(pcm), int(active[-1]) + 1 + round(rate * .095))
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
    return _render_spoken(_spoken_form(text), steps, tone, preset)


_STRETCHED_EXCLAMATION = re.compile(r"(?<![^\W\d_])([аоэ])\1{2,}(?![^\W\d_])", re.I)


def _stretch_exclamations(text):
    """Expand raw repeated exclamation vowels (e.g. 'Ааааа') into hyphenated F5 syllables ('А-а-а-а')."""
    return _STRETCHED_EXCLAMATION.sub(lambda m: f"{m[1]}-{m[1].lower()}-{m[1].lower()}-{m[1].lower()}", text)


def _spoken_form(text, rules=None):
    # Whitespace cleanup is per line so consecutive list items never turn
    # into a single dictionary phrase.
    lines = (reference_pronunciation.for_speech(_stretch_exclamations(clean_text_for_speech(line)), rules)
             for line in text.splitlines())
    return " ".join(filter(None, lines))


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
        if (len(prev) + 1 + len(chunk) <= 135
                and not prev_expressive
                and not echo_split
                and _acted_reading(prev, tone) is None
                and _acted_reading(chunk, tone) is None
                and _angry_reference_for(prev) == _angry_reference_for(chunk)):
            merged[-1] = prev + " " + chunk
        else:
            merged.append(chunk)
    return merged


def _render_spoken(cleaned, steps=10, tone="neutral", preset="nurlan"):
    if not cleaned or not re.search(r"\w", cleaned):
        raise ValueError("Для озвучки нужны слова.")
    pause = None
    if preset == "video2" and tone == "neutral" and _tony_question(cleaned):
        pcm, pause = _tony_phrasing()
    else:
        frames = [_render_chunk(chunk, steps, tone, preset) for chunk in _coalesced_chunks(cleaned, tone, preset)]
        gap = bytes(2 * 840) if tone == "angry" else bytes(2 * 3120)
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


def _render_in_worker(text, tone="neutral", preset="nurlan", steps=10):
    # Torch and F5 import and configure process-wide dependencies (including
    # unittest). Keep them out of the dialogue/recognition server and retain
    # the loaded weights between turns in a single inference process.
    global _worker, _warmup
    with _LOCK:
        worker = _pool()
    try:
        return worker.submit(_render_spoken, text, steps, tone, preset).result()
    except BrokenProcessPool as error:
        with _LOCK:
            if _worker is worker:
                worker.shutdown(wait=False, cancel_futures=True)
                _worker = _warmup = None
        raise VoiceUnavailable("Синтезатор остановился. Нажми «Слушать», чтобы запустить его снова.") from error


# Replaying a short clip can bypass a worker still synthesizing another answer.
_recent_clip = lru_cache(maxsize=24)(_render_in_worker)


def synthesize(text, *, tone="neutral", preset="nurlan", fast_dialogue=False):
    sample, _, _ = _sample_for(text, tone, preset)
    if preset == "video2" and not sample.is_file():
        raise VoiceUnavailable("Не найден образец второго голоса Сэма из ролика.")
    defaults = _spoken_form(text)
    rules = reference_pronunciation.entries()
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
