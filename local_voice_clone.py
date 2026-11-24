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
import threading
import textwrap
import wave

import numpy as np
from neural_tts import clean_text_for_speech
import reference_pronunciation

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "models" / "f5_russian" / "F5TTS_v1_Base"
REF_AUDIO = ROOT / "nurlan_ref.wav"
REF_TEXT = "Мы год в Москве живём, и вот она весь этот год сидела дома с ребёнком."
ANGRY_REFERENCE = ROOT / "data" / "sam-angry-reference.wav"
# The same speaker at 64.24–69.70 seconds of the supplied recording.
ANGRY_REF_TEXT = "Ничего. Сука, ненавижу вот это «ничего», потому что это ни хрена не ничего, это всё!"
GREETINGS = ROOT / "data" / "reference-greetings"
_ALMATY_RU = re.compile(r"\bалматы\b", re.IGNORECASE)
_LOCK = threading.Lock()
_worker = None
_warmup = None


class VoiceUnavailable(RuntimeError):
    pass


def _vocoder_path():
    local = MODEL.parent / "vocos"
    cache = Path(os.environ.get("HF_HUB_CACHE") or
                 Path(os.environ.get("HF_HOME") or Path.home() / ".cache" / "huggingface") / "hub")
    snapshots = cache / "models--charactr--vocos-mel-24khz" / "snapshots"
    for path in (local, *sorted(snapshots.glob("*"))):
        if (path / "config.yaml").is_file() and (path / "pytorch_model.bin").is_file():
            return path
    raise VoiceUnavailable("Для голоса из записи нужен локальный вокодер Vocos.")


@lru_cache(maxsize=1)
def _reference_id():
    return sha256(REF_AUDIO.read_bytes()).digest()


def greeting_path(text):
    key = sha256(_reference_id() + text.strip().encode()).hexdigest()
    return GREETINGS / (key + ".wav")


@lru_cache(maxsize=2)
def _conditioning(path, device, start=0., seconds=None):
    import torch

    with wave.open(str(path), "rb") as src:
        if (src.getnchannels(), src.getsampwidth(), src.getframerate()) != (1, 2, 24000):
            raise VoiceUnavailable("Образец голоса должен быть моно WAV PCM16 с частотой 24 кГц.")
        src.setpos(round(start * 24000))
        raw = src.readframes(src.getnframes() if seconds is None else round(seconds * 24000))
    reference = torch.from_numpy(np.frombuffer(raw, "<i2").astype("float32") / 32768).unsqueeze(0)
    rms = reference.square().mean().sqrt()
    if not len(raw) or not 0 < rms:
        raise VoiceUnavailable("В образце Сэма отсутствует звук.")
    if rms < .1:
        reference = reference * .1 / rms
    return reference.to(device), rms


@lru_cache(maxsize=1)
def _load():
    checkpoint = MODEL / "model_240000_inference.safetensors"
    vocab = MODEL / "vocab.txt"
    if not all(path.is_file() for path in (checkpoint, vocab, REF_AUDIO)):
        raise VoiceUnavailable("Не найдены файлы F5 или образец голоса из MP3.")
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
        raise VoiceUnavailable("Запусти Сэма через «Открыть урок.command», чтобы использовать окружение F5.") from error

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    reference, rms = _conditioning(REF_AUDIO, device, .15, 4.32 - .15)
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
    return model, vocoder, reference, rms, mel["target_sample_rate"], mel["hop_length"]


def _prepare_worker():
    _load()  # Only retain the large objects in this process.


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
        spoken_seconds = max(spoken_seconds, .30 * len(words))
    if re.search(r"\b(?:gee pee tee|джи пи ти)\b", text, re.I):
        spoken_seconds = max(spoken_seconds, .30 * len(words) + .32)
    return spoken_seconds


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


@lru_cache(maxsize=32)
def _render_chunk(text, steps, tone="neutral"):
    model, vocoder, reference, rms, rate, hop = _load()
    import torch
    from f5_tts.model.utils import convert_char_to_pinyin

    text, steps, seed = _sampling_inputs(text, steps)
    reference_text = REF_TEXT
    if tone == "angry":
        reference, rms = _conditioning(ANGRY_REFERENCE, str(reference.device))
        reference_text = ANGRY_REF_TEXT
    ref_seconds = reference.shape[-1] / rate
    spoken_seconds = _spoken_seconds(text, ref_seconds, reference_text)
    torch.manual_seed(seed)
    # The reference is a complete transcribed mono 24 kHz clip. Run F5's
    # sampler and Vocos directly without initializing audio transcription.
    with torch.inference_mode():
        generated, _ = model.sample(cond=reference, text=convert_char_to_pinyin([reference_text + " " + text]),
                                    duration=int((ref_seconds + spoken_seconds) * rate / hop), steps=steps,
                                    cfg_strength=2., sway_sampling_coef=-1.)
        spectrogram = generated.float()[:, reference.shape[-1] // hop:, :].permute(0, 2, 1)
        waveform = vocoder.decode(spectrogram)
        if rms < .1:
            waveform = waveform * rms / .1
        audio = waveform.squeeze().cpu().numpy()
    if not len(audio) or not np.isfinite(audio).all() or np.max(np.abs(audio)) < .001:
        raise VoiceUnavailable("Локальный синтезатор вернул пустой звук.")
    return (np.clip(audio, -1, 1) * 32767).round().astype("<i2").tobytes()


def _render(text, steps=7):
    """Build packaged lesson audio using the default pronunciation."""
    return _render_spoken(_spoken_form(text), steps)


def _spoken_form(text, rules=None):
    # Whitespace cleanup is per line so consecutive list items never turn
    # into a single dictionary phrase.
    lines = (reference_pronunciation.spoken_text(clean_text_for_speech(line), rules)
             for line in text.splitlines())
    return " ".join(filter(None, lines))


def _render_spoken(cleaned, steps=7, tone="neutral"):
    if not cleaned or not re.search(r"\w", cleaned):
        raise ValueError("Для озвучки нужны слова.")
    chunks = [chunk for sentence in re.split(r"(?<=[.!?])\s+", cleaned)
              for chunk in textwrap.wrap(sentence, width=150, break_on_hyphens=False)]
    frames = [_render_chunk(chunk, steps, tone) for chunk in chunks]
    out = io.BytesIO()
    with wave.open(out, "wb") as dest:
        dest.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
        dest.writeframes(bytes(2 * 2400).join(frames))
    return out.getvalue()


def _render_in_worker(text, tone="neutral"):
    # Torch and F5 import and configure process-wide dependencies (including
    # unittest). Keep them out of the dialogue/recognition server and retain
    # the loaded weights between turns in a single inference process.
    global _worker, _warmup
    with _LOCK:
        worker = _pool()
    try:
        return worker.submit(_render_spoken, text, 7, tone).result()
    except BrokenProcessPool as error:
        with _LOCK:
            if _worker is worker:
                worker.shutdown(wait=False, cancel_futures=True)
                _worker = _warmup = None
        raise VoiceUnavailable("Синтезатор остановился. Нажми «Слушать», чтобы запустить его снова.") from error


# Replaying a short clip can bypass a worker still synthesizing another answer.
_recent_clip = lru_cache(maxsize=24)(_render_in_worker)


def synthesize(text, *, tone="neutral"):
    defaults = _spoken_form(text)
    rules = reference_pronunciation.entries()
    spoken = _spoken_form(text, rules) if rules else defaults
    # Packaged lines keep working when an unrelated word is edited. Dynamic
    # renders are keyed on what F5 will actually say, including any corrections.
    render = _recent_clip if len(spoken) <= 240 else _render_in_worker
    if tone == "angry":
        if ANGRY_REFERENCE.is_file():
            return render(spoken, "angry")
        from voice_profile import change_tempo
        return change_tempo(synthesize(text), tone="angry")
    if spoken == defaults and REF_AUDIO.is_file():
        greeting = greeting_path(text)
        if greeting.is_file():
            return greeting.read_bytes()
    return render(spoken)
