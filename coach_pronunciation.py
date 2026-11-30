"""Check the first vowel of English 'client' against audio from the local microphone."""

import re
from functools import lru_cache

import numpy as np

import english_phone_ctc
import english_phone_model
import english_spelling
import starter
import word_dictation


@lru_cache(maxsize=1)
def _phone_ids():
    return {phone: index for index, phone in enumerate(word_dictation._acoustic_model()["labels"])}


def _align(frames, phones):
    """Match ordered sounds with flexible durations, including silence at both edges."""
    ids = _phone_ids()
    labels = ["pau", *phones, "pau"]
    emissions = np.column_stack([frames[:, [ids[p] for p in group.split("/")]].max(1) for group in labels])
    # A sound must occupy at least two 10 ms frames. Silence at the edges is optional.
    emissions = np.repeat(emissions, 2, axis=1)
    count = emissions.shape[1]
    scores = np.full(count, -np.inf)
    scores[[0, 1]] = 0.
    previous = np.empty_like(emissions, dtype=bool)
    for t, row in enumerate(emissions):
        advance = np.r_[-np.inf, scores[:-1]]
        previous[t] = advance > scores
        scores = row + np.maximum(scores, advance)
    pos = count - 3 + int(np.argmax(scores[-3:]))
    total = scores[pos]
    states = np.empty(len(frames), dtype=int)
    for t in reversed(range(len(frames))):
        states[t] = pos // 2
        pos -= int(previous[t, pos])
    return total, states


_HEAD = ("k/g", "l/r")
_TAIL = ("n/m", "t/d")
_TARGETS = (
    ("has_glide", (*_HEAD, "ay", "ax/ih", *_TAIL)),
    ("has_glide", (*_HEAD, "ay", *_TAIL)),
    ("needs_glide", (*_HEAD, "iy/ih", "eh/ih", *_TAIL)),
    ("needs_glide", (*_HEAD, "iy/ih", "y", "eh/ih", *_TAIL)),
)
# Similar sounds must be able to beat both alternatives, especially when the
# recognizer has mistaken a different word for the one under discussion.
_NEIGHBOURS = (
    ("k/g", "w", "ay", "ax/ih", "t/d"),       # quiet
    ("k/g", "l", "ay", "m", "ax/ih", "t/d"), # climate
    ("k/g", "l", "ay", "m"),                 # climb
    ("k/g", "l", "ay", "m/n", "b/p"),        # a nasal with a labial release
    ("k/g", "l", "ay", "m/n"),               # no final stop
    ("k/g", "l", "iy", "n"),                 # clean
    ("jh", "ay", "ax/ih", "n", "t/d"),        # giant
)


def _measure(frames):
    outcomes = [_align(frames, phones) for _, phones in _TARGETS]
    index = max(range(len(outcomes)), key=lambda i: outcomes[i][0])
    decision, phones = _TARGETS[index]
    score, states = outcomes[index]
    if not np.isfinite(score):
        return None
    other = max(outcomes[i][0] for i, (kind, _) in enumerate(_TARGETS) if kind != decision)
    ids = _phone_ids()
    peaks = []
    for i, phone in enumerate(phones, 1):
        values = frames[states == i][:, [ids[p] for p in phone.split("/")]].max(1)
        peaks.append(float(values.max()))
    active = (states > 0) & (states <= len(phones))
    quality = float((frames.max(1).sum() - score) / active.sum())
    duration = active.sum()
    contrast = float((score - other) / duration)
    return decision, quality, contrast, peaks, duration, score


def _isolated_word(samples):
    """Place the analysis grid at the word onset, independent of button timing."""
    if len(samples) < 1800:
        return None
    samples = samples - np.median(samples)
    # Short-time energy on every sample: waiting 5 ms longer to press Stop
    # must not shift the phoneme or character model's 10/20 ms frame grid.
    power = np.convolve(samples * samples, np.ones(96) / 96, mode="same")
    level = np.partition(power, -160)[-160:].mean()
    if level < .0003 ** 2:
        return None
    active = np.flatnonzero(power >= max(.00012 ** 2, level * .04 ** 2))
    if not len(active) or not 900 <= active[-1] + 1 - active[0] <= 19200:
        return None
    # Retain 15 ms of the quiet onset/release and provide the same half-hop
    # analysis margin even if the microphone file starts precisely at the word.
    start, end = int(active[0]) - 240, int(active[-1]) + 241
    sound = samples[max(0, start):min(len(samples), end)]
    padded = np.pad(sound, (80 + max(0, -start), 80 + max(0, end - len(samples))))
    return starter.prepare_mic(padded)


def _word_window(samples, words, index):
    # A separate phoneme CTC supplies a word boundary, independent of the vowel
    # comparison. Unknown words or an implausible boundary cannot justify feedback.
    import english_word_evidence
    if len(words) > 72 or any(not english_phone_ctc.pronunciation_ids(w) for w in words):
        return None
    probabilities = english_phone_ctc.log_probabilities(english_spelling.observations(samples))
    a, b = english_word_evidence.token_bounds(words, probabilities)[index]
    if not 6 <= b - a <= 55:
        return None
    return max(0, (a - 1) * 320), min(len(samples), (b + 1) * 320)


def _supports_russian_vowels(observations):
    """Check palatalised consonants that the English phone inventory cannot model."""
    import ru_letter_beam
    import ru_letters
    import ru_open_decoder

    frames = ru_letters.log_probabilities(observations, ru_open_decoder.acoustic_model())
    # A greedy decoder can flip its first consonant after a single frame shift.
    # Compare aligned letter probabilities to the unrestricted best path, and
    # insist on evidence across the whole word before comparing its vowels.
    alignment = ru_letter_beam.alignment(frames, "клиент")
    if alignment is None:
        return False
    loss_per_letter, _, mean_peak, weakest = alignment
    if loss_per_letter >= 1.25 or mean_peak < -1.8 or weakest < -5.0:
        return False
    candidates = ("клиент", "клайент", "клайнт", "климат", "клин", "квант")
    paths = [[ru_letters.ALPHABET.index(c) for c in word] for word in candidates]
    costs = english_spelling.ctc_costs(frames, paths) * len(frames)
    return costs[0] + 3.0 < min(costs[1:])


def assess_client(wav_bytes, transcript):
    """Return 'has_glide', 'needs_glide', or None; spelling never determines the verdict."""
    if not isinstance(transcript, str):
        return None
    words = re.findall(r"[^\W_]+(?:'[^\W_]+)*", transcript.lower().replace("’", "'"))
    words = ["client" if w in {"клиент", "клайнт"} else w for w in words]
    if words.count("client") != 1 or any(not w.isascii() for w in words):
        return None
    try:
        samples = starter.read_wav(wav_bytes, max_seconds=90)
    except ValueError:
        return None
    if len(samples) > 16000 * 45:
        return None
    if len(words) == 1:
        window = _isolated_word(samples)
        if window is None:
            return None
    else:
        samples = starter.prepare_mic(samples)
        if samples is None:
            return None
        bounds = _word_window(samples, words, words.index("client"))
        if bounds is None:
            return None
        window = samples[bounds[0]:bounds[1]]
    frames = english_phone_model.scores(starter._spectrum(window))
    if len(frames) < 18:
        return None
    result = _measure(frames)
    if result is None:
        return None
    winner, miss, contrast, peaks, duration, score = result
    if not (15 <= duration <= 110 and miss < 0.95 and contrast > 0.22):
        return None
    if peaks[0] < -3.2 or min(peaks[-2:]) < -2.1:
        return None
    if winner == "needs_glide" and miss > .7:
        return None
    competing = max(_align(frames, phones)[0] for phones in _NEIGHBOURS)
    if score - competing < 2.0:
        return None
    # A separate CTC decoder must hear the nasal consonant too. Otherwise
    # 'quiet' in particular can score well against this restricted contrast.
    observations = english_spelling.observations(window)
    if winner == "has_glide" and peaks[1] < -2.1:
        return None
    if winner == "needs_glide" and not _supports_russian_vowels(observations):
        return None
    phone_read = english_phone_ctc.log_probabilities(observations).argmax(axis=1)
    if not any(english_phone_ctc.SYMBOLS[p] in phone_read for p in ("n", "m")):
        letter_read = english_spelling.log_probabilities(observations, english_spelling.model()).argmax(axis=1)
        if not any(english_spelling.SYMBOLS[c] in letter_read for c in "nm"):
            return None
    return winner
