"""Locate individual English words using a locally trained acoustic segment classifier."""

from functools import lru_cache
from itertools import groupby
from pathlib import Path

import numpy as np

import english_phone_ctc as phones
import english_spelling as spelling
import english_spoken_readback as spoken

MODEL = Path(__file__).resolve().parent / "models/english_word_segments.npz"
POLICY = MODEL.with_name("english_word_spotting.npz")
BINS = 12
COMMON = (
    spoken.DEICTIC
    | spoken.FILLERS
    | spoken.UNFINISHED
    | spoken.GENERAL
    | set(
        "also gonna will more most many some someone something themselves actually basically probably maybe really quite rather very much just over under after before again always only still never ever little lots stuff those these them your yours their theirs ours mine his hers same seem seems than even every other else both each does definitely certainly exactly should could might must dont didnt thats theyre there okay yeah right gotta having doing getting anything nothing everything sometimes usually yes okay sure sort kind people things first good great really nice bad better best lot back make made take took goes gets give like liked know want wanted dont dont already somewhere anyone everyone around another anyway mean means somewhere".split()
    )
)


@lru_cache(maxsize=1)
def model():
    with np.load(MODEL, allow_pickle=False) as archive:
        return {
            key: (value.tolist() if key == "words" else value.astype("f"))
            for key, value in archive.items()
        }


def pool(frames, bounds):
    """Integrate within equal-duration bins without dropping very short sounds."""
    start, end = np.asarray(bounds).T
    at = np.clip(
        start[:, None] + (end - start)[:, None] * (np.arange(BINS + 1) / BINS),
        0,
        len(frames),
    )
    whole = at.astype(int)
    sums = np.vstack((np.zeros((1, frames.shape[1]), "f"), np.cumsum(frames, axis=0)))
    sampled = (
        sums[whole]
        + (at - whole).astype("f")[..., None]
        * frames[np.minimum(whole, len(frames) - 1)]
    )
    return np.diff(sampled, axis=1) / np.maximum(
        0.01, np.diff(at, axis=1)[..., None]
    ).astype("f")


def windows(n):
    lengths = (7, 10, 13, 16, 20, 24, 29, 35, 42, 50, 60, 73)
    return np.array(
        [(a, a + d) for d in lengths for a in range(0, n - d + 1, 3)] + [(0, n)],
        dtype=int,
    )


def edit(left, right):
    previous = list(range(len(right) + 1))
    for i, char in enumerate(left, 1):
        current = [i]
        for j, other in enumerate(right, 1):
            current.append(
                min(previous[j] + 1, current[-1] + 1, previous[j - 1] + (char != other))
            )
        previous = current
    return previous[-1]


def similarity(a, b):
    return 1 - edit(a, b) / max(1, len(a), len(b))


def candidates(observed):
    """Propose words across many boundaries. Independent CTC spellings verify each candidate."""
    net = model()
    adapted = spelling.log_probabilities(observed, spoken.models()[0])
    char = spelling.log_probabilities(observed, spelling.model())
    frames = np.column_stack(
        (observed, np.exp(0.45 * adapted), np.exp(0.45 * char))
    ).astype("f")
    bounds = windows(len(frames))
    p = pool(frames, bounds)
    x = ((p - net["mean"]) / net["scale"]).reshape(len(bounds), -1)
    lens = bounds[:, 1] - bounds[:, 0]
    x = np.column_stack((x, np.log(lens / 14).astype("f")))
    h = np.maximum(0, x @ net["first"] + net["bias"]) @ net["second"] + net["out_bias"]
    h /= np.maximum(0.00001, np.linalg.norm(h, axis=1, keepdims=True))
    tops, margins, peaks = [], [], []
    for i in range(0, len(h), 160):
        values = (20 * h[i : i + 160]) @ net["prototypes"]
        ids = values.argmax(1)
        best = values[np.arange(len(ids)), ids].copy()
        values[np.arange(len(ids)), ids] = -100
        tops.extend(ids)
        peaks.extend(best)
        margins.extend(best - values.max(1))
    tops = np.array(tops)
    peaks = np.array(peaks)
    margins = np.array(margins)
    # The window ranking here is independent of the topic of the current lesson.
    result = []
    charids = char.argmax(1)
    phoneids = adapted.argmax(1)
    for idx in np.unique(tops):
        word = net["words"][idx]
        if len(word) < 3 or not word[0].isalpha() or word in COMMON:
            continue
        positions = np.flatnonzero(tops == idx)
        pos = positions[np.argmax(peaks[positions] + 0.55 * margins[positions])]
        a, b = bounds[pos]
        length = b - a
        if len(positions) < 2 or peaks[pos] < 5.5:
            continue
        close = positions[
            (bounds[positions, 0] < a + 0.45 * length)
            & (bounds[positions, 1] > b - 0.45 * length)
        ]
        phone_seq = phones.pronunciation_ids(word)
        if not phone_seq:
            continue
        psim, csim = 0.0, 0.0
        for ext in (0, 2):
            l, r = max(0, a - ext), min(len(frames), b + ext)
            read_phone = [k for k, _ in groupby(phoneids[l:r]) if k > 1]
            read_char = "".join(
                spelling.ALPHABET[k] for k, _ in groupby(charids[l:r]) if k > 1
            )
            psim = max(psim, similarity(phone_seq, read_phone))
            csim = max(csim, similarity(word, read_char))
        v = [
            peaks[pos],
            margins[pos],
            np.log1p(len(close)),
            peaks[close].mean(),
            psim,
            csim,
            np.log1p(length),
            len(word),
            len(phone_seq),
            np.log1p(len(bounds)),
            len(close) / max(1, len(positions)),
        ]
        result.append((word, [float(x) for x in v], int(a), int(b)))
    return result


UNSPECIFIC = set(
    """not one i'm it's we're they're she's he's that's all some see more say day man two get use lot
fun way new since thank thanks type part such same too yet few last next twice three four than take can
can't cannot don't didn't wasn't seven five six eight nine ten time times still""".split()
)


def describes_topic(word):
    return (
        3 <= len(word) <= 40
        and word.isascii()
        and word.isalpha()
        and word not in COMMON
        and word not in UNSPECIFIC
    )


@lru_cache(maxsize=1)
def policy():
    with np.load(POLICY, allow_pickle=False) as data:
        return dict(data)


def grounded_word(observed):
    options = [row for row in candidates(observed) if describes_topic(row[0])]
    if not options:
        return None
    decoders = (
        spelling.log_probabilities(observed, spoken.models()[0]),
        phones.log_probabilities(observed),
    )
    readings = [
        [
            text.split()
            for text, _ in phones.decode(
                frames, phones.lexicon(phones.GRAMMAR), width=26, alpha=0.66, bonus=1.35
            )[:4]
        ]
        for frames in decoders
    ]
    calibrated = policy()
    best_word, best_score = None, 2.2
    for word, v, _, _ in options:
        support = [
            sum(word in text for text in group) / max(1, len(group))
            for group in readings
        ]
        if not all(support):
            continue
        top = [bool(group and word in group[0]) for group in readings]
        features = np.asarray([*v, *top, *support, min(support), max(support)])
        score = float(
            ((features - calibrated["mean"]) / calibrated["scale"])
            @ calibrated["weight"]
            + calibrated["bias"]
        )
        if score > best_score:
            best_word, best_score = word, score
    return best_word
