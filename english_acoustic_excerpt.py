"""Estimate whether a short, substantive English quotation is supported by Sam's acoustic readers."""

from collections import defaultdict
from difflib import SequenceMatcher
from functools import lru_cache
from pathlib import Path
import re

import numpy as np

import pronunciation
from english_answer_support import FILL, NEGATION, WEAK
from english_spoken_readback import DEICTIC, UNFINISHED

MODEL = Path(__file__).with_name("models") / "english_acoustic_excerpt.npz"
WEAK_WORDS = WEAK | set("had has got get yes no mean said really right little bit much more sorry hello thank thanks saying gonna wanna was isn't doesn't could've would've there's kind sorta sort nice fine always sometimes maybe though anyway exactly sure certain let's didn't they my your ours their her his because i'm i've isn't okay well also same still then back again today lot next use make talking like pretty gonna should yeah can".split())
TRAILING = DEICTIC | UNFINISHED | FILL | {"just", "very", "quite", "like", "some", "their", "than", "also", "too", "really"}
NUMBER = set("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty thirty forty fifty hundred thousand first second third".split())


def words(text):
    return tuple(re.findall(r"[a-z]+(?:'[a-z]+)*|[0-9]+", text.lower().replace("’", "'")))


def negative(word):
    return word in NEGATION or word in {"cannot", "none", "nowhere", "barely"} or word.endswith("n't")


@lru_cache(maxsize=16384)
def sound_units(word):
    known = pronunciation._dictionary().get(word)
    if known:
        return tuple(re.sub("[0-9]", "", phone).lower() for phone in known.split())
    return tuple(re.findall(r"th|sh|ch|ng|ph|[a-z]", word))


def coverage(target_words, observed):
    target = tuple(unit for word in target_words for unit in word)
    matched = np.zeros(len(target), dtype=bool)
    for i, _, size in SequenceMatcher(None, target, observed, autojunk=False).get_matching_blocks():
        matched[i:i + size] = True
    cursor = 0
    word_scores = []
    for w in target_words:
        word_scores.append(float(np.mean(matched[cursor:cursor + len(w)])) if w else 0.)
        cursor += len(w)
    return [min(word_scores), np.mean(word_scores), word_scores[0], word_scores[-1]]


def unsafe_spans(texts):
    """Keep context when a read places negation before, inside or across a quotation."""
    blocked = set()
    for sequence in set(texts):
        for i, word in enumerate(sequence):
            if not negative(word):
                continue
            without = sequence[:i] + sequence[i + 1:]
            for j in range(max(0, i - 7), min(len(without) - 2, i + 5)):
                for end in range(max(j + 3, i + 1), min(j + 8, len(without)) + 1):
                    blocked.add(without[j:end])
    return blocked


def candidates(raw):
    opts, greedy = raw.get("readings", ()), raw.get("greedy", ())
    if len(opts) != 8 or len(greedy) != 2:
        return [], np.empty((0, 0))
    alternatives = list(raw.get("alternatives", ()))[:8]
    readings = [raw.get("text", ""), *opts, *greedy, *alternatives]
    texts = [words(t) for t in readings]
    if any(len(t) > 150 for t in texts):
        return [], np.empty((0, 0))
    masks = defaultdict(int)
    unsafe = unsafe_spans(texts)
    for j, sequence in enumerate(texts):
        for k in range(len(sequence)):
            for n in range(1, min(9, len(sequence) - k) + 1):
                masks[sequence[k:k + n]] |= 1 << j

    phrases, features = [], []
    before, after = defaultdict(int), defaultdict(int)
    for seq, bitmask in masks.items():
        if len(seq) >= 4:
            count = ((bitmask >> 1) & 255).bit_count()
            before[seq[1:]] = max(before[seq[1:]], count)
            after[seq[:-1]] = max(after[seq[:-1]], count)
    unique_lengths = [len(s) for s in texts[1:11]]
    total = max(1, np.mean(unique_lengths))
    greedy_texts = ["".join(s).replace("'", "") for s in texts[9:11]]
    greedy_phones = [tuple(unit for w in s for unit in sound_units(w)) for s in texts[9:11]]
    for phrase, mask in masks.items():
        length = len(phrase)
        if not 3 <= length <= 8 or phrase in unsafe:
            continue
        if phrase[0] in FILL or phrase[-1] in TRAILING or len(set(phrase)) != length:
            continue
        informative = [w for w in phrase if len(w) >= 3 and w not in WEAK_WORDS and w not in NUMBER]
        if not informative or any(negative(w) or w.isdigit() or w in NUMBER for w in phrase):
            continue
        # N-best paths from the same reader are correlated. Require agreement from
        # two decoder outputs, including at least one of the eight primary readers.
        reader_mask = (mask >> 1) & 255
        alternatives_count = (mask >> 11).bit_count()
        if not reader_mask or (mask & 2047).bit_count() < 2:
            continue
        if not any(mask & (1 << i) for i in [1, 2, 3, 6, 7, 8]):
            continue
        if not all(w in pronunciation._dictionary() or w in pronunciation.LOCAL_NAMES for w in phrase):
            continue
        bits = [int(bool(mask & (1 << i))) for i in range(11)]
        acoustic_count = sum(bits[1:9])
        prefix = (masks[phrase[:-1]] >> 1) & 255
        suffix = (masks[phrase[1:]] >> 1) & 255
        pairs = [((masks[pair] >> 1) & 255).bit_count() / 8 for pair in zip(phrase, phrase[1:])]
        single = [((masks[(w,)] >> 1) & 255).bit_count() / 8 for w in phrase]
        content = [((masks[(w,)] >> 1) & 255).bit_count() / 8 for w in informative]
        chars = "".join(phrase).replace("'", "")
        partial = [
            SequenceMatcher(None, chars, g, autojunk=False).find_longest_match().size / len(chars)
            for g in greedy_texts
        ]
        sounds = [sound_units(w) for w in phrase]
        phone_scores = [v for g in greedy_phones for v in coverage(sounds, g)]
        grapheme_scores = [
            v for g in greedy_texts for v in coverage([list(w.replace("'", "")) for w in phrase], tuple(g))
        ]
        phrases.append(phrase)
        features.append([
            *bits, acoustic_count / 8, alternatives_count / max(len(alternatives), 1),
            max(bits[1:4]), max(bits[4:7]), max(bits[7:9]), sum(bits[9:11]) / 2,
            length / 8, min(1., length / total), len(informative) / length,
            min(single), np.mean(single), min(content), np.mean(content),
            min(pairs), np.mean(pairs), prefix.bit_count() / 8, suffix.bit_count() / 8,
            np.log1p(total), max(map(len, informative)) / 12, *partial,
            min(partial), np.std(unique_lengths) / total, len(set(phrase)) / length,
            *phone_scores, *grapheme_scores, before[phrase] / 8, after[phrase] / 8,
            float(raw.get("confidence", 0.)), float(raw.get("firstPass", False)), 
            float(bool(texts[0]) and len(texts[0]) == length),
        ])
    return phrases, np.asarray(features, dtype="float32")


@lru_cache(maxsize=1)
def _model():
    with np.load(MODEL, allow_pickle=False) as archive:
        return dict(archive)


def scores(x, model):
    linear = (x - model["center"]) / model["scale"] @ model["weights"] + model["bias"]
    forest = model["forest"]
    total = np.zeros(len(x))
    rows = np.arange(len(x))
    for tree in forest:
        indices = np.zeros(len(x), dtype=int)
        for _ in range(4):
            nodes = tree[indices]
            split = nodes[:, 0].astype(int)
            chosen = np.where(x[rows, split] <= nodes[:, 1], nodes[:, 2], nodes[:, 3])
            indices = np.where(split < 0, indices, chosen).astype(int)
        total += tree[indices, 4]
    probability = np.clip(total / len(forest), .001, .999)
    return .4 * linear + .6 * np.log(probability / (1 - probability))


def excerpt(raw):
    """Return a lower-case contiguous quotation or None. This never signals full understanding."""
    if not MODEL.is_file():
        return None
    phrases, x = candidates(raw)
    if not phrases:
        return None
    params = _model()
    logits = scores(x, params)
    index = int(np.argmax(logits))
    if logits[index] < params["threshold"]:
        return None
    return " ".join(phrases[index])
