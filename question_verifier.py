"""Compare a free transcript with competing questions using acoustic evidence."""
from functools import lru_cache
from collections import defaultdict
import gzip
from pathlib import Path
import re

import numpy as np

import multispeaker_acoustic
import starter
import word_dictation
import pronunciation

MODEL = Path(__file__).resolve().parent / "models/question_index.npz"
FLOOR = np.float32(-1e7)


def wording(text):
    return tuple(re.findall(r"[a-z]+(?:'[a-z]+)*", text.lower().replace("’", "'")))


@lru_cache(maxsize=1)
def _index():
    with np.load(MODEL) as data:
        parent, phone = data["parent"], data["phone"]
        terminal, phrase = data["terminal"], data["text_id"]
        texts = data["texts"].tobytes().decode().splitlines()
        labels = data["labels"].tolist()
    # Group contiguous children of each node for sparse, frame-by-frame search.
    edges = np.argsort(parent[1:], kind="stable").astype("i4") + 1
    offsets = np.empty(len(parent) + 1, dtype="i4")
    offsets[0] = 0
    np.cumsum(np.bincount(parent[1:], minlength=len(parent)), out=offsets[1:])
    order = np.argsort(terminal, kind="stable")
    return parent, phone, edges, offsets, terminal[order], phrase[order], texts, labels


def _active_frames(sound, model, warp=1.):
    frames = word_dictation.acoustic_scores(sound, model, warp)
    return _speech_frames(frames, model["labels"].tolist().index("pau"))


def _speech_frames(frames, silence):
    speech = np.flatnonzero(frames.argmax(axis=1) != silence)
    if len(speech) < 12:
        return frames[:0]
    return frames[max(0, speech[0]-2):speech[-1]+3]


def _children(nodes, offsets, edges):
    starts = offsets[nodes]
    counts = offsets[nodes+1] - starts
    end = np.cumsum(counts)
    slots = np.repeat(starts - (end - counts), counts) + np.arange(end[-1], dtype="i4")
    return edges[slots]


def candidates(frames, *, beam=1500, limit=12):
    """Token-passing search with two emitting states per phone and shared prefixes."""
    parent, phone, edges, offsets, terminal, phrase, texts, labels = _index()
    if len(frames) < 2:
        return []
    silence = labels.index("pau")
    active = edges[:offsets[1]]
    first = np.full(len(phone), FLOOR, dtype="f")
    second = np.full_like(first, FLOOR)
    first[active] = frames[0, phone[active]]
    for frame in frames[1:]:
        children = _children(active, offsets, edges)
        nodes = np.union1d(active, children)
        emission = frame[phone[nodes]]
        stay = np.maximum(emission, frame[silence] - .22)
        left = np.maximum(first[nodes]+stay, second[parent[nodes]]+emission)
        right = np.maximum(second[nodes]+stay, first[nodes]+emission)
        first[active] = FLOOR
        second[active] = FLOOR
        best = np.maximum(left, right)
        keep = np.flatnonzero(best > FLOOR / 2)
        if len(keep) > beam:
            keep = keep[np.argpartition(best[keep], -beam)[-beam:]]
        active = nodes[keep]
        first[active], second[active] = left[keep], right[keep]
    scores = second[terminal]
    keep = np.flatnonzero(scores > FLOOR / 2)
    ranked = {}
    for i in keep[np.argsort(scores[keep])[::-1]]:
        text = texts[phrase[i]]
        if text not in ranked:
            ranked[text] = float(frames.max(1).mean() - scores[i]/len(frames))
            if len(ranked) == limit:
                break
    return list(ranked.items())


@lru_cache(maxsize=1)
def _pronunciations():
    variants = defaultdict(list)
    with gzip.open(pronunciation.DICTIONARY, "rt", encoding="ascii") as rows:
        for row in rows:
            key, _, sounds = row.partition(" ")
            if "(" not in key:
                continue
            word = key.partition("(")[0]
            phones = tuple("ax" if p == "AH0" else p.rstrip("012").lower()
                           for p in sounds.partition("#")[0].split())
            if phones not in variants[word]:
                variants[word].append(phones)
    for word, reduced in {"you":"y ax", "your":"y er", "to":"t ax", "for":"f er", "are":"er",
                          "can":"k ax n", "do":"d ax", "would":"w ax d", "of":"ax v", "and":"ax n",
                          "what":"w ax t", "is":"ax z", "did":"d ih d"}.items():
        variants[word].append(tuple(reduced.split()))
    return variants


@lru_cache(maxsize=8192)
def _word_forms(word):
    primary = pronunciation.pronunciation(word) if word in pronunciation._dictionary() else starter.phones(word)
    return tuple(dict.fromkeys([tuple(primary), *_pronunciations().get(word, ())]))


def alignment_costs(frames, texts, labels):
    """Score competing transcriptions with independent pronunciation choices per word."""
    phone_id = {p: i for i, p in enumerate(labels)}
    emit, prev, join, other = [phone_id["pau"]], [0], [], []
    ends = []
    for text in texts:
        previous = [0]
        for word in wording(text):
            terminals = []
            for form in _word_forms(word):
                begin = len(emit)
                for p in form:
                    emit.extend([phone_id[p]]*2)
                prev.extend(range(begin-1, len(emit)-1))
                prev[begin] = previous[0]
                join.extend([begin] * (len(previous)-1))
                other.extend(previous[1:])
                terminals.append(len(emit)-1)
            previous = terminals
        ends.append(previous)
    emit, prev, join, other = (np.asarray(x, dtype="i4") for x in (emit, prev, join, other))
    scores = np.full(len(emit), FLOOR, dtype="f")
    scores[0] = 0.
    silence = phone_id["pau"]
    for frame in frames:
        advanced = scores[prev]
        np.maximum.at(advanced, join, scores[other])
        acoustic = frame[emit]
        scores = np.maximum(advanced + acoustic, scores + np.maximum(acoustic, frame[silence]-.22))
        scores[0] = FLOOR
    return np.array([frames.max(1).mean() - scores[ids].max()/len(frames) for ids in ends])


def _contrast_words(words):
    # Small changes of subject, tense or polarity can turn a good-sounding
    # transcript into an entirely different question.
    pairs = (("you","i"), ("my","your"), ("he","she"), ("we","they"), ("is","was"),
             ("are","were"), ("can","can't"), ("do","did"), ("do","don't"),
             ("does","doesn't"), ("did","didn't"), ("will","won't"))
    for pos, word in enumerate(words):
        for a, b in pairs:
            if word in (a, b):
                yield (*words[:pos], b if word == a else a, *words[pos+1:])


@lru_cache(maxsize=2)
def _word_ids(words_model):
    return {w: i for i, w in enumerate(word_dictation._graph()[0])}


def _prior(words, language, ids):
    # Unknown words may be legitimate. The open decoder's vocabulary is only
    # used to compare equally plausible acoustic readings.
    path = [ids.get(w, -1) for w in words]
    if -1 in path:
        return 8. * len(path)
    return -sum(float(language.next_score(path[:i], w)) for i, w in enumerate([*path, 0]))


def _crossovers(readings):
    # Combine the beginning and the end of independent word paths at a shared
    # word. This can recover a question not present in any text collection.
    alternatives = set()
    for left in readings:
        for right in readings:
            if left == right:
                continue
            for i, word in enumerate(left):
                for j in range(max(0, i-2), min(len(right)-1, i+3)):
                    if word == right[j]:
                        joined = left[:i+1] + right[j+1:]
                        if 2 < len(joined) <= 35 and word_dictation.asks_question(joined):
                            alternatives.add(joined)
    return alternatives


def _multispeaker_confirmation(sound, chosen, readings, forms, primary_length, main_model):
    """Confirm an existing question with a separately trained spectral model."""
    if len(chosen) < 3 or chosen not in readings[:2]:
        return False
    spectrum = starter._spectrum(sound)
    spectral = multispeaker_acoustic.scores(spectrum)
    labels = main_model["labels"].tolist()
    silence = labels.index("pau")
    independent = _speech_frames(spectral, silence)
    if not len(independent) or tuple(word_dictation._search(independent)) != chosen:
        return False
    primary = word_dictation._acoustic_frames(spectrum, main_model)
    combined = _speech_frames(.25 * primary + .75 * spectral, silence)
    if not len(combined) or tuple(word_dictation._search(combined)) != chosen:
        return False
    ranked = candidates(independent)
    if not ranked or not any(wording(text) == chosen and cost <= ranked[0][1] + .05
                             for text, cost in ranked[:2]):
        return False

    # Preserve subject, tense and polarity even when the competing sentence
    # sounds similar and the language model usually prefers the proposed text.
    alternatives = {wording(text) for text in forms}
    alternatives.update(wording(text) for text, _ in [*ranked, *candidates(combined)])
    alternatives.update(variant for line in tuple(alternatives) for variant in _contrast_words(line))
    others = sorted(alternatives - {chosen})
    if not others:
        return False
    keys = [chosen, *others]
    costs = alignment_costs(independent, [" ".join(line) for line in keys], labels)
    language = word_dictation._graph()[1]
    ids = _word_ids(language)
    costs += 3. * np.array([_prior(line, language, ids) for line in keys]) / primary_length
    return bool(np.min(costs[1:]) - costs[0] >= .06)


def review(sound, original, evidence):
    text = original.get("text", "")
    if not text.endswith("?") or len(wording(text)) < 2:
        return original
    main_model = word_dictation._acoustic_model()
    primary = evidence.get("frames")
    if primary is None:
        primary = _active_frames(sound, main_model)
    if not 16 <= len(primary) <= 650:
        return original
    secondary = _active_frames(sound, word_dictation._confirmation_model())
    if not len(secondary):
        return original
    forward, forward_cost = evidence.get("forward") or word_dictation._search(primary, with_cost=True)
    second, second_cost = word_dictation._search(secondary, with_cost=True)
    if "reverse" in evidence:
        reverse, reverse_cost = evidence["reverse"]
    else:
        backward, reverse_cost = word_dictation._search(primary[::-1], with_cost=True, reverse=True)
        reverse = backward[::-1]
    readings = [tuple(line) for line in (forward, second, reverse)]
    original_words = wording(text)
    texts = {original_words: text}
    for words in readings:
        if 2 <= len(words) <= 45:
            texts.setdefault(words, word_dictation._display(words))
    phrase_lists = [candidates(frames) for frames in (primary, secondary)]
    for alternatives in phrase_lists:
        for candidate, _ in alternatives:
            texts.setdefault(wording(candidate), candidate)
    crossovers = _crossovers(readings)
    for joined in sorted(crossovers):
        texts.setdefault(joined, word_dictation._display(joined))
    proposed = list(texts)
    for words in {original_words, *readings}:
        if 2 <= len(words) <= 45:
            for neighbor in _contrast_words(words):
                texts.setdefault(neighbor, " ".join(neighbor) + "?")
    forms = list(texts.values())
    labels = main_model["labels"].tolist()
    acoustic = alignment_costs(primary, forms, labels)
    alternate = alignment_costs(secondary, forms, labels)
    language = word_dictation._graph()[1]
    ids = _word_ids(language)
    prior = np.array([_prior(words, language, ids) for words in texts]) / len(primary)
    score = .65 * acoustic + .35 * alternate + 3.0 * prior
    keys = list(texts)
    ranking = sorted(range(len(proposed)), key=lambda i: score[i])
    leader = keys[ranking[0]]
    spoken = [wording(items[0][0]) if items else () for items in phrase_lists]
    chosen = original_words
    if leader != original_words:
        i = ranking[0]
        separation = score[ranking[1]]-score[i] if len(ranking) > 1 else 0.
        independent = readings.count(leader) >= 2 or (leader in readings and spoken.count(leader) == 2)
        clear_acoustics = (separation >= .12 and max(acoustic[i], alternate[i]) <= .85
                           and (spoken.count(leader) == 2 or leader in crossovers))
        if (word_dictation.asks_question(leader) and
                (independent or clear_acoustics)
                and acoustic[0]-acoustic[i] > .12 and alternate[0]-alternate[i] > .12):
            chosen = leader
    if spoken[0] and spoken[0] == spoken[1] and spoken[0] in readings:
        # Both acoustic models independently found this complete question, and
        # open dictation also proposed it. Settle a near-tie against a single
        # competing word path, keeping the spoken check when still ambiguous.
        consensus = spoken[0]
        n = keys.index(consensus)
        if (readings.count(original_words) <= 1 and max(acoustic[n], alternate[n]) <= 1.
                and score[n] <= score[keys.index(chosen)] + .14):
            chosen = consensus
    i = keys.index(chosen)
    result = original if chosen == original_words else {
        "text": texts[chosen], "source": "dictation", "confidence": original.get("confidence", 0.), "confirm": True}
    if not word_dictation.asks_question(chosen):
        return result
    # Direct send requires open-vocabulary agreement; a sentence's presence
    # in the text corpus is never sufficient to skip the spoken read-back.
    votes = readings.count(chosen)
    open_costs = [cost for words, cost in zip(readings, (forward_cost, second_cost, reverse_cost)) if words == chosen]
    competing = np.delete(score, i)
    margin = float(competing.min() - score[i]) if len(competing) else 0.
    directional = readings[0] == readings[2] == chosen and max(forward_cost, reverse_cost) <= .60
    if (len(chosen) >= 3 and votes >= 2 and margin >= .075 and
            ((directional and max(acoustic[i], alternate[i]) <= .84) or
             (max(open_costs) <= .77 and max(acoustic[i], alternate[i]) <= .75 and
              (votes == 3 or spoken.count(chosen) == 2)))):
        return {**result, "firstPass": True, "confirm": False}
    if _multispeaker_confirmation(sound, chosen, readings, forms, len(primary), main_model):
        return {**result, "firstPass": True, "confirm": False}
    if not result.get("confirm") and result.get("confidence", 0.) >= .94 and votes == 0:
        return {**result, "confirm": True}
    return result
