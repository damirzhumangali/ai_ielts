"""Word identities and meaning-bearing details from the project's own speech encoder.

A transcript hypothesis supplies only a segmentation. Each segment is separately
classified against the whole training vocabulary using its audio. IELTS prompts
and earlier turns are never inputs to the classifier.
"""

import itertools
import json
import re
from functools import lru_cache
from importlib import util
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT / "experiments" / "english-spontaneous"
ENCODER = ROOT / "models" / "english_detail_encoder.npz"
HEAD = ROOT / "models" / "english_detail_words.npz"
WORD = re.compile(r"[a-z]+(?:'[a-z]+)*")
NEGATORS = {
    "not",
    "never",
    "neither",
    "nor",
    "nowhere",
    "nobody",
    "nothing",
    "none",
    "without",
    "hardly",
    "barely",
    "rarely",
}
NUMBERS = {
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
    "twenty",
    "thirty",
    "forty",
    "fifty",
    "sixty",
    "seventy",
    "eighty",
    "ninety",
    "hundred",
    "thousand",
    "million",
    "first",
    "second",
    "third",
    "fourth",
    "fifth",
    "half",
    "twice",
}
TIMES = {
    "yesterday",
    "today",
    "tomorrow",
    "morning",
    "afternoon",
    "evening",
    "night",
    "weekend",
    "weekends",
    "weekly",
    "daily",
    "monday",
    "tuesday",
    "wednesday",
    "thursday",
    "friday",
    "saturday",
    "sunday",
    "january",
    "february",
    "march",
    "april",
    "may",
    "june",
    "july",
    "august",
    "september",
    "october",
    "november",
    "december",
    "minute",
    "minutes",
    "hour",
    "hours",
    "day",
    "days",
    "week",
    "weeks",
    "month",
    "months",
    "year",
    "years",
    "before",
    "after",
    "since",
    "until",
}
PEOPLE = {
    "mother",
    "father",
    "mom",
    "mum",
    "dad",
    "sister",
    "brother",
    "parent",
    "parents",
    "daughter",
    "son",
    "wife",
    "husband",
    "child",
    "children",
    "grandmother",
    "grandfather",
    "aunt",
    "uncle",
    "cousin",
    "family",
    "friend",
    "friends",
    "teacher",
    "teachers",
    "student",
    "students",
    "manager",
    "doctor",
    "neighbour",
    "neighbor",
    "classmates",
    "colleagues",
}
FUNCTION = {
    "a",
    "an",
    "the",
    "of",
    "for",
    "at",
    "to",
    "in",
    "into",
    "on",
    "as",
    "and",
    "or",
    "but",
    "because",
    "that",
    "if",
    "than",
    "so",
    "when",
    "while",
    "i",
    "i'm",
    "i've",
    "i'd",
    "i'll",
    "you",
    "you're",
    "you've",
    "your",
    "we",
    "we're",
    "we've",
    "our",
    "they",
    "their",
    "they're",
    "them",
    "he",
    "she",
    "his",
    "her",
    "him",
    "me",
    "my",
    "us",
    "it",
    "its",
    "it's",
    "is",
    "was",
    "were",
    "am",
    "are",
    "be",
    "been",
    "being",
    "this",
    "these",
    "those",
    "there",
    "here",
    "have",
    "has",
    "had",
    "can",
    "could",
    "would",
    "should",
    "will",
    "do",
    "does",
    "did",
    "uh",
    "um",
    "er",
    "erm",
    "ah",
    "oh",
    "yeah",
    "yep",
    "okay",
    "ok",
    "right",
    "yes",
    "well",
    "just",
    "really",
    "like",
    "kind",
    "sort",
    "think",
    "know",
    "mean",
    "some",
    "something",
    "very",
    "actually",
    "basically",
    "also",
    "then",
    "thing",
    "things",
    "what",
    "which",
    "who",
    "where",
    "how",
    "why",
    "about",
    "up",
    "down",
    "with",
    "out",
    "all",
    "go",
    "going",
    "got",
    "get",
    "said",
    "say",
    "saying",
    "gonna",
    "wanna",
    "that's",
    "there's",
}


def kind(word):
    if word.endswith("n't") or word in NEGATORS or word == "no":
        return "negation"
    if word in NUMBERS:
        return "number"
    if word in TIMES:
        return "time"
    if word in PEOPLE:
        return "person"
    if word not in FUNCTION and len(word) >= 3:
        return "word"
    return ""


@lru_cache(maxsize=1)
def encoder():
    import torch

    spec = util.spec_from_file_location(
        "sam_detail_encoder_network", ARCHIVE / "net.py"
    )
    module = util.module_from_spec(spec)
    spec.loader.exec_module(module)
    config = json.loads((ARCHIVE / "tokenizer.json").read_text())
    tokenizer = module.BPE(merges=config["merges"])
    network = module.Network(len(tokenizer.labels), config["width"], config["layers"])
    with np.load(ENCODER, allow_pickle=False) as data:
        network.load_state_dict(
            {key: torch.from_numpy(data[key]) for key in network.state_dict()}
        )
        mean, scale = data["obs_mean"], data["obs_scale"]
    return network.eval(), tokenizer, mean, scale


def encode_batch(items):
    import torch

    network, _tokenizer, mean, scale = encoder()
    device = next(network.parameters()).device
    lengths = [len(item) for item in items]
    data = np.zeros((len(items), max(lengths), 70), "f")
    for i, item in enumerate(items):
        data[i, : len(item)] = (item - mean) / scale
    with torch.inference_mode():
        _, logits, _, _, frames = network(
            torch.from_numpy(data).to(device), torch.tensor(lengths, device=device)
        )
        logits = logits.cpu().numpy()
        frames = frames.cpu().numpy()
    return [(logits[i, :n], frames[i, :n]) for i, n in enumerate(lengths)]


def align(logits, words, tokenizer):
    """Best monotonic CTC path; discard examples that cannot be aligned."""
    if not words or any(not WORD.fullmatch(word) for word in words):
        return []
    parts = [tokenizer.encode_word(word) for word in words]
    tokens = np.fromiter((token for row in parts for token in row), dtype=np.int32)
    states = np.zeros(2 * len(tokens) + 1, dtype=np.int32)
    states[1::2] = tokens
    if len(tokens) + (tokens[1:] == tokens[:-1]).sum() > len(logits):
        return []
    allowed = (states[2:] != 0) & (states[2:] != states[:-2])
    score = np.full(len(states), -1e20, "f")
    score[0] = 0
    prev = np.zeros((len(logits), len(states)), np.uint8)
    emission = np.ascontiguousarray(logits[:, states])
    for t in range(len(logits)):
        value = score.copy()
        move = prev[t]
        better = score[:-1] > value[1:]
        move[1:][better] = 1
        np.maximum(value[1:], score[:-1], out=value[1:])
        better = allowed & (score[:-2] > value[2:])
        move[2:][better] = 2
        value[2:][better] = score[:-2][better]
        score = value + emission[t]
    state = len(states) - (1 if score[-1] >= score[-2] else 2)
    owner = np.repeat(np.arange(len(words)), [len(x) for x in parts])
    peaks = np.full(len(logits), -1, np.int32)
    for t in range(len(logits) - 1, -1, -1):
        if state % 2:
            peaks[t] = owner[state // 2]
        state -= int(prev[t, state])
    active = np.flatnonzero(peaks >= 0)
    left = active[np.r_[True, np.diff(peaks[active]) != 0]]
    right = active[np.r_[np.diff(peaks[active]) != 0, True]]
    if len(left) != len(words):
        return []
    # The leading and trailing silence should not dominate the word vector.
    edges = np.r_[
        max(0, left[0] - 4),
        (right[:-1] + left[1:] + 1) // 2,
        min(len(logits), right[-1] + 5),
    ]
    return list(zip(edges[:-1].tolist(), edges[1:].tolist()))


def vectors(frames, spans):
    """Pool left, middle, right acoustic contexts; append log word duration."""
    bounds = np.asarray(spans, dtype=np.int32)
    a, b = bounds.T
    d = b - a
    c = np.vstack(
        (np.zeros((1, frames.shape[1]), dtype=frames.dtype), frames.cumsum(0))
    )
    parts = []
    for i in range(3):
        left = a + d * i // 3
        right = np.maximum(left + 1, a + d * (i + 1) // 3)
        parts.append((c[right] - c[left]) / (right - left)[:, None])
    return np.column_stack([*parts, np.log1p(d)]).astype("f")


@lru_cache(maxsize=1)
def word_head():
    with np.load(HEAD, allow_pickle=False) as saved:
        vocabulary = saved["words"].tolist()
        weights = {
            k: saved[k].astype("f") for k in saved.files if k not in ("words", "counts")
        }
    return vocabulary, {w: i for i, w in enumerate(vocabulary)}, weights


def word_probabilities(features):
    _words, _, weights = word_head()
    hidden = features @ weights["0.weight"].T + weights["0.bias"]
    mean = hidden.mean(axis=1, keepdims=True)
    hidden = (hidden - mean) / np.sqrt(hidden.var(axis=1, keepdims=True) + 1e-5)
    hidden = hidden * weights["1.weight"] + weights["1.bias"]
    hidden = hidden / (1 + np.exp(-np.clip(hidden, -50, 50)))
    scores = hidden @ weights["4.weight"].T + weights["4.bias"]
    scores -= scores.max(axis=1, keepdims=True)
    scores -= np.log(np.exp(scores).sum(axis=1, keepdims=True))
    return scores


def greedy_spans(logits, tokenizer):
    """Independent word starts inferred from emitted subword boundaries."""
    labels = logits.argmax(1)
    peaks = np.flatnonzero((labels > 0) & np.r_[True, labels[1:] != labels[:-1]])
    if not len(peaks):
        return []
    begins = [0]
    for i in range(1, len(peaks)):
        if tokenizer.labels[labels[peaks[i]]].startswith("▁"):
            begins.append(i)
    boundaries = [max(0, int(peaks[0]) - 4)]
    for i in begins[1:]:
        boundaries.append((int(peaks[i - 1]) + int(peaks[i]) + 1) // 2)
    boundaries.append(min(len(logits), int(peaks[-1]) + 5))
    return list(itertools.pairwise(boundaries))


def evidence(observed, result, encoded=None, *, segmental=True):
    """Compute open-vocabulary draft and closed-vocabulary word evidence from the same audio."""
    if not HEAD.is_file() or not ENCODER.is_file() or not result.get("text"):
        return {}
    logits, memory = encoded if encoded is not None else encode_batch([observed])[0]
    tokenizer = encoder()[1]
    vocabulary, ids, _ = word_head()
    texts = list(
        dict.fromkeys(
            [
                result["text"],
                *result.get("alternatives", ()),
                *result.get("readings", ()),
                *result.get("greedy", ()),
            ]
        )
    )
    alignments = {}
    all_spans = set()
    for text in texts:
        words = text.split()
        if not 1 <= len(words) <= 160:
            continue
        spans = align(logits, words, tokenizer)
        if spans:
            alignments[text] = spans
            all_spans.update(spans)
    if segmental:
        for text, spans in segmental_paths(logits, memory, tokenizer, alignments):
            if text not in alignments:
                alignments[text] = spans
                all_spans.update(spans)
    greedy = greedy_spans(logits, tokenizer)
    all_spans.update(greedy)
    if not all_spans:
        return {}
    ordered = sorted(all_spans)
    scores = word_probabilities(vectors(memory, ordered))
    top = scores.argmax(1)
    indexes = {span: i for i, span in enumerate(ordered)}

    def segment(span):
        i = indexes[span]
        return [
            *map(int, span),
            vocabulary[top[i]],
            round(float(np.exp(scores[i, top[i]])), 4),
        ]

    rows = {}
    for text, spans in alignments.items():
        items = []
        for w, span in zip(text.split(), spans):
            p = float(np.exp(scores[indexes[span], ids[w]])) if w in ids else 0.0
            items.append([*segment(span), round(p, 4), w in ids])
        rows[text] = items
    return {"paths": rows, "free": [segment(span) for span in greedy]}


def canonical_detail(word):
    # Keep time, agent, quantity and polarity distinctions; only normalise known
    # orthographic counterparts and connected speech reductions.
    return {
        "favourite": "favorite",
        "colour": "color",
        "mum": "mom",
        "ok": "okay",
        "gonna": "going",
        "wanna": "want",
        "gotta": "got",
        "kinda": "kind",
        "sorta": "sort",
        "could've": "could",
        "should've": "should",
        "would've": "would",
    }.get(word, word)


def elapsed_similarity(left, right):
    a, b = left[:2]
    c, d = right[:2]
    return max(0, min(b, d) - max(a, c)) / max(1, max(b, d) - min(a, c))


def candidates(result):
    """Assemble only time-aligned proposals supported by independent sound classification."""
    evidence = result.get("detailEvidence") or {}
    paths = evidence.get("paths") or {}
    original = result.get("text", "")
    base = paths.get(original)
    if not base:
        return []
    original_words = original.split()
    extra = [
        (item, w)
        for text, items in paths.items()
        for w, item in zip(text.split(), items)
    ]
    rows = []
    for index, (word, loc) in enumerate(zip(original_words, base)):
        choices = {}

        def add(w, p, origin, overlap, choices=choices, word=word):
            if not kind(w) or canonical_detail(w) == canonical_detail(word):
                return
            slot = choices.setdefault(w, [0.0, 0.0, 0.0, 0, 0])
            slot[0] = max(slot[0], p if origin == "base" else 0.0)
            slot[1] = max(slot[1], p * overlap if origin == "free" else 0.0)
            slot[2] = max(slot[2], p * overlap if origin == "path" else 0.0)
            if origin == "read":
                slot[3] += 1
            if origin == "path":
                slot[4] += 1

        add(loc[2], loc[3], "base", 1)
        for target in evidence["free"]:
            overlap = elapsed_similarity(loc, target)
            if overlap >= 0.42:
                add(target[2], target[3], "free", overlap)
        for target, w in extra:
            overlap = elapsed_similarity(loc, target)
            if overlap < 0.55:
                continue
            add(target[2], target[3], "path", overlap)
            add(w, 0, "read", overlap)
        for w, properties in choices.items():
            base_p, free_p, path_p, transcriptions, bounds = properties
            max_prob = max(base_p, free_p, path_p)
            if not max_prob:
                continue
            rows.append(
                {
                    "index": index,
                    "original": word,
                    "word": w,
                    "base": base_p,
                    "free": free_p,
                    "path": path_p,
                    "readings": transcriptions,
                    "bounds": bounds,
                    "originalProb": loc[4],
                    "start": loc[0],
                    "end": loc[1],
                    "score": max_prob,
                }
            )
    return rows


def correct(result, minimum=0.65, ratio=3.0, readers=0, free=0.0):
    """Return conservative acoustic substitutions without altering any first-pass decision."""
    original = result.get("text", "")
    words = original.split()
    edits = []
    seen = set()
    for row in sorted(candidates(result), key=lambda r: r["score"], reverse=True):
        i, probability = row["index"], row["score"]
        orig_word = row["original"]
        cand_word = row["word"]
        # Polarity / negation protection: require higher evidence ratio for negations
        req_ratio = ratio * 1.3 if (kind(orig_word) == "negation" or kind(cand_word) == "negation") else ratio
        if (
            i in seen
            or probability < minimum
            or probability < req_ratio * max(0.01, row["originalProb"])
        ):
            continue
        if row["readings"] < readers or row["free"] < free:
            continue
        words[i] = row["word"]
        seen.add(i)
        edits.append(row)
    return " ".join(words), edits


SELECTION = ROOT / "models" / "english_detail_selection.npz"


@lru_cache(maxsize=1)
def selection():
    with np.load(SELECTION, allow_pickle=False) as data:
        rank = data["rank"]
        threshold = float(data["threshold"])
        correction = data["correction"].tolist()
        gate = data["gate"] if "gate" in data else None
        center = data["center"] if "center" in data else None
        scale = data["scale"] if "scale" in data else None
        auto = float(data["auto"]) if "auto" in data else 0.55
        return rank, threshold, correction, gate, center, scale, auto


def best_path(result, rank, threshold):
    paths = result["detailEvidence"].get("paths", {})
    original = result.get("text", "")
    if original not in paths:
        return original
    scores = {
        s: float(path_features(result, s, items) @ rank) for s, items in paths.items()
    }
    highest = max(scores, key=scores.get)
    return highest if scores[highest] - scores[original] >= threshold else original


def refine(observed, result):
    """Choose the complete editable draft, preserving the existing full-answer decision."""
    if "detailEvidence" not in result:
        return result
    raw = {key: value for key, value in result.items() if key != "detailEvidence"}
    if not result["detailEvidence"] or raw.get("firstPass") or not SELECTION.exists():
        return raw
    ret = selection()
    rank, threshold, correction = ret[0], ret[1], ret[2]
    gate = ret[3] if len(ret) > 3 else None
    center = ret[4] if len(ret) > 4 else None
    scale = ret[5] if len(ret) > 5 else None
    auto = ret[6] if len(ret) > 6 else 0.55

    selected = best_path(result, rank, threshold)
    revised, _edits = correct({**result, "text": selected}, *correction)

    paths = result["detailEvidence"].get("paths", {})
    items = paths.get(selected)
    is_faithful = False
    prob = 0.0
    if items and gate is not None and center is not None and scale is not None:
        import english_answer_support

        feat = path_features(result, selected, items)
        norm_f = (feat - center) / np.maximum(0.001, scale)
        prob = 1.0 / (1.0 + np.exp(-np.clip(float(norm_f @ gate), -20, 20)))
        # A familiar vocabulary and a high average word score say little about
        # a misheard event. Require the unassisted and language-guided decodes
        # to independently support this whole reading before reacting to it.
        words = english_answer_support.tokens(revised)
        is_faithful = (revised == selected and prob >= auto and bool(words)
                       and all(any(english_answer_support.tokens(s) == words for s in result.get(key, ()))
                               for key in ("greedy", "readings")))

    if is_faithful:
        raw.pop("uncertainWords", None)
        raw.update(text=revised, firstPass=True, confirm=False, confidence=round(float(prob), 3))
    elif revised != raw.get("text"):
        # Word positions changed; calculate uncertainty for the current display.
        import english_answer_support

        raw.pop("uncertainWords", None)
        raw.update(text=revised, firstPass=False, confirm=True, confidence=0.0)
        raw = english_answer_support.readings_support(raw, len(observed))
    return raw


def path_features(result, text, items):
    """Evidence for every word position, including identities that change the claim."""
    words = text.split()
    base = result["text"].split()
    choice = result.get("alternatives") or []
    opts = result.get("readings") or []
    known = np.array([i[5] for i in items], bool)
    posterior = np.array([i[4] for i in items])
    match = np.array([w == i[2] for w, i in zip(words, items)], bool)
    pmax = np.array([i[3] for i in items])
    content = np.array([bool(kind(w)) for w in words])
    critical = np.array(
        [kind(w) in {"number", "negation", "person", "time"} for w in words]
    )
    free = result["detailEvidence"]["free"]
    mask = []
    for w, item in zip(words, items):
        mask.append(
            max([elapsed_similarity(item, x) * x[3] for x in free if x[2] == w] or [0])
        )

    def avg(array, subset):
        return np.mean(array[subset]) if subset.any() else 0.0

    lp = np.log(np.maximum(0.001, posterior))
    odds = lp - np.log(np.maximum(0.001, pmax))
    free_support = np.asarray(mask)
    return np.asarray(
        [
            text == result["text"],
            (len(choice) - choice.index(text)) / max(1, len(choice))
            if text in choice
            else 0,
            opts.count(text) / max(1, len(opts)),
            text in (result.get("greedy") or []),
            len(words) / max(1, len(base)),
            abs(len(base) - len(words)) / max(1, len(base)),
            len(words) / 50,
            items[-1][1] / (25 * len(words)),
            known.mean(),
            match.mean(),
            posterior.mean(),
            lp.mean(),
            odds.mean(),
            np.quantile(lp, 0.2),
            np.quantile(odds, 0.2),
            (posterior >= 0.3).mean(),
            free_support.mean(),
            avg(match, content),
            avg(lp, content),
            avg(odds, content),
            avg(free_support, content),
            avg(match, critical),
            avg(lp, critical),
            content.mean(),
            critical.mean(),
        ],
        "f",
    )


@lru_cache(maxsize=1)
def local_language():
    lexfile = ROOT / "models" / "english_detail_pairs.npz"
    if not lexfile.is_file():
        return {}
    with np.load(lexfile, allow_pickle=False) as saved:
        return dict(zip(saved["pairs"].tolist(), saved["bonus"].astype("f").tolist()))


@lru_cache(maxsize=1)
def longer_context():
    path = ROOT / "models" / "english_detail_context.npz"
    if not path.is_file():
        return {}, {}
    with np.load(path, allow_pickle=False) as saved:
        return (
            dict(zip(saved["pairs"].tolist(), saved["pairBonus"].astype("f").tolist())),
            dict(
                zip(
                    saved["triples"].tolist(), saved["tripleBonus"].astype("f").tolist()
                )
            ),
        )


def segmental_paths(logits, memory, tokenizer, paths):
    """Independent word decoder over time: propose boundaries, classify spans, score CTC + word pairs."""
    vocab, _ids, _ = word_head()
    free = greedy_spans(logits, tokenizer)
    if not free:
        return []
    # Restrict the lattice to plausible word edges agreed on by acoustic readings.
    from collections import Counter
    from heapq import nlargest

    hits = Counter()
    for spans in paths.values():
        hits.update(a for a, _ in spans[1:])
    hits.update({a: max(1, len(paths)) for a, _ in free[1:]})
    left, right = free[0][0], free[-1][1]
    if right - left <= 2:
        return []
    edges = [left, right]
    for frame, _ in hits.most_common():
        if left < frame < right and all(abs(frame - e) >= 3 for e in edges):
            edges.append(frame)
    # Keep deletion recovery possible where all sentence decoders merged a run.
    edges.sort()
    edges = sorted(
        {
            *edges,
            *(
                int(k)
                for a, b in itertools.pairwise(edges)
                if b - a >= 18
                for k in np.linspace(a, b, max(2, round((b - a) / 7) + 1))[1:-1]
            ),
        }
    )
    links = [
        (i, j)
        for i, a in enumerate(edges)
        for j in range(i + 1, min(len(edges), i + 13))
        if edges[j] - a <= 52 or j == i + 1
    ]
    spans = [(edges[i], edges[j]) for i, j in links]
    prior = local_language()
    pair_hint, triple_hint = longer_context()
    features = vectors(memory, spans)
    options = []
    values = []
    if not len(features):
        return []
    # Batches bound transient memory for long turns.
    for offset in range(0, len(features), 128):
        probs = word_probabilities(features[offset : offset + 128])
        shortlist = np.argpartition(probs, -5, axis=1)[:, -5:]
        options.extend(shortlist.tolist())
        values.extend(np.take_along_axis(probs, shortlist, axis=1).tolist())
    n = len(links)
    # Evaluate wordpiece evidence for each proposed word against the actual span.
    maximum = max(
        len(tokenizer.encode_word(vocab[idx])) for opt in options for idx in opt
    )
    states = np.zeros((n, 5, 2 * maximum + 1), dtype="i")
    sizes = np.zeros((n, 5), dtype="i")
    for i, opt in enumerate(options):
        for j, idx in enumerate(opt):
            seq = tokenizer.encode_word(vocab[idx])
            states[i, j, 1 : 2 * len(seq) : 2] = seq
            sizes[i, j] = 2 * len(seq)
    log = logits - logits.max(1, keepdims=True)
    probs = np.full(states.shape, -1e5, "f")
    probs[:, :, 0] = 0
    allowed = (states[:, :, 2:] != 0) & (states[:, :, 2:] != states[:, :, :-2])
    start, end = np.asarray(spans).T
    for offset in range(max(end - start)):
        pos = np.minimum(start + offset, len(logits) - 1)
        value = probs.copy()
        np.maximum(value[:, :, 1:], probs[:, :, :-1], out=value[:, :, 1:])
        np.maximum(
            value[:, :, 2:],
            np.where(allowed, probs[:, :, :-2], -1e5),
            out=value[:, :, 2:],
        )
        value += log[pos[:, None, None], states]
        probs = np.where((start + offset < end)[:, None, None], value, probs)
    at = np.arange(n)[:, None]
    label = np.arange(5)[None, :]
    ctc = np.maximum(probs[at, label, sizes], probs[at, label, sizes - 1])
    options = np.asarray(options)
    values = np.asarray(values)
    results = []
    outgoing = [[] for edge in edges]
    for k, (i, j) in enumerate(links):
        outgoing[i].append((j, k))
    for acoust, lm, insertion, context_weight in [
        (0.32, 0.38, 0.55, 0.0),
        (0.6, 0.55, 0.1, 0.0),
        (0.35, 0.18, 0.42, 0.68),
        (0.57, 0.25, 0.1, 0.45),
    ]:
        score = ctc * acoust + values + insertion
        # Each history retains its best prefix. The language model is a local,
        # supervised word-pair adjustment that cannot propose unheard words.
        beams = [{} for edge in edges]
        beams[0][-1] = (0.0, ())
        for i in range(len(edges) - 1):
            if not beams[i]:
                continue
            best = nlargest(7, beams[i].items(), key=lambda t: t[1][0])
            for j, k in outgoing[i]:
                for option, am in zip(options[k], score[k]):
                    idx = int(option)
                    scored = []
                    for last, (previous_score, history) in best:
                        pair = (last + 1) * len(vocab) + idx
                        bonus = lm * prior.get(pair, 0.0)
                        if context_weight:
                            earlier = history[-2][2] if len(history) >= 2 else -1
                            triple = (
                                (earlier + 1) * (len(vocab) + 1) + last + 1
                            ) * len(vocab) + idx
                            bonus += context_weight * (
                                pair_hint.get(pair, 0.0) + triple_hint.get(triple, 0.0)
                            )
                        scored.append((previous_score + bonus, history))
                    total, history = max(scored)
                    total += am
                    if total > beams[j].get(idx, (-1e15, ()))[0]:
                        beams[j][idx] = (total, (*history, (i, j, idx)))
        if beams[-1]:
            _, path = max(beams[-1].values())
            text = " ".join(vocab[idx] for _, _, idx in path)
            results.append((text, [(edges[i], edges[j]) for i, j, _ in path]))
    return results
