"""Open-vocabulary English CTC search with direct word units and phonemes."""

import math
from functools import lru_cache
from pathlib import Path
from itertools import groupby
from difflib import SequenceMatcher
from itertools import combinations
import numpy as np
import english_phone_ctc as phone
import english_spelling as spelling
import english_spoken_readback as spoken
import word_dictation


def layernorm(y, w, b):
    y = y - y.mean(-1, keepdims=True)
    return y / np.sqrt((y * y).mean(-1, keepdims=True) + 1e-5) * w + b


def recurrent(x, w, suffix):
    # PyTorch packs the reset, update and candidate parameters in that order.
    prefix = "rnn."
    z = x @ w[prefix + "weight_ih_l0" + suffix].T + w[prefix + "bias_ih_l0" + suffix]
    hh = w[prefix + "weight_hh_l0" + suffix].T
    bias = w[prefix + "bias_hh_l0" + suffix]
    h = np.zeros(hh.shape[0], dtype="f")
    out = np.zeros((len(x), len(h)), dtype="f")
    for i, row in enumerate(z):
        a, b, c = np.split(row, 3)
        d, e, f = np.split(h @ hh + bias, 3)
        reset = 1 / (1 + np.exp(-np.clip(a + d, -40, 40)))
        update = 1 / (1 + np.exp(-np.clip(b + e, -40, 40)))
        h = update * h + (1 - update) * np.tanh(c + reset * f)
        out[i] = h
    return out


def log_probabilities(observed, w):
    """Dilated convolutions followed by local/global attention and optional bidirectional GRU."""
    x = (observed - w["mean"]) / w["scale"]
    x = np.maximum(0, x @ w["input.weight"].T + w["input.bias"])
    for i, d in enumerate(spelling.DILATIONS):
        p = np.pad(x, ((d, d), (0, 0)))
        y = (
            np.column_stack((p[: len(x)], x, p[2 * d :])) @ w[f"blocks.{i}.weight"].T
            + w[f"blocks.{i}.bias"]
        )
        x = x + 0.6 * np.maximum(
            0, layernorm(y, w[f"norms.{i}.weight"], w[f"norms.{i}.bias"])
        )
    q, k, v = (
        (x @ w["qkv.weight"].T + w["qkv.bias"])
        .reshape(len(x), 3, 4, 20)
        .transpose(1, 2, 0, 3)
    )
    dist = np.abs(np.arange(len(x), dtype="f")[:, None] - np.arange(len(x), dtype="f"))
    scores = (
        q @ k.transpose(0, 2, 1) / np.sqrt(np.float32(20))
        - np.asarray([0.12, 0.05, 0.025, 0.008], dtype="f")[:, None, None] * dist
    )
    att = np.exp(scores - scores.max(-1, keepdims=True))
    y = (att / att.sum(-1, keepdims=True) @ v).transpose(1, 0, 2).reshape(len(x), 80)
    x = x + 0.4 * (
        layernorm(y, w["cnorm.weight"], w["cnorm.bias"]) @ w["context.weight"].T
        + w["context.bias"]
    )
    if "bridge.weight" in w:
        h = np.column_stack(
            (recurrent(x, w, ""), recurrent(x[::-1], w, "_reverse")[::-1])
        )
        x = x + 0.5 * (h @ w["bridge.weight"].T + w["bridge.bias"])
    y = x @ w["head.weight"].T + w["head.bias"]
    y -= y.max(-1, keepdims=True)
    return y - np.log(np.exp(y).sum(-1, keepdims=True))


class Lexicon(phone.Lexicon):
    def __init__(self, grammar, vocab):
        super().__init__(grammar)
        words = {w: i for i, w in enumerate(self.words)}
        for j, word in enumerate(vocab, len(phone.LABELS)):
            i = words.get(word)
            if i is not None:
                self.children[0][j] = len(self.children)
                self.children.append({})
                self.ends.append([i])
                self.last.append(j)
                self.pot.append(math.log(self.gram.unigram[i]))


def load(path, grammar=phone.GRAMMAR):
    with np.load(path, allow_pickle=False) as d:
        vocab = d["vocab"].tolist()
        w = {k: d[k].astype("f") for k in d.files if k != "vocab"}
    return w, vocab, Lexicon(grammar, vocab)


def encoded(text, ids):
    seq = []
    for w in text.split():
        labels = [ids[w]] if w in ids else phone.pronunciation_ids(w)
        if not labels:
            return []
        if seq:
            seq.append(1)
        seq.extend(labels)
    return seq


def edit(a, b):
    row = list(range(len(b) + 1))
    for i, elem in enumerate(a, 1):
        r = [i]
        for j, col in enumerate(b, 1):
            r.append(min(r[-1] + 1, row[j] + 1, row[j - 1] + (elem != col)))
        row = r
    return row[-1]


def shared_paths(options):
    generated = {}
    for left, right in combinations(options[:5], 2):
        a = left.split()
        b = right.split()
        if len(a) < 3 or len(b) < 3:
            continue
        common = SequenceMatcher(None, a, b, autojunk=False).get_matching_blocks()
        for i, j, k in common:
            if not k or abs((i + k) / len(a) - (j + k) / len(b)) > 0.28:
                continue
            for seq in (a[: i + k] + b[j + k :], b[: j + k] + a[i + k :]):
                candidate = " ".join(seq)
                if candidate not in options and 2 <= len(seq) <= 40:
                    generated.setdefault(candidate, None)
    return list(generated)[:12]


FILLER = frozenset(("um", "uh", "er", "erm"))


def normalized(text):
    words = [w for w in text.split() if w not in FILLER]
    return tuple(words) if words else tuple(text.split())


def similarity(a, b):
    return 1 - edit(a, b) / max(1, len(a), len(b))


def readings(observed, word_model, phone_model, lex, vocab, current=""):
    mixed = log_probabilities(observed, word_model)
    adapted = log_probabilities(observed, phone_model)
    original = spelling.log_probabilities(observed, spoken.models()[0])
    chars = spelling.log_probabilities(observed, spelling.model())
    fused = 0.60 * adapted + 0.40 * original
    phone_top = phone.decode(
        fused, phone.lexicon(phone.GRAMMAR), width=54, alpha=0.70, bonus=1.55
    )
    word_top = phone.decode(mixed, lex, width=40, alpha=0.58, bonus=1.30)
    paths = list(
        dict.fromkeys(
            s for options in (phone_top[:7], word_top[:7]) for s, _ in options
        )
    )
    original_top = phone.decode(
        original, phone.lexicon(phone.GRAMMAR), width=35, alpha=1.03, bonus=2.0
    )
    third = [s for s, _ in original_top[:4]]
    current = spelling.normalize(current)
    current_opts = [current] if current and phone.encode(current) else []
    bases = list(
        dict.fromkeys(
            current_opts + paths[:2] + [s for s, _ in word_top[:2]] + third[:1]
        )
    )
    paths = list(dict.fromkeys(paths + third + current_opts + shared_paths(bases)))
    if not paths:
        return [], np.empty((0, 19)), {}
    n = len(observed)
    ids = {w: i for i, w in enumerate(vocab, len(phone.LABELS))}
    paths = [s for s in paths if phone.encode(s)]
    if not paths:
        return [], np.empty((0, 19)), {}
    p = phone.sequence_costs(fused, paths)
    c = spelling.sequence_costs(chars, paths)
    j = spelling.ctc_costs(mixed, [encoded(t, ids) for t in paths])
    a = phone.sequence_costs(adapted, paths)
    fusions = [dict(phone_top), dict(word_top)]
    cast = [
        {} if not d else {t: (s - max(d.values())) / n for t, s in d.items()}
        for d in fusions
    ]
    best = [options[0][0] if options else "" for options in (phone_top, word_top)]
    raw_seq = [k for k, g in groupby(np.argmax(fused, axis=1)) if k]
    charseq = [k for k, g in groupby(np.argmax(chars, axis=1)) if k]
    mixed_raw = [k for k, g in groupby(np.argmax(mixed, axis=1)) if k]
    feature = []
    for idx, t in enumerate(paths):
        words = t.split()
        pp = phone.encode(t)
        wm = encoded(t, ids)
        row = [
            -p[idx],
            -j[idx],
            -c[idx],
            -a[idx],
            cast[0].get(t, -0.32),
            cast[1].get(t, -0.32),
            similarity(pp, raw_seq),
            similarity(wm, mixed_raw),
            similarity([spelling.SYMBOLS[v] for v in t], charseq),
            *[similarity(words, b.split()) for b in best],
            len(words) / n * 10,
            len(pp) / n,
            1.0 * (t == best[0]),
            1.0 * (t == best[1]),
            similarity(words, current.split()),
            1.0 * (t == current),
            similarity(words, third[0].split()) if third else 0,
            1.0 * bool(third and t == third[0]),
        ]
        feature.append(row)
    return (
        paths,
        np.array(feature),
        dict(length=n, mean=fused.max(1).mean(), word=mixed.max(1).mean()),
    )


MODEL = Path(__file__).resolve().parent / "models/english_conversational_units.npz"
PHONES = MODEL.with_name("english_conversational_gru.npz")
POLICY = MODEL.with_name("english_conversational_decision.npz")


@lru_cache(maxsize=1)
def models():
    word_model, vocab, lex = load(MODEL)
    with np.load(PHONES, allow_pickle=False) as archive:
        phone_model = {k: archive[k].astype("f") for k in archive.files if k != "vocab"}
    with np.load(POLICY, allow_pickle=False) as archive:
        policy = dict(archive)
    return word_model, phone_model, lex, vocab, policy


def equivalent(text):
    # Conventional spelling and filled pauses do not change the claim in a complete reading.
    return normalized(" ".join("ok" if w == "okay" else w for w in text.split()))


def decision_features(paths, features, meta, current, rank):
    scores = features @ rank
    best = int(scores.argmax())
    text = paths[best]
    previous = paths.index(current) if current in paths else None
    rivals = [i for i, t in enumerate(paths) if equivalent(t) != equivalent(text)]
    margin = scores[best] - scores[rivals].max() if rivals else 0.0
    n = meta["length"]
    chosen = features[best]
    values = np.r_[
        chosen[:3],
        chosen[4:11],
        np.log1p(len(text.split())),
        len(text) / n,
        margin,
        chosen[13:19],
        meta["mean"],
        meta["word"],
        np.sqrt(n) / 10,
        chosen[:4] - features[:, :4].max(0),
        (chosen - features[previous])[:3] if previous is not None else [0.0, 0.0, 0.0],
    ]
    return values, best, previous


@lru_cache(maxsize=1)
def earlier_model():
    with np.load(
        PHONES.with_name("english_conversational_initial.npz"), allow_pickle=False
    ) as archive:
        return {k: v.astype("f") for k, v in archive.items() if k != "vocab"}


def earlier_agreement(observed, word_model, lexicon, vocab, current, policy):
    # An earlier locally trained acoustic checkpoint has a different advantage on clear read speech.
    paths, features, meta = readings(
        observed, word_model, earlier_model(), lexicon, vocab, current
    )
    if current not in paths or not np.isfinite(features).all():
        return 0.0
    vector, chosen, index = decision_features(
        paths, features, meta, current, policy["early_rank"]
    )
    if chosen != index or sum(features[chosen, [13, 14, 18]]) != 3:
        return 0.0
    x = np.r_[(vector - policy["early_center"]) / policy["early_scale"], 1.0]
    return float(1 / (1 + np.exp(-np.clip(x @ policy["early_gate"], -40.0, 40.0))))


def review(sound, result, *, observed=None, return_draft=False):
    """Verify a whole answer. Fast callers can request one explicitly tentative reading."""
    if (
        result.get("firstPass")
        or result.get("reason") == "silence"
        or result.get("partialExcerpt")
        or result.get("source") == "personal"
        or (
            result.get("text")
            and not result.get("confirm")
            and result.get("confidence", 0) >= 0.94
        )
        or not 8000 <= len(sound) <= 16 * 16000
    ):
        return result
    if not MODEL.is_file() or not PHONES.is_file() or not POLICY.is_file():
        return result
    current = spelling.normalize(result.get("text", ""))
    word, phonemes, lexicon, vocab, policy = models()
    observed = spelling.observations(sound) if observed is None else observed
    paths, features, meta = readings(observed, word, phonemes, lexicon, vocab, current)
    usable = np.isfinite(features).all(axis=1)
    paths = [text for i, text in enumerate(paths) if usable[i]]
    if not paths:
        return result
    features = features[usable]
    x, index, previous = decision_features(
        paths, features, meta, current, policy["rank"]
    )
    x = np.r_[(x - policy["center"]) / policy["scale"], 1.0]
    probability = 1 / (1 + np.exp(-np.clip(x @ policy["gate"], -40.0, 40.0)))
    text = paths[index]
    words = text.split()
    if word_dictation.asks_question(words):
        return result
    # A lone hesitation cannot stand for a learner's IELTS answer.
    if len(words) == 1 and words[0] in {
        "uh",
        "um",
        "er",
        "erm",
        "hmm",
        "mhm",
        "like",
        "a",
        "an",
        "and",
        "i",
        "the",
        "it",
        "so",
        "eh",
        "e",
        "o",
    }:
        return result
    # Complete agreement of all three open word searches and the previous reading is
    # required to use the lower threshold. Confirm this case using the earlier checkpoint too.
    matched = (
        previous == index
        and len(words) >= 2
        and sum(features[index, [13, 14, 18]]) == 3
    )
    if matched and 0.18 <= probability < policy["threshold"]:
        early = earlier_agreement(observed, word, lexicon, vocab, current, policy)
        if early >= policy["agreement"]:
            probability = max(probability, early)
            accepted = True
        else:
            accepted = False
    else:
        accepted = probability >= policy["threshold"]
    if accepted:
        return {
            "text": word_dictation._display(words),
            "source": "english-conversational-ctc",
            "confidence": round(float(probability), 3),
            "firstPass": True,
            "confirm": False,
        }
    improves_readback = (
        previous is not None
        and index != previous
        and len(words) >= 3
        and not result.get("excerpt")
        and not result.get("text", "").endswith("?")
        and x @ policy["readback"] >= np.log(3.0)
    )
    if improves_readback or (return_draft and not current and len(words) >= 2):
        return {
            "text": word_dictation._display(words),
            "source": "english-conversational-readback",
            "confidence": round(float(probability), 3),
            "firstPass": False,
            "confirm": True,
        }
    return result
