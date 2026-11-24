"""Open-word English candidate generation and calibrated whole-answer decisions."""

from pathlib import Path
from functools import lru_cache
from collections import Counter
from difflib import SequenceMatcher
import math
import numpy as np
import statement_recognition as st, question_verifier as q, english_spelling as sp, word_dictation as w


def apply(path, edit):
    a, b, rep = edit
    return path[:a] + rep + path[b:]


def segments(path, other):
    edits = set()
    for tag, a, b, c, d in SequenceMatcher(
        None, path, other, autojunk=False
    ).get_opcodes():
        if tag == "equal" or max(b - a, d - c) > 7:
            continue
        edits.add((a, b, other[c:d]))
        if b - a == d - c and d - c > 1:
            edits.update((a + i, a + i + 1, (other[c + i],)) for i in range(d - c))
    return edits


def acoustic(paths, frames, letters):
    labels = w._acoustic_model()["labels"].tolist()
    forms = [" ".join(path) for path in paths]
    phon = np.column_stack(
        [q.alignment_costs(mat, forms, labels) for mat in frames]
    ).clip(0.0, 6.0)
    spell = sp.sequence_costs(letters, forms).clip(0.0, 5.0)
    return np.column_stack((phon, spell))


@lru_cache(maxsize=120000)
def prior(path):
    grams = st._languages()
    return [q._prior(path, lang, ids) for lang, ids in grams]


def expand(orig, voters, frames, letters):
    # Collect edits bounded by unchanged observed words, including insertions and omissions.
    votes = Counter(voters)
    positions = Counter()
    for choice, n in votes.items():
        for seg in segments(orig, choice):
            positions[seg] += min(n, 3)
    edits = [e for e, n in positions.most_common(110) if 1 <= len(apply(orig, e)) <= 40]
    forms = [orig] + [apply(orig, edit) for edit in edits]
    scores = acoustic(forms, frames, letters)
    n = len(frames[-1])
    weights = np.array([0.09, 0.22, 0.44, 0.25])
    cost = scores @ weights

    def local(e, i):
        return (cost[i + 1] - cost[0]) * n + 0.18 * np.log1p(9 / positions[e])

    # Combine disjoint replacements. Order by approximate total acoustic + word prior, then verify full readings.
    base = tuple([0.0, 0, orig])
    beam = [base]
    for pos in sorted(set(e[0] for e in edits)):
        choices = [(e, local(e, i)) for i, e in enumerate(edits) if e[0] == pos]
        proposed = {row[2]: row for row in beam}
        for c, last, phrase in beam:
            if pos < last:
                continue
            for e, delta in choices:
                a, b, rep = e
                delta_pos = len(phrase) - len(orig)
                aa = a + delta_pos
                bb = b + delta_pos
                new = phrase[:aa] + rep + phrase[bb:]
                z = c + delta
                entry = (z, max(b, a + 1), new)
                if new and (new not in proposed or z < proposed[new][0]):
                    proposed[new] = entry
        beam = sorted(
            proposed.values(), key=lambda row: row[0] + 1.6 * prior(row[2])[1]
        )[:32]
    ranked = dict.fromkeys(r[2] for r in beam)
    for variant in sorted(
        range(len(forms)),
        key=lambda i: (cost[i] - cost[0]) * n + 1.6 * prior(forms[i])[1],
    )[:16]:
        ranked[forms[variant]] = None
    return list(ranked), forms, scores


class EnglishLetterLexicon:
    def __init__(self):
        words, lang, *_ = w._graph(st.MODEL)
        self.words = words
        self.lm = lang
        self.children = [{}]
        self.terminal = [-1]
        self.potential = [0.0]
        self.boundary = 0
        self.start_context = ()
        for word_id, spelling in enumerate(words[1:], 1):
            node = 0
            freq = math.log(lang.unigram[word_id])
            for ch in spelling:
                s = sp.SYMBOLS[ch]
                if s not in self.children[node]:
                    self.children[node][s] = len(self.children)
                    self.children.append({})
                    self.terminal.append(-1)
                    self.potential.append(freq)
                node = self.children[node][s]
                self.potential[node] = max(self.potential[node], freq)
            self.terminal[node] = word_id

    @lru_cache(maxsize=80000)
    def conditional(self, prev, word):
        return float(self.lm.next_score(prev, word))

    def advance(self, prev, w):
        return (*prev[-2:], w)

    def prefix_score(self, prev, node):
        return self.potential[node]


@lru_cache(maxsize=2)
def letter_lexicon():
    return EnglishLetterLexicon()


import multispeaker_acoustic
import english_phone_ctc
import english_phone_model
import english_word_evidence as word_check
import english_short_acoustics
import ru_letter_beam
import starter

MODEL = Path(__file__).resolve().parent / "models" / "english_answer_lattice.npz"


@lru_cache(maxsize=1)
def weights():
    if not MODEL.is_file():
        return None
    with np.load(MODEL, allow_pickle=False) as fitted:
        return dict(fitted)


@lru_cache(maxsize=1)
def spoken_language():
    lexicon = english_phone_ctc.lexicon(english_phone_ctc.GRAMMAR)
    return lexicon.gram, {word: i for i, word in enumerate(lexicon.words)}


def phone_searches(sound):
    spectrum = starter._spectrum(sound)
    first = w._acoustic_frames(spectrum, w._acoustic_model())
    second = multispeaker_acoustic.scores(spectrum)
    third = english_phone_model.scores(spectrum)
    silence = w._acoustic_model()["labels"].tolist().index("pau")
    probability_mixture = (
        0.17 * np.exp(first) + 0.36 * np.exp(second) + 0.47 * np.exp(third)
    )
    arithmetic = q._speech_frames(
        np.log(np.maximum(probability_mixture, 1e-30)), silence
    )
    geometric = q._speech_frames(0.16 * first + 0.36 * second + 0.48 * third, silence)
    variants = {}
    for name, frames, weight, reverse in (
        ("mixf", arithmetic, 3.0, False),
        ("mixr", arithmetic, 3.0, True),
        ("logf", geometric, 4.0, False),
        ("logr", geometric, 4.0, True),
    ):
        if len(frames) < 2:
            return {}
        graph = w._reverse_graph(st.MODEL) if reverse else w._graph(st.MODEL)
        readings = w._search(
            frames[::-1] if reverse else frames,
            lm_weight=weight,
            reverse=reverse,
            graph=graph,
            beam=22,
            alternatives=9,
        )
        variants[name] = [
            tuple(reading[::-1] if reverse else reading)
            for reading, cost in readings
            if reading
        ]
    return variants


def recognition_features(paths, previous, bases, phonetic, characters, frames, letters):
    order = np.argsort(-bases)
    voters = (
        [paths[i] for i in order[:8]]
        + [phrase for readings in phonetic.values() for phrase in readings[:4]]
        + characters[:4]
    )
    anchor = Counter([previous, *[v[0] for v in phonetic.values()]]).most_common(1)[0][
        0
    ]
    aggregate, _, _ = expand(anchor, voters, frames, letters)
    candidates = list(
        dict.fromkeys(
            [
                *paths,
                *[p for group in phonetic.values() for p in group],
                *characters[:6],
                *aggregate,
            ]
        )
    )
    nframes = len(frames[-1])
    ac = acoustic(candidates, frames, letters)
    lm = np.array([prior(p) for p in candidates]) / nframes
    sources = [paths, *phonetic.values(), characters, aggregate]
    features = np.zeros((len(candidates), len(sources) * 2 + 9))
    for j, phrase in enumerate(candidates):
        for i, reading in enumerate(sources):
            rank = reading.index(phrase) if phrase in reading else 1000
            features[j, 2 * i : 2 * i + 2] = (
                [1 / (1 + rank), float(phrase == reading[0])] if reading else [0.0, 0.0]
            )
        distance = np.array(
            [st._distance(phrase, p) / max(len(phrase), len(p)) for p in voters]
        )
        features[j, -9:] = [
            distance.mean(),
            np.mean(distance == 0),
            np.mean(distance < 0.22),
            np.mean(distance < 0.43),
            len(phrase) / nframes * 35,
            phrase == previous,
            phrase == anchor,
            len("".join(phrase)) / nframes,
            j < len(paths) and j in order[:3],
        ]
    return candidates, np.column_stack((ac, lm, features)), voters, anchor


def candidate_features(
    paths, previous, bases, phonetic, characters, frames, letters, phones, spoken, model
):
    candidates, base, voters, anchor = recognition_features(
        paths, previous, bases, phonetic, characters, frames, letters
    )
    order = np.argsort(-(base @ model["lattice_rank"]))
    heads = [
        previous,
        *[ls[0] for ls in phonetic.values()],
        *spoken[:2],
        *characters[:1],
    ]
    second_inputs = [candidates[i] for i in order[:5]] + heads + spoken[:5]
    second, _, _ = expand(
        spoken[0] if spoken else previous, second_inputs, frames, letters
    )
    combined = list(dict.fromkeys([*candidates, *spoken, *second[:19]]))
    result = np.zeros((len(combined), base.shape[1] + 7))
    result[: len(candidates), : base.shape[1]] = base
    extra = combined[len(candidates) :]
    if extra:
        values = acoustic(extra, frames, letters)
        nframes = len(frames[-1])
        for i, phrase in enumerate(extra, len(candidates)):
            result[i, :6] = [
                *values[i - len(candidates)],
                *(np.array(prior(phrase)) / nframes),
            ]
            delta = np.array(
                [st._distance(phrase, v) / max(len(phrase), len(v)) for v in voters]
            )
            result[i, base.shape[1] - 9 : base.shape[1]] = [
                delta.mean(),
                np.mean(delta == 0),
                np.mean(delta < 0.22),
                np.mean(delta < 0.43),
                len(phrase) / nframes * 35,
                phrase == previous,
                phrase == anchor,
                len("".join(phrase)) / nframes,
                False,
            ]
    texts = [" ".join(p) for p in combined]
    result[:, -7] = english_phone_ctc.sequence_costs(phones, texts).clip(0.0, 4.0)
    gram, ids = spoken_language()
    result[:, -6] = [q._prior(phrase, gram, ids) / len(phones) for phrase in combined]
    for j, p in enumerate(combined):
        result[j, -5:] = [
            1 / (1 + spoken.index(p)) if p in spoken else 0.0,
            bool(spoken and p == spoken[0]),
            1 / (1 + second.index(p)) if p in second else 0.0,
            bool(second and p == second[0]),
            min(st._distance(p, v) / max(len(p), len(v)) for v in spoken)
            if spoken
            else 1.0,
        ]
    return combined, result


def posterior(features, model, prefix):
    values = ((features - model[prefix + "center"]) / model[prefix + "scale"]) @ model[
        prefix + "coef"
    ][:-1] + model[prefix + "coef"][-1]
    return 1 / (1 + np.exp(-np.clip(values, -40, 40)))


def summarize_words(features, model):
    reliable = posterior(features, model, "w")
    logprob = np.log(np.maximum(reliable, 0.001))
    return np.r_[
        reliable.min(),
        np.sort(reliable)[:2].mean(),
        reliable.mean(),
        logprob.mean(),
        logprob.sum(),
        reliable[0],
        reliable[-1],
        np.quantile(reliable, [0.25, 0.6]),
        features[:, [0, 6, 12, 18, 19, 20, 24]].max(0),
        features[:, 31:].min(0),
        features[:, 31:].mean(0),
    ]


def candidate_row(features, score, observations, i, model):
    local = summarize_words(observations, model)
    competing = np.delete(features[:, [0, 1, 2, 3, -7]], i, axis=0)
    margins = (
        (competing.min(0) - features[i, [0, 1, 2, 3, -7]]) * 15
        if len(competing)
        else np.zeros(5)
    )
    next_score = np.delete(score, i)
    rank_margin = min(4.0, score[i] - next_score.max()) if len(next_score) else 0.0
    return np.r_[features[i], local, rank_margin, np.clip(margins, -3.0, 3.0)]


def candidate_rows(
    candidates, features, previous, frames, letters, phones, phonetic, characters, model
):
    score = features @ model["rank"]
    order = np.argsort(-score)
    others = [
        previous,
        *[v[0] for v in phonetic.values()],
        *characters[:1],
        *[candidates[i] for i in order[:4]],
        *[v[1] for v in phonetic.values() if len(v) > 1],
    ]
    selected = list(dict.fromkeys([*order[:6], candidates.index(previous)]))
    rows = []
    word_observations = []
    for i in selected:
        path = candidates[i]
        observations = np.column_stack(
            (
                word_check.word_matrix(path, frames, letters, others),
                word_check.evidence(path, phones, letters),
            )
        )
        word_observations.append(observations)
        rows.append(candidate_row(features, score, observations, i, model))
    return [candidates[i] for i in selected], np.stack(rows), word_observations


def evaluate(candidates, features, previous, frames, letters, phones, phonetic, characters, model, observed):
    paths, rows, word_observations = candidate_rows(
        candidates, features, previous, frames, letters, phones, phonetic, characters, model
    )
    raw_scores = rows @ model["wrank"]
    prior = posterior(rows, model, "g")
    j = int(raw_scores.argmax())
    probability = float(prior[j])
    verified = probability >= model["automatic"] and word_observations[j][:, 38].min() >= 0
    local = english_short_acoustics.weights()
    if not verified and local is not None:
        j, probability, verified = english_short_acoustics.choose(
            observed, paths, raw_scores, prior, word_observations, local
        )
        verified = verified and word_observations[j][:, 38].min() >= 0
    path = paths[j]
    details = word_observations[j]
    return (
        path,
        probability,
        verified,
        details,
        posterior(details, model, "w"),
    )


_FUNCTION_WORDS = frozenset(
    "i i'm i've my we we're we've it it's there they're you your they he she him her this the a as is was are to of for that be with yes no".split()
)
_NEGATIVE_OR_CONTROL = frozenset(
    "no not won't don't didn't never hardly couldn't shouldn't wouldn't cannot can't stop cancel switch start".split()
)


@lru_cache(maxsize=1)
def _lexical_terms():
    import gzip
    with gzip.open(MODEL.parent.parent / "data/english_glossary.tsv.gz", "rt") as source:
        return {line.partition("\t")[0] for line in source}


@lru_cache(maxsize=2048)
def consonant_rivals(word):
    if not word.isalpha() or not 6 <= len(word) <= 15:
        return ()
    consonants = "bcdfghjklmnpqrstvwxyz"
    forms = {word[:i] + word[i + 1:] for i in range(1, len(word)-1) if word[i] in consonants}
    forms.update(word[:i] + c + word[i:] for i in range(1, len(word)) for c in consonants)
    phones = english_phone_ctc.pronunciation_ids(word)
    return tuple(sorted(rival for rival in forms & _lexical_terms()
                        if english_phone_ctc.pronunciation_ids(rival)
                        and 0 < st._distance(phones, english_phone_ctc.pronunciation_ids(rival)) <= 2))


def clearer_lexical_reading(path, observed, letters, phones):
    # Word search can exclude a less frequent noun (e.g. county). Compare
    # complete utterances so a sound in the following word cannot decide it.
    original = " ".join(path)
    alternatives = [" ".join((*path[:i], rival, *path[i+1:]))
                    for i, word in enumerate(path) for rival in consonant_rivals(word)]
    if not alternatives or len(alternatives) > 40:
        return None
    import english_spoken_readback
    adapted = sp.log_probabilities(observed, english_spoken_readback.models()[0])
    forms = [original, *alternatives]
    costs = np.stack((sp.sequence_costs(letters, forms), english_phone_ctc.sequence_costs(phones, forms),
                      english_phone_ctc.sequence_costs(adapted, forms)))
    gains = (costs[:, :1] - costs[:, 1:]) * len(letters)
    best = int(gains.min(axis=0).argmax())
    if gains[:, best].min() >= 3. and gains[:, best].mean() >= 4.:
        return alternatives[best]
    return None


def excerpt_candidate(path, word_confidence, word_observations):
    """Choose a contiguous, acoustically supported excerpt of an uncertain answer."""
    if len(path) < 4 or any(
        word in _NEGATIVE_OR_CONTROL or word.endswith("n't") for word in path
    ):
        return ""
    supported = (
        (word_confidence >= 0.90)
        & (word_observations[:, 24] >= 0.50)
        & (word_observations[:, 38] >= 0.0)
    )
    best = None
    for start in range(len(path) - 2):
        for end in range(start + 3, min(start + 8, len(path)) + 1):
            phrase = path[start:end]
            if not supported[start:end].all() or not any(
                word not in _FUNCTION_WORDS and len(word) > 3 for word in phrase
            ):
                continue
            choice = (float(word_confidence[start:end].sum()), start, end)
            if best is None or choice > best:
                best = choice
    if best is None:
        return ""
    return " ".join(path[best[1] : best[2]])


def answer(
    sound, previous_paths, previous_features, frames, letters, *, observations=None
):
    model = weights()
    if (
        model is None
        or not english_phone_ctc.MODEL.is_file()
        or not english_phone_ctc.GRAMMAR.is_file()
    ):
        return None
    previous_scores = previous_features @ st.policy()["rank"]
    previous = previous_paths[int(np.argmax(previous_scores))]
    variants = phone_searches(sound)
    if not variants or any(not ls for ls in variants.values()):
        return None
    chars = [
        q.wording(text)
        for text, score in ru_letter_beam.decode(
            letters,
            letter_lexicon(),
            width=72,
            lm_weight=1.3,
            word_bonus=1.7,
            alphabet=sp.ALPHABET,
        )[:12]
    ]
    observed = sp.observations(sound) if observations is None else observations
    phones = english_phone_ctc.log_probabilities(observed)
    spoken = [q.wording(text) for text in english_phone_ctc.proposals(phones, st.MODEL)]
    candidates, x = candidate_features(
        previous_paths,
        previous,
        previous_scores,
        variants,
        chars,
        frames,
        letters,
        phones,
        spoken,
        model,
    )
    picked, prob, verified, word_rows, confidence = evaluate(
        candidates, x, previous, frames, letters, phones, variants, chars, model, observed
    )
    if not 3 <= len(picked) <= 60 or w.asks_question(picked):
        return None
    confident = False
    if verified:
        grammatical = word_check.measures(picked, frames, letters, phones)
        confident = grammatical[4] >= -0.5
    result = {
        "text": w._display(picked),
        "source": "english-word-lattice",
        "confidence": round(prob, 3),
        "firstPass": bool(confident),
        "confirm": not confident,
    }
    if not confident:
        excerpt = excerpt_candidate(picked, confidence, word_rows)
        if excerpt:
            result["excerpt"] = excerpt
        import english_spoken_readback
        return english_spoken_readback.review(result, observed, letters, phones)
    clearer = clearer_lexical_reading(picked, observed, letters, phones)
    if clearer:
        return {**result, "text": w._display(clearer.split()), "firstPass": False, "confirm": True,
                "source": "nearby-spoken-word"}
    return result
