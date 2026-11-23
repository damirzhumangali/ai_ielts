"""Local word search with trigram context and independent CTC acoustic comparisons."""
from dataclasses import dataclass
from functools import lru_cache
from math import log
from pathlib import Path
import re

import numpy as np

import ru_ctc
import ru_letter_beam as beam
import ru_letters
import ru_word_acoustic
import ru_phone_beam


ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "models" / "ru_context_lm.npz"


class ContextLexicon(beam.Lexicon):
    def __init__(self, path, *, reverse=False):
        super().__init__(path, reverse=reverse, load_pairs=False)
        self.size = self.boundary + 1
        self.start_context = (self.boundary, self.boundary)
        with np.load(path, allow_pickle=False) as data:
            self.pair_ids = data["pair_ids"]
            self.pair_counts = data["pair_counts"]
            self.tri_ids = data["tri_ids"]
            self.tri_counts = data["tri_counts"]
        if reverse:
            first, second = np.divmod(self.pair_ids, self.size)
            self.pair_ids = second * self.size + first
            first, third = np.divmod(self.tri_ids, self.size)
            first, second = np.divmod(first, self.size)
            self.tri_ids = (third * self.size + second) * self.size + first
            for keys, counts in ((self.pair_ids, self.pair_counts), (self.tri_ids, self.tri_counts)):
                order = np.argsort(keys)
                keys[:], counts[:] = keys[order], counts[order]
        self.paths = []
        for word in self.words:
            node, path = 0, []
            for char in (reversed(word) if reverse else word):
                node = self.children[node][beam.SYMBOLS[char]]
                path.append(node)
            self.paths.append(tuple(path))

    def advance(self, context, word):
        return context[1], word

    def _continuations(self, context_id, keys, counts):
        start, end = np.searchsorted(keys, [context_id * self.size, (context_id + 1) * self.size])
        return keys[start:end] - context_id * self.size, counts[start:end]

    @lru_cache(maxsize=800)
    def _bigram(self, previous):
        ids, counts = self._continuations(previous, self.pair_ids, self.pair_counts)
        return dict(zip(ids.tolist(), counts.tolist())), float(counts.sum())

    @lru_cache(maxsize=1200)
    def distribution(self, context):
        a, b = context
        pair, pair_total = self._bigram(b)
        ids, values = self._continuations(a * self.size + b, self.tri_ids, self.tri_counts)
        triples = dict(zip(ids.tolist(), values.tolist()))
        # Interpolate each context with its shorter history, retaining probability
        # for a new continuation. Sparse contexts receive less weight.
        big_backoff = 15. + .9 * len(pair)
        tri_backoff = 16. + 1.8 * len(triples)
        big_total = pair_total + big_backoff
        tri_total = float(values.sum()) + tri_backoff
        uni_weight = max(.035, (big_backoff / big_total) * (tri_backoff / tri_total))
        big_weight = (tri_backoff / tri_total) / big_total
        return pair, triples, uni_weight, big_weight, 1. / tri_total

    @lru_cache(maxsize=65536)
    def conditional(self, context, word):
        pair, tri, uni_weight, big_weight, tri_weight = self.distribution(context)
        return log(uni_weight * self.prob[word] + big_weight * pair.get(word, 0) + tri_weight * tri.get(word, 0))

    @lru_cache(maxsize=800)
    def likely_words(self, context):
        pair, tri, uni_weight, _, _ = self.distribution(context)
        # Sparse contextual lookahead admits rare words after familiar beginnings.
        # All other word forms can still extend any compatible acoustic prefix.
        frequent = set(sorted(pair, key=pair.get, reverse=True)[:48])
        frequent.update(sorted(tri, key=tri.get, reverse=True)[:48])
        return [(word, self.conditional(context, word)) for word in frequent if word != self.boundary], log(uni_weight)

    @lru_cache(maxsize=800)
    def _lookahead(self, context):
        words, fallback = self.likely_words(context)
        prefix = {}
        for word, value in words:
            for node in self.paths[word]:
                prefix[node] = max(prefix.get(node, -100.), value)
        return prefix, fallback

    def prefix_score(self, context, node):
        if not node:
            return 0.
        scores, fallback = self._lookahead(context)
        return max(scores.get(node, -100.), self.potential[node] + fallback)

    def prior(self, text):
        ctx = self.start_context
        score = 0.
        for token in text.split():
            index = self.indices.get(token)
            if index is None:
                return -np.inf
            score += self.conditional(ctx, index)
            ctx = self.advance(ctx, index)
        return score + self.conditional(ctx, self.boundary)


@lru_cache(maxsize=1)
def lexicon():
    return ContextLexicon(MODEL)


@dataclass(frozen=True)
class Search:
    text: str
    gap: float
    acoustic_gap: float
    best_on_both: bool
    letter_error: float
    other_error: float
    worst_word: float
    other_worst: float
    cost: float
    other_cost: float
    mean_peak: float
    phone_error: float
    min_peak: float


@lru_cache(maxsize=1)
def _pronunciations(lm):
    return ru_phone_beam.Pronunciations(lm)


def acoustic_views(primary, other, lm, context_phones=None):
    # Build different candidate lists before comparing their complete acoustic
    # likelihoods. Character peaks from separately trained CTC models can occur
    # at different times on exactly the same recording.
    first = beam.decode(primary, lm, width=72, lm_weight=.65, word_bonus=1.65)
    second = beam.decode(other, lm, width=40, lm_weight=.65, word_bonus=1.65)
    views = [first[:14], second[:8]]
    if context_phones is not None:
        views.append(ru_phone_beam.decode(context_phones, _pronunciations(lm))[:9])
    return views


def _candidate_search(primary, other, lm, context_phones=None):
    views = acoustic_views(primary, other, lm, context_phones)
    texts = list(dict.fromkeys(text for view in views for text, _ in view))
    return texts, tuple(view[0][0] if view else "" for view in views)


def candidates(primary, other, lm, context_phones=None):
    return _candidate_search(primary, other, lm, context_phones)[0]


def compare(primary, other, phones, choices, lm, context_phones=None, *, score=None, prior=None, costs=None, preferred=None):
    if not choices:
        return None
    if costs is None:
        spellings = [[beam.SYMBOLS[ch] for ch in text] for text in choices]
        costs = np.stack([beam._path_costs(frames, spellings, sum_paths=True) for frames in (primary, other)])
    if prior is None:
        prior = np.array([.70 * lm.prior(text) + 1.65 * len(text.split()) for text in choices])
    if score is None:
        score = -.72 * costs[0] - .28 * costs[1] + prior
        if context_phones is not None:
            pronunciations = [[p for word in text.split() for p in ru_word_acoustic.phones(word)] for text in choices]
            phone_costs = beam._path_costs(context_phones, pronunciations, sum_paths=True)
            score = -.57 * costs[0] - .20 * costs[1] - .23 * phone_costs + prior
    ordering = np.argsort(score)[::-1]
    best = ordering[0] if preferred is None else choices.index(preferred)
    if not np.isfinite(score[best]):
        return None
    text = choices[best]
    nearest = next((i for i in ordering if i != best), None)
    gap = score[best] - score[nearest] if nearest is not None else 30.
    separate = -costs + prior
    best_on_both = bool((separate.argmax(axis=1) == best).all())
    rivals = [i for i in range(len(choices)) if i != best]
    acoustic_gap = min((float(np.mean(costs[:, i] - costs[:, best])) for i in rivals), default=30.)
    fits = [beam.alignment(frames, text) for frames in (primary, other)]
    if any(fit is None for fit in fits):
        return None
    plain = text.replace(" ", "")
    distances = [ru_ctc.edit_distance(plain, ru_letters.greedy(frames).replace(" ", "")) / len(plain)
                 for frames in (primary, other)]
    phone_error = ru_ctc.free_phone_disagreement(context_phones if context_phones is not None else phones,
                                                 text.split())
    return Search(text, float(gap), acoustic_gap, best_on_both, *distances,
                  fits[0][1], fits[1][1], fits[0][0], fits[1][0], fits[0][2], phone_error, fits[0][3])


@lru_cache(maxsize=1)
def acoustic_model():
    return ru_letters.load(ROOT / "models" / "ru_letters_context.npz")


def display(text):
    parts = text.split()
    first = parts[0]
    question = (first in {"как", "где", "когда", "куда", "откуда", "зачем", "почему", "кто", "что", "чем",
                          "сколько", "какой", "какая", "какие", "какое", "какую", "каков", "который",
                          "чей", "кому", "можешь", "можете", "можно", "разве", "неужели"}
                or "ли" in parts[:4] or parts[:2] in (["вы", "можете"], ["ты", "можешь"]))
    # The acoustic alphabet treats a hyphen as a word boundary.
    text = re.sub(r"\bпо (русски|английски|французски|немецки|испански|итальянски)\b", r"по-\1", text)
    return text[:1].upper() + text[1:] + ("?" if question else ".")


def decide(match, corroborated=False, leaders=()):
    if match is None or len(match.text.replace(" ", "")) < 5:
        return None
    if (match.gap < .5 or match.letter_error > .48 or match.other_error > .56
            or match.worst_word > 1.7 or match.cost > .90 or match.phone_error > .82):
        return None
    direct = (len(match.text.replace(" ", "")) >= 8 and match.best_on_both and match.gap >= 2.
              and match.letter_error <= .28 and match.other_error <= .32
              and match.worst_word <= .80 and match.phone_error <= .38)
    if corroborated and len(match.text.split()) >= 2:
        direct |= (match.best_on_both and match.gap >= 1.1 and match.letter_error <= .27
                   and match.other_error <= .30 and match.worst_word <= .85
                   and match.phone_error <= .46 and match.cost <= .50)
    if len(leaders) == 3:
        # A language-model favorite can win rescoring on both letter paths even
        # when the phonetic search hears a different sequence of words.
        direct &= (match.acoustic_gap >= 0. or leaders[0] == leaders[2] == match.text)
        all_agree = all(text == match.text for text in leaders)
        direct |= (all_agree and match.gap >= .8 and match.min_peak >= -3.
                   and match.letter_error <= .25 and match.other_error <= .30
                   and match.phone_error <= .28 and match.worst_word <= 1. and match.cost <= .5)
    return {"text": display(match.text), "source": "ru-open-context", "confidence": .96 if direct else .85,
            "confirm": not direct, "firstPass": direct}


def propose(observed, phones, earlier, primary, context_phones):
    if observed is None or phones is None:
        return None
    import ru_dialogue_search
    import ru_second_reading
    prior = ru_letters.normalize_text(earlier.get("text", ""))
    features = observed[::2]
    evidence = ru_dialogue_search.search(features, primary, context_phones, prior, check_rates=False)
    decision = ru_dialogue_search.decide(evidence, prior)
    if decision or earlier.get("text"):
        return decision
    return ru_second_reading.readback(evidence, prior, features, primary, context_phones)
