"""Decode letter CTC with a word trie and a smoothed bigram language model."""
from dataclasses import dataclass
from functools import lru_cache
from heapq import nlargest
from math import exp, log, log1p
from pathlib import Path

import numpy as np

import ru_ctc
import ru_letters
import ru_word_acoustic
from ru_letters import ALPHABET


MODEL = Path(__file__).resolve().parent / "models" / "ru_letter_lexicon.npz"
MIN_SCORE = float("-inf")
LM_WEIGHT = .82
WORD_BONUS = 1.5
SYMBOLS = {char: index for index, char in enumerate(ALPHABET)}


def _log_add(left, right):
    if left < right:
        left, right = right, left
    if right == MIN_SCORE or left - right > 18:
        return left
    return left + log1p(exp(right - left))


class Lexicon:
    def __init__(self, path, *, reverse=False, load_pairs=True):
        with np.load(path, allow_pickle=False) as data:
            self.words = tuple(data["words"].tolist())
            self.counts = data["unigrams"].astype(float) + 1
            if load_pairs:
                self.pairs = dict(zip(data["pair_ids"].tolist(), data["pair_counts"].tolist()))
        self.boundary = len(self.words)
        self.start_context = self.boundary
        self.indices = {word: index for index, word in enumerate(self.words)}
        self.prob = self.counts / self.counts.sum()
        self.children = [{}]
        self.terminal = [-1]
        self.potential = [0.]
        for idx, word in enumerate(self.words):
            node = 0
            frequency = log(self.prob[idx])
            for char in (reversed(word) if reverse else word):
                label = SYMBOLS[char]
                if label not in self.children[node]:
                    self.children[node][label] = len(self.children)
                    self.children.append({})
                    self.terminal.append(-1)
                    self.potential.append(frequency)
                node = self.children[node][label]
                self.potential[node] = max(self.potential[node], frequency)
            self.terminal[node] = idx

    @lru_cache(maxsize=64000)
    def conditional(self, previous, word):
        count = self.pairs.get(previous * len(self.counts) + word, 0)
        # Interpolation keeps unseen combinations possible even after a frequent word.
        return log(.80 * count / self.counts[previous] + .20 * self.prob[word])

    def advance(self, previous, word):
        return word

    def prefix_score(self, previous, node):
        return self.potential[node]

    def sentence_score(self, text):
        previous = self.boundary
        score = 0.
        for word in text.split():
            index = self.indices.get(word)
            if index is None:
                return MIN_SCORE
            score += LM_WEIGHT * self.conditional(previous, index) + WORD_BONUS
            previous = index
        return score + LM_WEIGHT * self.conditional(previous, self.boundary)


def decode(frames, lexicon, width=56, lm_weight=LM_WEIGHT, word_bonus=WORD_BONUS, *, alphabet=ALPHABET):
    """Prefix beam; blank and nonblank probabilities must stay separate for doubled letters."""
    if not len(frames):
        return []
    # prefix -> [blank, nonblank, trie node, previous complete word, last symbol]
    beam = {"": [0., MIN_SCORE, 0, lexicon.start_context, 0]}
    favorites = np.argsort(frames, axis=1)[:, -10:]
    for frame, labels in zip(frames.tolist(), favorites.tolist()):
        threshold = max(frame) - 8
        options = set(i for i in labels if i > 0 and frame[i] > threshold)
        new = {}
        for prefix, (blank, nonblank, node, previous, last) in beam.items():
            total = _log_add(blank, nonblank)
            stay = new.get(prefix)
            if stay is None:
                stay = new[prefix] = [MIN_SCORE, MIN_SCORE, node, previous, last]
            stay[0] = _log_add(stay[0], total + frame[0])
            if last:
                stay[1] = _log_add(stay[1], nonblank + frame[last])
            for label in options:
                origin = blank if label == last else total
                if origin == MIN_SCORE:
                    continue
                if label == 1:
                    word = lexicon.terminal[node]
                    if word < 0:
                        continue
                    dest = 0
                    delta = lm_weight * (lexicon.conditional(previous, word) - lexicon.prefix_score(previous, node)) + word_bonus
                    next_previous = lexicon.advance(previous, word)
                else:
                    dest = lexicon.children[node].get(label)
                    if dest is None:
                        continue
                    delta = lm_weight * (lexicon.prefix_score(previous, dest) - lexicon.prefix_score(previous, node))
                    next_previous = previous
                extended = prefix + alphabet[label]
                score = origin + frame[label] + delta
                entry = new.get(extended)
                if entry is None:
                    new[extended] = [MIN_SCORE, score, dest, next_previous, label]
                else:
                    entry[1] = _log_add(entry[1], score)
        selected = nlargest(width, new.items(), key=lambda pair: _log_add(pair[1][0], pair[1][1]))
        beam = dict(selected)
    terminals = {}
    for prefix, (blank, nonblank, node, previous, last) in beam.items():
        word = lexicon.terminal[node]
        score = _log_add(blank, nonblank)
        if word >= 0:
            score += lm_weight * (lexicon.conditional(previous, word) - lexicon.prefix_score(previous, node)) + word_bonus
            previous = lexicon.advance(previous, word)
        elif not prefix or last != 1:
            continue
        score += lm_weight * lexicon.conditional(previous, lexicon.boundary)
        transcript = prefix.strip()
        terminals[transcript] = _log_add(terminals.get(transcript, MIN_SCORE), score)
    return sorted(terminals.items(), key=lambda item: -item[1])


def aligned_states(frames, text):
    """Align a spelling to CTC frames, retaining the blank and letter states."""
    letters = np.asarray([SYMBOLS[ch] for ch in text], dtype=int)
    if not len(letters):
        return None
    chain = np.zeros(2 * len(letters) + 1, dtype=int)
    chain[1::2] = letters
    best = np.full(len(chain), -np.inf)
    best[0] = 0
    history = []
    skip = (chain != 0) & (chain != np.roll(chain, 2))
    skip[:2] = False
    for frame in frames:
        transitions = np.stack((best, np.r_[-np.inf, best[:-1]], np.r_[[-np.inf] * 2, best[:-2]]))
        transitions[2, ~skip] = -np.inf
        history.append(transitions.argmax(axis=0).astype(np.int8))
        best = transitions.max(axis=0) + frame[chain]
    node = len(chain) - 1 - int(best[-2] > best[-1])
    if not np.isfinite(best[node]):
        return None
    nodes = []
    for step in reversed(history):
        nodes.append(node)
        node -= int(step[node])
    nodes = np.asarray(nodes[::-1])
    return letters, chain, nodes


def alignment(frames, text):
    """Forced CTC Viterbi compared with an unconstrained best path, by word and by letter."""
    state = aligned_states(frames, text)
    if state is None:
        return None
    letters, chain, nodes = state
    assigned = chain[nodes]
    losses = frames.max(axis=1) - frames[np.arange(len(frames)), assigned]
    positions = np.flatnonzero(letters == 1)
    ranges = zip(np.r_[0, positions + 1], np.r_[positions, len(letters)])
    word_losses = [float(losses[(nodes >= 2 * start + 1) & (nodes <= 2 * end)].sum() / (end - start))
                   for start, end in ranges if end > start]
    peaks = [float(np.max(frames[nodes == 2 * j + 1, label])) for j, label in enumerate(letters)]
    return (float(losses.sum() / len(letters)), max(word_losses), float(np.mean(peaks)), min(peaks))


def _path_costs(frames, sequences, *, sum_paths=False):
    """CTC cost relative to the unconstrained best frame labels, for all candidates."""
    combine = np.logaddexp if sum_paths else np.maximum
    lengths = np.asarray([len(sequence) for sequence in sequences])
    labels = np.zeros((len(sequences), 2 * max(lengths) + 1), dtype=int)
    for row, sequence in enumerate(sequences):
        labels[row, 1:2 * len(sequence):2] = sequence
    skip = (labels[:, 2:] != 0) & (labels[:, 2:] != labels[:, :-2])
    best = np.full(labels.shape, -np.inf, dtype=np.float32)
    best[:, 0] = 0.
    advanced = np.empty_like(best)
    for frame in frames:
        advanced[:] = best
        combine(advanced[:, 1:], best[:, :-1], out=advanced[:, 1:])
        combine(advanced[:, 2:], np.where(skip, best[:, :-2], -np.inf), out=advanced[:, 2:])
        best = advanced + frame[labels]
    rows = np.arange(len(lengths))
    end = 2 * lengths
    return frames.max(axis=1).sum() - combine(best[rows, end], best[rows, np.maximum(end - 1, 0)])


@lru_cache(maxsize=1)
def _lesson_graph():
    def spelling(word, origin):
        boundary = [SYMBOLS[" "]] if origin else []
        return boundary + [SYMBOLS[char] for char in ru_letters.normalize_text(word)]
    return ru_ctc.build_graph(spelling)


def _include_lesson_path(frames, lexicon, choices):
    """A lesson can supply one extra word path. Compare it against the open acoustic search."""
    words, _ = ru_ctc.best_path(frames, _lesson_graph())
    extra = ru_letters.normalize_text(" ".join(words))
    if not extra or any(text == extra for text, _ in choices):
        return choices
    top, score = choices[0]
    sequences = [[SYMBOLS[char] for char in text] for text in (top, extra)]
    top_cost, extra_cost = _path_costs(frames, sequences, sum_paths=True)
    relative = top_cost - extra_cost + lexicon.sentence_score(extra) - lexicon.sentence_score(top)
    if not np.isfinite(relative):
        return choices
    return sorted([*choices, (extra, score + relative + 3.)], key=lambda item: -item[1])


@lru_cache(maxsize=1)
def _lexicon():
    return Lexicon(MODEL)


@lru_cache(maxsize=1)
def _weights():
    return ru_letters.load()


@dataclass(frozen=True)
class Evidence:
    text: str
    margin: float
    phone_error: float
    phone_cost: float
    letter_error: float
    letter_cost: float
    worst_word: float
    mean_peak: float


def evidence(letters, phones):
    if letters is None or phones is None or not 12 <= len(letters) <= 901:
        return None
    lexicon = _lexicon()
    choices = decode(letters, lexicon)[:10]
    if not choices:
        return None
    choices = _include_lesson_path(letters, lexicon, choices)
    sequences = [[phone for word in text.split() for phone in ru_word_acoustic.phones(word)]
                 for text, _ in choices]
    costs = _path_costs(phones, sequences)
    tokens = phones.argmax(axis=1)
    unique = np.r_[True, tokens[1:] != tokens[:-1]]
    free_phones = tokens[(tokens != 0) & unique].tolist()
    errors = [ru_ctc.edit_distance(sequence, free_phones) for sequence in sequences]
    combined = [score - .35 * cost - .5 * error
                for (_, score), cost, error in zip(choices, costs, errors)]
    ranking = sorted(range(len(combined)), key=combined.__getitem__, reverse=True)
    best = ranking[0]
    text = choices[best][0]
    spoken = len(sequences[best])
    if not spoken or not np.isfinite(combined[best]):
        return None
    fit = alignment(letters, text)
    if fit is None:
        return None
    bare = text.replace(" ", "")
    free = ru_letters.greedy(letters).replace(" ", "")
    margin = combined[best] - combined[ranking[1]] if len(ranking) > 1 else float("inf")
    return Evidence(text, float(margin), errors[best] / spoken, float(costs[best]) / spoken,
                    ru_ctc.edit_distance(bare, free) / len(bare), fit[0], fit[1], fit[2])


@lru_cache(maxsize=1)
def _verification_weights():
    return ru_letters.load(ru_letters.MODEL.with_name("ru_letters_verify.npz"))


def _can_verify(match):
    return (match is not None and len(match.text.split()) >= 3
            and len(match.text.replace(" ", "")) >= 8 and match.margin >= 1.
            and match.phone_error <= .34 and match.phone_cost <= .9 and match.letter_error <= .36
            and match.worst_word <= 1. and match.letter_cost <= .5)


def propose(observed, phones):
    if observed is None or phones is None:
        return None
    features = observed[::2]
    match = evidence(ru_letters.log_probabilities(features, _weights()), phones)
    result = decision(match)
    if result and result["confirm"] and _can_verify(match):
        other = evidence(ru_letters.log_probabilities(features, _verification_weights()), phones)
        if _can_verify(other) and other.text == match.text:
            return {**result, "confidence": .96, "firstPass": True, "confirm": False}
    return result


def decision(match):
    if match is None or len(match.text.replace(" ", "")) < 4:
        return None
    if (match.margin < .65 or match.phone_error > .5 or match.phone_cost > 2.
            or match.letter_error > .38 or match.letter_cost > .83 or match.worst_word > 1.55):
        return None
    direct = (len(match.text.replace(" ", "")) >= 8 and match.margin >= 2.2
              and match.phone_error <= .29 and match.phone_cost <= 1.15
              and match.letter_error <= .26 and match.letter_cost <= .46
              and match.worst_word <= .95 and match.mean_peak >= -1.05
              and (match.phone_error <= .18 or match.letter_error <= .12))
    text = match.text
    question = text.split()[0] in {
        "где", "куда", "откуда", "зачем", "почему", "когда", "как", "кто", "что", "чем", "сколько",
        "какой", "какая", "какие", "какое", "какую", "который", "чей", "кому", "можешь", "можно",
    } or "ли" in text.split()[:4]
    return {"text": text.capitalize() + ("?" if question else "."), "confidence": .96 if direct else .85,
            "firstPass": direct, "confirm": not direct, "source": "ru-letters"}
