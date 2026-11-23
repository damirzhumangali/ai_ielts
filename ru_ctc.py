"""Independent Russian phone recognition with CTC blank/repeat timing."""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

import ru_question_language
import ru_word_acoustic


MODEL = Path(__file__).resolve().parent / "models" / "ru_ctc.npz"


@lru_cache(maxsize=1)
def _weights():
    with np.load(MODEL, allow_pickle=False) as data:
        return {k:data[k].astype("f") for k in data.files}


def scores(observed):
    """Return log phone probabilities every 20 ms. Index zero is the CTC blank."""
    if observed is None:
        return None
    w = _weights()
    features = (observed[::2] - w["mean"]) / w["std"]
    values = np.maximum(0., features @ w["input.weight"].T + w["input.bias"])
    for i in range(4):
        step = 2 ** i
        padded = np.pad(values, ((step, step), (0, 0)))
        window = np.column_stack((padded[:-2*step], values, padded[2*step:]))
        residual = window @ w[f"blocks.{i}.weight"].T + w[f"blocks.{i}.bias"]
        # Tanh approximation to GELU, shared on all platforms without SciPy.
        values = values + .5 * residual * (1 + np.tanh(.79788456 * (residual + .044715 * residual**3)))
        values = (values - values.mean(axis=1, keepdims=True)) / np.sqrt(values.var(axis=1, keepdims=True) + 1.e-5)
        values = values * w[f"norms.{i}.weight"] + w[f"norms.{i}.bias"]
    logits = values @ w["ctc.weight"].T + w["ctc.bias"]
    logits -= logits.max(axis=1, keepdims=True)
    return logits - np.log(np.exp(logits).sum(axis=1, keepdims=True))


@dataclass(frozen=True)
class Graph:
    labels: np.ndarray
    predecessor: np.ndarray
    dest: np.ndarray
    group: np.ndarray
    edges: np.ndarray
    insertion_cost: np.ndarray
    words: dict
    finals: np.ndarray


@lru_cache(maxsize=1)
def _graph():
    return build_graph(lambda word, origin: ru_word_acoustic.phones(word))


def build_graph(tokenize):
    """Compile the shared lesson grammar for either phone or letter CTC emissions."""
    arcs, accepted = ru_question_language.graph()
    labels = [0] * len(arcs)
    incoming = [{i} for i in range(len(arcs))]
    starts = [[] for _ in arcs]
    ends = [[] for _ in arcs]
    words = {}
    for origin, choices in enumerate(arcs):
        for word, destination in choices.items():
            phones = tokenize(word, origin)
            if not phones:
                continue
            starts[origin].append(len(labels))
            words[len(labels)] = word
            for j, phone in enumerate(phones):
                if j:
                    gap = len(labels)
                    labels.append(0)
                    incoming.append({gap, gap - 1})
                node = len(labels)
                sources = {node, origin if not j else node - 1}
                if j and phone != phones[j-1]:
                    sources.add(node-2)
                labels.append(phone)
                incoming.append(sources)
            last = len(labels) - 1
            ends[destination].append(last)
            incoming[destination].add(last)
    # Between different adjacent phones, CTC can cross a word boundary
    # without a blank. Identical phones need an intervening blank.
    for boundary, successors in enumerate(starts):
        for first in successors:
            incoming[first].update(last for last in ends[boundary] if labels[last] != labels[first])
    counts = list(map(len, incoming))
    predecessor = np.concatenate([sorted(group) for group in incoming])
    dest = np.repeat(np.arange(len(labels)), counts)
    starts_word = np.isin(dest, list(words)) & (predecessor != dest)
    finals = set(accepted) | {last for end in accepted for last in ends[end]}
    return Graph(np.array(labels), predecessor, dest, np.r_[0, np.cumsum(counts)[:-1]],
                 np.arange(len(dest)), -1.2 * starts_word.astype("f"), words, np.array(sorted(finals)))


def best_path(frames, graph):
    value = np.full(len(graph.labels), -1.e8, dtype="f")
    value[0] = 0.
    history = np.empty((len(frames), len(value)), np.uint16 if len(value) <= 65535 else np.int32)
    for t, frame in enumerate(frames):
        costs = value[graph.predecessor] + graph.insertion_cost
        highest = np.maximum.reduceat(costs, graph.group)
        edges = np.where(costs == highest[graph.dest], graph.edges, len(costs))
        history[t] = graph.predecessor[np.minimum.reduceat(edges, graph.group)]
        value = highest + frame[graph.labels]
    node = graph.finals[np.argmax(value[graph.finals])]
    score = value[node]
    words = []
    for row in history[::-1]:
        previous = row[node]
        if previous != node and node in graph.words:
            words.append(graph.words[node])
        node = previous
    return words[::-1], score


def edit_distance(left, right):
    previous = list(range(len(right) + 1))
    for i, item in enumerate(left):
        current = [i + 1]
        for j, other in enumerate(right):
            current.append(min(current[-1] + 1, previous[j+1] + 1, previous[j] + int(item != other)))
        previous = current
    return previous[-1]


def free_phone_disagreement(frames, words):
    phones = [p for word in words for p in ru_word_acoustic.phones(word)]
    if not phones or frames is None:
        return 1.
    free = frames.argmax(axis=1)
    keep = (free != 0) & np.r_[True, free[1:] != free[:-1]]
    return edit_distance(free[keep], phones) / len(phones)


def _weakest_word(frames, words):
    chain = [{word:i + 1} for i, word in enumerate(words)] + [{}]
    graph = ru_word_acoustic.trellis(chain, {len(words)})
    _, _, path = ru_word_acoustic.search(frames, graph, backtrace=True, return_nodes=True)
    labels = graph.labels[path]
    owners = graph.owner[path]
    spoken = labels != ru_word_acoustic.SILENCE
    if not spoken.any():
        return np.inf
    loss = frames.max(axis=1) - frames[np.arange(len(path)), labels]
    return max(loss[owners == owner].sum() / max(12, np.count_nonzero(owners == owner))
               for owner in np.unique(owners[spoken]))


def propose(frames, other_acoustic=None):
    if frames is None or not 12 <= len(frames) <= 901:
        return None
    words, path_score = best_path(frames, _graph())
    if len(words) < 2:
        return None
    phones = [p for word in words for p in ru_word_acoustic.phones(word)]
    if len(phones) < 5:
        return None
    # Compare the grammatical reconstruction against what the same recording
    # sounds like with *no* grammar. A best legal sentence can still be wrong.
    disagreement = free_phone_disagreement(frames, words)
    loss = (frames.max(axis=1).sum() - path_score) / len(phones)
    if disagreement > .35 or loss > 1.17:
        return None
    first = disagreement <= .23 and loss <= .78
    if other_acoustic is not None:
        worst = _weakest_word(other_acoustic, words)
        if worst >= 2.6:
            return None
        first = first and worst < 1.65
    return {"text":ru_question_language.display(words), "confidence":.96 if first else .85,
            "confirm":not first, "firstPass":bool(first), "source":"ru-ctc"}
