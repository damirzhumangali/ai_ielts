"""Verify compositional lesson questions against independent local CTC recognizers."""
from dataclasses import dataclass
from functools import lru_cache
import numpy as np

import ru_acoustic_confidence as confidence
import ru_ctc
import ru_letter_beam as beam
import ru_letters
import ru_question_language as grammar
import ru_word_acoustic as acoustic


_OPENERS = frozenset(("слушай", "скажи", "подскажи", "кстати", "пожалуйста", "напомни", "сэм", "а", "ну"))
_POLITE = {("можешь", "сказать"), ("можешь", "подсказать")}
# Compare common reduced vowels and devoiced consonants only in the auxiliary
# edit-distance test. The actual CTC alignment still scores every letter.
_SIMILAR = str.maketrans({"ё": "а", "о": "а", "я": "а", "э": "е", "и": "е", "ы": "е",
                          "ю": "у", "й": "", "ь": "", "ъ": "", "з": "с", "ж": "ш",
                          "б": "п", "д": "т", "г": "к", "в": "ф", " ": ""})


def content(words):
    start = 2 if tuple(words[:2]) in _POLITE else 0
    while start < len(words) - 1 and words[start] in _OPENERS:
        start += 1
    return tuple(words[start:])


def _text(words):
    return ru_letters.normalize_text(" ".join(words))


def _spelling(words):
    return [beam.SYMBOLS[c] for c in _text(words)]


def _pronunciation(words):
    return [label for word in words for label in acoustic.phones(word)]


def _relative_error(hypothesis, reference):
    wanted = reference.translate(_SIMILAR)
    return ru_ctc.edit_distance(hypothesis.translate(_SIMILAR), wanted) / max(1, len(wanted))


@lru_cache(maxsize=512)
def _alternatives(words):
    """Legal one-word substitutions, insertions, omissions and explicit polarity rivals."""
    result = {}
    original = content(words)
    arcs, _ = grammar.graph()
    node = 0
    for i in range(len(words) + 1):
        before, after = words[:i], words[i:]
        for word in arcs[node]:
            for seq in (before + (word,) + after, before + (word,) + after[1:]):
                if content(seq) != original and grammar.accepts(seq):
                    kind = "short insertion" if len(seq) > len(words) and len(word) <= 2 else "word"
                    result[seq] = kind
        if not after:
            break
        removed = before + after[1:]
        if content(removed) != original and grammar.accepts(removed):
            result[removed] = "word"
        if after[0] == "не":
            result[removed] = "polarity"
        else:
            if after[0] in {"мне", "на", "мы", "они", "а", "ну", "я", "ты"}:
                result[before + ("не",) + after[1:]] = "polarity"
            if after[0] not in _OPENERS and (not before or before[-1] != "не"):
                result[before + ("не",) + after] = "polarity"
        node = arcs[node][after[0]]
    if words != original:
        for replacement in (("не",), ("я", "не"), ("мы", "не"), ("мне", "не"), ("нет", "не")):
            result[replacement + original] = "polarity"
    result.pop(words, None)
    return tuple((sequence, kind) for sequence, kind in result.items() if sequence)


@dataclass
class Fit:
    disagreement: float
    mean_cost: float
    word_edit: float
    word_cost: float
    window_cost: float
    open_advantage: float
    phone_edit: float
    phone_cost: float
    negation: float
    rival_margins: dict
    onset: int


def _fit(scores, phones, words):
    text = _text(words)
    state = beam.aligned_states(scores, text)
    if state is None:
        return None
    labels, chain, nodes = state
    loss = scores.max(axis=1) - scores[np.arange(len(scores)), chain[nodes]]
    edges = [0]
    for index in np.flatnonzero(labels == beam.SYMBOLS[" "]):
        edges.append(int(np.median(np.flatnonzero(nodes == 2 * index + 1))))
    edges.append(len(scores))
    spelled = text.split()
    start = len(spelled) - len(_text(content(words)).split())
    first_letter = sum(len(word) + 1 for word in spelled[:start])
    first_frame = np.flatnonzero(nodes == 2 * first_letter + 1)[0]
    onset = max(0, int(first_frame) - 3)
    edits, costs = [], []
    for word, left, right in zip(spelled[start:], edges[start:], edges[start + 1:]):
        if len(word) >= 3:
            edits.append(_relative_error(ru_letters.greedy(scores[left:right]), word))
            costs.append(float(loss[left:right].sum()) / len(word))
    if not edits:
        return None
    core_loss = loss[edges[start]:]
    window = min(12, len(core_loss))
    peak = np.convolve(core_loss, np.ones(window) / window, mode="valid").max()

    rivals = _alternatives(tuple(words))
    sequences = [words, *(sequence for sequence, _ in rivals)]
    letter_costs = beam._path_costs(scores, [_spelling(sequence) for sequence in sequences], sum_paths=True)
    phone_ids = [_pronunciation(sequence) for sequence in sequences]
    phone_costs = beam._path_costs(phones, phone_ids, sum_paths=True)
    if not np.isfinite(letter_costs[0] + phone_costs[0]):
        return None
    letter_margins = letter_costs[1:] - letter_costs[0]
    phone_margins = phone_costs[1:] - phone_costs[0]
    margins = {"word": np.inf, "short insertion": np.inf, "polarity": np.inf}
    negation = np.inf
    for (_, kind), letter_delta, phone_delta in zip(rivals, letter_margins, phone_margins):
        margins[kind] = min(margins[kind], float(letter_delta + phone_delta))
        if kind == "polarity":
            negation = min(negation, float(letter_delta))

    # Compare the legal sentence against what the same network hears with the
    # lesson grammar disabled. There is no language-model reward in this test.
    alternatives = [hyp for hyp, _ in beam.decode(scores, beam._lexicon(), width=34)[:4] if hyp != text]
    free_cost = letter_costs[0]
    if alternatives:
        free_cost = beam._path_costs(scores, [_spelling(hyp.split()) for hyp in alternatives], sum_paths=True).min()
    free = phones.argmax(axis=1)
    unique = np.r_[True, free[1:] != free[:-1]]
    spoken = phone_ids[0]
    return Fit(_relative_error(ru_letters.greedy(scores), text), float(loss.sum()) / len(labels),
               max(edits), max(costs), float(peak), float(letter_costs[0] - free_cost) / (len(text) - text.count(" ")),
               ru_ctc.edit_distance(free[(free != 0) & unique].tolist(), spoken) / len(spoken),
               float(phone_costs[0]) / len(spoken), negation, margins, onset)


def _supported(a, b):
    if a is None or b is None:
        return False
    for key, threshold in (("word", 1.4), ("short insertion", 10.), ("polarity", 1.6)):
        first, second = a.rival_margins[key], b.rival_margins[key]
        if min(first, second) < -2.5 or max(first, second) < threshold:
            return False
    for name, lower, upper in (("word_edit", .64, .88), ("word_cost", 2.9, 4.),
                               ("window_cost", 2.25, 2.8), ("disagreement", .48, .80),
                               ("mean_cost", 1.2, 2.1), ("open_advantage", .85, 1.5)):
        first, second = getattr(a, name), getattr(b, name)
        if min(first, second) >= lower or max(first, second) >= upper:
            return False
    return (min(a.phone_edit, b.phone_edit) < .63 and min(a.phone_cost, b.phone_cost) < 3.4
            and min(a.negation, b.negation) > -2 and max(a.negation, b.negation) > 1)


def _prefix_is_plausible(fits, length):
    if any(fit is None for fit in fits) or abs(fits[0].onset - fits[1].onset) > max(12, length * .2):
        return False
    return (min(fit.open_advantage for fit in fits) < 2.
            and max(fit.open_advantage for fit in fits) < 3.2
            and min(fit.rival_margins["polarity"] for fit in fits) > -2.5
            and max(fit.rival_margins["polarity"] for fit in fits) > 1.6)


def _phone_rivals(phones, common):
    words, _ = ru_ctc.best_path(phones, ru_ctc._graph())
    if content(words) != common:
        return None
    rivals = _alternatives(tuple(words))
    sequences = [words, *(seq for seq, _ in rivals)]
    costs = beam._path_costs(phones, [_pronunciation(seq) for seq in sequences], sum_paths=True)
    margins = {"word": np.inf, "short insertion": np.inf, "polarity": np.inf}
    for (_, kind), delta in zip(rivals, costs[1:] - costs[0]):
        margins[kind] = min(margins[kind], float(delta))
    return margins


@lru_cache(maxsize=1)
def _openings():
    return tuple(sorted({tuple((intro + " " + particle).split())
                         for intro in grammar._INTRO for particle in grammar._PARTICLE}))


@lru_cache(maxsize=1)
def _negatable():
    arcs, _ = grammar.graph()
    return frozenset(word for node in arcs if "не" in node for word in arcs[node["не"]])


def polarity_supported(words, phones):
    """Compare the positive and negative readings directly in the phone lattice."""
    if phones is None:
        return True
    rivals = []
    for i, word in enumerate(words):
        if word not in _negatable():
            continue
        if i and words[i - 1] == "не":
            rivals.append(words[:i - 1] + words[i:])
        else:
            rivals.append(words[:i] + ("не",) + words[i:])
            if i and words[i - 1] in {"я", "мне", "мы"}:
                rivals.append(words[:i - 1] + ("не",) + words[i:])
    if not rivals:
        return True
    costs = beam._path_costs(phones, [_pronunciation(path) for path in (words, *rivals)], sum_paths=True)
    return np.isfinite(costs[0]) and costs[1:].min() - costs[0] > np.log(3.)


def prefix_has_content(letters, context_letters, context_phones, onset):
    """An open-lexicon word must beat every polite lead-in on all four readouts."""
    if (onset < 7 or context_letters is None or context_phones is None
            or len(context_letters) != len(context_phones)):
        return False
    allowed = _openings()  # Includes silence.
    decoded = beam.decode(context_letters[:onset], beam._lexicon(), width=36)
    rivals = {tuple(text.split()) for text, _ in decoded[:6]} | {
        ("не",), ("я", "не"), ("мы", "не"), ("не", "знаю"), ("не", "скажи")}
    rivals.difference_update(allowed)
    if not rivals:
        return False
    paths = (*allowed, *sorted(rivals))
    spellings = [_spelling(path) for path in paths]
    sounds = [_pronunciation(path) for path in paths]
    # Check the same competing words with the joint character/phone encoder and
    # two separately trained encoders. Ambiguous openers should stay optional.
    competing = np.ones(len(rivals), dtype=bool)
    for frames, labels in ((context_letters, spellings), (context_phones, sounds),
                           *((frames, spellings) for frames in letters)):
        costs = beam._path_costs(frames[:onset], labels, sum_paths=True)
        competing &= costs[:len(allowed)].min() - costs[len(allowed):] > np.log(1000.)
        if not competing.any():
            return False
    return True


def _agreed_core(letters, phones, paths, fits, common, context_letters, context_phones):
    if len(common) < 3 or sum(map(len, common)) < 10 or any(fit is None for fit in fits):
        return False
    same_opening = paths[0] == paths[1]
    if same_opening and context_letters is None:
        return False
    core_fits = []
    if _prefix_is_plausible(fits, len(phones)):
        core_fits = [_fit(scores[fit.onset:], phones[fit.onset:], common)
                     for scores, fit in zip(letters, fits)]
        if not same_opening and _supported(*core_fits):
            return True
    if context_letters is None or len(context_letters) != len(phones):
        return False
    words, _ = ru_ctc.best_path(context_letters, beam._lesson_graph())
    if content(words) != common:
        return False
    trained_phone_head = context_phones is not None
    context_phones = phones if context_phones is None else context_phones
    full = _fit(context_letters, context_phones, words)
    if full is None:
        return False
    if core_fits and full.rival_margins["polarity"] > 0 and full.open_advantage < 1.8:
        third = _fit(context_letters[full.onset:], context_phones[full.onset:], common)
        if any(_supported(fit, third) for fit in core_fits):
            return True
    if not trained_phone_head:
        return False
    all_fits = [*fits, full]
    if sum(fit.rival_margins["polarity"] >= 0 for fit in all_fits) < 2:
        return False
    onsets = [fit.onset for fit in all_fits]
    if max(onsets) - min(onsets) > max(16, .25 * len(phones)):
        return False
    # Each encoder may place a disputed discourse marker at a different point.
    # The semantic slots, their order, polarity, and quantities must all match.
    scoped = [scores[t:] for scores, t in zip([*letters, context_letters], onsets)]
    phone_views = [phones[int(np.median(onsets)):], context_phones[onsets[2]:]]
    features = confidence.vector(scoped, phone_views, _text(common))
    return confidence.supported(features, _phone_rivals(context_phones, common))


def propose(observed, phones, *, context_letters=None, context_phones=None):
    if observed is None or phones is None or not 12 <= len(phones) <= 901:
        return None
    letters = [ru_letters.log_probabilities(observed[::2], weights)
               for weights in (beam._weights(), beam._verification_weights())]
    paths = [ru_ctc.best_path(scores, beam._lesson_graph())[0] for scores in letters]
    common = content(paths[0])
    if (common != content(paths[1]) or len(common) < 2 or sum(map(len, common)) < 9
            or sum(len(word) >= 3 and word not in _OPENERS for word in common) < 2):
        return None
    fits = [_fit(scores, phones, path) for scores, path in zip(letters, paths)]
    if not _supported(*fits) and not _agreed_core(letters, phones, paths, fits, common,
                                                 context_letters, context_phones):
        return None
    onset = int(np.median([fit.onset for fit in fits]))
    if context_phones is not None and not polarity_supported(common, context_phones[onset:]):
        return None
    if prefix_has_content(letters, context_letters, context_phones, onset):
        return None
    words = paths[0] if paths[0] == paths[1] else common
    return {"text": grammar.display(words), "source": "ru-lesson-consensus", "confidence": .96,
            "firstPass": True, "confirm": False}
