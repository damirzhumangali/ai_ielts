"""Local Russian phone acoustic model and connected-word Viterbi search."""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import re

import numpy as np

import multispeaker_acoustic
import ru_question_language
import russian_synthesis
import starter

MODEL = Path(__file__).resolve().parent / "models" / "ru_word_acoustic.npz"
# These broad categories also provide an initialization using the tutor's
# English phone recognizer. Russian emissions are learned from Russian audio.
ENGLISH = {
    "_": "pau", "а": "aa ah ax", "о": "ao ow", "у": "uw uh", "ы": "ih ax",
    "и": "iy ih", "э": "eh ae", "ə": "ax ah", "й": "y iy", "л": "l", "м": "m", "н": "n",
    "р": "r d", "б": "b", "п": "p", "в": "v", "ф": "f", "г": "g", "к": "k",
    "д": "d", "т": "t", "с": "s", "з": "z", "ж": "zh sh", "ш": "sh", "щ": "sh ch",
    "ц": "s t", "ч": "ch", "х": "hh k",
}
LABELS = tuple(ENGLISH)
SILENCE = 0
_OFFSETS = (-6, -3, -1, 0, 1, 3, 6)
_NEGATIVE = -1.e8


# Accents distinguish unstressed vowels that reduce in connected speech.
_MARKED = """
амбрЕлла англИйский англИйское англИйском билЕт БразИлии БразИлия
валЮта валЮту вОду врачОм вЫучить ГермАнии ГермАния готОвить
дЕсяти дОброе Индии Индия инженЕром испАнии испАния итАлии итАлия
КазахстАн КазахстАна КазахстАне каковА КанАда КанАде КанАды киломЕтрах
КитАе КитАй КитАя континЕнте копИть материкЕ мечтАю миллилИтров
миллионЕром минУт минУтах мУзыка музыкАнтом мУзыку назовИ назывАется
напОмни научИться нахОдится начАть начинАть означАет остановИ
отклАдывать переведИ перевОдится ПерУ пилОтом пОваром повторИ
пожАлуйста подсказАть подскажИ путешЕствовать
разговОрный разбогатЕть разговОр произношЕние рисовАть секундАх сегОдня
стАть столИца столИцей столИцу ТУрции ТУрция улУчшить учИтелем
учИть футбОл хотИм хочУ худОжником часАх чегО читАть шАхматы
явлЯется япОнии япОния подготОвиться программИстом
"""
_ACCENTS = {}
for _token in _MARKED.split():
    for _pos, _ch in enumerate(_token):
        if _ch in "АЕЁИОУЫЭЮЯ":
            _ACCENTS[_token.lower()] = _token.lower()[:_pos + 1] + "\u0301" + _token.lower()[_pos + 1:]
            break


@lru_cache(maxsize=12000)
def phones(word):
    # Word-final в is normally devoiced; as a proclitic it attaches to the
    # following noun and is most often voiced instead.
    if word == "в":
        return (LABELS.index("в"),)
    return tuple(LABELS.index(p.sound) for piece in re.findall(r"[а-яё]+", word.lower())
                 for p in russian_synthesis._phones(_ACCENTS.get(piece, piece)) if p.sound in ENGLISH)


def observations(samples, warp=1.):
    spectrum = starter._spectrum(samples)
    if warp != 1.:
        # Warp speech formants while preserving frame timing for supervision.
        original = np.arange(spectrum.shape[1])
        locations = np.clip(original * warp, 0, len(original) - 1.001)
        left = locations.astype(int)
        weight = locations - left
        spectrum = spectrum[:, left] * (1 - weight) + spectrum[:, left + 1] * weight
    mel = multispeaker_acoustic.mel_features(spectrum)
    english = multispeaker_acoustic.scores(spectrum)
    # Square-root posteriorgrams are less sensitive to speaker timbre than
    # log-spectrum alone and retain evidence from several plausible phones.
    observed = np.column_stack((mel, np.exp(.5 * english))).astype("f")
    return observed, english


def context(observed):
    padded = np.pad(observed, ((6, 6), (0, 0)), mode="edge")
    return np.column_stack([padded[6 + offset:6 + offset + len(observed)] for offset in _OFFSETS])


def initial_scores(english):
    source = list(multispeaker_acoustic._model()["labels"])
    return np.column_stack([english[:, [source.index(p) for p in values.split()]].max(axis=1)
                            for values in ENGLISH.values()]).astype("f")


def emissions(observed, weights):
    values = context((observed - weights["mean"]) / weights["scale"])
    for i in range(2):
        values = np.maximum(values @ weights[f"w{i}"] + weights[f"b{i}"], 0.)
    logits = values @ weights["w2"] + weights["b2"]
    logits -= logits.max(axis=1, keepdims=True)
    return logits - np.log(np.exp(logits).sum(axis=1, keepdims=True))


@dataclass(frozen=True)
class Trellis:
    labels: np.ndarray
    previous: np.ndarray
    beginnings: np.ndarray
    origins: np.ndarray
    particle_penalty: np.ndarray
    pauses: np.ndarray
    ends: np.ndarray
    groups: np.ndarray
    repeats: np.ndarray
    finals: np.ndarray
    word_at: dict
    owner: np.ndarray


def trellis(arcs, finals):
    """Each arc emits word phones. Silence is optional at every word boundary."""
    count = len(arcs)
    pauses = np.arange(count)
    labels = [SILENCE] * count
    previous = list(pauses)
    beginnings, origins, word_at = [], [], {}
    incoming = [[i] for i in pauses]
    for src, choices in enumerate(arcs):
        for word, dst in choices.items():
            path = phones(word)
            if not path:
                continue
            i = len(labels)
            beginnings.append(i)
            origins.append(src)
            word_at[i] = word
            labels.extend(path)
            previous.extend(range(i - 1, i + len(path) - 1))
            incoming[dst].append(len(labels) - 1)
    sizes = np.array(list(map(len, incoming)))
    groups = np.r_[0, np.cumsum(sizes)[:-1]]
    owner = np.full(len(labels), -1, dtype="i2")
    for node in beginnings:
        owner[node:node + len(phones(word_at[node]))] = node
    ends = np.concatenate(incoming)
    return Trellis(np.array(labels), np.array(previous), np.array(beginnings), np.array(origins),
                   np.array([5. if word_at[i] == "ну" else 0. for i in beginnings], dtype="f"), pauses,
                   ends, groups, np.repeat(np.arange(count), sizes), np.array(sorted(finals)), word_at, owner)


@lru_cache(maxsize=1)
def _grammar():
    return trellis(*ru_question_language.graph())


def search(frames, graph, *, backtrace=False, exclude="", word_cost=6.5, return_nodes=False):
    """Score all graph paths jointly, retaining a predecessor for exact backtracking."""
    n = len(graph.labels)
    scores = np.full(n, _NEGATIVE, np.float32)
    scores[0] = 0.
    nodes = np.arange(n, dtype="i2")
    parents = graph.previous.astype("i2").copy()
    roots = graph.beginnings
    word_costs = word_cost + graph.particle_penalty
    if exclude:
        word_costs[[graph.word_at[i] == exclude for i in roots]] = 1.e7
    history = np.empty((len(frames), n), dtype="i2") if backtrace else None
    for t, frame in enumerate(frames):
        exits = scores[graph.ends]
        best = np.maximum.reduceat(exits, graph.groups)
        advances = scores[graph.previous] - .36
        advances[roots] = best[graph.origins] - word_costs
        advances[graph.pauses] = best - .4
        stays = scores - .16
        if backtrace:
            exiting = np.minimum.reduceat(np.where(exits == best[graph.repeats], graph.ends, n), graph.groups)
            parents[roots] = exiting[graph.origins]
            parents[graph.pauses] = exiting
            history[t] = np.where(advances > stays, parents, nodes)
        scores = np.maximum(stays, advances) + frame[graph.labels]
    final = np.isin(graph.repeats, graph.finals)
    terminals = graph.ends[final]
    current = terminals[np.argmax(scores[terminals])]
    score = float(scores[current])
    if not backtrace:
        return score
    traced = np.empty(len(frames), dtype=int)
    words = []
    for t in range(len(frames) - 1, -1, -1):
        traced[t] = current
        parent = history[t, current]
        if parent != current and current in graph.word_at:
            words.append(graph.word_at[current])
        current = parent
    return score, words[::-1], traced if return_nodes else graph.labels[traced]


@lru_cache(maxsize=1)
def _model():
    with np.load(MODEL, allow_pickle=False) as data:
        return {key: value.astype("f") for key, value in data.items()}


def analysis(samples, weights=None):
    clean = starter.prepare_mic(samples)
    if clean is None or len(clean) < 2400:
        return None, None
    observed, english = observations(clean)
    weights = _model() if weights is None else weights
    frames = emissions(observed, weights)
    source = initial_scores(english)
    return .92 * frames + .08 * np.maximum(source, -7.), observed


def frame_scores(samples, weights=None):
    return analysis(samples, weights)[0]


def evidence_from_scores(frames):
    if frames is None:
        return None
    graph = _grammar()
    score, words, traced = search(frames, graph, backtrace=True, return_nodes=True)
    aligned = graph.labels[traced]
    if not words or score <= _NEGATIVE / 2:
        return None
    chosen = frames[np.arange(len(frames)), aligned]
    voiced = aligned != SILENCE
    if voiced.sum() < 8:
        return None
    maximum = frames.max(axis=1)
    loss = float((maximum - chosen)[voiced].mean())
    fit = float(chosen[voiced].mean())
    owners = graph.owner[traced]
    losses = maximum - chosen
    local_losses = [float(losses[owners == owner].sum() / max(12, (owners == owner).sum()))
                    for owner in np.unique(owners[voiced])]
    worst = max(local_losses)
    alternatives = list(dict.fromkeys([words[-1], *[w for w in words if len(w) > 3][:2], words[0]]))
    if "не" in words and "не" not in alternatives:
        alternatives.append("не")
    rival = max(search(frames, graph, exclude=word) for word in alternatives)
    if "не" not in words:
        # A rival containing every winning word plus a negation survives
        # exclusions of individual words. Compare it on precisely the same audio.
        for i in range(len(words)):
            negative = words[:i] + ["не"] + words[i:]
            if ru_question_language.accepts(" ".join(negative)):
                linear = [{w: j + 1} for j, w in enumerate(negative)] + [{}]
                rival = max(rival, search(frames, trellis(linear, {len(negative)})))
    margin = (score - rival) / max(voiced.sum(), 1)
    return {"text":ru_question_language.display(words), "words":words, "loss":loss, "fit":fit,
            "margin":float(margin), "worst":worst, "frames":int(voiced.sum()), "duration":len(frames) / 100}


def recognize_from_scores(frames):
    evidence_in_turn = evidence_from_scores(frames)
    if not evidence_in_turn:
        return {"text":"", "confidence":0., "reason":"silence"}
    item = evidence_in_turn
    # The whole-turn mean can look convincing when one important noun is
    # wrong. Require both a good global fit and support for each emitted word.
    clear = item["loss"] < .42 and item["margin"] >= .12
    distinctive = len(item["words"]) >= 4 and item["loss"] < .60 and item["margin"] >= .32
    first = (clear or distinctive) and item["fit"] > -1.33 and item["worst"] < 1.28
    plausible = (item["loss"] < .75 and item["worst"] < 1.85 and item["fit"] > -1.55
                 and (item["margin"] >= .07 or (item["loss"] < .30 and item["margin"] > .018)))
    if not first and not plausible:
        return {"text":"", "confidence":0., "reason":"unknown"}
    return {"text":item["text"], "confidence":.96 if first else .84,
            "confirm":not first, "firstPass":first, "source":"ru-word-acoustic"}


def recognize(wav):
    return recognize_from_scores(frame_scores(starter.read_wav(wav, max_seconds=16)))
