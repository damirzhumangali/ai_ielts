"""A bilingual extractive reader trained locally on learner stories."""
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import re

import numpy as np

import story_reader_features as features
from story_reader_contrast import ClauseEvidence, CONTRAST_FEATURES, numeric_pair


ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "models" / "story_reader_events.pt"
MAX_WORDS = 256
MAX_ANSWER_WORDS = 20
BOUNDARY = {".", "!", "?", ";", "…"}
PUNCT = re.compile(r"^[^\w]+$")
_CLOSING_QUOTE = {"»": "«", "”": "“", '"': '"', "’": "‘"}


class WordPieces:
    """Learn byte-pair merges within words. Runtime uses the same ordered merges."""

    def __init__(self, alphabet, merges):
        self.alphabet = list(alphabet)
        self.merges = [tuple(pair) for pair in merges]
        self.ranks = {pair: i for i, pair in enumerate(self.merges)}
        pieces = dict.fromkeys([*self.alphabet, *(a + b for a, b in self.merges)])
        self.ids = {piece: i + 2 for i, piece in enumerate(pieces)}

    @classmethod
    def train(cls, texts, limit=640):
        counts = Counter(tuple("▁" + m[0].casefold()) for text in texts for m in features.tokens(text))
        alphabet = sorted({c for word in counts for c in word})
        merges = []
        while len(alphabet) + len(merges) < limit:
            pairs = Counter()
            for word, count in counts.items():
                for pair in zip(word, word[1:]):
                    pairs[pair] += count
            if not pairs:
                break
            pair, support = pairs.most_common(1)[0]
            if support < 2:
                break
            merges.append(pair)
            updated = Counter()
            for word, count in counts.items():
                updated[cls._merge(word, pair)] += count
            counts = updated
        return cls(alphabet, merges)

    @staticmethod
    def _merge(word, pair):
        result = []
        i = 0
        while i < len(word):
            if word[i:i + 2] == pair:
                result.append(pair[0] + pair[1])
                i += 2
            else:
                result.append(word[i])
                i += 1
        return tuple(result)

    @lru_cache(maxsize=12000)
    def encode(self, word):
        pieces = tuple("▁" + word.casefold())
        while len(pieces) > 1:
            pair = min(zip(pieces, pieces[1:]), key=lambda p: self.ranks.get(p, float("inf")))
            if pair not in self.ranks:
                break
            pieces = self._merge(pieces, pair)
        return [self.ids.get(p, 1) for p in pieces[:12]]


@dataclass
class Reading:
    pieces: np.ndarray
    tags: np.ndarray
    question: np.ndarray
    question_size: int
    spans: np.ndarray
    context: np.ndarray
    origins: list
    word_origins: list
    story: list
    numeric_pairs: list


_FUNCTION_WORDS = set("""a an the of in on at for to from by with and but so that this it
    i my your you we our did do does was were is are have has had who what which why how when where
    я мы ты мой твой наш он она оно это этот что кто почему где как когда сколько который и но а же
    в во на у с со к от для по из за был была были было""".split())


def _keys(matches):
    return [features.key(m[0]) if m[0].casefold() not in _FUNCTION_WORDS and not PUNCT.fullmatch(m[0]) else ""
            for m in matches]


def encode(question, history, tokenizer):
    q = features.tokens(question)[:60]
    if not q:
        return None
    # Keep the most recent turns within the token budget; all offsets stay tied
    # to a specific learner turn even when an older long answer is truncated.
    turns = []
    remaining = MAX_WORDS - len(q)
    for idx in reversed(range(max(0, len(history) - 5), len(history))):
        matches = features.tokens(history[idx])[-remaining:]
        if matches:
            turns.append((idx, matches))
            remaining -= len(matches)
        if remaining == 0:
            break
    turns.reverse()
    if not turns:
        return None
    qkeys = set(_keys(q)) - {""}
    qtags = features.token_features(q)
    token_tags = [np.column_stack((qtags, np.tile([1., 0., 0., 0.], (len(q), 1))))]
    strings = [m[0] for m in q]
    spans, context, origins = [], [], []
    query_features = features.question_features(question)
    money = query_features[features.QUESTION_FEATURES.index("money")]
    pairs = []
    word_origins = [None] * len(q)
    for order, (turn_index, words) in enumerate(turns):
        start = len(strings)
        strings.extend(m[0] for m in words)
        word_origins.extend((turn_index, m.start(), m.end()) for m in words)
        keys = _keys(words)
        clauses = ClauseEvidence(words, keys, q, qkeys)
        overlap = np.array([float(bool(w) and w in qkeys) for w in keys])
        recent = (order + 1) / len(turns)
        tags = features.token_features(words)
        token_tags.append(np.column_stack((tags, np.zeros(len(words)),
                                           np.full(len(words), recent), np.arange(len(words)) / len(words), overlap)))
        turn_match = len(set(keys) & qkeys) / max(1, len(qkeys))
        cuts = [0] + [i + 1 for i, m in enumerate(words) if m[0] in BOUNDARY]
        if cuts[-1] != len(words):
            cuts.append(len(words))
        span_start = len(spans)
        for lo, hi in zip(cuts, cuts[1:]):
            sentence_match = len(set(keys[lo:hi]) & qkeys) / max(1, len(qkeys))
            for i in range(lo, hi):
                if PUNCT.fullmatch(words[i][0]):
                    continue
                for j in range(i, min(i + MAX_ANSWER_WORDS, hi)):
                    if PUNCT.fullmatch(words[j][0]):
                        opening = _CLOSING_QUOTE.get(words[j][0])
                        if not opening or not any(m[0] == opening for m in words[i:j]):
                            continue
                    size = j - i + 1
                    spans.append((start + i, start + j, start + max(i - 1, lo), start + min(j + 1, hi - 1),
                                  start + max(lo, i - 6), start + min(hi - 1, j + 6)))
                    context.append((np.log1p(size) / 3, size == 1, recent, i / max(1, len(words) - 1),
                                    j / max(1, len(words) - 1), i == lo, j + 1 == hi or words[j + 1][0] in BOUNDARY,
                                    turn_match, sentence_match, overlap[max(lo, i-5):i].sum() / 5,
                                    overlap[j+1:min(hi, j+6)].sum() / 5, overlap[i:j+1].mean(),
                                    any(m[0] == "," for m in words[i:j+1]), *clauses.span(i, j)))
                    origins.append((turn_index, words[i].start(), words[j].end()))
        if money and -1 in clauses.alignment and 1 in clauses.alignment:
            indices = {(s[0] - start, s[1] - start): k for k, s in enumerate(spans[span_start:], span_start)}
            pairs.extend(numeric_pair(words, tags, clauses, indices, features.TOKEN_FEATURES))
    if not spans:
        return None
    pieces = np.zeros((len(strings), 12), dtype=np.int64)
    for i, word in enumerate(strings):
        ids = tokenizer.encode(word)
        pieces[i, :len(ids)] = ids
    return Reading(pieces, np.concatenate(token_tags).astype("float32"), query_features, len(q),
                   np.asarray(spans, dtype=np.int64), np.asarray(context, dtype="float32"), origins, word_origins, history, pairs)


@lru_cache(maxsize=1)
def _load():
    if not MODEL.is_file():
        return None
    try:
        import torch
        from story_reader_net import SpanReader
    except ImportError:
        return None
    data = torch.load(MODEL, map_location="cpu", weights_only=True)
    if (data["feature_names"] != list(features.TOKEN_FEATURES)
            or data["question_names"] != list(features.QUESTION_FEATURES)
            or data.get("contrast_names") != list(CONTRAST_FEATURES)):
        raise ValueError("Story reader weights and feature schema differ")
    tokenizer = WordPieces(data["alphabet"], data["merges"])
    model = SpanReader(len(tokenizer.ids) + 2)
    model.load_state_dict(data["weights"])
    return tokenizer, model.eval(), data["threshold"]


def _narrator_question(question, history):
    """Resolve second person in a retrospective question about the storyteller."""
    story = " ".join(history[-5:]).casefold()
    if (not re.search(r"\b(?:я|мне|мой|моя|i|my)\b", story)
            or re.search(r"\b(?:ты|тебя|тебе|твой|you|your)\b", story)
            or re.search(r"\b(?:сэм|sam)\b", question, re.I)):
        return None
    if re.search(r"\bты\s+[а-яё-]+л[аи]?(?:ся|сь)?\b", question, re.I):
        alternate = re.sub(r"\bты\b", "я", question, count=1, flags=re.I)
    elif re.search(r"\b(?:did|had|were) you\b", question, re.I):
        alternate = re.sub(r"\b(did|had|were) you\b", lambda m: ("was" if m[1].lower() == "were" else m[1]) + " I",
                           question, count=1, flags=re.I)
    else:
        return None
    # Shared story vocabulary is required before treating "you" as the narrator.
    if (set(_keys(features.tokens(question))) & set(_keys(features.tokens(story)))) - {""}:
        return alternate
    return None


def _arrival_question(question):
    # Keep the traveller, destination and time when rephrasing the question.
    forms = {"приехал": "добрался", "приехала": "добралась", "приехали": "добрались",
             "доехал": "добрался", "доехала": "добралась", "доехали": "добрались"}
    match = re.match(r"^на ч[её]м (я|мы|ты|вы) (приехал[аи]?|доехал[аи]?)\b", question.strip(), re.I)
    if match:
        return f"Как {match[1].lower()} {forms[match[2].lower()]}" + question.strip()[match.end():]
    return None


def predict(question, history):
    """Return the first ranked extract, or an explicit abstention. Never consult labelled training examples."""
    if not history or not question.strip():
        return None
    loaded = _load()
    if loaded is None:
        return None
    import torch
    from story_reader_net import batch, decoding_scores
    tokenizer, model, threshold = loaded
    reading = encode(question, list(history), tokenizer)
    if reading is None:
        return None
    @torch.inference_mode()
    def best_span(item):
        ranks, null = model(*batch([item]))
        value, best = decoding_scores(ranks, [item])[0].max(0)
        return item.origins[int(best)], float(value - null[0])

    origin, margin = best_span(reading)
    from story_event_reply import realize
    turn, left, right = origin
    expanded = realize(question, reading.story[turn], left, right)
    agreement = None
    if margin < threshold:
        alternate = _narrator_question(question, reading.story)
        basis = "perspectiveAgreement"
        if alternate is None and expanded:
            alternate = _arrival_question(question)
            basis = "arrivalAgreement"
    if margin < threshold and alternate:
        other = encode(alternate, reading.story, tokenizer)
        if other is not None:
            other_origin, other_margin = best_span(other)
            if other_origin == origin and other_margin >= threshold:
                agreement, margin = basis, other_margin
    if margin < threshold:
        text = ("В твоём рассказе не нашёл этой детали." if re.search("[а-яё]", question, re.I)
                else "I couldn't find that detail in your story.")
        return {"text": text, "answerable": False, "score": margin, "threshold": threshold}
    from story_reply import _display
    quote = reading.story[turn][left:right]
    ru = bool(re.search("[а-яё]", quote, re.I))
    line = expanded or _display(quote, ru)
    line = line[:1].upper() + line[1:]
    return {"text": line.rstrip(".!?") + ".", "answerable": True, "score": margin, "threshold": threshold,
            "turn": turn, "start": left, "end": right, "quote": quote,
            **({agreement: True} if agreement else {})}
