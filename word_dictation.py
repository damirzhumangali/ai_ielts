"""Local word-loop speech decoder using the tutor's acoustic model and trained n-grams."""
from collections import defaultdict
from functools import lru_cache
import gzip
import json
from pathlib import Path
import threading

import numpy as np

import multispeaker_acoustic
import pronunciation
import starter


MODEL = Path(__file__).resolve().parent / "models/talk_words.json.gz"
ACOUSTIC = MODEL.with_name("talk_acoustic.npz")
CONFIRM_ACOUSTIC = MODEL.with_name("talk_confirmation.npz")
QUESTION = {"what", "what's", "which", "how", "why", "when", "where", "who", "whose", "can",
            "could", "did", "does", "do", "is", "are", "would", "should", "will", "have"}
QUESTION.update({"where's", "who's", "how's", "when's", "isn't", "aren't", "can't", "won't", "don't", "doesn't"})
PROPER = {"english", "french", "spanish", "german", "russian", "chinese", "japanese", "american", "british",
          "london", "almaty", "astana", "madrid", "paris", "berlin", "tokyo",
          "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"}
NEGATIVE = -1.e8


@lru_cache(maxsize=1)
def _acoustic_model():
    with np.load(ACOUSTIC) as data:
        return dict(data)


@lru_cache(maxsize=1)
def _confirmation_model():
    with np.load(CONFIRM_ACOUSTIC) as data:
        return {key: value.astype("f") if value.dtype == np.float16 else value for key, value in data.items()}


def context_features(samples, offsets, warp=1., normalize=0.):
    return _context(starter._spectrum(samples), offsets, warp, normalize)


def _context(spectrum, offsets, warp, normalize):
    cepstra = starter._features_from_spectrum(spectrum, warp)[:, 28:42]
    if normalize:
        # Estimate microphone colour from voiced passages, omitting the quiet edges.
        speech = cepstra[:, -1] > -3.
        if speech.any():
            cepstra[:, :-1] -= normalize * cepstra[speech, :-1].mean(axis=0)
    indexes = np.arange(len(cepstra))[:, None] + offsets
    return cepstra[np.clip(indexes, 0, len(cepstra) - 1)].reshape(len(cepstra), -1)


def acoustic_scores(samples, model, warp=1.):
    return _acoustic_frames(starter._spectrum(samples), model, warp)


def _acoustic_frames(spectrum, model, warp=1.):
    features = _context(spectrum, model["offsets"], warp, model.get("normalize", 0.))
    activations = np.clip((features - model["mean"]) / model["scale"], -7, 7)
    for layer in range(4):
        activations = activations @ model[f"w{layer}"] + model[f"b{layer}"]
        if layer < 3:
            np.maximum(activations, 0., out=activations)
    activations -= activations.max(axis=1, keepdims=True)
    return activations - np.log(np.exp(activations).sum(axis=1, keepdims=True))


def short_confirmation(samples, competitors):
    """Recover a brief yes/no only when three acoustic views agree against all competitors."""
    model = _confirmation_model()
    labels = model["labels"].tolist()
    matches = []
    for warp in (1., .9, 1.1):
        match = starter._phrase_match(acoustic_scores(samples, model, warp), labels, competitors)
        if not match or match[0] not in {"No.", "Yes."} or match[1] > 2.1 or match[2] < .55:
            return None
        if matches and matches[0][0] != match[0]:
            return None
        matches.append(match)
    if np.mean([item[1] for item in matches]) > 2. or matches[0][2] < .8:
        return None
    return {"text": matches[0][0], "confidence": round(min(.95, .5 + .6 * min(item[2] for item in matches)), 3)}


class WordTransitions:
    """Sparse interpolated n-grams; keep dense rows only for words currently in the search."""

    def __init__(self, data, reverse=False):
        self.unigram = np.array(data["uni"], dtype="f") + .25
        self.unigram /= self.unigram.sum()
        self.bigrams = self._counts(self._grams(data, "bi", reverse))
        self.trigrams = self._counts(self._grams(data, "tri", reverse))
        self.fourgrams = self._counts(self._grams(data, "four", reverse))

    @staticmethod
    def _grams(data, order, reverse):
        if not reverse:
            yield from data.get(order, ())
            return
        for *words, count in data.get(order, ()):
            if words[:2] != [0, 0]:
                yield (*reversed(words), count)
        # Training pads only the start with two boundaries. Recreate that
        # padding for the opposite direction from the forward ending counts.
        if order in {"tri", "four"}:
            shorter = "bi" if order == "tri" else "tri"
            for *words, count in data[shorter]:
                if words[-1] == 0 and words[-2] and (order == "four" or count >= 3):
                    yield (0, *reversed(words), count)

    @staticmethod
    def _counts(rows):
        grouped = defaultdict(list)
        for *context, dest, count in rows:
            grouped[tuple(context)].append((dest, count))
        return {ctx: np.asarray(values, dtype=np.int32).T for ctx, values in grouped.items()}

    @lru_cache(maxsize=256)
    def bigram(self, word):
        row = self.bigrams.get((word,))
        probs = self.unigram.copy()
        if row is not None:
            dest, freq = row
            probs *= 1. + .75 * len(dest)
            probs[dest] += freq
        probs /= probs.sum()
        return np.log(probs)

    @lru_cache(maxsize=1024)
    def trigram(self, first, second):
        row = self.trigrams.get((first, second))
        if row is None:
            return None
        dest, freq = row
        backoff = 2.5 + .75 * len(dest)
        total = freq.sum() + backoff
        prob = (freq + backoff * np.exp(self.bigram(second)[dest])) / total
        return float(np.log(backoff / total)), dest, np.log(prob).astype("f")

    @lru_cache(maxsize=256)
    def search_row(self, older, previous, word):
        """The beam may revisit the same three-word history on many audio frames."""
        local = self.trigram(previous, word)
        longer = self.fourgrams.get((older, previous, word))
        row = self.bigram(word)
        if local is None and longer is None:
            return row
        row = row.copy()
        if local is not None:
            backoff, dest, weight = local
            row += backoff
            row[dest] = weight
        if longer is not None:
            dest, freq = longer
            blend = 4. + len(dest)
            total = freq.sum() + blend
            weights = np.log((freq + blend * np.exp(row[dest])) / total)
            row += np.log(blend / total)
            row[dest] = weights
        return row

    def endings(self):
        # All words can end a sentence via backoff, including unfamiliar pairs.
        scores = []
        for word in range(1, len(self.unigram)):
            row = self.bigrams.get((word,))
            if row is None:
                scores.append(self.unigram[0])
            else:
                dest, freq = row
                backoff = 1. + .75 * len(dest)
                scores.append((freq[dest == 0].sum() + backoff * self.unigram[0]) / (freq.sum() + backoff))
        return np.log(np.asarray(scores, dtype="f"))

    def next_score(self, history, target):
        prior, previous, word = (0, 0, 0, *history)[-3:]
        score = self.bigram(word)[target]
        if not history:
            return score
        tri = self.trigram(previous, word)
        if tri is not None:
            backoff, dest, values = tri
            matching = values[dest == target]
            score = matching[0] if len(matching) else score + backoff
        four = self.fourgrams.get((prior, previous, word))
        if four is not None:
            dest, freq = four
            blend = 4. + len(dest)
            score = np.log((freq[dest == target].sum() + blend * np.exp(score)) / (freq.sum() + blend))
        return score


_language_lock = threading.Lock()


@lru_cache(maxsize=6)
def _load_language(model_path, reverse):
    with gzip.open(model_path, "rt", encoding="utf8") as stream:
        data = json.load(stream)
    return data["words"], WordTransitions(data, reverse)


def language_model(model_path, reverse=False):
    # A microphone request can arrive while the opening prompt is warming this index.
    with _language_lock:
        return _load_language(model_path, reverse)


@lru_cache(maxsize=2)
def _graph(model_path=MODEL):
    words, language = language_model(model_path)
    labels = _acoustic_model()["labels"].tolist()
    index = {phone: i for i, phone in enumerate(labels)}
    # Full and reduced pronunciations share one language-model word and history.
    variants = {word: [tuple(starter.phones(word))] for word in words[1:]}
    with gzip.open(pronunciation.DICTIONARY, "rt", encoding="ascii") as dictionary:
        for line in dictionary:
            spelling, _, raw = line.partition(" ")
            word = spelling.partition("(")[0]
            if word in variants:
                phones = tuple("ax" if p == "AH0" else p.rstrip("012").lower()
                               for p in raw.partition("#")[0].split())
                if phones not in variants[word]:
                    variants[word].append(phones)
    reductions = {"you": "y ax", "your": "y er", "was": "w ax z", "is": "ax z",
                  "could": "k ax d", "would": "w ax d", "can": "k ax n",
                  "and": "ax n", "them": "dh ax m", "from": "f r ax m"}
    for word, phones in reductions.items():
        if word in variants and tuple(phones.split()) not in variants[word]:
            variants[word].append(tuple(phones.split()))
    seq = []
    word_ids = []
    for word_id, word in enumerate(words[1:], 1):
        for variant in variants[word]:
            seq.append(np.repeat([index[p] for p in variant], 2))
            word_ids.append(word_id)
    first_variant = np.cumsum([0, *(len(v) for v in variants.values())])
    lengths = np.asarray([len(s) for s in seq])
    ends = np.cumsum(lengths) - 1
    starts = ends - lengths + 1
    return (words, language, language.endings(), np.concatenate(seq), starts, ends, index["pau"],
            np.asarray(word_ids), first_variant)


@lru_cache(maxsize=2)
def _reverse_graph(model_path=MODEL):
    base = _graph() if model_path == MODEL else _graph(model_path)
    words, _, _, labels, starts, ends, silence, word_ids, first_variant = base
    _, language = language_model(model_path, reverse=True)
    positions = np.repeat(starts + ends, ends - starts + 1) - np.arange(len(labels))
    return words, language, language.endings(), labels[positions], starts, ends, silence, word_ids, first_variant


def _search(frames, lm_weight=6.5, beam=12, with_cost=False, reverse=False, *, graph=None, alternatives=0):
    if graph is None:
        graph = _reverse_graph() if reverse else _graph()
    words, language, endings, labels, starts, ends, silence, word_ids, first_variant = graph
    n = len(words)
    score = np.full(len(labels), NEGATIVE, dtype="f")
    link = np.full(len(labels), -1, dtype=np.int32)
    history = np.full((len(frames), n), -1, dtype=np.int32)
    score[starts] = lm_weight * language.bigram(0)[word_ids] + frames[0, labels[starts]]
    for t, frame in enumerate(frames[1:], 1):
        variant_scores = score[ends]
        completed = np.maximum.reduceat(variant_scores, first_variant[:-1])
        best = np.argpartition(completed, -beam)[-beam:]
        live = best[completed[best] > NEGATIVE / 2]
        entry_score = None
        if len(live):
            ids = live + 1
            terminals = [a if b == a + 1 else a + np.argmax(variant_scores[a:b])
                         for a, b in zip(first_variant[live], first_variant[live+1])]
            history[t-1, ids] = link[ends[terminals]]
            parents = history[t-1, ids]
            grandparents = np.where(parents >= 0, history.ravel()[parents], -1)
            previous = np.where(parents >= 0, parents % n, 0)
            older = np.where(grandparents >= 0, grandparents % n, 0)
            lm = np.stack([language.search_row(a, b, word) for a, b, word in zip(older, previous, ids)])
            values = completed[live, None] + lm_weight * lm[:, 1:] - 1.1
            rows = np.argmax(values, axis=0)
            entry_score = np.max(values, axis=0)
            entry_link = (t-1) * n + ids[rows]
        emission = frame[labels]
        stay = score + np.maximum(emission, frame[silence] - .22)
        advance = np.roll(score, 1)
        prev = np.roll(link, 1)
        if entry_score is None:
            advance[starts] = NEGATIVE
        else:
            advance[starts] = entry_score[word_ids-1]
            prev[starts] = entry_link[word_ids-1]
        advance += emission
        wins = advance > stay
        link = np.where(wins, prev, link)
        score = np.maximum(stay, advance)
    completed = score[ends] + lm_weight * endings[word_ids-1]
    # Re-rank competing complete paths with the probability of ending the
    # sentence after their last three words, before choosing the transcript.
    best_score = NEGATIVE
    best_path = []
    best_acoustic = NEGATIVE
    seen = set()
    final_paths = []
    for top in np.argsort(completed)[-48:][::-1]:
        if completed[top] < NEGATIVE / 2:
            break
        sequence = [word_ids[top]]
        ancestor = link[ends[top]]
        while ancestor >= 0:
            t, word = divmod(int(ancestor), n)
            sequence.append(word)
            ancestor = history[t, word]
        path = tuple(reversed(sequence))
        if path in seen:
            continue
        seen.add(path)
        end_score = score[ends[top]] + lm_weight * language.next_score(path, 0)
        if alternatives:
            final_paths.append((float(end_score), path, score[ends[top]]))
        if end_score > best_score:
            best_score, best_path, best_acoustic = end_score, path, score[ends[top]]
    def reading(path, acoustic_score):
        language_score = sum(language.next_score(path[:i], word) for i, word in enumerate(path))
        acoustic = acoustic_score - lm_weight * language_score + 1.1 * max(0, len(path)-1)
        return [words[word] for word in path], float(frames.max(axis=1).mean() - acoustic / len(frames))

    if alternatives:
        return [reading(path, acoustic) for _, path, acoustic in sorted(final_paths, reverse=True)[:alternatives]]
    phrase = [words[word] for word in best_path]
    if not with_cost:
        return phrase
    # Remove the exact transition weights from the winning path. This keeps
    # the actual reduced pronunciations that matched the student's recording.
    return reading(best_path, best_acoustic)


def asks_question(words):
    if not words:
        return False
    prefix = tuple(words[:3])
    return (words[0] in QUESTION or prefix[:2] in {("tell","me"), ("remind","me"), ("i","wonder"),
                                                    ("any","idea"), ("any","tips"), ("any","advice")}
            or prefix == ("i","was","wondering") or (prefix == ("i'd","like","to") and "know" in words))


def _display(words):
    line = " ".join(w.capitalize() if w == "i" or w.startswith("i'") or w in PROPER else w for w in words)
    return line[:1].upper() + line[1:] + ("?" if asks_question(words) else ".")


def decode(sound, allow_single=False, competing_phrase=None, catalog=None, *, evidence=None):
    """Propose a transcript for prepared 16 kHz microphone samples."""
    model = _acoustic_model()
    spectrum = starter._spectrum(sound)
    power = spectrum.sum(axis=1)
    voiced = spectrum[power > power.max() * .005]
    if not len(voiced) or np.median(np.partition(voiced, -3, axis=1)[:, -3:].sum(axis=1) / voiced.sum(axis=1)) > .92:
        return {"text": "", "confidence": 0., "reason": "unrecognized"}
    full_frames = _acoustic_frames(spectrum, model)
    frames = full_frames
    silence = model["labels"].tolist().index("pau")
    active = np.flatnonzero(frames.argmax(axis=1) != silence)
    if len(active) < (12 if allow_single else 18):
        return {"text":"", "confidence":0., "reason":"unrecognized"}
    frames = frames[max(0, active[0]-2):active[-1]+3]
    path, cost = _search(frames, with_cost=True)
    if evidence is not None:
        evidence.update(frames=frames, forward=(path, cost))
    if catalog is not None:
        recognized, vocabulary = catalog
        match = starter._phrase_match(frames, model["labels"].tolist(), vocabulary)
        if (match and match[0] in recognized and match[1] <= 1.15 and match[2] >= .40
                and match[1] <= cost + .13):
            # The wider-context acoustic classifier can recover a practiced
            # question only when it explains the sound as well as free dictation.
            return {"text": recognized[match[0]], "confidence": round(min(.95, .5+.6*match[2]), 3),
                    "source": "phrase", "confirm": True}
    # A separate network trained on accented speech can resolve a disagreement
    # between forward and reverse word search. Keep the original acoustic evidence
    # for the independent first-pass verifier and for any competing catalog phrase.
    backward = None
    if not allow_single and not competing_phrase and 2 <= len(path) <= 60:
        backward, backward_cost = _search(frames[::-1], with_cost=True, reverse=True)
        if evidence is not None:
            evidence["reverse"] = backward[::-1], backward_cost
        if backward[::-1] != path:
            combined = .25 * full_frames + .75 * multispeaker_acoustic.scores(spectrum)
            speech = np.flatnonzero(combined.argmax(axis=1) != silence)
            if len(speech) >= 18:
                combined = combined[max(0, speech[0]-2):speech[-1]+3]
                candidate, candidate_cost = _search(combined, with_cost=True)
                if 2 <= len(candidate) <= 60 and candidate != path:
                    reverse, reverse_cost = _search(combined[::-1], with_cost=True, reverse=True)
                    agrees = reverse[::-1] == candidate
                    # An unclear statement can be a misheard question. Offer the
                    # second transcript for spoken verification; an existing
                    # question requires agreement to change its wording.
                    if agrees or not asks_question(path):
                        frames, path, cost = combined, candidate, candidate_cost
                        backward, backward_cost = reverse, reverse_cost
                        if evidence is not None:
                            if agrees:
                                evidence["multispeakerAgreement"] = (candidate, candidate_cost, reverse_cost)
                            else:
                                evidence["multispeakerFallback"] = tuple(candidate)
    if not (1 if allow_single else 2) <= len(path) <= 60:
        return {"text":"", "confidence":0., "reason":"unrecognized"}
    text = _display(path)
    if cost > (.85 if len(path) == 1 else 1.4) or len(set(frames.argmax(axis=1))) < (3 if len(path) == 1 else 5):
        return {"text": "", "confidence": 0., "reason": "unrecognized"}
    if competing_phrase:
        labels = model["labels"].tolist()
        ids = [labels.index(phone) for phone in starter.phones(competing_phrase)]
        fixed_cost = frames.max(axis=1).mean() - starter.path_score(frames, ids, silence)
        # Only overrule a passing whole phrase when the word path accounts for
        # substantially more of the recording, e.g. "how far" vs "where".
        if fixed_cost < cost + .55:
            return {"text": "", "confidence": 0., "reason": "catalog_match"}
    proposal = {"text":text, "confidence":round(float(np.clip(1-cost/2, .01, .95)),3),
                "source":"dictation", "confirm":True}
    if cost <= .60 and len(path) >= 3 and path[0] in QUESTION:
        if backward is None:
            backward, backward_cost = _search(frames[::-1], with_cost=True, reverse=True)
            if evidence is not None:
                evidence["reverse"] = backward[::-1], backward_cost
        if backward_cost <= .60 and path == backward[::-1]:
            proposal["directionAgreement"] = True
    return proposal
