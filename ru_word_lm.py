"""Search a bounded Russian word lexicon against acoustic frames and learned word-pair counts."""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

import ru_question_language
import ru_word_acoustic as acoustic


MODEL = Path(__file__).resolve().parent / "models" / "ru_word_lm.npz"
_FLOOR = -1e8
_LM_WEIGHT = 3.2
_QUESTION_WORDS = frozenset("кто что где куда откуда когда почему зачем сколько какой какая какое какие "
                            "какого как чем чему кому кого чья чьи разве неужели ли можно".split())
_LEADING = frozenset("а и ну ты вы мы я он она мне нам тебе вам с у в на о к из по до "
                     "скажи подскажи слушай пожалуйста кстати сэм".split())


@dataclass(frozen=True)
class Lexicon:
    words: tuple
    labels: np.ndarray
    previous: np.ndarray
    skip_nodes: np.ndarray
    heads: np.ndarray
    tails: np.ndarray
    pauses: np.ndarray
    head_to_word: dict
    start: np.ndarray
    end: np.ndarray
    unigrams: np.ndarray
    sources: np.ndarray
    targets: np.ndarray
    groups: np.ndarray
    costs: np.ndarray
    prefix_counts: np.ndarray
    trigram_keys: np.ndarray
    trigram_counts: np.ndarray

    def context_gain(self, older, left, right, base):
        """Interpolated trigram/bigram likelihood ratio, with counts from actual word triples."""
        k = len(self.words) + 1
        keys = (older * k + left) * k + right
        # A direct-mapped cache is safe here: a colliding triple just backs off.
        bucket = (keys ^ (keys >> 11)) & (len(self.trigram_keys) - 1)
        count = np.where(self.trigram_keys[bucket] == keys, self.trigram_counts[bucket], 0.)
        return np.log((count * np.exp(-np.maximum(base, -14.)) + 6.) /
                      (self.prefix_counts[older, left] + 6.)).astype("f")


@lru_cache(maxsize=2)
def _lexicon(ctc=False):
    with np.load(MODEL, allow_pickle=False) as f:
        words = tuple(f["words"].tolist())
        counts = f["counts"].astype(float)
        freq, start, end = (f[k].astype(float) for k in ("unigram", "start", "end"))
        trigrams = f["trigrams"]
    v = len(words)
    # One shared acoustic chain per lexical item regardless of its number of contexts.
    labels = [acoustic.SILENCE] * (v + 1)
    previous = list(range(v + 1))
    heads, tails, skip_nodes = [], [], []
    for word in words:
        seq = acoustic.phones(word)
        if not seq:
            raise ValueError("Empty pronunciation for " + word)
        head = len(labels)
        heads.append(head)
        for i, phone in enumerate(seq):
            if ctc and i:
                labels.append(acoustic.SILENCE)
                if seq[i - 1] != phone:
                    skip_nodes.append(len(labels))
            labels.append(phone)
        tails.append(len(labels) - 1)
        previous.extend(range(head - 1, len(labels) - 1))

    prefix_counts = np.vstack((counts, start)).astype("f")
    unigrams = (freq + 1.) / (freq.sum() + v)
    start = np.log((start + .5) / (start.sum() + .5 * v))
    end = np.log((end + .5) / (counts.sum(axis=1) + end + 2.))
    # Keep the strongest observed followers of each word, with a discounted
    # unigram path for every omitted or previously unseen word pair.
    denominator = counts.sum(axis=1) + 5.
    keep = min(36, v)
    chosen = np.argpartition(counts, -keep, axis=1)[:, -keep:]
    origins = np.broadcast_to(np.arange(v)[:, None], chosen.shape)
    valid = counts[origins, chosen] >= 2
    sources, targets = origins[valid], chosen[valid]
    joint = np.log((counts[sources, targets] + .5) / denominator[sources])
    # Empty target groups need a sentinel edge; backoff remains available.
    sources = np.r_[sources, np.zeros(v, dtype=int)]
    targets = np.r_[targets, np.arange(v)]
    joint = np.r_[joint, np.full(v, _FLOOR)]
    order = np.argsort(targets, kind="stable")
    sources, targets, joint = sources[order], targets[order], joint[order]
    groups = np.searchsorted(targets, np.arange(v))
    heads = np.asarray(heads)
    # Retain the larger count in a hash collision. Count lookups verify the
    # original key so collisions can never add evidence for another triple.
    trigrams = trigrams[np.argsort(trigrams[:, 3], kind="stable")]
    k = v + 1
    keys = (trigrams[:, 0] * k + trigrams[:, 1]) * k + trigrams[:, 2]
    capacity = 1 << (len(keys) * 8).bit_length()
    buckets = (keys ^ (keys >> 11)) & (capacity - 1)
    trigram_keys = np.full(capacity, -1, "i4")
    trigram_counts = np.zeros(capacity, "f")
    trigram_keys[buckets] = keys
    trigram_counts[buckets] = trigrams[:, 3]
    return Lexicon(words, np.asarray(labels), np.asarray(previous), np.asarray(skip_nodes, dtype=int),
                   heads, np.asarray(tails),
                   np.arange(1, v + 1), dict(zip(heads, range(v))), start.astype("f"), end.astype("f"),
                   np.log(.1 * unigrams).astype("f"), sources, targets, groups, joint.astype("f"),
                   prefix_counts, trigram_keys, trigram_counts)


def _search(frames, lex, weight, *, trace=True, exclude=-1, ctc=False):
    n = len(lex.labels)
    positions = np.arange(n, dtype=np.int16)
    parents = lex.previous.copy()
    edge_ids = np.arange(len(lex.sources))
    history = np.empty((len(frames), n), dtype=np.int16) if trace else None
    scores = np.full(n, _FLOOR, "f")
    scores[0] = 0.
    contexts = np.full(n, len(lex.words), "i4")
    boundary_repeat = lex.labels[lex.tails[lex.sources]] == lex.labels[lex.heads[lex.targets]]
    start, fallback, observed = weight * lex.start, weight * lex.unigrams, weight * lex.costs
    for t, frame in enumerate(frames):
        # A word can link immediately to the next one or cross a silent pause.
        word_nodes = np.where(scores[lex.tails] >= scores[lex.pauses], lex.tails, lex.pauses)
        if ctc:
            # Two identical phone tokens require a blank, even across words.
            prior_nodes = np.where(boundary_repeat, lex.pauses[lex.sources], word_nodes[lex.sources])
            # An unseen pair can be joined at any interword blank.
            fallback_nodes = lex.pauses
        else:
            prior_nodes = word_nodes[lex.sources]
            fallback_nodes = word_nodes
        best_id = scores[fallback_nodes].argmax()
        older = contexts[prior_nodes]
        edges = scores[prior_nodes] + observed + weight * lex.context_gain(older, lex.sources, lex.targets, lex.costs)
        best = np.maximum.reduceat(edges, lex.groups)
        backed = scores[fallback_nodes[best_id]] + fallback
        entry = np.maximum(np.maximum(best, backed), scores[0] + start) - (0. if ctc else 1.1)
        if exclude >= 0:
            entry[exclude] = _FLOOR
        advance = scores[lex.previous] - (0. if ctc else .36)
        if ctc:
            skip = lex.skip_nodes
            choose_skip = scores[skip - 2] > advance[skip]
            parents[skip] = np.where(choose_skip, skip - 2, lex.previous[skip])
            advance[skip] = np.maximum(advance[skip], scores[skip - 2])
        advance[lex.heads] = entry
        advance[lex.pauses] = scores[lex.tails] - (0. if ctc else .40)
        advance[0] = _FLOOR
        stay = scores if ctc else scores - .16
        best_edges = np.minimum.reduceat(np.where(edges == best[lex.targets], edge_ids, len(edges)), lex.groups)
        via = np.where(backed > best, best_id, lex.sources[best_edges])
        at_start = scores[0] + start >= np.maximum(best, backed)
        parents[lex.heads] = np.where(at_start, 0, np.where(backed > best, fallback_nodes[best_id], prior_nodes[best_edges]))
        parents[lex.pauses] = lex.tails
        sources = np.where(advance > stay, parents, positions)
        contexts = contexts[sources]
        moving_heads = advance[lex.heads] > stay[lex.heads]
        contexts[lex.heads[moving_heads]] = np.where(at_start, len(lex.words), via)[moving_heads]
        if trace:
            history[t] = sources
        scores = np.maximum(advance, stay) + frame[lex.labels]
    tails = np.where(scores[lex.tails] >= scores[lex.pauses], lex.tails, lex.pauses)
    boundary = lex.context_gain(contexts[tails], np.arange(len(lex.words)), len(lex.words), lex.end)
    final = scores[tails] + weight * (lex.end + boundary)
    word = final.argmax()
    total = float(final[word])
    if not trace:
        return total
    node = tails[word]
    aligned = np.empty(len(frames), dtype=np.int16)
    segments = []
    for t in range(len(frames) - 1, -1, -1):
        aligned[t] = lex.labels[node]
        before = history[t, node]
        if before != node and node in lex.head_to_word:
            segments.append((int(t), lex.head_to_word[node]))
        node = before
    return total, segments[::-1], aligned


def evidence(frames):
    """Return an acoustically aligned word path and its competitor/garbage margins."""
    if frames is None or not 22 <= len(frames) <= 1650:
        return None
    lex = _lexicon()
    score, segments, aligned = _search(frames, lex, _LM_WEIGHT)
    if not 2 <= len(segments) <= 16:
        return None
    words = [lex.words[word] for _, word in segments]
    if not _looks_like_question(words):
        return None
    spoken = aligned != acoustic.SILENCE
    if spoken.sum() < 18:
        return None
    best = frames.max(axis=1)
    chosen = frames[np.arange(len(frames)), aligned]
    delta = best - chosen
    token_losses = []
    for (first, _), stop in zip(segments, [start for start, _ in segments[1:]] + [len(frames)]):
        voiced = spoken[first:stop]
        if voiced.any():
            token_losses.append(float(delta[first:stop][voiced].mean()))
    loss, fit = float(delta[spoken].mean()), float(chosen[spoken].mean())
    output = {"words":words, "loss":loss, "fit":fit, "worst":max(token_losses, default=99.),
              "margin":0., "agreement":False}
    if loss > .66 or fit < -1.85:
        return output
    # A plausible language model alone should not produce a transcript.
    # Require the same words with substantially less language-model influence.
    _, weaker, _ = _search(frames, lex, 1.55)
    output["agreement"] = [i for _, i in segments] == [i for _, i in weaker]
    if not output["agreement"]:
        return output
    # Mask the first word, final slot and one content word. Each masked search
    # can substitute any word, including a previously unseen word transition.
    critical = dict.fromkeys([segments[0][1], segments[-1][1],
                              max(segments, key=lambda item: len(lex.words[item[1]]))[1],
                              *(word for _, word in segments if lex.words[word] in {"не", "ни", "без"})])
    rival = max(_search(frames, lex, _LM_WEIGHT, trace=False, exclude=w) for w in critical)
    output["margin"] = float((score - rival) / spoken.sum())
    return output


def _hmm_result(item):
    if (not item or not item["agreement"] or item["loss"] > .32 or item["fit"] < -1.35 or
            item["worst"] > .70 or item["margin"] < .075):
        return None
    text = ru_question_language.display(item["words"]).rstrip(".?") + "?"
    first = (item["loss"] <= .18 and item["worst"] <= .43 and item["fit"] >= -.90 and
             item["margin"] >= .19)
    return {"text": text, "confidence": .96 if first else .84, "confirm": not first, "firstPass": first,
            "source": "ru-word-lm"}


def _joint_frames(hmm, temporal):
    # CTC spikes may lag the HMM phone by several frames. Compare a short
    # local window, then use the separately trained CTC network for the blank.
    padded = np.pad(hmm, ((4, 4), (0, 0)), mode="edge")
    support = np.maximum.reduce([padded[shift:shift+len(hmm):2] for shift in range(9)])
    if len(temporal) != len(support):
        raise ValueError("The acoustic frames must come from the same recording.")
    support -= support.max(axis=1, keepdims=True)
    support[:, acoustic.SILENCE] = 0.
    return temporal + .60 * np.maximum(support, -6.)


def _looks_like_question(words):
    for word in words[:5]:
        if word in _QUESTION_WORDS:
            return True
        if word not in _LEADING:
            return False
    return False


def _ctc_probability(frames, words):
    """CTC forward log probability, summed over the alignments of one transcript."""
    seq = [p for word in words for p in acoustic.phones(word)]
    if not seq:
        return _FLOOR
    labels = np.zeros(2 * len(seq) + 1, dtype=int)
    labels[1::2] = seq
    skip = np.r_[False, False, (labels[2:] != acoustic.SILENCE) & (labels[2:] != labels[:-2])]
    scores = np.full(len(labels), _FLOOR, "f")
    scores[0] = 0.
    for row in frames:
        one = np.r_[_FLOOR, scores[:-1]]
        two = np.r_[_FLOOR, _FLOOR, scores[:-2]]
        scores = np.logaddexp(np.logaddexp(scores, one), np.where(skip, two, _FLOOR)) + row[labels]
    return float(np.logaddexp(scores[-2], scores[-1]))


def ctc_evidence(frames, temporal, hmm_words=()):
    """Independently search the language model with CTC, then check the HMM alignment."""
    import ru_ctc
    if frames is None or temporal is None or not 11 <= len(temporal) <= 825:
        return None
    lex = _lexicon(ctc=True)
    joint = _joint_frames(frames, temporal)
    score, segments, aligned = _search(joint, lex, .58, ctc=True)
    words = [lex.words[i] for _, i in segments]
    if not 2 <= len(words) <= 16 or not _looks_like_question(words):
        return None
    path = [phone for word in words for phone in acoustic.phones(word)]
    raw = np.argmax(temporal, axis=1)
    greedy = raw[(np.r_[True, raw[1:] != raw[:-1]]) & (raw != acoustic.SILENCE)]
    err = ru_ctc.edit_distance(greedy, path) / len(path)
    loss = float((temporal.max(axis=1) - temporal[np.arange(len(temporal)), aligned]).sum() / len(path))
    output = {"words":words, "distance":float(err), "loss":loss, "stable":False, "matches":False,
              "hmmLoss":99., "hmmWorst":99., "margin":0., "advantage":0.}
    if err > .48 or loss > .95:
        return output
    _, independent, _ = _search(temporal, lex, .43, ctc=True)
    output["stable"] = [i for _, i in independent] == [i for _, i in segments]
    output["matches"] = list(hmm_words) == words
    if not (output["stable"] or output["matches"]):
        return output

    # Check every proposed phone chain against the HMM; the temporal search
    # does not get to invent a new word just because a frequent pair fits.
    forced = tuple({word:i + 1} for i, word in enumerate(words)) + ({},)
    _, _, fixed = acoustic.search(frames, acoustic.trellis(forced, {len(words)}), backtrace=True)
    voice = fixed != acoustic.SILENCE
    if not voice.any():
        return output
    differences = frames.max(axis=1) - frames[np.arange(len(frames)), fixed]
    output["hmmLoss"] = float(differences[voice].mean())
    voiced_error = differences[voice]
    output["hmmWorst"] = float(np.quantile(voiced_error, .90))
    if hmm_words and not output["matches"]:
        output["advantage"] = ((_ctc_probability(temporal, words) - _ctc_probability(temporal, hmm_words))
                               / len(path))
    critical = {segments[0][1], segments[-1][1], max(segments, key=lambda x: len(lex.words[x[1]]))[1]}
    rival = max(_search(joint, lex, .58, ctc=True, trace=False, exclude=i) for i in critical)
    output["margin"] = float((score - rival) / len(path))
    return output


def propose(frames, ctc_frames=None):
    """Open-word proposal with separate acoustic evidence for sending or reading back."""
    item = evidence(frames)
    if ctc_frames is None:
        return _hmm_result(item)
    check = ctc_evidence(frames, ctc_frames, item["words"] if item else ())
    return _combine(item, check)


def _combine(item, check):
    candidate = _hmm_result(item)
    if not check:
        return candidate
    # An inexact question is read back for confirmation. Each route must pass
    # its own acoustic guard even where the language model gives a high prior.
    agreement = check["stable"] and check["matches"]
    first = (agreement and check["distance"] <= .27 and check["loss"] <= .65 and
             check["hmmLoss"] <= .29 and check["hmmWorst"] <= 1.1 and check["margin"] >= .15)
    confirmed = (agreement and check["distance"] <= .35 and check["loss"] <= .80 and
                 check["hmmLoss"] <= .35 and check["margin"] >= .05)
    # When recognizers disagree, the temporal recognizer may repair an
    # acoustic near miss. Require positive audio likelihood against the
    # *actual* competing transcript and high HMM support for the replacement.
    correction = (check["stable"] and check["distance"] <= .26 and check["loss"] <= .40 and
                  check["hmmWorst"] <= .8 and check["hmmLoss"] <= .29 and check["margin"] >= .05 and
                  check["advantage"] >= .22)
    if not (first or confirmed or correction) or (candidate and candidate["firstPass"] and not first):
        if candidate and candidate["confirm"] and check["advantage"] >= .8 and check["hmmLoss"] > .40:
            return None
        return candidate
    text = ru_question_language.display(check["words"]).rstrip(".?") + "?"
    return {"text":text, "confidence":.96 if first else .84, "confirm":not first, "firstPass":first,
            "source":"ru-word-lm-temporal"}
