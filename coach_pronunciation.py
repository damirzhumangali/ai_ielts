"""Check the first vowel of English 'client' against audio from the local microphone."""

import re
from functools import lru_cache

import numpy as np

import english_phone_ctc
import english_phone_model
import english_spelling
import starter
import word_dictation


@lru_cache(maxsize=1)
def _phone_ids():
    return {phone: index for index, phone in enumerate(word_dictation._acoustic_model()["labels"])}


def _align(frames, phones):
    """Match ordered sounds with flexible durations, including silence at both edges."""
    ids = _phone_ids()
    labels = ["pau", *phones, "pau"]
    emissions = np.column_stack([frames[:, [ids[p] for p in group.split("/")]].max(1) for group in labels])
    # A sound must occupy at least two 10 ms frames. Silence at the edges is optional.
    emissions = np.repeat(emissions, 2, axis=1)
    count = emissions.shape[1]
    scores = np.full(count, -np.inf)
    scores[[0, 1]] = 0.
    previous = np.empty_like(emissions, dtype=bool)
    for t, row in enumerate(emissions):
        advance = np.r_[-np.inf, scores[:-1]]
        previous[t] = advance > scores
        scores = row + np.maximum(scores, advance)
    pos = count - 3 + int(np.argmax(scores[-3:]))
    total = scores[pos]
    states = np.empty(len(frames), dtype=int)
    for t in reversed(range(len(frames))):
        states[t] = pos // 2
        pos -= int(previous[t, pos])
    return total, states


_HEAD = ("k/g", "l/r")
_TAIL = ("n/m", "t/d")
_TARGETS = (
    ("has_glide", (*_HEAD, "ay", "ax/ih", *_TAIL)),
    ("has_glide", (*_HEAD, "ay", *_TAIL)),
    ("needs_glide", (*_HEAD, "iy/ih", "eh/ih", *_TAIL)),
    ("needs_glide", (*_HEAD, "iy/ih", "y", "eh/ih", *_TAIL)),
)
# Similar sounds must be able to beat both alternatives, especially when the
# recognizer has mistaken a different word for the one under discussion.
_NEIGHBOURS = (
    ("k/g", "w", "ay", "ax/ih", "t/d"),       # quiet
    ("k/g", "l", "ay", "m", "ax/ih", "t/d"), # climate
    ("k/g", "l", "ay", "m"),                 # climb
    ("k/g", "l", "ay", "m/n", "b/p"),        # a nasal with a labial release
    ("k/g", "l", "ay", "m/n"),               # no final stop
    ("k/g", "l", "iy", "n"),                 # clean
    ("jh", "ay", "ax/ih", "n", "t/d"),        # giant
)


def _measure(frames):
    outcomes = [_align(frames, phones) for _, phones in _TARGETS]
    index = max(range(len(outcomes)), key=lambda i: outcomes[i][0])
    decision, phones = _TARGETS[index]
    score, states = outcomes[index]
    if not np.isfinite(score):
        return None
    other = max(outcomes[i][0] for i, (kind, _) in enumerate(_TARGETS) if kind != decision)
    ids = _phone_ids()
    peaks = []
    for i, phone in enumerate(phones, 1):
        values = frames[states == i][:, [ids[p] for p in phone.split("/")]].max(1)
        peaks.append(float(values.max()))
    active = (states > 0) & (states <= len(phones))
    quality = float((frames.max(1).sum() - score) / active.sum())
    duration = active.sum()
    contrast = float((score - other) / duration)
    return decision, quality, contrast, peaks, duration, score


def _isolated_word(samples):
    """Place the analysis grid at the word onset, independent of button timing."""
    if len(samples) < 1800:
        return None
    samples = samples - np.median(samples)
    # Short-time energy on every sample: waiting 5 ms longer to press Stop
    # must not shift the phoneme or character model's 10/20 ms frame grid.
    power = np.convolve(samples * samples, np.ones(96) / 96, mode="same")
    level = np.partition(power, -160)[-160:].mean()
    if level < .0003 ** 2:
        return None
    active = np.flatnonzero(power >= max(.00012 ** 2, level * .04 ** 2))
    if not len(active) or not 900 <= active[-1] + 1 - active[0] <= 19200:
        return None
    # Retain 15 ms of the quiet onset/release and provide the same half-hop
    # analysis margin even if the microphone file starts precisely at the word.
    start, end = int(active[0]) - 240, int(active[-1]) + 241
    sound = samples[max(0, start):min(len(samples), end)]
    padded = np.pad(sound, (80 + max(0, -start), 80 + max(0, end - len(samples))))
    return starter.prepare_mic(padded)


def _word_window(samples, words, index):
    # A separate phoneme CTC supplies a word boundary, independent of the vowel
    # comparison. Unknown words or an implausible boundary cannot justify feedback.
    import english_word_evidence
    if len(words) > 72 or any(not english_phone_ctc.pronunciation_ids(w) for w in words):
        return None
    probabilities = english_phone_ctc.log_probabilities(english_spelling.observations(samples))
    a, b = english_word_evidence.token_bounds(words, probabilities)[index]
    if not 6 <= b - a <= 55:
        return None
    return max(0, (a - 1) * 320), min(len(samples), (b + 1) * 320)


def _supports_russian_vowels(observations):
    """Check palatalised consonants that the English phone inventory cannot model."""
    import ru_letter_beam
    import ru_letters
    import ru_open_decoder

    frames = ru_letters.log_probabilities(observations, ru_open_decoder.acoustic_model())
    # A greedy decoder can flip its first consonant after a single frame shift.
    # Compare aligned letter probabilities to the unrestricted best path, and
    # insist on evidence across the whole word before comparing its vowels.
    alignment = ru_letter_beam.alignment(frames, "клиент")
    if alignment is None:
        return False
    loss_per_letter, _, mean_peak, weakest = alignment
    if loss_per_letter >= 1.25 or mean_peak < -1.8 or weakest < -5.0:
        return False
    candidates = ("клиент", "клайент", "клайнт", "климат", "клин", "квант")
    paths = [[ru_letters.ALPHABET.index(c) for c in word] for word in candidates]
    costs = english_spelling.ctc_costs(frames, paths) * len(frames)
    return costs[0] + 3.0 < min(costs[1:])


def assess_client(wav_bytes, transcript):
    """Return 'has_glide', 'needs_glide', or None; spelling never determines the verdict."""
    if not isinstance(transcript, str):
        return None
    words = re.findall(r"[^\W_]+(?:'[^\W_]+)*", transcript.lower().replace("’", "'"))
    words = ["client" if w in {"клиент", "клайнт"} else w for w in words]
    if words.count("client") != 1 or any(not w.isascii() for w in words):
        return None
    try:
        samples = starter.read_wav(wav_bytes, max_seconds=90)
    except ValueError:
        return None
    if len(samples) > 16000 * 45:
        return None
    if len(words) == 1:
        window = _isolated_word(samples)
        if window is None:
            return None
    else:
        samples = starter.prepare_mic(samples)
        if samples is None:
            return None
        bounds = _word_window(samples, words, words.index("client"))
        if bounds is None:
            return None
        window = samples[bounds[0]:bounds[1]]
    frames = english_phone_model.scores(starter._spectrum(window))
    if len(frames) < 18:
        return None
    result = _measure(frames)
    if result is None:
        return None
    winner, miss, contrast, peaks, duration, score = result
    if not (15 <= duration <= 110 and miss < 0.95 and contrast > 0.22):
        return None
    if peaks[0] < -3.2 or min(peaks[-2:]) < -2.1:
        return None
    if winner == "needs_glide" and miss > .7:
        return None
    competing = max(_align(frames, phones)[0] for phones in _NEIGHBOURS)
    if score - competing < 2.0:
        return None
    # A separate CTC decoder must hear the nasal consonant too. Otherwise
    # 'quiet' in particular can score well against this restricted contrast.
    observations = english_spelling.observations(window)
    if winner == "has_glide" and peaks[1] < -2.1:
        return None
    if winner == "needs_glide" and not _supports_russian_vowels(observations):
        return None
    phone_read = english_phone_ctc.log_probabilities(observations).argmax(axis=1)
    if not any(english_phone_ctc.SYMBOLS[p] in phone_read for p in ("n", "m")):
        letter_read = english_spelling.log_probabilities(observations, english_spelling.model()).argmax(axis=1)
        if not any(english_spelling.SYMBOLS[c] in letter_read for c in "nm"):
            return None
    return winner


_FUNCTION_WORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "been", "by", "do", "for", "from",
    "had", "has", "have", "he", "her", "his", "i", "i'm", "in", "is", "it", "it's",
    "its", "me", "my", "no", "not", "of", "on", "or", "our", "she", "so", "that",
    "the", "their", "them", "they", "this", "to", "us", "was", "we", "were", "you", "your",
})


_CONSONANTS = frozenset({
    "b", "ch", "d", "dh", "f", "g", "hh", "jh", "k", "l", "m", "n", "ng",
    "p", "r", "s", "sh", "t", "th", "v", "w", "y", "z", "zh",
})
_LONG_VOWELS = frozenset({"iy", "uw", "aa", "ao", "er", "ey", "ay", "ow", "aw", "oy"})


def _phoneme_issue_catalog(issue_type, final_phone=""):
    if issue_type == "th":
        return "th / θ-ð", "межзубный th: кончик языка между зубами, не /s/ и не /z/"
    if issue_type == "wv":
        return "w / v", "контраст w/v: для /w/ округли губы без зубов, для /v/ верхние зубы касаются губы"
    if issue_type == "r":
        return "звук r", "английский /r/: загни кончик языка назад без вибрации русского «р»"
    if issue_type == "vowel":
        return "долгий гласный", "не обрывай долгий гласный звук — тяни его чётко и ровно"
    if issue_type == "ending":
        suffix = f" /{final_phone}/" if final_phone else ""
        return f"окончание{suffix}".strip(), f"проглоченное окончание{suffix}: чётко договаривай согласный в конце слова"
    if issue_type == "ng":
        return "ng / ŋ", "носовой /ŋ/ в конце без лишнего твёрдого /g/ или /k/"
    if issue_type == "ae":
        return "звук æ", "открытый гласный /æ/ — опусти челюсть шире, чем на русском «э»"
    return "clarity", "смазанное слово — произнеси ударный гласный и согласные чётче"


def _classify_phoneme_segments(phone_runs):
    """Identify which specific phoneme category degraded inside a word's aligned frames."""
    if not phone_runs:
        return None
    best_type = None
    best_deficit = 0.0
    best_final = ""
    total_phones = len(phone_runs)
    for idx, (sym, p_pen, n_frames) in enumerate(phone_runs):
        is_tail = idx >= total_phones - 2 and sym in _CONSONANTS
        candidate = None
        deficit = p_pen
        if sym in ("th", "dh") and p_pen >= 0.58:
            candidate = "th"
        elif sym in ("w", "v") and p_pen >= 0.58:
            candidate = "wv"
        elif sym in ("r", "er") and p_pen >= 0.62:
            candidate = "r"
        elif idx == total_phones - 1 and sym in _CONSONANTS and (p_pen >= 0.62 or n_frames <= 1):
            candidate = "ending"
            deficit = p_pen + (0.25 if n_frames <= 1 else 0.0)
        elif sym in _LONG_VOWELS and (p_pen >= 0.62 or n_frames <= 3):
            candidate = "vowel"
            deficit = p_pen + (0.20 if n_frames <= 3 else 0.0)
        elif sym == "ng" and p_pen >= 0.65:
            candidate = "ng"
        elif sym == "ae" and p_pen >= 0.65:
            candidate = "ae"
        elif is_tail and p_pen >= 0.78:
            candidate = "ending"
        if candidate and deficit > best_deficit:
            best_deficit = deficit
            best_type = candidate
            best_final = sym if candidate == "ending" else ""
    if not best_type:
        return None
    hint, tip = _phoneme_issue_catalog(best_type, best_final)
    return best_type, hint, tip


def _phoneme_hint_for_word(word_lower, phone_runs=None):
    """Return `(issue_type, badge, tip)` using aligned phoneme frames or lexical fallback."""
    if phone_runs:
        diagnosed = _classify_phoneme_segments(phone_runs)
        if diagnosed:
            return diagnosed
    import pronunciation as _pron_dict
    phones = (
        tuple(_pron_dict.pronunciation(word_lower))
        if word_lower in _pron_dict._dictionary()
        else tuple(starter.phones(word_lower))
    )
    if not phones:
        hint, tip = _phoneme_issue_catalog("clarity")
        return "clarity", hint, tip
    for issue, keys in (("th", ("th", "dh")), ("wv", ("w", "v")), ("r", ("r", "er"))):
        if any(k in phones for k in keys):
            hint, tip = _phoneme_issue_catalog(issue)
            return issue, hint, tip
    if phones[-1] in ("d", "b", "g", "z", "v", "t", "s", "k", "p", "jh"):
        hint, tip = _phoneme_issue_catalog("ending", phones[-1])
        return "ending", hint, tip
    if any(k in _LONG_VOWELS for k in phones):
        hint, tip = _phoneme_issue_catalog("vowel")
        return "vowel", hint, tip
    if "ng" in phones:
        hint, tip = _phoneme_issue_catalog("ng")
        return "ng", hint, tip
    if "ae" in phones:
        hint, tip = _phoneme_issue_catalog("ae")
        return "ae", hint, tip
    hint, tip = _phoneme_issue_catalog("clarity")
    return "clarity", hint, tip


def _phone_words_with_runs(path, frames):
    """Run forced Viterbi phoneme alignment returning summary rows and per-phoneme deficits."""
    import english_word_evidence
    (emit, prev, join, other, tok, ends), sil = english_word_evidence.diagram(path)
    size = len(emit)
    scores = np.full(size, -1e9, dtype="f")
    scores[0] = 0.0
    hist = np.zeros((len(frames), size), dtype=np.int32)
    logits = frames[:, emit]
    stay = np.maximum(logits, frames[:, [sil]] - 0.22)
    ids = np.arange(size)
    for t in range(len(frames)):
        pred = prev.copy()
        for j, prev_j in zip(join, other):
            if scores[prev_j] > scores[pred[j]]:
                pred[j] = prev_j
        go = scores[pred] + logits[t]
        rest = scores + stay[t]
        take = go > rest
        hist[t] = np.where(take, pred, ids)
        scores = np.maximum(go, rest)
        scores[0] = -1e9
    current = ends[np.argmax(scores[ends])]
    states = np.empty(len(frames), dtype=np.int32)
    for t in range(len(frames) - 1, -1, -1):
        states[t] = current
        current = hist[t, current]
    t_idx = np.arange(len(states))
    father = hist[t_idx, states]
    ac = np.where(father == states, stay[t_idx, states], logits[t_idx, states])
    pen = frames.max(1) - ac
    tokens = tok[states]
    labels = tuple(word_dictation._acoustic_model()["labels"])

    out = []
    runs_by_word = []
    for i in range(1, len(path) + 1):
        pos = np.flatnonzero(tokens == i)
        if not len(pos):
            out.append([4.0, 4.0, 4.0, 0.0])
            runs_by_word.append(())
            continue
        v = pen[pos]
        w_states = states[pos]
        distinct = np.r_[True, np.diff(w_states) != 0]
        v2 = v[distinct]
        out.append([float(v.mean()), float(np.percentile(v, 80)), float(v2.mean()), float((v2 < 0.5).mean())])
        # Group pairs of HMM states belonging to the same phoneme slot inside the word.
        runs = []
        last_slot = None
        slot_pens = []
        for idx_t, st in enumerate(w_states):
            slot = int(st) // 2
            sym = labels[int(emit[st])]
            if last_slot != (slot, sym):
                if last_slot is not None and slot_pens:
                    runs.append((last_slot[1], float(np.mean(slot_pens)), len(slot_pens)))
                last_slot = (slot, sym)
                slot_pens = [float(v[idx_t])]
            else:
                slot_pens.append(float(v[idx_t]))
        if last_slot is not None and slot_pens:
            runs.append((last_slot[1], float(np.mean(slot_pens)), len(slot_pens)))
        runs_by_word.append(tuple(runs))
    return out, runs_by_word


def _align_whisper_confidences(words, whisper_words):
    """Map Whisper per-word probabilities onto tokenized transcript words in order."""
    out = [None] * len(words)
    if not whisper_words:
        return out
    cleaned_whisper = [
        (re.sub(r"[^a-z']", "", str(item.get("word") or "").lower().replace("’", "'")), item.get("confidence"))
        for item in whisper_words
        if isinstance(item, dict) and item.get("confidence") is not None
    ]
    w_idx = 0
    for i, target in enumerate(words):
        key = re.sub(r"[^a-z']", "", target.lower())
        for scan in range(w_idx, min(len(cleaned_whisper), w_idx + 4)):
            if cleaned_whisper[scan][0] == key:
                try:
                    out[i] = max(0.0, min(1.0, float(cleaned_whisper[scan][1])))
                except (TypeError, ValueError):
                    pass
                w_idx = scan + 1
                break
    return out


def build_spoken_drill(weak_words, *, transcript="", word_items=()):
    """Create a short focused spoken practice drill targeting the weakest sound or word."""
    target_item = (weak_words[0] if weak_words else None)
    if target_item is None and word_items:
        candidates = [w for w in word_items if not w.get("isFunction") and w.get("score", 100) < 88]
        if candidates:
            target_item = min(candidates, key=lambda w: w["score"])
    if not target_item:
        return None
    word = target_item["word"]
    low = word.lower()
    issue = target_item.get("issueType") or "clarity"
    label = target_item.get("phonemeHint") or issue

    if issue == "th":
        phrase = "I think this path works well." if low in ("think", "this", "that", "the", "these", "those", "there", "path") else f"I think {low} works well."
    elif issue == "wv":
        phrase = "Very warm weather every week." if low in ("weather", "very", "week", "warm", "work", "every") else f"We value {low} every week."
    elif issue == "r":
        phrase = "Try reading a really great report." if low in ("try", "read", "reading", "really", "great", "report", "right") else f"Try saying {low} really clearly."
    elif issue == "ending":
        phrase = "Worked, finished, and checked every task." if low.endswith(("ed", "t", "d")) and len(low) >= 5 else f"Pronounce every sound in {low} clearly."
    elif issue == "vowel":
        phrase = f"Speak {low} slowly and hold the vowel."
    else:
        tokens = [m.group(0) for m in re.finditer(r"[A-Za-z]+(?:'[A-Za-z]+)?", transcript or "")]
        idx = next((i for i, tok in enumerate(tokens) if tok.lower() == low), -1)
        if idx >= 0 and len(tokens) >= 3:
            lo = max(0, idx - 2)
            hi = min(len(tokens), max(lo + 4, idx + 3))
            phrase = " ".join(tokens[lo:hi]) + "."
            phrase = phrase[0].upper() + phrase[1:]
        else:
            phrase = f"Say {low} clearly once more."

    return {
        "targetWord": word,
        "issueType": issue,
        "issueLabel": label,
        "drillPhrase": phrase,
        "previousScore": target_item["score"],
    }


def _enrich_word_item(item):
    import pronunciation as _pron_dict
    card = _pron_dict.articulation_card(item["word"], item.get("issueType", ""))
    if card.get("ipa"):
        item["ipa"] = card["ipa"]
    if card.get("ruGuide"):
        item["ruGuide"] = card["ruGuide"]
    item["syllableCount"] = card.get("syllableCount", 1)
    item["stressedSyllable"] = card.get("stressedSyllable", 1)
    if card.get("soundTips"):
        item["soundTips"] = card["soundTips"]
    return item


def _mixed_clip_for_words(samples, words, whisper_words):
    if samples is None or not whisper_words:
        return None
    low_set = {w.lower() for w in words}
    starts, ends = [], []
    for entry in whisper_words:
        if not isinstance(entry, dict):
            continue
        tok = re.sub(r"[^a-z']", "", str(entry.get("word") or "").lower().replace("’", "'"))
        if tok in low_set and isinstance(entry.get("start"), (int, float)) and isinstance(entry.get("end"), (int, float)):
            starts.append(int(max(0.0, float(entry["start"]) - 0.08) * 16000))
            ends.append(int(min(len(samples) / 16000.0, float(entry["end"]) + 0.08) * 16000))
    if not starts or max(ends) - min(starts) < 3200:
        return None
    return np.asarray(samples[min(starts):max(ends)], dtype=np.float32)


def assess_utterance(samples, transcript, *, intervals=None, frames=None, whisper_words=None, question=""):
    """Score per-word acoustic + Whisper pronunciation, articulation cards, and recovery suggestions."""
    if not transcript:
        return None
    words = [m.group(0) for m in re.finditer(r"[A-Za-z]+(?:'[A-Za-z]+)?", transcript)]
    if not 1 <= len(words) <= 45:
        return None
    has_cyrillic = bool(re.search(r"[а-яё]", transcript, re.I))
    sample_rate = 16000
    aligned_samples = samples
    if frames is None:
        if has_cyrillic:
            aligned_samples = _mixed_clip_for_words(samples, words, whisper_words)
        if aligned_samples is None or len(aligned_samples) < (2400 if len(words) == 1 else 4800) or not english_phone_model.available():
            if has_cyrillic and whisper_words:
                return _whisper_only_report(words, whisper_words, transcript=transcript, question=question)
            return None
        audio = np.asarray(aligned_samples, dtype=np.float32)
        if not has_cyrillic and intervals:
            start = max(0, int(intervals[0][0]) - 1600)
            end = min(len(audio), int(intervals[-1][1]) + 1600)
            audio = audio[start:end]
        if len(audio) < 2400 or float(np.sqrt(np.mean(audio * audio))) < 1e-4:
            return None
        spectrum = starter._spectrum(audio)
        if len(spectrum) < 12:
            return None
        frames = english_phone_model.scores(spectrum)
    else:
        frames = np.asarray(frames, dtype=np.float32)
        if len(frames) < 10:
            return None

    ids = _phone_ids()
    pau_id = ids.get("pau")
    argmax = frames.argmax(1)
    top_phones = set(int(x) for x in argmax if int(x) != pau_id)
    counts = np.bincount(argmax)
    min_phones = 2 if len(words) == 1 else min(4, len(words))
    if len(top_phones) < min_phones or int(counts.max()) > 0.78 * len(frames):
        return None

    path = tuple(w.lower() for w in words)
    try:
        matrix, runs_by_word = _phone_words_with_runs(path, frames)
    except (KeyError, ValueError, IndexError, RuntimeError):
        return None
    if len(matrix) != len(path):
        return None

    whisper_confs = _align_whisper_confidences(words, whisper_words)
    word_items = []
    weak_words = []
    for display_word, word_key, row, w_runs, w_conf in zip(words, path, matrix, runs_by_word, whisper_confs):
        v_mean, v80, v2_mean, crisp_frac = float(row[0]), float(row[1]), float(row[2]), float(row[3])
        if not (np.isfinite(v_mean) and np.isfinite(v80) and np.isfinite(v2_mean)):
            continue
        penalty = 0.45 * v_mean + 0.25 * v80 + 0.20 * min(v2_mean, 4.0) + 0.55 * (1.0 - max(0.0, min(1.0, crisp_frac)))
        acoustic_score = 100.0 - 24.0 * penalty
        whisper_penalty = max(0.0, (0.78 - w_conf) * 28.0) if w_conf is not None else 0.0
        whisper_penalty = min(14.0, whisper_penalty)
        score = int(max(15, min(99, round(acoustic_score - whisper_penalty))))
        is_func = word_key in _FUNCTION_WORDS
        item = {"word": display_word, "score": score, "isFunction": is_func}
        if w_conf is not None:
            item["whisperConfidence"] = round(w_conf, 2)
        threshold = 58 if is_func else 78
        if score < threshold or (w_conf is not None and w_conf < 0.58 and not is_func):
            issue_type, phoneme_hint, tip = _phoneme_hint_for_word(word_key, w_runs)
            item["issueType"] = issue_type
            item["phonemeHint"] = phoneme_hint
            item["tip"] = tip
            _enrich_word_item(item)
            weak_words.append(item)
        else:
            _enrich_word_item(item)
        word_items.append(item)

    if not word_items:
        return None
    weak_words.sort(key=lambda entry: entry["score"])
    content_scores = [w["score"] for w in word_items if not w["isFunction"]] or [w["score"] for w in word_items]
    mean_score = sum(content_scores) / len(content_scores)
    min_score = min(content_scores)
    overall = int(max(15, min(99, round(0.75 * mean_score + 0.25 * min_score))))

    if intervals and not has_cyrillic:
        active_seconds = round(sum(e - s for s, e in intervals) / sample_rate, 2)
        pauses = sum(1 for (_, e), (s, _) in zip(intervals, intervals[1:]) if (s - e) >= 12000)
    else:
        total_len = len(aligned_samples) if aligned_samples is not None else len(frames) * 160
        active_seconds = round(total_len / sample_rate, 2)
        pauses = 0
    wpm = int(min(260, round(len(words) * 60.0 / max(0.8, active_seconds))))

    report = {
        "overallScore": overall,
        "wpm": wpm,
        "activeSeconds": active_seconds,
        "pauseCount": pauses,
        "wordCount": len(words),
        "words": word_items[:30],
        "weakWords": weak_words[:5],
        "tip": weak_words[0]["tip"] if weak_words else "Звучание чистое и разборчивое.",
    }
    import english_word_recovery
    suggestions = english_word_recovery.suggest_words(word_items, whisper_words=whisper_words, question=question)
    if suggestions:
        report["wordSuggestions"] = suggestions
    drill = build_spoken_drill(weak_words, transcript=transcript, word_items=word_items)
    if drill:
        report["drill"] = drill
    return report


def _whisper_only_report(words, whisper_words, *, transcript="", question=""):
    """Build word-level articulation and recovery guidance when mixed RU+EN lacks clean English-only frames."""
    whisper_confs = _align_whisper_confidences(words, whisper_words)
    word_items = []
    weak_words = []
    for display_word, w_conf in zip(words, whisper_confs):
        conf = w_conf if w_conf is not None else 0.85
        score = int(max(25, min(96, round(40 + conf * 56))))
        is_func = display_word.lower() in _FUNCTION_WORDS
        item = {"word": display_word, "score": score, "isFunction": is_func, "whisperConfidence": round(conf, 2)}
        if not is_func and conf < 0.72:
            issue_type, phoneme_hint, tip = _phoneme_hint_for_word(display_word.lower())
            item.update({"issueType": issue_type, "phonemeHint": phoneme_hint, "tip": tip})
            _enrich_word_item(item)
            weak_words.append(item)
        else:
            _enrich_word_item(item)
        word_items.append(item)
    if not word_items:
        return None
    overall = int(round(sum(w["score"] for w in word_items) / len(word_items)))
    report = {
        "overallScore": overall,
        "wpm": 0,
        "activeSeconds": 0.0,
        "pauseCount": 0,
        "wordCount": len(words),
        "words": word_items[:30],
        "weakWords": weak_words[:5],
        "tip": weak_words[0]["tip"] if weak_words else "Хорошая чёткость английских слов в смешанной реплике.",
    }
    import english_word_recovery
    suggestions = english_word_recovery.suggest_words(word_items, whisper_words=whisper_words, question=question)
    if suggestions:
        report["wordSuggestions"] = suggestions
    drill = build_spoken_drill(weak_words or word_items[:1], transcript=transcript, word_items=word_items)
    if drill:
        report["drill"] = drill
    return report
