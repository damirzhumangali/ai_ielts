"""Accent-aware phonetic word recovery using CMUdict, spoken LM bigrams, and acoustic scores."""
from functools import lru_cache
import gzip
import json
import math
from pathlib import Path
import re

import pronunciation

_ROOT = Path(__file__).resolve().parent
_SPOKEN_LM = _ROOT / "models" / "english_spoken_words.json.gz"

# Bidirectional ESL / Russian-accent confusion families to always test as high-prior candidates.
_CONFUSION_GROUPS = (
    ("think", "sink", "fink", "thing"),
    ("thought", "sought", "taught", "fought"),
    ("three", "free", "tree"),
    ("through", "true", "threw"),
    ("thorough", "sorrow", "furrow"),
    ("thoroughly", "completely", "actually"),
    ("thank", "sank", "tank"),
    ("they", "day", "say"),
    ("them", "then", "den"),
    ("there", "their", "dare", "where"),
    ("weather", "whether", "feather", "leather"),
    ("very", "wary", "berry", "fairy"),
    ("work", "walk", "woke", "word"),
    ("word", "world", "work"),
    ("live", "leave", "life"),
    ("feel", "fill", "fell"),
    ("bad", "bed", "bat"),
    ("man", "men"),
    ("wet", "vet"),
    ("west", "vest"),
    ("wine", "vine"),
    ("mouth", "mouse"),
    ("path", "pass", "past"),
    ("clothes", "close", "closed"),
    ("breath", "bread", "breathe"),
    ("heart", "hard", "hurt"),
    ("sheet", "sit", "seat"),
    ("beach", "bit", "beat", "bench"),
    ("peace", "piece", "peas"),
    ("wait", "weight", "way"),
    ("right", "write", "light"),
    ("read", "red", "lead"),
)

_CONFUSION_INDEX = {}
for _group in _CONFUSION_GROUPS:
    for _w in _group:
        _CONFUSION_INDEX.setdefault(_w, []).extend(c for c in _group if c != _w)

_SOFT_SUBS = {
    frozenset(("TH", "S")): 0.22,
    frozenset(("TH", "F")): 0.25,
    frozenset(("TH", "T")): 0.28,
    frozenset(("DH", "Z")): 0.22,
    frozenset(("DH", "D")): 0.24,
    frozenset(("W", "V")): 0.22,
    frozenset(("AE", "EH")): 0.24,
    frozenset(("IY", "IH")): 0.24,
    frozenset(("UW", "UH")): 0.26,
    frozenset(("ER", "AO")): 0.30,
    frozenset(("ER", "AA")): 0.34,
    frozenset(("AA", "AO")): 0.26,
    frozenset(("NG", "N")): 0.25,
    frozenset(("R", "L")): 0.32,
    frozenset(("D", "T")): 0.24,
    frozenset(("B", "P")): 0.24,
    frozenset(("G", "K")): 0.24,
    frozenset(("Z", "S")): 0.24,
    frozenset(("V", "F")): 0.24,
    frozenset(("JH", "CH")): 0.30,
    frozenset(("AH", "AA")): 0.30,
    frozenset(("AH", "EH")): 0.32,
}

_DROPPABLE_TAILS = frozenset({"D", "T", "S", "Z", "P", "K", "G", "B", "V", "NG"})


def _base_phones(word):
    return tuple(p.rstrip("012") for p in pronunciation.raw_phones(word))


def phoneme_distance(phones_a, phones_b):
    """Weighted phonetic edit distance where typical ESL/Russian-accent shifts have low cost."""
    n, m = len(phones_a), len(phones_b)
    if not n or not m:
        return float(n + m)
    dp = [[0.0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = dp[i - 1][0] + (0.45 if i == n and phones_a[i - 1] in _DROPPABLE_TAILS else 0.95)
    for j in range(1, m + 1):
        dp[0][j] = dp[0][j - 1] + (0.45 if j == m and phones_b[j - 1] in _DROPPABLE_TAILS else 0.95)
    for i, a in enumerate(phones_a, 1):
        for j, b in enumerate(phones_b, 1):
            if a == b:
                sub = 0.0
            else:
                sub = _SOFT_SUBS.get(frozenset((a, b)), 1.0)
            del_cost = 0.45 if (i == n and a in _DROPPABLE_TAILS) else 0.92
            ins_cost = 0.45 if (j == m and b in _DROPPABLE_TAILS) else 0.92
            dp[i][j] = min(dp[i - 1][j - 1] + sub, dp[i - 1][j] + del_cost, dp[i][j - 1] + ins_cost)
    return dp[n][m]


@lru_cache(maxsize=1)
def _lexicon_and_lm():
    if not _SPOKEN_LM.is_file():
        vocab = sorted({w for grp in _CONFUSION_GROUPS for w in grp})
        phones_map = {w: p for w in vocab if (p := _base_phones(w))}
        return tuple(phones_map), phones_map, {}, {}, {}
    data = json.loads(gzip.open(_SPOKEN_LM, "rt", encoding="utf-8").read())
    words = data.get("words") or []
    uni_counts = data.get("uni") or []
    word_to_id = {w: i for i, w in enumerate(words) if isinstance(w, str) and w.isascii() and w.isalpha()}
    phones_map = {}
    for w in set(word_to_id) | {cw for grp in _CONFUSION_GROUPS for cw in grp}:
        p = _base_phones(w)
        if p:
            phones_map[w] = p
    total_uni = max(1, sum(uni_counts))
    uni_log = {}
    for w, idx in word_to_id.items():
        cnt = uni_counts[idx] if idx < len(uni_counts) else 1
        uni_log[w] = math.log(max(1, cnt) / total_uni)
    bigrams = {}
    for prev_id, cur_id, cnt in data.get("bi") or ():
        bigrams[(prev_id, cur_id)] = cnt
    return tuple(phones_map), phones_map, word_to_id, uni_log, bigrams


def _context_score(prev_word, candidate, next_word, *, word_to_id, uni_log, bigrams, topic_words):
    score = uni_log.get(candidate, -11.5) * 0.18
    cid = word_to_id.get(candidate)
    if cid is not None:
        if prev_word and (pid := word_to_id.get(prev_word)) is not None:
            cnt = bigrams.get((pid, cid), 0)
            if cnt > 0:
                score += min(3.2, 0.75 * math.log1p(cnt))
        if next_word and (nid := word_to_id.get(next_word)) is not None:
            cnt = bigrams.get((cid, nid), 0)
            if cnt > 0:
                score += min(2.6, 0.65 * math.log1p(cnt))
    if candidate in topic_words:
        score += 1.6
    return score


def _explain_difference(spoken, candidate, phones_s, phones_c):
    s_set, c_set = set(phones_s), set(phones_c)
    if ("TH" in c_set or "DH" in c_set) and (s_set & {"S", "Z", "T", "D", "F"}):
        return f"звук /θ/ или /ð/ в «{candidate}» мог прозвучать как «{spoken}»"
    if ("W" in c_set and "V" in s_set) or ("V" in c_set and "W" in s_set):
        return f"смешение звуков w/v («{spoken}» → «{candidate}»)"
    if ("IY" in c_set and "IH" in s_set) or ("AE" in c_set and "EH" in s_set):
        return f"краткий/долгий гласный в «{candidate}»"
    if len(phones_c) > len(phones_s) and phones_c[-1] in _DROPPABLE_TAILS:
        return f"оглушённое или потерянное окончание в «{candidate}»"
    return f"близкое звучание к «{candidate}»"


def suggest_words(word_items, *, whisper_words=None, question="", limit=2):
    """Identify accented/misheard content words and rank likely intended English words."""
    if not word_items:
        return []
    vocab, phones_map, word_to_id, uni_log, bigrams = _lexicon_and_lm()
    topic_words = set(re.findall(r"[a-z]{3,}", (question or "").lower()))

    conf_by_index = []
    if whisper_words and len(whisper_words) == len(word_items):
        conf_by_index = [w.get("confidence", 1.0) for w in whisper_words]
    else:
        conf_by_index = [item.get("whisperConfidence", 1.0) for item in word_items]

    tokens_low = [re.sub(r"[^a-z']", "", item["word"].lower()) for item in word_items]
    suggestions = []
    seen_spoken = set()

    for idx, item in enumerate(word_items):
        if len(suggestions) >= limit:
            break
        spoken = tokens_low[idx]
        if not spoken or len(spoken) < 3 or spoken in seen_spoken:
            continue
        w_conf = conf_by_index[idx] if idx < len(conf_by_index) and conf_by_index[idx] is not None else 1.0
        ac_score = item.get("score", 100)
        in_confusion = spoken in _CONFUSION_INDEX
        suspicious = w_conf < 0.72 or ac_score < 76 or in_confusion
        if not suspicious or spoken not in phones_map:
            continue

        phones_s = phones_map[spoken]
        prev_w = tokens_low[idx - 1] if idx > 0 else ""
        next_w = tokens_low[idx + 1] if idx + 1 < len(tokens_low) else ""

        candidates = set(_CONFUSION_INDEX.get(spoken, ()))
        if w_conf < 0.72 or ac_score < 74:
            len_s = len(phones_s)
            for cand in vocab:
                if cand == spoken or len(cand) < 3:
                    continue
                phones_c = phones_map[cand]
                if abs(len(phones_c) - len_s) <= 1 and (
                    phones_c[0] == phones_s[0]
                    or frozenset((phones_c[0], phones_s[0])) in _SOFT_SUBS
                ):
                    candidates.add(cand)

        spoken_ctx = _context_score(
            prev_w, spoken, next_w,
            word_to_id=word_to_id, uni_log=uni_log, bigrams=bigrams, topic_words=topic_words,
        )
        best = None
        for cand in candidates:
            phones_c = phones_map.get(cand)
            if not phones_c:
                continue
            dist = phoneme_distance(phones_s, phones_c)
            if dist > 1.35:
                continue
            cand_ctx = _context_score(
                prev_w, cand, next_w,
                word_to_id=word_to_id, uni_log=uni_log, bigrams=bigrams, topic_words=topic_words,
            )
            # Candidate must meaningfully improve contextual fit over spoken word unless spoken is non-lexical / very low confidence.
            ctx_gain = cand_ctx - spoken_ctx
            need_gain = 0.25 if w_conf < 0.65 or ac_score < 72 else 0.90
            if ctx_gain < need_gain:
                continue
            combined_score = ctx_gain - dist * 1.15
            if best is None or combined_score > best[0]:
                best = (combined_score, cand, dist, phones_c)

        if not best:
            continue
        _, cand, dist, phones_c = best
        card = pronunciation.articulation_card(cand)
        conf_est = round(max(0.55, min(0.95, 0.88 - dist * 0.22 + (0.08 if w_conf < 0.65 else 0.0))), 2)
        seen_spoken.add(spoken)
        suggestions.append({
            "spoken": item["word"],
            "suggested": cand,
            "confidence": conf_est,
            "reason": _explain_difference(spoken, cand, phones_s, phones_c),
            "ipa": card["ipa"],
            "ruGuide": card["ruGuide"],
            "soundTips": card["soundTips"],
        })

    return suggestions
