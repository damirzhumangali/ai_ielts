"""Validate and partition the local bilingual story-reading corpus."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
import unicodedata


def _tokens(text):
    text = unicodedata.normalize("NFKC", text).casefold().replace("ё", "е").replace("’", "'")
    return re.findall(r"[^\W_]+(?:'[^\W_]+)*", text)


def _narrative(row):
    # A changed turn break or sentence punctuation must not hide a duplicate.
    return tuple(_tokens(" ".join(row["turns"])))


def _has_words(value):
    return isinstance(value, str) and bool(_tokens(value))


def _contains_span(turns, text):
    left = r"(?<!\w)" if text[0].isalnum() else ""
    right = r"(?!\w)" if text[-1].isalnum() else ""
    pattern = re.compile(left + re.escape(text) + right, re.I)
    return any(pattern.search(turn) for turn in turns)


def _check_row(row):
    if not isinstance(row, dict) or not _has_words(row.get("id")) or row["id"] != row["id"].strip():
        raise ValueError("expected a nonempty story id")
    sid = row["id"]
    if row.get("language") not in ("en", "ru"):
        raise ValueError(f"{sid}: expected en or ru")
    turns = row.get("turns")
    if not isinstance(turns, list) or not turns or not all(_has_words(turn) for turn in turns):
        raise ValueError(f"{sid}: expected a nonempty list of story turns")
    questions = row.get("qa")
    if not isinstance(questions, list) or not questions:
        raise ValueError(f"{sid}: expected at least one question")
    seen = set()
    for index, item in enumerate(questions):
        label = f"{sid} question {index + 1}"
        if not isinstance(item, dict) or not _has_words(item.get("q")) or "answer" not in item:
            raise ValueError(f"{label}: expected a question and its answer field")
        q = tuple(_tokens(item["q"]))
        if q in seen:
            raise ValueError(f"{label}: duplicate question within story")
        seen.add(q)
        answer = item["answer"]
        if answer is not None and (not _has_words(answer) or answer != answer.strip()):
            raise ValueError(f"{label}: an answer must be a nonempty span")
        evidence = item.get("evidence")
        if (not isinstance(evidence, list) or
                any(type(i) is not int or not 0 <= i < len(turns) for i in evidence) or
                len(set(evidence)) != len(evidence)):
            raise ValueError(f"{label}: invalid evidence turn indices")
        distractors = item.get("distractors", [])
        if not isinstance(distractors, list):
            raise ValueError(f"{label}: distractors must be a list")
        alternatives = set()
        for foil in distractors:
            if not _has_words(foil) or foil != foil.strip() or not _contains_span(turns, foil):
                raise ValueError(f"{label}: distractor must be a span in this story")
            normalized = tuple(_tokens(foil))
            if normalized in alternatives or normalized == tuple(_tokens(answer or "")):
                raise ValueError(f"{label}: duplicate distractor or distractor identical to answer")
            alternatives.add(normalized)
        if answer is None:
            if evidence:
                raise ValueError(f"{label}: an unknown answer must have no evidence")
            continue
        if not evidence:
            raise ValueError(f"{label}: an answer needs a nonempty span and evidence")
        # Preserve spelling, whitespace and punctuation for span supervision.
        if not _contains_span((turns[i] for i in evidence), answer):
            raise ValueError(f"{label}: answer is not a span in the declared evidence")


def validate_disjoint(left, right):
    """Reject shared IDs and copied narratives. Paraphrases still require provenance review."""
    ids, narratives = set(), set()
    for row in left:
        ids.add(row["id"])
        narratives.add(_narrative(row))
    for row in right:
        if row["id"] in ids:
            raise ValueError(f"{row['id']}: shared story id")
        if _narrative(row) in narratives:
            raise ValueError(f"{row['id']}: shared narrative text")


def _index_story(row, ids, narratives):
    _check_row(row)
    sid, narrative = row["id"], _narrative(row)
    if sid in ids:
        raise ValueError(f"{sid}: duplicate story id")
    if narrative in narratives:
        raise ValueError(f"{sid}: duplicate narrative text")
    ids.add(sid)
    narratives.add(narrative)


def load_stories(path):
    rows = []
    ids, narratives = set(), set()
    with Path(path).open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                _index_story(row, ids, narratives)
            except ValueError as error:
                raise ValueError(f"{path}, line {number}: {error}") from error
            rows.append(row)
    if not rows:
        raise ValueError(f"{path}: empty story collection")
    return rows


def split_stories(rows, seed=29):
    """Return train and development rows, holding out one fifth of each language."""
    train, dev = [], []
    ids, narratives = set(), set()
    groups = {"en": [], "ru": []}
    for row in rows:
        _index_story(row, ids, narratives)
        groups[row["language"]].append(row)
    for group in groups.values():
        group.sort(key=lambda row: sha256(f"{seed}\0{row['id']}".encode("utf-8")).digest())
        size = max(1, (len(group) + 2) // 5) if len(group) >= 2 else 0
        dev.extend(group[:size])
        train.extend(group[size:])
    return train, dev


def answer_metrics(pairs):
    """Score (reference, prediction) pairs. None denotes an explicit missing answer.

    Token F1 and exact match measure wording, so semantic correctness still
    needs separate grading. Unknown answers do not inflate answerable F1.
    """
    total = exact = answerable = answer_exact = actual_unknown = predicted_unknown = unknown_hits = 0
    f1_sum = 0.0
    for reference, prediction in pairs:
        total += 1
        if prediction is None:
            predicted_unknown += 1
        if reference is None:
            actual_unknown += 1
            if prediction is None:
                exact += 1
                unknown_hits += 1
            continue
        answerable += 1
        gold = _tokens(reference)
        found = _tokens(prediction) if prediction is not None else []
        if gold and gold == found:
            exact += 1
            answer_exact += 1
        if gold and found:
            overlap = sum((Counter(gold) & Counter(found)).values())
            f1_sum += 2 * overlap / (len(gold) + len(found))
    return {
        "total": total, "exact": exact, "exact_match": exact / total if total else None,
        "answerable": answerable, "answerable_exact_match": answer_exact / answerable if answerable else None,
        "answerable_token_f1": f1_sum / answerable if answerable else None,
        "unanswerable": actual_unknown, "predicted_unknown": predicted_unknown, "correct_unknown": unknown_hits,
        "unknown_precision": unknown_hits / predicted_unknown if predicted_unknown else None,
        "unknown_recall": unknown_hits / actual_unknown if actual_unknown else None,
    }
