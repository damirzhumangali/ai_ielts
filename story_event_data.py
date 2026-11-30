"""Ground event supervision in exact character spans of the original learner turns."""
import json
from pathlib import Path

import story_reader_features as features

ROLES = ("actor", "recipient", "action", "object", "place", "time", "reason", "means", "amount", "duration", "source")
STAGES = ("expected", "reported", "observed", "actual", "previous", "planned")


def _occurrences(turn, phrase):
    if not isinstance(phrase, str) or not phrase.strip():
        return []
    tokens = features.tokens(turn)
    ends = {m.end() for m in tokens}
    return [(m.start(), m.start() + len(phrase)) for m in tokens
            if m.start() + len(phrase) in ends and
            turn[m.start():m.start() + len(phrase)].casefold() == phrase.casefold()]


def _evidence(turn, phrase, anchors):
    positions = _occurrences(turn, phrase)
    if not positions:
        raise ValueError(f"no token-aligned evidence for {phrase!r}")
    distance = lambda pos: min(max(0, a - pos[1], pos[0] - b) for a, b in anchors)
    nearest = min(map(distance, positions))
    return [pos for pos in positions if distance(pos) == nearest]


def attach_events(rows, paths):
    """Join annotations by story ID before splitting, without sharing labels across stories."""
    by_id = {r["id"]: r for r in rows}
    seen = set()
    for path in paths:
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            annotation = json.loads(line)
            sid = annotation["id"]
            if sid in seen or sid not in by_id:
                raise ValueError(f"unknown or repeated annotated story {sid}")
            seen.add(sid)
            try:
                _attach(by_id[sid], annotation)
            except (KeyError, ValueError, IndexError, TypeError) as exc:
                raise ValueError(f"{sid}: {exc}") from exc
    if seen != set(by_id):
        raise ValueError(f"missing annotations for {sorted(set(by_id) - seen)}")


def _attach(row, annotations):
    slots = []
    event_anchors = []
    for event in annotations["events"]:
        turn = event["turn"]
        if type(turn) != int or not 0 <= turn < len(row["turns"]):
            raise ValueError("invalid event turn")
        source = row["turns"][turn]
        anchors = _occurrences(source, event["anchor"])
        stage = event.get("stage")
        if not anchors or stage not in (None, "unspecified", *STAGES):
            raise ValueError(f"invalid event anchor or stage: {event}")
        current = {}
        for role, quote in event["roles"].items():
            if role not in ROLES:
                raise ValueError(f"invalid role {role}")
            current[role] = [(turn, a, b) for a, b in _evidence(source, quote, anchors)]
        slots.append(current)
        event_anchors.append([(turn, a, b) for a, b in anchors])
    if not slots:
        raise ValueError("empty event list")
    row["events"] = annotations["events"]
    row["event_slots"] = slots
    row["event_anchors"] = event_anchors
    questions = {q["q"].casefold().strip(" ?.!") for q in row["qa"]}
    for item in annotations["qa"]:
        event, role, answer = item["event"], item["role"], item["answer"]
        qkey = item["q"].casefold().strip(" ?.!")
        if role not in ROLES or not qkey or qkey in questions:
            raise ValueError(f"invalid role or duplicate question: {item}")
        questions.add(qkey)
        qa = dict(q=item["q"], answer=answer, evidence=[], role=role, event=event)
        if event is not None:
            if type(event) != int or not 0 <= event < len(slots):
                raise ValueError("invalid event index")
            source = annotations["events"][event]
            quote = source["roles"][role]
            if not isinstance(answer, str) or quote.casefold() != answer.casefold():
                raise ValueError(f"answer must be its annotated role span: {item}")
            qa.update(evidence=[source["turn"]], positive_origins=slots[event][role], stage=source.get("stage"))
        elif answer is not None:
            raise ValueError("an ungrounded question must have a null answer")
        # Confusers are spans with the right role at another event, or a
        # different role at the right event. Never penalise the correct wording.
        wrong = set()
        for i, other in enumerate(slots):
            for other_role, positions in other.items():
                if other_role == role or i == event:
                    for t, a, b in positions:
                        if row["turns"][t][a:b].casefold() != (answer or "").casefold():
                            wrong.add((t, a, b))
        qa["wrong_origins"] = wrong
        row["qa"].append(qa)
