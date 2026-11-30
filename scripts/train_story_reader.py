"""Train, select on held-out stories, then refit the bilingual reader on the full corpus."""
import argparse
from copy import deepcopy
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import random
import sys

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import story_reader as reader
import story_reader_features as features
from story_reader_data import answer_metrics, load_stories, split_stories
from story_reader_net import SpanReader, batch, decoding_scores
from story_reader_contrast import CONTRAST_FEATURES
from story_event_data import ROLES, STAGES, attach_events

EVENT_FILES = [ROOT / f"data/story_events_{lang}.jsonl" for lang in ("ru", "en")]


@dataclass
class Example:
    reading: reader.Reading
    answer: str | None
    target: np.ndarray
    left: np.ndarray
    right: np.ndarray
    distractors: np.ndarray
    role: int
    stage: int
    slot_spans: np.ndarray
    stage_spans: np.ndarray
    anchors: np.ndarray


def texts(rows):
    for row in rows:
        yield from row["turns"]
        yield from (qa["q"] for qa in row["qa"])


def examples(rows, tokenizer):
    output = []
    for row in rows:
        slots = row.get("event_slots", [])
        events = row.get("events", [])
        for qa in row["qa"]:
            reading = reader.encode(qa["q"], row["turns"], tokenizer)
            gold = (qa["answer"] or "").casefold()
            quotes = [reading.story[t][i:j].casefold() for t, i, j in reading.origins]
            target = np.array([quote == gold and origin[0] in qa["evidence"]
                               for quote, origin in zip(quotes, reading.origins)], dtype=bool)
            if "positive_origins" in qa:
                origins = set(qa["positive_origins"])
                target &= np.array([loc in origins for loc in reading.origins])
            if gold and not target.any():
                raise ValueError(f"Unreachable span in {row['id']}: {qa['answer']!r}")
            wrong = {text.casefold() for text in qa.get("distractors", [])}
            if not wrong.issubset(quotes):
                raise ValueError(f"Unreachable distractor in {row['id']}: {wrong.difference(quotes)}")
            wrong_origins = qa.get("wrong_origins", set())
            distractors = np.array([quote in wrong or origin in wrong_origins
                                    for quote, origin in zip(quotes, reading.origins)], dtype=bool)
            role, stage = qa.get("role"), qa.get("stage")
            if not role and gold:
                correct = {origin for keep, origin in zip(target, reading.origins) if keep}
                matched = [(kind, e.get("stage")) for event_slots, e in zip(slots, events)
                           for kind, locations in event_slots.items() if correct.intersection(locations)]
                roles, stages = {r for r, _ in matched}, {s for _, s in matched}
                role = next(iter(roles)) if len(roles) == 1 else None
                stage = next(iter(stages)) if len(stages) == 1 else None
            slot_positions = {loc for event_slots in slots for loc in event_slots.get(role, ())}
            stage_positions = {loc for e, event_slots in zip(events, slots) if stage in STAGES and e.get("stage") == stage
                               for locations in event_slots.values() for loc in locations}
            event = qa.get("event")
            anchor_locations = row["event_anchors"][event] if event is not None else []
            anchor_mask = np.array([loc is not None and any(loc[0] == t and a <= loc[1] and loc[2] <= b
                                   for t, a, b in anchor_locations) for loc in reading.word_origins])
            positions = reading.spans[target]
            left = np.isin(reading.spans[:, 0], positions[:, 0])
            right = np.isin(reading.spans[:, 1], positions[:, 1])
            output.append(Example(reading, qa["answer"], target, left, right, distractors,
                                  ROLES.index(role) if role in ROLES else -1,
                                  STAGES.index(stage) if stage in STAGES else -1,
                                  np.array([o in slot_positions for o in reading.origins]),
                                  np.array([o in stage_positions for o in reading.origins]), anchor_mask))
    return output


def semantic_loss(questions, predictions, valid, classes, spans):
    classes = torch.tensor(classes)
    known = classes.ge(0)
    if not known.any():
        return questions.new_zeros(())
    value = F.cross_entropy(questions[known], classes[known])
    # Rank all annotated spans of that role. An unannotated role in a story
    # remains unsupervised instead of supplying a possibly false negative.
    labels = torch.zeros_like(valid)
    for i, positives in enumerate(spans):
        labels[i, :len(positives)] = torch.from_numpy(positives)
    available = known & labels.any(1)
    if available.any():
        selected = predictions[torch.arange(len(classes)), :, classes.clamp_min(0)]
        ranked = selected.masked_fill(~valid, -1.e4)[available].log_softmax(1)
        value = value - ranked.masked_fill(~labels[available], -1.e4).logsumexp(1).mean()
    return value


def loss(net, samples):
    scores, unknown, qr, qs, roles, stages, valid, anchors = net(*batch([ex.reading for ex in samples]), supervise=True)
    b, n = scores.shape
    labels = torch.zeros((3, b, n), dtype=torch.bool)
    foils = torch.zeros((b, n), dtype=torch.bool)
    for i, s in enumerate(samples):
        labels[:, i, :len(s.target)] = torch.from_numpy(np.stack((s.target, s.left, s.right)))
        foils[i, :len(s.target)] = torch.from_numpy(s.distractors)
    positive = labels[0].any(dim=1)
    confidence = scores.max(1).values - unknown
    value = .8 * F.binary_cross_entropy_with_logits(confidence, positive.float())
    if positive.any():
        ranks = scores[positive].log_softmax(1)
        log_mass = ranks.masked_fill(~labels[:, positive], -1.e4).logsumexp(-1)
        value = value - (.65 * log_mass[0] + .175 * (log_mass[1] + log_mass[2])).mean()
    contrasted = foils.any(1)
    if contrasted.any():
        # The correct span (or the unknown logit) must outrank the most
        # convincing annotated alternative, including nested number fragments.
        gold = torch.where(positive, scores.masked_fill(~labels[0], -1.e4).amax(1), unknown)
        wrong = scores.masked_fill(~foils, -1.e4).amax(1)
        value = value + .65 * F.softplus(1. + wrong[contrasted] - gold[contrasted]).mean()
    evidence = torch.zeros_like(anchors, dtype=torch.bool)
    for i, sample in enumerate(samples):
        evidence[i, :len(sample.anchors)] = torch.from_numpy(sample.anchors)
    known_event = evidence.any(1)
    if known_event.any():
        ranked = anchors[known_event].log_softmax(1)
        value = value - .35 * ranked.masked_fill(~evidence[known_event], -1.e4).logsumexp(1).mean()
    return (value + .35 * semantic_loss(qr, roles, valid, [s.role for s in samples], [s.slot_spans for s in samples])
            + .17 * semantic_loss(qs, stages, valid, [s.stage for s in samples], [s.stage_spans for s in samples]))


@torch.inference_mode()
def evaluate(model, samples):
    model.eval()
    predictions = []
    contrasted = preferred = 0
    for offset in range(0, len(samples), 10):
        group = samples[offset:offset + 10]
        readings = [e.reading for e in group]
        raw, unknown = model(*batch(readings))
        ranks = decoding_scores(raw, readings)
        values, best = ranks.max(1)
        for i, (e, index, margin) in enumerate(zip(group, best.tolist(), (values - unknown).tolist())):
            t, a, b = e.reading.origins[index]
            predictions.append((e.answer, e.reading.story[t][a:b], margin))
            if e.distractors.any():
                scores = raw[i, :len(e.target)]
                gold = scores[e.target].max() if e.target.any() else unknown[i]
                preferred += int(gold > scores[e.distractors].max())
                contrasted += 1
    choices = []
    margins = np.array([margin for _, _, margin in predictions])
    thresholds = sorted({0., *np.quantile(margins, np.linspace(0., 1., 31)).tolist()})
    for threshold in thresholds:
        metrics = answer_metrics((a, s if m >= threshold else None) for a, s, m in predictions)
        metrics.update(contrast_questions=contrasted, gold_above_distractor=preferred)
        # Overall exact match already rewards a correct abstention. F1 also
        # gives credit to semantically useful extracts with different edges.
        score = (.30 * metrics["answerable_token_f1"] + .50 * metrics["exact_match"]
                 + .20 * min(.75, metrics["unknown_recall"]))
        choices.append((score, -abs(threshold), threshold, metrics))
    best = max(choices, key=lambda row: row[:2])
    return best[0], best[2], best[3]


def train(rows, epochs, seed, dev=None):
    torch.manual_seed(seed)
    rng = random.Random(seed)
    tokenizer = reader.WordPieces.train(texts(rows))
    model = SpanReader(len(tokenizer.ids) + 2)
    smoothed = deepcopy(model).eval()
    smoothed.requires_grad_(False)
    samples = examples(rows, tokenizer)
    development = examples(dev, tokenizer) if dev else []
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.015)
    best = None
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        rng.shuffle(samples)
        for start in range(0, len(samples), 12):
            optimizer.zero_grad()
            cost = loss(model, samples[start:start + 12])
            if not torch.isfinite(cost):
                raise ValueError("Non-finite training loss")
            cost.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.)
            optimizer.step()
            # Average successive estimates to reduce changes in evidence scores
            # caused by the order of small bilingual training batches.
            with torch.no_grad():
                torch._foreach_lerp_(list(smoothed.parameters()), list(model.parameters()), .025)
        if development and (epoch == 1 or epoch % 4 == 0 or epoch == epochs):
            score, threshold, metrics = evaluate(smoothed, development)
            history.append({"epoch": epoch, "threshold": threshold, **metrics})
            print(f"dev {epoch}: span F1={metrics['answerable_token_f1']:.3f} exact={metrics['exact_match']:.3f} null recall={metrics['unknown_recall']:.3f}", flush=True)
            if best is None or score > best[0]:
                best = (score, epoch, threshold)
        if not development and epoch % 8 == 0:
            print(f"refit {epoch}/{epochs}", flush=True)
    return smoothed, tokenizer, best, history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=ROOT / "data/story_reader_200.jsonl")
    parser.add_argument("--output", type=Path, default=reader.MODEL)
    parser.add_argument("--events", type=Path, nargs="+", default=EVENT_FILES)
    parser.add_argument("--epochs", type=int, default=32)
    parser.add_argument("--seed", type=int, default=29)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    rows = load_stories(args.corpus)
    train_rows, dev_rows = split_stories(rows, args.seed)
    attach_events(rows, args.events)
    _, _, (_, chosen, threshold), logs = train(train_rows, args.epochs, args.seed, dev_rows)
    model, tokenizer, _, _ = train(rows, chosen, args.seed)
    digest = sha256(args.corpus.read_bytes()).hexdigest()
    total_questions = sum(len(s["qa"]) for s in rows)
    metadata = {"version": 3, "corpus_sha256": digest, "seed": args.seed, "epochs": chosen,
                "stories": len(rows), "questions": total_questions, "parameters": sum(p.numel() for p in model.parameters()),
                "events": sum(len(r["events"]) for r in rows),
                "annotation_sha256": {p.name: sha256(p.read_bytes()).hexdigest() for p in args.events},
                "event_questions": sum("event" in q for r in rows for q in r["qa"]),
                "contrast_questions": sum(bool(q.get("distractors")) for r in rows for q in r["qa"]),
                "distractors": sum(len(q.get("distractors", ())) for r in rows for q in r["qa"]),
                "train_ids": [r["id"] for r in train_rows], "dev_ids": [r["id"] for r in dev_rows],
                "refit_ids": [r["id"] for r in rows], "development": logs}
    checkpoint = {"weights": model.state_dict(), "alphabet": tokenizer.alphabet, "merges": tokenizer.merges,
                  "threshold": threshold, "feature_names": list(features.TOKEN_FEATURES),
                  "question_names": list(features.QUESTION_FEATURES), "contrast_names": list(CONTRAST_FEATURES),
                  "metadata": metadata}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temp = args.output.with_suffix(".tmp")
    torch.save(checkpoint, temp)
    temp.replace(args.output)
    print(json.dumps({k: metadata[k] for k in ("stories","questions","epochs","parameters","corpus_sha256")}), flush=True)


if __name__ == "__main__":
    main()
