"""Fit and evaluate the two-language IELTS long-response router from local acoustic measurements."""

import argparse
from collections import defaultdict
import csv
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import coach_language_id as lid
import starter


def digest(s):
    return hashlib.sha256(s.encode()).digest()


@lru_cache(maxsize=40)
def packed_file(path):
    return np.load(path, mmap_mode="r", allow_pickle=False)


def read_row(row, scale):
    if "offset" in row:
        start = row["offset"]
        block = packed_file(row["path"])[start:start + row["length"]]
        return block.astype("float32") * scale["step"] + scale["low"]
    return np.load(row["path"], allow_pickle=False).astype("float32")


def english(path):
    if path.suffix == ".json":
        return json.loads(path.read_text())
    return [json.loads(line) for line in path.open()]


def english_selection(paths, selection):
    rows = [r for path in paths for r in english(path)]
    regional = [r for r in rows if r["group"] == "regional"]
    if not regional:
        return rows
    selected = [r for r in regional if r["speaker"] in selection["speakers"]]
    identities = "\n".join(sorted(
        f"{r['key']} {r['segment_pcm_sha256']} {r['length']}" for r in selected
    )).encode()
    if hashlib.sha256(identities).hexdigest() != selection["identities_sha256"]:
        raise ValueError("The selected CORAAL source segments differ from the pinned manifest")
    return [r for r in rows if r["group"] != "regional"] + selected


def russian(paths):
    items = {}
    for path in paths:
        with path.open() as f:
            for r in csv.DictReader(f, delimiter="\t"):
                key = Path(r["path"]).stem
                items[key] = dict(r, key=key, group="ru-cv" if key.startswith("common_voice") else "ru-read")
    return list(items.values())


def summaries(rows, scale, target, limits):
    counts = defaultdict(int)
    out = []
    for r in sorted(rows, key=lambda r: digest("sam-developed-lid/" + r["key"])):
        group, key = r["group"], r["key"]
        if counts[group] >= limits.get(group, 100000) or r.get("length", 180) < lid.DEVELOPED_MIN_FRAMES:
            continue
        if "seconds" in r and float(r["seconds"]) < 3.4:
            continue
        o = read_row(r, scale)
        if len(o) < lid.DEVELOPED_MIN_FRAMES:
            continue
        if len(o) > 400:
            middle = len(o) // 2
            o = np.concatenate((o[:200], o[middle:middle + 200]))
        # The English q8 arrays are already dequantized with precisely this scale.
        raw = lid.features(o)
        feat = raw if "offset" in r else lid._quantized_features(o, **scale)
        base = lid._model()
        prior = (raw - base["center"]) / base["scale"] @ base["weight"] + base["intercept"]
        out.append((key, group, float(prior), feat, target))
        counts[group] += 1
    return out


def fit(rows):
    train = [r for r in rows if digest("lid-margin/" + r[0])[0] >= 38]
    margins = [r for r in rows if digest("lid-margin/" + r[0])[0] < 38]
    x, y, old = np.stack([r[3] for r in train]), np.array([r[4] for r in train]), np.array([r[2] for r in train])
    center, scale = x.mean(0), np.maximum(x.std(0), .025)
    x = np.column_stack(((x-center)/scale, np.ones(len(x)))).astype("float64")
    w = np.zeros(x.shape[1])
    balance = len(y) / (2 * np.bincount(y)[y])
    reg = np.diag([16.] * (len(w) - 1) + [.025])
    for _ in range(25):
        p = 1 / (1 + np.exp(-np.clip(old + x @ w, -40, 40)))
        grad = x.T @ (balance * (p-y)) + reg @ w
        hess = x.T @ (x * (balance * p * (1-p))[:,None]) + reg
        step = np.linalg.solve(hess, grad)
        # Backtracking prevents a large Newton step from saturating the logistic model.
        def loss(v):
            a = old + x @ v
            return np.sum(balance * (np.logaddexp(0, a) - y * a)) + .5 * v @ reg @ v
        magnitude = 1.
        while magnitude > .01 and loss(w - magnitude * step) > loss(w):
            magnitude *= .5
        w -= magnitude * step
        if np.linalg.norm(magnitude * step) < 1e-5:
            break
    model = dict(center=center, scale=scale, weight=w[:-1], intercept=w[-1])
    def score(r):
        return r[2] + (r[3]-center)/scale @ w[:-1] + w[-1]
    ru = [score(r) for r in margins if r[4] == 1 and r[2] >= 0]
    en = [score(r) for r in margins if r[4] == 0 and r[2] < 0]
    model.update(switch_below=min(-2., min(ru) - .25), switch_above=max(2., max(en) + .25))
    audit = {"fit": dict_counts(train), "margin": dict_counts(margins)}
    return model, audit


def dict_counts(rows):
    out = defaultdict(int)
    for r in rows:
        out[r[1]] += 1
    return dict(out)


def evaluate(rows, model):
    groups = defaultdict(lambda: dict(count=0, prior_correct=0, developed_correct=0, fixed=0, regressed=0))
    for key, group, base, summary, target in rows:
        original = int(base >= 0) == target
        adapted = int(lid._developed_logit(base, summary, model) >= 0) == target
        result = groups[group]
        for name, value in (("count", 1), ("prior_correct", original), ("developed_correct", adapted),
                            ("fixed", adapted and not original), ("regressed", original and not adapted)):
            result[name] += int(value)
    return dict(groups)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--english-train", nargs="+", type=Path, required=True)
    p.add_argument("--english-eval", nargs="+", type=Path, required=True)
    p.add_argument("--russian-manifests", nargs="+", type=Path, required=True)
    p.add_argument("--russian-test-waves", type=Path, required=True)
    p.add_argument("--scale", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--report", type=Path, required=True)
    p.add_argument("--regional-selection", type=Path, default=ROOT / "data/coach_developed_regional_selection.json")
    p.add_argument("--include-regional", action="store_true")
    args = p.parse_args()
    with np.load(args.scale) as z:
        scale = {"low": z["low"], "step": z["step"]}
    russian_rows = russian(args.russian_manifests)
    selection = json.loads(args.regional_selection.read_text())
    train_rows = [r for r in english_selection(args.english_train, selection["train"]) if r.get("split", "train") == "train"]
    if not args.include_regional:
        train_rows = [r for r in train_rows if r["group"] != "regional"]
    samples = summaries(train_rows, scale, 0, {"edacc":1800, "ami":1800})
    samples += summaries([r for r in russian_rows if r["split"] == "train"], scale, 1, {"ru-cv":3300})
    model, report = fit(samples)
    hold = {r["key"]:r for r in english_selection(args.english_eval, selection["dev"])}
    assert not set(hold).intersection(r[0] for r in samples)
    control = summaries(hold.values(), scale, 0, {})
    control += summaries([r for r in russian_rows if r["split"] == "dev"], scale, 1, {})
    base = lid._model()
    for p in sorted(args.russian_test_waves.glob("*.wav")):
        x = starter.read_wav(p.read_bytes(), max_seconds=90)
        o = lid.observations(x)
        if o is None or len(o) < lid.DEVELOPED_MIN_FRAMES:
            continue
        raw = lid.features(o)
        prior = (raw-base["center"])/base["scale"] @ base["weight"] + base["intercept"]
        control.append((p.stem, "ru-fleurs", float(prior), lid._quantized_features(o, **scale), 1))
    report.update(evaluation=evaluate(control, model), switch_below=float(model["switch_below"]),
                  switch_above=float(model["switch_above"]), min_frames=lid.DEVELOPED_MIN_FRAMES,
                  training_manifest_sha256={str(p.name)+"@"+p.parent.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in args.english_train+args.russian_manifests},
                  regional_selected_source_identities={role: values["identities_sha256"] for role,values in selection.items()},
                  control_note="All long dev recordings; Common Voice dev is file-disjoint, speaker IDs unavailable. AMI includes fresh-control and internal extended dev. FLEURS tested directly from the audio waveform.")
    np.savez_compressed(args.output, **model, low=scale["low"], step=scale["step"])
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["evaluation"]), flush=True)


if __name__ == "__main__":
    main()
