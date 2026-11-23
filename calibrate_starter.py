"""Fit a rejection gate on simulated lesson phrases and real unrelated speech.

Uses ASR validation utterances only. No lesson evaluation recordings are read.
The shared gate is calibrated on the original introduction and café vocabulary.
New role plays use this gate provisionally and are evaluated separately.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import starter


def collect(folder, rng):
    units = defaultdict(list)
    negatives = []
    for lab in sorted((folder / "lab").glob("*.lab")):
        if int(lab.stem[-4:]) % 16 != 1:
            continue
        wav = folder / "wav" / lab.with_suffix(".wav").name
        if not wav.is_file():
            continue
        sound = starter.read_wav(wav.read_bytes())
        parts, edges = [], [0]
        for row in lab.read_text().splitlines():
            if len(row.split()) == 3:
                end, _, phone = row.split()
                parts.append(phone)
                edges.append(min(len(sound), round(float(end) * 16000)))
        for i, phone in enumerate(parts):
            if phone == "pau":
                continue
            for n in range(1, min(8,len(parts)-i)+1):
                seq = tuple(parts[i:i+n])
                if "pau" in seq or edges[i+n]-edges[i] < 100:
                    break
                units[seq].append((sound, edges[i], edges[i+n]))
        duration = int(rng.integers(6500, 31000))
        start = int(rng.integers(0,max(1,len(sound)-duration)))
        negatives.append(sound[start:start+duration])
    return units, negatives


def join_sample(seq, units, rng):
    clips = []
    i = 0
    while i < len(seq):
        if seq[i] == "pau":
            # "Tea, please" is spoken both continuously and with a brief pause.
            if rng.random() < .5:
                clips.append(np.zeros(int(rng.uniform(.05, .16) * 16000)))
            i += 1
            continue
        for n in range(min(8,len(seq)-i),0,-1):
            pool = units.get(tuple(seq[i:i+n]))
            if pool:
                audio, begin, end = pool[int(rng.integers(len(pool)))]
                clip = audio[begin:end].copy()
                fade = min(32,len(clip)//3)
                if fade:
                    clip[:fade] *= np.linspace(0,1,fade)
                    clip[-fade:] *= np.linspace(1,0,fade)
                clips.append(clip)
                i += n
                break
        else:
            raise ValueError(f"Missing phone: {seq[i]}")
    sound = np.concatenate(clips)
    return np.interp(np.arange(0,len(sound),rng.uniform(.90,1.11)), np.arange(len(sound)),sound)


def fit(folders, *, cost_limit=None, margin_floor=None):
    rng = np.random.default_rng(52)
    pos, neg = [], []
    for folder in folders:
        units, negatives = collect(folder,rng)
        for text in starter.ORIGINAL_LINES:
            for _ in range(6):
                match = starter.match_audio(join_sample(starter.phones(text),units,rng), starter.ORIGINAL_LINES)
                if match:
                    pos.append((match[0] == text, *match[1:]))
        neg.extend(m[1:] for clip in negatives if (m := starter.match_audio(clip, starter.ORIGINAL_LINES)))
    p, n = np.asarray(pos), np.asarray(neg)
    trials = []
    for max_cost in np.arange(9, 31) / 10:
        if cost_limit is not None and max_cost > cost_limit:
            continue
        for min_margin in [.04,.07,.1,.15,.2,.25,.30,.35,.4,.5]:
            if margin_floor is not None and min_margin < margin_floor:
                continue
            accept_pos = (p[:,1] <= max_cost) & (p[:,2] >= min_margin)
            false_accept = np.mean((n[:,0]<=max_cost) & (n[:,1]>=min_margin))
            if false_accept <= .04:
                correct = np.mean(accept_pos * p[:,0])
                wrong = np.mean(accept_pos * (1-p[:,0]))
                trials.append((correct-2*wrong, -false_accept, -max_cost, min_margin))
    if not trials:
        raise RuntimeError("No candidate met the false-accept limit.")
    _, fpr, cost, margin = max(trials)
    cost = float(-cost)
    accepted = (p[:,1] <= cost) & (p[:,2] >= margin)
    settings = {"max_cost":cost, "min_margin":margin,
                "calibration_assembled_phrases":len(p), "calibration_nonlesson_excerpts":len(n),
                "calibration_correct":int(np.sum(accepted & (p[:,0] == 1))),
                "calibration_wrong_phrase":int(np.sum(accepted & (p[:,0] == 0))),
                "calibration_nonlesson_accepted":int(np.sum((n[:,0] <= cost) & (n[:,1] >= margin))),
                "calibration_false_accept_rate":round(float(-fpr),3)}
    (starter.BASE/"models/starter_gate.json").write_text(json.dumps(settings,indent=2)+"\n")
    print(settings)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders",nargs="+",type=Path)
    parser.add_argument("--max-cost", type=float, help="Upper bound on acceptable acoustic cost.")
    parser.add_argument("--min-margin", type=float, help="Lower bound on the lead over competing phrases.")
    args = parser.parse_args()
    fit(args.folders, cost_limit=args.max_cost, margin_floor=args.min_margin)
