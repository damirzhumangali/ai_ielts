"""Run the isolated research recognizer in the local Sam project environment."""

import argparse, json, sys
from pathlib import Path
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--project",
        required=True,
        type=Path,
        help="Path to the installed Sam source and project-owned runtime models",
    )
    audio = parser.add_mutually_exclusive_group(required=True)
    audio.add_argument("--wav", type=Path)
    audio.add_argument("--features", type=Path)
    args = parser.parse_args()
    sys.path.insert(1, str(args.project.resolve()))
    import english_spelling, starter, inference, policy

    root = Path(__file__).resolve().parent
    if args.wav:
        signal = starter.prepare_mic(
            starter.read_wav(args.wav.read_bytes(), max_seconds=18)
        )
        if signal is None:
            print(json.dumps({"text": "", "firstPass": False, "reason": "silence"}))
            return
        obs = english_spelling.observations(signal)
    else:
        obs = np.load(args.features, allow_pickle=False).astype("f")
    if obs.ndim != 2 or obs.shape[1] != 70 or not 1 <= len(obs) <= 1008:
        raise ValueError("Expected 1–1008 frames with 70 acoustic measurements each")
    inference.init(root / "acoustic.npz", root / "grammar.gz", False)
    readings = inference.run(obs)
    if not readings:
        print(json.dumps({"text": "", "firstPass": False}))
        return
    with np.load(root / "final-policy.npz", allow_pickle=False) as d:
        idx, prob, complete = policy.choose(
            readings, d["rank"], (d["mean"], d["scale"], d["gate"])
        )
    print(
        json.dumps(
            {
                "text": readings["paths"][idx],
                "confidence": prob,
                "firstPass": bool(prob >= 0.65 and complete),
                "confirm": not bool(prob >= 0.65 and complete),
            }
        )
    )


if __name__ == "__main__":
    main()
