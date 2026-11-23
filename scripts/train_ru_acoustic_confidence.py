"""Rebuild the local lesson acoustics verifier from aggregate, transcript-free training features."""
import argparse
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "data" / "ru_lesson_confidence_training.npz"
DEFAULT_MODEL = ROOT / "models" / "ru_acoustic_confidence.npz"


def _fit(x, target, sources):
    # Balance synthetic questions, natural near-miss pairs, human word splices and
    # unrelated natural controls. Source is used for weighting only during fitting.
    importance = np.ones(len(target), dtype=float)
    for group, budget in enumerate((.38, .29, .21, .12)):
        selected = sources == group
        importance[selected] = budget / max(1, selected.sum())
    importance *= len(importance) / importance.sum()
    mean = np.average(x, axis=0, weights=importance)
    std = np.maximum(np.sqrt(np.average((x - mean) ** 2, axis=0, weights=importance)), .08)
    design = np.column_stack((np.clip((x - mean) / std, -6., 6.), np.ones(len(x))))
    penalty = np.diag([6.] * x.shape[1] + [.01])
    coef = np.zeros(design.shape[1])
    for _ in range(30):
        prob = 1 / (1 + np.exp(-np.clip(design @ coef, -30., 30.)))
        grad = design.T @ (importance * (prob - target)) + penalty @ coef
        hessian = design.T @ (design * (importance * prob * (1 - prob))[:, None]) + penalty
        step = np.linalg.solve(hessian, grad)
        coef -= step
        if np.max(np.abs(step)) < 1.e-5:
            break
    return dict(mean=mean, std=std, weight=coef[:-1], intercept=coef[-1])


def _scores(x, model):
    return np.clip((x - model["mean"]) / model["std"], -6., 6.) @ model["weight"] + model["intercept"]


def _operating_point(scores, target):
    if target.all() or not target.any():
        raise ValueError("Calibration requires independently labeled correct and incorrect candidates")
    return max(0., float(scores[~target].max())) + .18


def train(dataset, output):
    with np.load(dataset, allow_pickle=False) as data:
        features = data["features"].astype(float)
        labels = data["labels"].astype(bool)
        source = data["source"]
        development = data["fold"] == 0
        gaps = data["phone_margins"].astype(float)
    training = ~development
    # Forced natural utterance pairs train the acoustic verifier. For threshold
    # selection only include actual hypotheses emitted by three different networks.
    calibration = development & (source != 1)
    base = _fit(features[training], labels[training], source[training])
    logits = _scores(features, base)
    threshold = _operating_point(logits[calibration], labels[calibration])
    fourth = np.isfinite(gaps).all(axis=1) & (gaps[:, 0] > -2.) & (gaps[:, 1] > -.5) & (gaps[:, 2] > .5)
    extra = np.column_stack((logits, np.tanh(gaps / 7.)))
    fourth_train = training & fourth
    fourth_calibration = calibration & fourth
    corroborated = _fit(extra[fourth_train], labels[fourth_train], source[fourth_train])
    verified = _scores(extra[fourth_calibration], corroborated)
    fourth_threshold = _operating_point(verified, labels[fourth_calibration])
    model = {**base, **{"four_" + key: value for key, value in corroborated.items()},
             "three_threshold": threshold, "four_threshold": fourth_threshold}
    np.savez_compressed(output, **model)
    print(f"Training pairs {training.sum()}, including {fourth_train.sum()} for the phone-vote head.")
    print(f"Three-way calibration: {calibration.sum()} candidates, "
          f"{(logits[calibration] >= threshold).sum()} accepted; threshold {threshold:.3f}.")
    print(f"Four-way calibration: {fourth_calibration.sum()} candidates, "
          f"{(verified >= fourth_threshold).sum()} accepted; threshold {fourth_threshold:.3f}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output", type=Path, default=DEFAULT_MODEL)
    args = parser.parse_args()
    train(args.dataset, args.output)
