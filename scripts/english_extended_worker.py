"""Child process for the project-trained acoustic ensemble (stdin is length-framed)."""

from pathlib import Path
import gc
import json
import struct
import sys

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "experiments" / "english-spontaneous"
sys.path[:0] = [str(ARCHIVE), str(ROOT)]
import numpy as np
import english_answer_support
import english_detail_acoustic
import english_extended_consensus as consensus
import inference
from english_extended_units import ExtendedNetwork, RetainedSearch, checkpoint_network, checkpoint_state
import policy


def initialize(model=None, grammar=None):
    inference.init(ARCHIVE / "acoustic.npz", grammar or ARCHIVE / "grammar.gz", False)
    # The three token tries read the identical n-gram counts. Keep a single
    # sparse transition table for the lifetime of the voice chat.
    inference.bpes.gram = inference.chars.gram
    inference.phones.gram = inference.chars.gram
    inference.base = None
    gc.collect()
    if model:
        with np.load(model, allow_pickle=False) as d:
            inference.net = checkpoint_network(d, inference.tok).eval()
            inference.net.load_state_dict(checkpoint_state(inference.net, d))
            inference.means, inference.scales = d["obs_mean"], d["obs_scale"]
            if isinstance(inference.net, ExtendedNetwork):
                retained, _, mean, scale = english_detail_acoustic.encoder()
                if not (np.allclose(mean, inference.means) and
                        np.allclose(scale, inference.scales)):
                    raise ValueError("Mismatch between the English acoustic feature scales")
                inference.net = RetainedSearch(inference.net, retained).eval()
                inference.net.choice_weights = d["word_choice"]
                inference.net.choice_margin = float(d["choice_margin"])
    with np.load(ARCHIVE / "final-policy.npz", allow_pickle=False) as d:
        return d["rank"], (d["mean"], d["scale"], d["gate"])


def select_result(readout, calibration, votes=None):
    empty = dict(
        source="extendedEnglish",
        text="",
        confidence=0.0,
        firstPass=False,
        confirm=True,
        alternatives=[],
        readings=[],
        greedy=[],
    )
    if not readout:
        return empty
    rank, gate = calibration
    index, conf, complete = policy.choose(readout, rank, gate)
    matrix = np.nan_to_num(np.asarray(readout["x"]), nan=-9.0, neginf=-9.0, posinf=9.0)
    ranked = np.argsort(matrix @ rank)[::-1]
    paths = readout["paths"]
    original = paths[index]
    text = original
    if votes is not None and len(original.split()) >= 6:
        combined = consensus.combine(consensus.sources(readout, rank, index), votes)
        if combined:
            text = combined
    # The full-answer gate was fitted to the ranked acoustic hypothesis.
    # A changed reading needs a new whole-answer check in the dialogue layer.
    if policy.canonical(original) != policy.canonical(text):
        conf, complete = 0.0, False
    return dict(
        source="extendedEnglish",
        text=text,
        confidence=round(conf, 5),
        firstPass=bool(complete and conf >= 0.65),
        confirm=not (complete and conf >= 0.65),
        alternatives=list(dict.fromkeys([text, original, *(paths[k] for k in ranked)]))[
            :8
        ],
        readings=readout["opts"],
        greedy=readout["greedy"],
    )


def decode_observations(observed, calibration, votes):
    readout = inference.run(observed)
    result = select_result(readout, calibration, votes)
    if not result["text"] or result["firstPass"]:
        return result
    if english_detail_acoustic.HEAD.is_file() and english_detail_acoustic.SELECTION.is_file():
        result["detailEvidence"] = english_detail_acoustic.evidence(
            observed, result, encoded=getattr(inference.net, "retained_encoding", None)
        )
    if "_localFrames" in readout:
        from english_extended_word_choice import choices
        import english_extended_length_edits as length_edits
        reviewed = english_detail_acoustic.refine(
            observed, english_answer_support.readings_support(result, len(observed))
        )
        anchor = reviewed["text"]
        top = result["alternatives"][:5]
        top.extend([top[0]] * (5 - len(top)))
        proposal = choices(
            anchor, [*result["readings"], *result["greedy"], *top],
            readout["_localFrames"], inference.tok, inference.net.units,
            inference.net.choice_weights, inference.net.choice_margin,
        )
        if length_edits.MODEL.is_file() and not reviewed.get("firstPass"):
            proposal = length_edits.revise(
                proposal, result["readings"], result["greedy"], result["alternatives"],
                readout["_localFrames"], inference.tok, inference.net.units,
            )
        if proposal != anchor:
            result["acousticWordRevision"] = {"anchor": anchor, "text": proposal}
    return result


def main():
    model = ROOT / "models" / "english_extended_acoustic.npz"
    grammar = ROOT / "models" / "english_extended_grammar.json.gz"
    calibration = initialize(
        model if model.exists() else None, grammar if grammar.exists() else None
    )
    votes = np.load(
        ROOT / "models" / "english_extended_word_votes.npy", allow_pickle=False
    )
    stream = sys.stdin.buffer
    while True:
        header = stream.read(4)
        if len(header) != 4:
            break
        (frames,) = struct.unpack("<I", header)
        if not 1 <= frames <= 1008:
            raise ValueError("Invalid acoustic frame count")
        payload = stream.read(frames * 70 * 4)
        if len(payload) != frames * 70 * 4:
            break
        try:
            observed = np.frombuffer(payload, dtype="<f4").reshape(frames, 70)
            result = decode_observations(observed, calibration, votes)
            line = json.dumps(result, allow_nan=False)
        except Exception as error:
            line = json.dumps({"error": f"{type(error).__name__}: {error}"})
        print(line, flush=True)


if __name__ == "__main__":
    main()
