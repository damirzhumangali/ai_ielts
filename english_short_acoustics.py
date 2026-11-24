"""Compare short answer hypotheses against locally trained phoneme and word CTC heads."""
from functools import lru_cache
from itertools import groupby
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

import english_conversational_ctc as conversation
import english_phone_ctc as phones
import english_spelling as spelling
from english_spoken_readback import UNFINISHED

MODEL = Path(__file__).resolve().parent / "models" / "english_short_acoustics.npz"


@lru_cache(maxsize=1)
def vocabulary():
    return {word: i for i, word in enumerate(conversation.models()[3], len(phones.LABELS))}


def head_features(frames, labels):
    greedy = [label for label, _ in groupby(frames.argmax(axis=1)) if label]
    costs = spelling.ctc_costs(frames, labels)
    costs = np.nan_to_num(costs, nan=6., posinf=6.).clip(0., 6.)
    distances = np.array([conversation.edit(greedy, path) / max(len(greedy), len(path), 1)
                          for path in labels])
    lengths = np.array([len(path) for path in labels]) / max(1, len(greedy))
    # The greedy alignment supplies a recording-specific floor for the CTC cost.
    greedy_cost = spelling.ctc_costs(frames, [greedy])[0]
    return np.column_stack((costs, costs - costs.min(), costs - greedy_cost, distances, lengths))


def evidence(observed, paths, *, phone_frames=None):
    word_model, phone_model, _, _, _ = conversation.models()
    phrases = [" ".join(path) for path in paths]
    if phone_frames is None:
        phone_frames = conversation.log_probabilities(observed, phone_model)
    word_frames = conversation.log_probabilities(observed, word_model)
    phone_scores = head_features(phone_frames, [phones.encode(text) or [] for text in phrases])
    word_scores = head_features(word_frames, [conversation.encoded(text, vocabulary()) for text in phrases])
    return np.column_stack((phone_scores, word_scores))


def rank_features(acoustic, previous_scores):
    return np.column_stack((acoustic, previous_scores - previous_scores.max()))


def confidence_features(acoustic, scores, previous_confidence, path, words, index):
    others = np.delete(scores, index)
    relative = scores[index] - others.max() if len(others) else 0.
    confidence = float(np.clip(previous_confidence, .001, .999))
    return np.r_[acoustic[index], np.log(confidence / (1-confidence)), relative,
                 len(path), words[:, 38].min()]


_WEIGHT_SHAPES = {
    "rank": (11,), "gcenter": (14,), "gscale": (14,), "gcoef": (15,),
    "supported_cost": (2,), "automatic": (),
}


def read_weights(path):
    with open(path, "rb") as stream:
        archive = np.load(stream, allow_pickle=False)
        if not isinstance(archive, np.lib.npyio.NpzFile):
            raise ValueError("Expected a short-answer model archive")
        with archive:
            if not _WEIGHT_SHAPES.keys() <= set(archive.files):
                raise ValueError("Incomplete short-answer weights")
            model = {name: archive[name] for name in _WEIGHT_SHAPES}
    for name, value in model.items():
        if (value.shape != _WEIGHT_SHAPES[name] or value.dtype.kind not in "fiu"
                or not np.isfinite(value).all()):
            raise ValueError(f"Incompatible short-answer weight {name}")
    if (np.any(model["gscale"] <= 0) or np.any(model["supported_cost"] < 0)
            or not 0 < model["automatic"] <= 1):
        raise ValueError("Invalid short-answer calibration")
    return model


@lru_cache(maxsize=1)
def _published_weights(path, inode, mtime, size):
    # The stat values key the cache by publication, including after an invalid
    # file is replaced. Each recognition keeps a single immutable snapshot.
    try:
        return read_weights(path)
    except (OSError, ValueError, EOFError, BadZipFile):
        return None


def weights():
    if not all(p.is_file() for p in (conversation.MODEL, conversation.PHONES, conversation.POLICY)):
        return None
    try:
        info = MODEL.stat()
    except OSError:
        return None
    return _published_weights(MODEL, info.st_ino, info.st_mtime_ns, info.st_size)


# English permits stranded prepositions and auxiliary verbs. Check the actual
# ending against audio continuations, so a complete “the people I work with”
# can pass while a final weakly pronounced complement still triggers read-back.
_OPEN_ENDINGS = UNFINISHED | frozenset(
    "about above across after along among around as before behind below beneath beside between "
    "beyond during except inside into near off onto outside over since than through toward towards "
    "under until upon within without because although while".split()
)


def ending_supported(path, phone_frames):
    if path[-1] not in _OPEN_ENDINGS:
        return True
    labels = phones.encode(" ".join(path))
    if not labels:
        return False
    greedy = [int(label) for label, _ in groupby(phone_frames.argmax(1)) if label]
    boundary = phones.SYMBOLS["|"]
    # Start after the last predicted word boundary. An unstressed ending can
    # contain a single vowel, including when the word head missed that word.
    suffix = []
    for label in reversed(greedy):
        if label == boundary:
            break
        suffix.insert(0, label)
        if len(suffix) == 10:
            break
    alternatives = [labels + [boundary] + suffix[-n:] for n in range(1, min(10, len(suffix)) + 1)]
    if not alternatives:
        return False
    costs = spelling.ctc_costs(phone_frames, [labels, *alternatives])
    end_margin = (costs[1:].min() - costs[0]) * len(phone_frames)
    return bool(end_margin >= np.log(3.0))


def choose(observed, paths, raw_scores, prior, word_rows, model):
    phone_frames = conversation.log_probabilities(observed, conversation.models()[1])
    acoustic = evidence(observed, paths, phone_frames=phone_frames)
    scores = rank_features(acoustic, raw_scores) @ model["rank"]
    index = int(scores.argmax())
    vector = confidence_features(acoustic, scores, prior[index], paths[index], word_rows[index], index)
    logit = (vector - model["gcenter"]) / model["gscale"] @ model["gcoef"][:-1] + model["gcoef"][-1]
    probability = float(1 / (1 + np.exp(-np.clip(logit, -40., 40.))))
    # A high logit outside the acoustics of correctly transcribed training speech
    # is extrapolation. Only use the rank order for read-back in that case.
    supported = np.all(acoustic[index, [0, 5]] <= model["supported_cost"])
    verified = supported and probability >= model["automatic"] and ending_supported(paths[index], phone_frames)
    return index, probability, bool(verified)
