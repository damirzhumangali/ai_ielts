"""Use spontaneous-speech acoustics for uncertain IELTS answers."""
from functools import lru_cache
from pathlib import Path
import numpy as np

import english_phone_ctc as phones
import english_spelling as letters
import word_dictation as words

MODEL = Path(__file__).resolve().parent / "models" / "english_conversation_phones.npz"
POLICY = MODEL.with_name("english_spoken_readback.npz")
FILLERS = {"uh", "um", "mhm", "yeah", "hmm"}
UNFINISHED = set("to the a an or and for on in at from my your our their of if but very really is was were are with by have has do did what how why".split())
GENERAL = set("that this something anything thing things some could would should there well like know think think's then want went been were here much very really quite other have done about come going able only just being which what when because".split())
DEICTIC = set("i me mine myself we us ourselves they them themselves you yourself yourselves he him himself she her herself it itself who whom".split())


@lru_cache(maxsize=1)
def models():
    with np.load(POLICY, allow_pickle=False) as f:
        policy = dict(f)
    return letters.load_model(MODEL, phones.LABELS), policy


def features(current, alternative, delta, original_frames, adapted_frames, confidence):
    old, new = current.split(), alternative.split()
    vocab = set(old + new)
    return np.r_[
        np.clip(delta, -200, 200) / len(original_frames),
        np.array([len(old), len(new)]) * 10 / len(original_frames),
        len(new) / max(len(old), 1), len(set(old) & set(new)) / max(len(vocab), 1),
        confidence, bool(set(old) & FILLERS), bool(set(new) & FILLERS), bool(new and new[0] in FILLERS),
        np.exp(original_frames[:, 0]).mean(), np.exp(adapted_frames[:, 0]).mean(),
        original_frames.max(1).mean(), adapted_frames.max(1).mean(),
        (original_frames.argmax(1) == adapted_frames.argmax(1)).mean(),
    ]


def verified_excerpt(excerpt, options):
    tokens = excerpt.split()
    if not 3 <= len(tokens) <= 8 or tokens[-1] in UNFINISHED:
        return False
    if not any(len(word) >= 4 and word not in GENERAL | UNFINISHED | FILLERS for word in tokens):
        return False
    target = " " + excerpt + " "
    return all(target in " " + text + " " for text, score in options[:2]) and len(options) >= 2


def review(result, observed, letter_frames, phone_frames):
    if not result.get("confirm") or not MODEL.is_file() or not POLICY.is_file():
        return result
    acoustic, policy = models()
    adapted = letters.log_probabilities(observed, acoustic)
    options = phones.decode(adapted, phones.lexicon(phones.GRAMMAR), width=56, alpha=.66, bonus=1.35)
    if not options:
        return result
    excerpt = result.get("excerpt")
    if excerpt and verified_excerpt(excerpt, options):
        tokens = excerpt.split()
        anchors = {word for word in tokens if len(word) >= 4} - (GENERAL | UNFINISHED | FILLERS | DEICTIC)
        # A quote such as “I love the way you” has no complete referent for a
        # follow-up, even when every quoted word agrees with the recording.
        if len(anchors) >= 2 and tokens[-1] not in DEICTIC:
            return {**result, "partialExcerpt": True}
        return result
    current = letters.normalize(result["text"])
    candidate = options[0][0]
    if not current or current == candidate or not 3 <= len(candidate.split()) <= 60 or words.asks_question(candidate.split()):
        return result
    texts = [current, candidate]
    scores = np.stack((letters.sequence_costs(letter_frames, texts), phones.sequence_costs(phone_frames, texts),
                       phones.sequence_costs(adapted, texts)))
    if not np.isfinite(scores).all():
        return result
    delta = (scores[:, 0] - scores[:, 1]) * len(letter_frames)
    vector = features(current, candidate, delta, phone_frames, adapted, result.get("confidence", 0))
    weight = policy["weight"]
    logit = ((vector - policy["center"]) / policy["scale"]) @ weight[:-1] + weight[-1]
    if logit < np.log(3.):  # P(the alternative reduces word errors) must exceed 0.75.
        return result
    return {"text": words._display(candidate.split()), "source": "spoken-readback", "confidence": result["confidence"],
            "confirm": True, "firstPass": False}
