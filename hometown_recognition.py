"""Verify open English dictation when the IELTS tutor has just asked about the learner's hometown."""
from functools import lru_cache
import re

import numpy as np

import multispeaker_acoustic
import question_verifier
import starter
import word_dictation
import world_context
import world_reasoning


_ORIGIN = re.compile(r"(?P<lead>(?:i (?:was (?:born|raised) in|come from|grew up in|(?:currently )?live in|"
                     r"am (?:originally )?from)|i'm (?:originally )?from|my hometown is) )(?P<place>.+)")


@lru_cache(maxsize=1)
def _places():
    _, _, countries, capitals, *_ = world_reasoning._index()
    return world_context._city_names().keys() | countries.keys() | capitals.keys()


def review(sound, original, evidence):
    """Only promote words the general recognizer already heard, using three unconstrained word searches."""
    text = original.get("text", "")
    if not text or text.endswith("?") or original.get("firstPass"):
        return original
    words = question_verifier.wording(text)
    origin = _ORIGIN.fullmatch(" ".join(words))
    if not origin or origin["place"] not in _places():
        return original
    model = word_dictation._acoustic_model()
    labels = model["labels"].tolist()
    primary = evidence.get("frames")
    if primary is None:
        primary = question_verifier._active_frames(sound, model)
    if not 16 <= len(primary) <= 500:
        return original
    forward, cost = evidence.get("forward") or word_dictation._search(primary, with_cost=True)
    if tuple(forward) != words or cost > .77:
        return original
    if "reverse" in evidence:
        reverse, cost = evidence["reverse"]
    else:
        backwards, cost = word_dictation._search(primary[::-1], with_cost=True, reverse=True)
        reverse = backwards[::-1]
    if tuple(reverse) != words or cost > .77:
        return original
    spectrum = starter._spectrum(sound)
    secondary = question_verifier._speech_frames(multispeaker_acoustic.scores(spectrum), labels.index("pau"))
    if not len(secondary):
        return original
    independent, cost = word_dictation._search(secondary, with_cost=True)
    if tuple(independent) != words or cost > .77:
        return original

    # Distinguish the learner's own address from a different person's, a past address or a negation.
    rivals = set(question_verifier._contrast_words(words))
    if words[0] == "i'm":
        rivals.update([("i'm", "not", *words[1:]), ("you're", *words[1:])])
    if words[:2] in (("i", "live"), ("i", "come")):
        past = "lived" if words[1] == "live" else "came"
        rivals.update([("i", past, *words[2:]), ("i", "don't", *words[1:])])
    if words[:2] in (("i", "am"), ("i", "was")):
        rivals.add((*words[:2], "not", *words[2:]))
    for i, w in enumerate(words[:-1]):
        if w in ("in", "from"):
            rivals.add((*words[:i+1], "the", *words[i+1:]))
    if not rivals:
        return original
    paths = [words, *sorted(rivals - {words})]
    phrases = [" ".join(path) for path in paths]
    acoustic = question_verifier.alignment_costs(primary, phrases, labels)
    alternate = question_verifier.alignment_costs(secondary, phrases, labels)
    if max(acoustic[0], alternate[0]) > .75:
        return original
    language = word_dictation._graph()[1]
    ids = question_verifier._word_ids(language)
    prior = np.array([question_verifier._prior(path, language, ids) for path in paths])
    ranking = .65 * acoustic + .35 * alternate + 3 * prior / len(primary)
    if min(ranking[1:]) - ranking[0] < .075:
        return original
    place = origin["place"].title()
    line = origin["lead"].capitalize() + place + "."
    return {**original, "text": line, "confirm": False, "firstPass": True, "source": "hometown-dictation"}
