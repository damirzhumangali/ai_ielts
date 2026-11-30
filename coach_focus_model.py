"""Learn which of the learner's own clauses makes a useful next turn."""
import argparse
import csv
from functools import lru_cache
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

import numpy as np


ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "models" / "coach_focus.npz"
DATA = ROOT / "data" / "coach_focus_pairs.tsv"
_WORD = re.compile(r"[^\W_]+(?:[’'-][^\W_]+)*", re.UNICODE)
_STOP = set("""a an the and or it this that these those as for of at on in to from with is am are was were i my
    me mine we us our he she they them you your do did have has i'm i've it's really just actually very quite
    в на и но к с из у за по не я мы мне у меня это этот она он они мой моя мои как что а был была были
    вообще очень просто ну вот если да конечно""".split())
_CONTENTLESS = re.compile(
    r"\b(?:that(?:'s| is) (?:about |pretty much )?(?:it|all)|things? (?:are|were) (?:fine|great|okay)|"
    r"nothing (?:special|much)|(?:i |we )?(?:quite |really )?like it|i (?:don't|do not) (?:really )?know|"
    r"hard to (?:tell|say)|it (?:was|is) (?:very |quite )?(?:nice|interesting|great|good|fine)|"
    r"мне (?:очень |все )?нравится|так и (?:живем|живу)|вот и все|ничего (?:особенного|такого)|"
    r"все (?:хорошо|отлично|нормально)|не знаю|трудно сказать|как то так)\b"
)
_CORRECTION = re.compile(r"\b(?:actually[, ]+no|i meant|not .{1,40} but|rather than|not anymore|instead|"
                         r"no,? (?:i mean|actually)|точнее|я име(?:ю|л[аи]?) в виду|я ошиб\w*|не .{1,40} а|вместо)\b")
_RELATION = re.compile(r"\b(?:but|because|since|unless|although|instead|in order to|to avoid|so that|"
                       r"used to|ended up|had to|until|after|before|"
                       r"но|потому что|так как|зато|хотя|раньше|пришлось|чтобы|после|до того|с тех пор)\b")
_SCHEDULE = re.compile(r"\b(?:each|every|twice|daily|usually|weekly|once|fridays?|week\w*|hours?|minutes?|months?|"
                       r"кажд\w*|обычно|дважды|утрам|вечерам|пятниц\w*|час\w*|минут\w*|недел\w*|месяц\w*)\b")
_NUMBER = re.compile(r"\b(?:\d[\d.,]*|one|two|three|four|five|six|seven|eight|nine|ten|half|hundred|"
                     r"два|две|три|четыре|пять|семь|восемь|десять|полчаса|тысяч\w*)\b")
_PERSON = re.compile(r"\b(?:i|we|my|our|mine|i'm|я|мы|мне|меня|мой|мо[яиею]|наш\w*)\b")
_DETAIL = re.compile(r"\b(?:under(?:neath)?|behind|beside|near|next to|across|between|inside|outside|above|below|"
                     r"рядом|вдоль|между|через|около|возле|внутри|напротив|под|над)\b")
_EVALUATION = re.compile(r"\b(?:interesting|great|nice|fine|enjoy\w*|love|lovely|hard to|like it|"
                         r"интере[сн]\w*|любл\w*|хорош\w*|нрав\w*|понрав\w*|красив\w*|отличн\w*|замечательн\w*)\b")
_ABE = re.compile(r"(?:\b(?:Dr|Mr|Ms|Mrs|St|т|ул|г|им)|\b[A-ZА-Я])\.$")
_QUALIFIER = re.compile(r"^(?:but|unless|except|not (?:on|the)|no,? i (?:mean|meant)|sorry,? i meant|"
                        r"actually,? (?:no|i (?:meant|mean))|rather,|но|кроме|если только не|вернее|точнее|нет[, ]+я)\b", re.I)
_NEGATED_ROLE = re.compile(r"^(?:я не [а-яё-]+|i(?:'m| am) not (?:a |an )?[a-z-]+)[.!?]$", re.I)
_DENIAL = re.compile(r"\b(?:not|never|didn't|wasn't|weren't|cannot|can't|не)\b", re.I)
_REPLACEMENT = re.compile(r"^(?:(?:my |our |his |her |the )?[\w'’-]+(?: [\w'’-]+)? (?:did|was|had|does|can)|"
                          r"это (?:мой |моя |наш |наша )?[а-яё-]+)[.!?](?:\s|$)", re.I)
_RESTART = re.compile(r"\s+(?=(?:(?:and then|after that|later on|another time|и потом|после этого|"
                      r"на следующий день) (?:i|we|he|she|they|я|мы|он|она|они)\b|"
                      r"(?:sometimes|these days|теперь|а сейчас) (?:i|we|я|мы)\b))", re.I)
_FEATURE_NAMES = ("words", "lexical", "density", "specific_name", "quantity", "time", "causal_or_change",
                  "self_correction", "location", "personal", "nonanswer", "evaluation", "repeated", "adds_detail", "same_context")


def _normal(text):
    return text.casefold().replace("’", "'").replace("ё", "е")


def _tokens(text):
    return {t[:7] for t in _WORD.findall(_normal(text)) if len(t) > 1 and t not in _STOP}


def _features(fragment, previous):
    text = _normal(fragment)
    words = _WORD.findall(fragment)
    terms = _tokens(fragment)
    shared = len(terms & previous) / max(1, len(terms))
    novel = len(terms - previous)
    names = sum(word[0].isupper() and _normal(word) not in _STOP for word in words[1:])
    reversal = any(_NEGATED_ROLE.fullmatch(sentence.strip() + ".") for sentence in fragment.split(".")[:-1])
    return np.array((
        min(len(words), 20) / 20, min(len(terms), 14) / 14, len(terms) / max(1, len(words)),
        min(2, names) / 2, bool(_NUMBER.search(text)), bool(_SCHEDULE.search(text)),
        bool(_RELATION.search(text)), bool(_CORRECTION.search(text) or reversal), bool(_DETAIL.search(text)),
        bool(_PERSON.search(text)), bool(_CONTENTLESS.search(text)), bool(_EVALUATION.search(text)), shared,
        min(8, novel) / 8, bool(previous and shared >= .85),
    ), dtype=np.float64)


@lru_cache(maxsize=1)
def _weights():
    with np.load(MODEL, allow_pickle=False) as model:
        if tuple(model["features"]) != _FEATURE_NAMES:
            raise ValueError("Incompatible IELTS reply focus weights")
        return model["weights"]


def _parts(answer):
    # Slice the original string. A correction or a limiting condition remains
    # with the statement it qualifies, including punctuation between the two.
    start = 0
    for boundary in re.finditer(r"(?<=[.!?;])\s+", answer):
        preceding = answer[start:boundary.start()]
        following = answer[boundary.end():]
        if (_ABE.search(preceding) or _QUALIFIER.match(following) or
                (_DENIAL.search(preceding) and _REPLACEMENT.match(following)) or
                (_NEGATED_ROLE.fullmatch(preceding) and re.match(r"^(?:I(?:'m| am)|Я)\b", following, re.I))):
            continue
        fragment = answer[start:boundary.start()].strip()
        if fragment:
            yield fragment
        start = boundary.end()
    fragment = answer[start:].strip()
    if fragment:
        yield fragment


def select(answer, previous=""):
    """Return a complete exact excerpt; previous is the preceding learner turn."""
    candidates = list(_parts(answer))
    # Microphone transcripts often have no sentence punctuation. Split long
    # stretches at a new narrated event, keeping conditions and corrections intact.
    if len(candidates) == 1 and len(candidates[0].split()) > 27 and not _CORRECTION.search(_normal(answer)):
        restarts = _RESTART.split(candidates[0])
        if all(len(clause.split()) >= 4 for clause in restarts):
            candidates = restarts
    if len(candidates) < 2:
        return candidates[0] if candidates else ""
    context = _tokens(previous)
    weights = _weights()
    return max(candidates, key=lambda phrase: float(_features(phrase, context) @ weights))


def _read_pairs(path):
    with path.open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file, delimiter="\t"):
            yield row["split"], row["previous"], row["prefer"], row["over"]


def train(data=DATA, output=MODEL):
    rows = {"train": [], "dev": [], "test": []}
    for split, previous, prefer, over in _read_pairs(data):
        context = _tokens(previous)
        pair = _features(prefer, context) - _features(over, context)
        rows[split].append(pair)
    # Pairwise logistic loss. Only the difference matters, so decisions do not
    # depend on whether the more informative sentence came first in the answer.
    matrix = np.stack(rows["train"])
    weights = np.zeros(matrix.shape[1])
    for _ in range(750):
        residual = 1 / (1 + np.exp(np.clip(matrix @ weights, -40, 40)))
        weights += .35 * (matrix.T @ residual / len(matrix) - .012 * weights)
    with NamedTemporaryFile(dir=output.parent, suffix=".npz", delete=False) as handle:
        temp = Path(handle.name)
    try:
        np.savez_compressed(temp, features=_FEATURE_NAMES, weights=weights)
        temp.replace(output)
    finally:
        temp.unlink(missing_ok=True)
    _weights.cache_clear()
    for label, pairs in rows.items():
        print(f"{label}: {int(np.sum(np.stack(pairs) @ weights > 0))}/{len(pairs)} pairs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", action="store_true")
    if parser.parse_args().train:
        train()
