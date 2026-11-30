"""Train and run the local Russian/English classifier of relations between story clauses."""
import argparse
import csv
from functools import lru_cache
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

import numpy as np


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "story_relation_pairs.tsv"
MODEL = ROOT / "models" / "story_relation.npz"
LABELS = ("", "result", "cause", "goal", "correction", "sequence")
_PREFIX = {
    "explanation": r"because(?: of)?|as(?= (?:the|we|i|he|she|they) )|due to|owing to|that's because|"
                   r"it's because|(?:my|the) reason (?:was|is)|потому(?:,? что)?|так как|поскольку|"
                   r"(?:все )?(?:дело|причина) (?:была |было |был )?в том|все потому|из-за(?! этого)",
    "consequence": r"as a result|which (?:meant|means|made)|that(?:'s| is| was) why|therefore|consequently|"
                   r"that (?:left|made|gave|meant|forced|allowed)|в результате|в итоге|поэтому|из-за этого|"
                   r"благодаря этому|от этого|так что|вот (?:почему|и)",
    "purpose": r"so (?:that|as to)|in order to|for the purpose of|to(?= [a-z])|"
               r"(?:my|our) (?:aim|goal) (?:was|is) to|чтобы|для того,? чтобы|ради|с целью|моя цель",
    "bare_so": r"so(?! (?:far|much|many|often|long|well|tired|busy|what|nice|hard)\b)",
    "future_ability": r"so (?:(?:[a-z'-]+) ){1,4}(?:can|could|would|wouldn't|couldn't|can't)",
    "intent": r"(?:i|we) (?:want(?:ed)?|hope[d]?|plan(?:ned)?|aim(?:ed)?|intend(?:ed)?) to|"
              r"(?:я|мы) (?:хочу|хотел[аи]?|хотим|надеял[аи]сь|планиру\w*|собира\w*|рассчитыва\w*)",
    "repair": r"(?:(?:actually|wait|sorry|no|нет|погоди|вообще-то)[, ]+)*(?:i (?:meant|mean)|"
              r"(?:more )?precisely|sorry[, ]+it was|нет\b[, ]+(?!проблем|ответа)|"
              r"no[, ]+(?:actually|it was|i mean|my|his|her|on)|вообще-то[, ]+не|"
              r"(?:я |мы )?(?:ошиб(?:ся|лась|лись)|имел[аи]? в виду|имею в виду|перепутал[аи]?)|"
              r"вернее|точнее|поправка|то есть|не [^.,]{1,35}, а|not [^.,]{1,35}, but)",
    "temporal": r"(?:and |first,? )?then|after (?:that|this)|afterwards|later (?:on|that)|"
                r"(?:a |(?:one|two|three|several|a few|ten|five) )?(?:seconds?|minutes?|hours?|days?|weeks?|months?) later|"
                r"(?:on )?the (?:next|following) (?:day|morning|night|week|weekend)|"
                r"(?:а |и |и только )?(?:потом|затем)|после (?:этого|того)|дальше|позже|позднее|"
                r"на следующ\w* (?:день|недел\w*|утро)|спустя|через (?:час\w*|минут\w*|(?:дв\w*|три|пять|\d+) \w+)",
    "changed": r"(?:and |but )?(?:now|ever since|since then)|(?:и |а |но )?(?:теперь|с тех пор)",
    "conditional": r"(?:and |but )?(?:if|unless|perhaps|maybe|i wonder|although|whereas|even though)|"
                   r"(?:а |но )?(?:если(?: бы)?|хотя|возможно|может быть|наверное)|since (?=\d)",
}
_PREFIX = {name: re.compile(r"^(?:" + expr + r")\b") for name, expr in _PREFIX.items()}
_RESULT_STATE = re.compile(r"\b(?:ends? up|ended up|turn(?:s|ed)? into|no longer|works? again|"
                           r"still (?:hangs|use)|(?:it|one|they) (?:hangs?|stands?|sits?|lies?|stays?|now\b)|"
                           r"got (?:stuck|lost|wet)|had to|пришлось|больше не|теперь (?:там|он\w*|им|я|у)|"
                           r"оказал(?:ась|ся|ось|ись)|снова \w+|висит|хранится|превратил\w*)\b")
_REPAIR_END = re.compile(r"(?:,\s*(?:actually|sorry|если точнее)|[, ]+(?:not|а не) [\w -]+|я перепутал[аи]?)$")
_ANAPHOR = re.compile(r"\b(?:it|them|that|its|this|the same|его|ее|их|эт[оатуи]|он[оаи]?|тот же)\b")
_CONTINUING_SUBJECT = re.compile(r"^(?:(?:and|а|и|но) )?(?:she|he|they|it|он|она|они|оно)\b")
_BAD_LEFT = re.compile(r"^(?:if |unless |suppose |если |допустим )|\b(?:might|would (?!always|often|usually)|"
                       r"wouldn't|could have|(?:я|мы) бы|\w+(?:л|ла|ли) бы)\b")
_TOPIC_CHANGE = re.compile(r"\b(?:changing (?:the )?subject|something else entirely|(?:another|my) question is|"
                           r"поговорим о|другой вопрос|сменим тему|совсем о другом|хочу рассказать про)\b")
_DISRUPTION = re.compile(r"\b(?:broke|broke down|snapped|lost|missed|jammed|flooded|overflowed|"
                         r"fell|cancelled|canceled|interrupted|shut|closed|froze|stopped working|"
                         r"сломал\w*|потерял\w*|опоздал\w*|прорвало|застрял\w*|отменил\w*)\b")
_INTRODUCED = re.compile(r"\b(?:made|built|printed|produced|assembled|crafted|stitched|drew|baked|wrote|"
                         r"found|bought|ordered|acquired|received|gave me|brought|picked up|"
                         r"сделал\w*|смастерил\w*|построил\w*|распечатал\w*|нарисовал\w*|сшил\w*|"
                         r"наш[её]л|нашла|купил\w*|заказал\w*|подарил\w*|получил\w*)\b")
_USES = re.compile(r"\b(?:(?:keep|use|uses|keeps|wear|wears|store|stores|carry|carries) (?:it|them)|"
                   r"(?:it|they) (?:has|have) become|(?:it|they) (?:became|turned into)|"
                   r"использу\w* (?:е[её]|его|их)|(?:хран\w*|ношу|носит|держ\w*) (?:е[её]|его|их)|"
                   r"(?:в н[её]м|в ней|на н[её]м|на ней) (?:хран\w*|держ\w*|леж\w*))\b")
_MANIPULATED = re.compile(r"\b(?:framed|painted|mounted|pinned|lent|posted|hung|sold|wrapped|wore|folded|"
                          r"gave|sent|took|displayed|carried|filled) (?:it|them)\b|"
                          r"\b(?:повесил\w*|покрасил\w*|отправил\w*|сложил\w*|продал\w*|свернул\w*|"
                          r"подарил\w*|передал\w*|показал\w*) (?:е[её]|его|их)\b")
_VALUE = re.compile(r"\b(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten|twelve|"
                    r"один|одна|два|две|три|четыре|пять|шесть|семь|восемь|девять|десять)\b")
_LATIN_CYRILLIC_WORD = re.compile(r"[^\W_]+(?:['-][^\W_]+)*")
_FUNCTION = set("a an the my i we he his she its her in to that they their it our was were not on of with at out "
                "в во и из на о не это он она они мы я был моя мой свой но как его нее мне поэтому и я".split())
_FEATURES = (*_PREFIX, "factual_so", "obstructed_so", "outcome_state", "resolved_reference", "changed_link",
             "new_use", "handled_object", "revised_value", "anaphor", "same_subject",
             "overlap", "repair_tail", "link_and", "bare_and", "uncertain_left", "other_subject", "question", "bias")


def _normal(text):
    return " ".join(text.casefold().replace("ё", "е").replace("’", "'").split()).strip(" .;:,!?—–")


def _terms(text):
    return {w[:5] for w in _LATIN_CYRILLIC_WORD.findall(text) if len(w) > 2 and w not in _FUNCTION}


def _features(left, right, bridge):
    first, next_clause, link = map(_normal, (left, right, bridge))
    joined = next_clause if not link or next_clause.startswith(link + " ") else link + " " + next_clause
    signals = {name: bool(pattern.match(joined)) for name, pattern in _PREFIX.items()}
    if joined.startswith("to "):
        # Infinitival purpose and the preposition of destination have the
        # same spelling. A noun-only destination supplies no goal clause.
        from english_rephrase import verb_form
        following = _LATIN_CYRILLIC_WORD.findall(joined[3:])
        signals["purpose"] = bool(following and verb_form(following[0]) and
                                  not (len(following) == 1 and following[0] in {"school", "work", "market", "park", "bank", "shop", "camp"}))
    outcome = bool(_RESULT_STATE.search(joined))
    referent = bool(_ANAPHOR.search(next_clause))
    shared = len(_terms(first) & _terms(next_clause))
    conjunction = link in {"and", "и", "a", "а", "but", "но"} or joined.startswith(("and ", "и ", "but ", "а ", "но "))
    obstructed_so = signals["bare_so"] and signals["future_ability"] and bool(_DISRUPTION.search(first))
    factual_so = signals["bare_so"] and not (signals["future_ability"] or signals["purpose"])
    introduced = bool(_INTRODUCED.search(first))
    revised_value = (re.match(r"(?:actually|in fact|на самом деле|вообще-то)[, ]+", joined) is not None
                     and bool(_VALUE.search(first)) and bool(_VALUE.search(next_clause)))
    return np.array([*signals.values(), factual_so, obstructed_so, outcome, outcome and (referent or shared),
                     signals["changed"] and (referent or shared), introduced and bool(_USES.search(next_clause)),
                     introduced and bool(_MANIPULATED.search(next_clause)), revised_value,
                     referent, bool(_CONTINUING_SUBJECT.match(joined)),
                     min(shared, 3) / 3, bool(_REPAIR_END.search(next_clause)), conjunction and (referent or shared),
                     conjunction, bool(_BAD_LEFT.search(first)), bool(_TOPIC_CHANGE.search(joined)),
                     right.rstrip().endswith("?"), 1.0], dtype=float)


@lru_cache(maxsize=1)
def _model():
    with np.load(MODEL, allow_pickle=False) as model:
        if tuple(model["features"]) != _FEATURES or tuple(model["labels"]) != LABELS:
            raise ValueError("Incompatible story relation model")
        return model["weights"], float(model["threshold"])


def _probabilities(matrix, weights):
    scores = matrix @ weights
    scores -= scores.max(axis=-1, keepdims=True)
    exp = np.exp(scores)
    return exp / exp.sum(axis=-1, keepdims=True)


def classify(left, right, bridge=""):
    """Return the right clause's relation to the left, or abstain when unclear."""
    if not left.strip() or not right.strip() or not _terms(_normal(left)) or not _LATIN_CYRILLIC_WORD.search(right):
        return ""
    if left.rstrip().endswith("?") or right.rstrip().endswith("?"):
        return ""
    first = _normal(left)
    if _BAD_LEFT.search(first) or _TOPIC_CHANGE.search(_normal(right)) or _PREFIX["conditional"].match(_normal(right)):
        return ""
    if _normal(right) in {"да", "нет", "угу", "yes", "no", "maybe", "почему", "why"}:
        return ""
    vector = _features(left, right, bridge)
    weights, threshold = _model()
    probabilities = _probabilities(vector, weights)
    index = int(probabilities.argmax())
    return LABELS[index] if probabilities[index] >= threshold else ""


def _read(data):
    with data.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    groups = {name: {row["story"] for row in rows if row["split"] == name} for name in ("train", "dev", "test")}
    if groups["train"] & groups["dev"] or (groups["train"] | groups["dev"]) & groups["test"]:
        raise ValueError("Each story must belong to just one split.")
    return rows


def train(data=DATA, output=MODEL):
    rows = _read(data)
    def examples(label):
        return [r for r in rows if r["split"] == label]

    def make_matrix(items):
        return (np.stack([_features(r["left"], r["right"], r["bridge"]) for r in items]),
                np.array([LABELS.index(r["label"] if r["label"] != "none" else "") for r in items]))

    x, y = make_matrix(examples("train"))
    weights = np.zeros((len(_FEATURES), len(LABELS)))
    target = np.eye(len(LABELS))[y]
    for _ in range(750):
        residual = _probabilities(x, weights) - target
        weights -= .85 * ((x.T @ residual) / len(x) + .0015 * weights)
    dev_x, dev_y = make_matrix(examples("dev"))
    dev_prob = _probabilities(dev_x, weights)
    # A wrong inferred link costs more than declining to guess one. Resolve
    # equal dev scores toward the higher confidence cutoff.
    def quality(cutoff):
        prediction = np.where(dev_prob.max(axis=1) >= cutoff, dev_prob.argmax(axis=1), 0)
        wrong_claim = (prediction != dev_y) & (prediction != 0)
        return np.sum(prediction == dev_y) - 2 * np.sum(wrong_claim), cutoff
    threshold = max((.47, .52, .57, .62, .67, .72), key=quality)
    with NamedTemporaryFile(dir=output.parent, suffix=".npz", delete=False) as handle:
        temp = Path(handle.name)
    try:
        np.savez_compressed(temp, labels=LABELS, features=_FEATURES, weights=weights, threshold=threshold)
        temp.replace(output)
    finally:
        temp.unlink(missing_ok=True)
    _model.cache_clear()


def evaluate(split, data=DATA):
    items = [r for r in _read(data) if r["split"] == split]
    results = [(r["label"], classify(r["left"], r["right"], r["bridge"]) or "none") for r in items]
    print(split, sum(reference == actual for reference, actual in results), "/", len(items), "correct;",
          sum(ref != got and got != "none" for ref, got in results), "incorrect links;")
    print("per label", {label or "none": sum(a == b == (label or "none") for a, b in results) for label in LABELS})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--eval", choices=("train", "dev", "test"))
    options = parser.parse_args()
    if options.train:
        train()
    if options.eval:
        evaluate(options.eval)
