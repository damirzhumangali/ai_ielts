"""Ground neural next-word generation in a small, typed English grammar.

Arguments stay opaque copy actions. A syntax tree fixes which argument plays
which role; the language model chooses words along grammatical continuations.
"""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import re

import numpy as np


MODEL = Path(__file__).resolve().parent / "models" / "answer_words.npz"


@dataclass(frozen=True)
class Fact:
    """None states the relation, True affirms it, False denies the same relation."""
    relation: str
    subject: str
    object: str
    polarity: bool | None = None
    object_plural: bool | None = None
    verb: tuple[str, str, str] | None = None  # For an observed action: lemma, past form (or ''), participle.


# A lexical entry gives a head and its complements, not an answer to a question.
# The entries can be combined with any grounded arguments and inflected for
# number and negation. Inverse entries put the object in subject position.
_COPULAR = {
    "is_a": ("", "classified as", "considered"),
    "property": ("", "described as"),
    "part_of": ("part of", "a component of", "one part of"),
    "has_part": ("made up in part of",),
    "located_in": ("in", "located in", "found in"),
    "similar": ("similar in meaning to", "close in meaning to"),
    "opposite": ("the opposite of", "opposite in meaning to"),
    "common_kind": ("both", "both classified as", "both considered"),
    "equals": ("equal to", "equivalent to"),
    "before": ("before", "earlier than"),
    "after": ("after", "later than"),
    "called": ("called", "named"), "on": ("on", "on top of"),
    "under": ("under", "underneath"), "beside": ("beside", "next to"),
}
_TRANSITIVE = {
    "has": (("have", ""),), "owns": (("own", ""),), "has_part": (("include", ""), ("contain", "")),
    "borders": (("border", ""), ("share", "a border with")),
    "uses_currency": (("use", ""),),
    "equals": (("equal", ""),),
    "before": (("precede", ""), ("come", "before")),
    "after": (("follow", ""), ("come", "after")),
    "causes": (("cause", ""), ("lead", "to")),
    "needs": (("need", ""), ("require", "")),
    "lives_in": (("live", "in"), ("reside", "in")), "works_at": (("work", "at"),),
    "opens_at": (("open", "at"),), "closes_at": (("close", "at"),),
    "starts_at": (("start", "at"), ("begin", "at")), "ends_at": (("end", "at"), ("finish", "at")),
}
_INVERSE_COPULAR = {
    "has_part": ("part of", "a component of"), "owns": ("owned by",),
    "borders": ("bordered by",), "located_in": (),
    "uses_currency": ("used as currency in", "an official currency of"),
    "causes": ("caused by", "a result of"), "needs": ("needed by", "required by"),
    "opposite": ("the opposite of",), "similar": ("close in meaning to",),
    "before": ("after",), "after": ("before",),
}
_COMPARISONS = {"larger":"smaller", "greater":"less", "smaller":"larger", "less":"greater",
                "taller":"shorter", "shorter":"taller", "heavier":"lighter", "lighter":"heavier",
                "older":"younger", "younger":"older"}
# Each nominal predicate becomes an NP with an 'of' complement. Either that
# NP or the value of the attribute can be the grammatical subject.
_ATTRIBUTES = {"capital": ("the capital", "the capital city"),
               "definition": ("one meaning", "a dictionary meaning")}
_SYMMETRIC = {"borders", "opposite", "similar", "equals"}
RELATIONS = frozenset(_COPULAR) | _TRANSITIVE.keys() | _COMPARISONS.keys() | _ATTRIBUTES.keys() | {"examples", "action"}
_TOKEN = re.compile(r"[a-z]+(?:'[a-z]+)?|\d+(?:\.\d+)?", re.I)


@lru_cache(maxsize=1)
def _model():
    with np.load(MODEL, allow_pickle=False) as archive:
        arrays = {k: archive[k] for k in ("embedding", "hidden", "bias", "output", "intercept")}
        ids = {w: i for i, w in enumerate(archive["vocabulary"].tolist())}
    return ids, arrays


@lru_cache(maxsize=4096)
def _distribution(left, right):
    _, m = _model()
    context = m["embedding"][[left, right]].reshape(-1)
    features = np.tanh(context @ m["hidden"] + m["bias"])
    logits = features @ m["output"] + m["intercept"]
    logits -= logits.max()
    return logits - np.log(np.exp(logits).sum())


def _plural(text):
    lower = text.lower()
    if "," in text and " and " in lower:
        return True
    if lower in ("i", "we", "you", "they"):
        return lower != "i"
    if text == "I" or lower in {"the united states", "the netherlands", "the philippines", "the bahamas",
                                 "the maldives", "the seychelles", "the united arab emirates"}:
        return False
    if not lower.startswith(("the ", "a ", "an ")) and text[0].isupper():
        return False
    head = re.split(r"\s+(?:of|in|with|from|on|that)\s+", lower, maxsplit=1)[0].split()
    if head[0] in ("a", "an", "each", "one"):
        return False
    return (head[-1] in {"children", "people", "men", "women", "mice", "geese", "feet", "teeth"}
            or (head[-1].endswith("s") and not head[-1].endswith(("ss", "us", "is"))))


def _verb_form(lemma, plural):
    if plural:
        return lemma
    if lemma == "have":
        return "has"
    if re.search(r"[^aeiou]y$", lemma):
        return lemma[:-1] + "ies"
    if lemma.endswith(("s", "sh", "ch", "x", "o")):
        return lemma + "es"
    return lemma + "s"


def _clauses(fact):
    """Yield well-typed clause constituents containing @s and @o exactly once."""
    relation = fact.relation
    negative = fact.polarity is False
    number = {"@s": relation == "common_kind" or _plural(fact.subject),
              "@o": _plural(fact.object) if fact.object_plural is None else fact.object_plural}
    if relation == "action":
        # Action heads come from a premise in this chat. Inflect the auxiliaries
        # for the new question without substituting a different lexical verb.
        if not fact.verb:
            raise ValueError("A grounded action requires its verb.")
        base, past, participle = fact.verb
        finite = past or _verb_form(base, number["@s"])
        if negative:
            aux = "did" if past else ("do" if number["@s"] else "does")
            yield ("@s", aux, "not", base, "@o")
        else:
            yield ("@s", finite, "@o")
            yield ("it", "was" if past else "is", "@s", "that", finite, "@o")
        if participle:
            aux = (("were" if number["@o"] else "was") if past else ("are" if number["@o"] else "is"))
            yield ("@o", aux, "not" if negative else "", participle, "by", "@s")
        return

    def copula(subject, complements, obj, plural=None):
        plural = number.get(subject, False) if plural is None else plural
        forms = ("are",) if plural else ("is",)
        if (subject == "@s" and fact.subject == "I") or (subject == "@o" and fact.object == "I"):
            forms = ("am",)
        for form in forms:
            links = [form] if not negative else [form + " not"]
            if negative and form != "am":
                links.append(form + "n't")
            for link in links:
                for complement in complements:
                    yield (subject, link, complement, obj)

    def verb(subject, entries, obj):
        bare = number[subject] or (fact.subject if subject == "@s" else fact.object) == "I"
        for lemma, preposition in entries:
            if negative:
                aux = "do" if bare else "does"
                heads = [aux + " not " + lemma, aux + "n't " + lemma]
            else:
                heads = [_verb_form(lemma, bare)]
            for head in heads:
                yield (subject, head, preposition, obj)

    if relation in _COMPARISONS:
        yield from copula("@s", (relation + " than",), "@o")
        yield from copula("@o", (_COMPARISONS[relation] + " than",), "@s")
        for subject, link, complement, _ in copula("@s", (relation,), "@o"):
            yield ("compared with", "@o,", subject, link, complement)
        return
    if relation in _ATTRIBUTES:
        for head in _ATTRIBUTES[relation]:
            noun = head + " of @s"
            yield from copula(noun, ("",), "@o", plural=False)
            yield from copula("@o", ("",), noun, plural=False)
        if relation == "definition":
            modal = "cannot" if negative else "can"
            yield ("@s", modal, "mean", "@o")
        return
    if relation == "examples":
        several = (bool(re.search(r",|\band\b|\bor\b", fact.object, re.I))
                   if fact.object_plural is None else fact.object_plural)
        for head in ("examples of", "some examples of") if several else ("an example of", "one example of"):
            noun = head + " @s"
            yield from copula(noun, ("",), "@o", plural=several)
            yield from copula("@o", ("",), noun, plural=several)
        yield ("examples of", "@s", "do not include" if negative else "include", "@o")
        return
    yield from copula("@s", _COPULAR.get(relation, ()), "@o")
    yield from verb("@s", _TRANSITIVE.get(relation, ()), "@o")
    schedule = {"opens_at":"opening", "closes_at":"closing", "starts_at":"start", "ends_at":"end"}
    if relation in schedule:
        yield ("the", schedule[relation], "time for", "@s", "is not" if negative else "is", "@o")
    if relation in _SYMMETRIC:
        yield from verb("@o", _TRANSITIVE.get(relation, ()), "@s")
        if relation == "equals":
            yield from copula("@o", _COPULAR[relation], "@s")
    yield from copula("@o", _INVERSE_COPULAR.get(relation, ()), "@s")
    if relation == "part_of":
        yield from verb("@o", (("include", ""), ("contain", "")), "@s")
    if relation == "uses_currency":
        yield from (terms + ("as currency",) for terms in verb("@s", (("use", ""),), "@o"))
    if relation == "has" and not negative:
        head = _verb_form("have", number["@s"] or fact.subject == "I")
        yield ("one thing", "@s", head, "is", "@o")
        yield ("@o", "is something", "@s", head)


def _term(text, quote):
    if not text or not text.strip() or not text.isprintable():
        raise ValueError("A fact needs two printable English arguments.")
    text = text.strip()
    return "“" + text + "”" if quote else text


def _tokens(fragment):
    return re.findall(r"@[so]|[\w]+(?:'[\w]+)?|[^\w\s]", fragment)


def _sentence(parts):
    text = " ".join(parts)
    text = re.sub(r"\s+([,.;!?])", r"\1", text)
    first = 1 if text.startswith("“") else 0
    # Lexical strings inside quotation marks keep their dictionary spelling.
    if not first:
        text = text[:1].upper() + text[1:]
    return text if text.endswith((".", "!", "?")) else text + "."


def realize(fact: Fact, variant: int = 0) -> str:
    """Generate a grounded utterance; variant indexes distinct ranked hypotheses."""
    if fact.relation not in RELATIONS or not (fact.polarity is None or type(fact.polarity) is bool):
        raise ValueError("Unsupported fact relation or polarity.")
    if type(variant) is not int or variant < 0:
        raise ValueError("A wording variant must be a nonnegative integer.")
    lexical = fact.relation in {"definition", "similar", "opposite"}
    slots = {"@s": _term(fact.subject, lexical), "@o": _term(fact.object, lexical)}
    ids, _ = _model()
    # The grammar contributes legal next tokens, including atomic copy actions.
    # Following this prefix graph prevents the LM from deleting an argument,
    # inventing a fact, or flipping the direction of an asymmetric predicate.
    graph = {}
    for terms in _clauses(fact):
        node = graph
        for token in _tokens(" ".join(terms)):
            node = node.setdefault(token, {})
        node[None] = None
    prefix = [] if fact.polarity is None else ["Yes," if fact.polarity else "No,"]
    ranked = []
    stack = [(graph, prefix, (0, 0), 0., 0)]
    while stack:
        node, parts, context, score, length = stack.pop()
        for token, following in node.items():
            if token is None:
                final = score + float(_distribution(*context)[0])
                ranked.append((final / (length + 1), _sentence(parts)))
                continue
            surface = slots.get(token, token)
            nxt, weight, count = context, score, length
            for word in _TOKEN.findall(surface.lower()):
                k = ids.get(word, 1)
                weight += float(_distribution(*nxt)[k])
                nxt = (nxt[1], k)
                count += 1
            stack.append((following, [*parts, surface], nxt, weight, count))
    ranked.sort(key=lambda p: (-p[0], p[1]))
    remaining = dict((line, score) for score, line in reversed(ranked))
    if not remaining:
        raise ValueError("The fact has no grammatical realization.")
    steps = variant % len(remaining)
    best = ranked[0][1]
    # Prefer a different word order on repeats while retaining fluency. Bigrams
    # capture the distinction between "capital of X is Y" and its converse.
    if steps:
        def bigrams(line):
            words = ["<s>", *_TOKEN.findall(line.lower()), "</s>"]
            return set(zip(words, words[1:]))
        sets = {line: bigrams(line) for line in remaining}
        previous = []
        for _ in range(steps):
            previous.append(sets[best])
            del remaining[best]
            def preference(line):
                same = max(len(sets[line] & seen) / len(sets[line] | seen) for seen in previous)
                return remaining[line] - .9 * same, line
            best = max(remaining, key=preference)
    return best
