"""Retrieve the noun sense supported by an English description, using a local gloss index."""
from functools import lru_cache
import math
from pathlib import Path
import re

import numpy as np

from answer_realizer import Fact


INDEX = Path(__file__).resolve().parent / "data" / "word_clues.npz"
TOKEN = re.compile(r"[a-z]+")
STOP = set("""a an the to of from at as and or is are be been being was were by with for who which where
that this their its his her in on into out over about when consists consisting someone somebody one
some something any typically usually used use using commonly especially often can could certain kind type
i we you he she they them it during called means name named term words word english other do does
instrument device machine apparatus tool person people man woman occupation job profession object item
thing stuff material a these those such only very than so then has have having""".split())
DOMAINS = {
    "person": {18}, "artifact": {6}, "animal": {5}, "plant": {20},
    "phenomenon": {11,17,19,22,26,28}, "place": {6,15}, "feeling": {12,26},
}
PERSON = r"(?:some(?:one|body)|(?:an? |the )?(?:person|professional|worker|craftsman|specialist|scientist|doctor|adult|child|people))"
ARTIFACT = r"(?:(?:an? |the )?(?:tool|instrument|device|machine|appliance|implement|utensil|apparatus))"


class Normalizer:
    def __init__(self, nodes, exceptions):
        self.words = {word.lower() for node in nodes for word in node[2] if word and " " not in word}
        self.exceptions = {**exceptions["noun"], **exceptions["verb"]}
        # A pluralized lexical noun ("buildings") is the object of "designs
        # buildings"; collapsing it into the verb "build" also matches someone
        # who designs and builds entirely different objects.
        self.ing_nouns = {node[2][0] for node in nodes if node[0] == "noun" and node[2][0].endswith("ing")
                          and node[1] in (5,6,13,14,15,17,18,20,27)}

    @lru_cache(maxsize=65536)
    def base(self, word):
        if word in self.exceptions:
            word = self.exceptions[word][0]
        if len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
            variants = [word[:-1]]
            if word.endswith("ies"):
                variants.insert(0,word[:-3]+"y")
            if word.endswith(("xes","ches","shes","ses","sses","oes")):
                variants.append(word[:-2])
            word = next((v for v in variants if v in self.words), word)
        for ending in ("ing","ed"):
            if word in self.ing_nouns:
                break
            if len(word) > len(ending)+2 and word.endswith(ending):
                bare = word[:-len(ending)]
                variants = [bare, bare + "e"]
                if len(bare) > 2 and bare[-1] == bare[-2]:
                    variants.append(bare[:-1])
                word = next((v for v in variants if v in self.words), word)
                break
        return word

    def terms(self, text):
        # In "designing or building or using gadgets", building is a
        # coordinated action. In "designs buildings" it is the object.
        raw = re.sub(r"\b([a-z]+ing) (and|or) ([a-z]+ing)\b",
                     lambda m: m[1] + " " + m[2] + " " + self._gerund(m[3]), text.lower())
        return {w for token in TOKEN.findall(raw) if token not in STOP
                and (w := self.base(token)) not in STOP and len(w) > 1}

    def _gerund(self, word):
        stem = word[:-3]
        return next((v for v in (stem,stem+"e") if v in self.words),word)


def clue_description(text):
    """Only explicit word-finding requests enter reverse retrieval."""
    name = re.fullmatch(
        r"(?:what (?:do|would|could|can|should) (?:you|we|people|i) call|"
        r"what(?:'s| is) (?:the |an? )?(?:english )?(?:word|term|name) (?:for|of)|"
        r"what (?:english )?(?:word|term) (?:describes|means)|"
        r"is there (?:an? |any )?(?:english )?(?:word|term|name) for|"
        r"how (?:do|would) (?:you|we) (?:say|describe)|"
        r"(?:i(?:'m| am) (?:trying to (?:find|remember)|looking for)|i need) (?:an? |the )?(?:english )?word for|"
        r"who (?:would|might) (?:you|i) call (?:to|for)|"
        r"what(?:'s| is) (?:it|that) called when) (.+)", text)
    if name:
        body = name[1].removesuffix(" in english").strip()
    else:
        suffix = re.fullmatch(r"(?:what (?:is|are)|how do you say) (.+?) (?:called|known as)(?: in english)?", text)
        if not suffix:
            return None
        body = suffix[1]
    if re.search(r"\b(?:my|your|our|yesterday|tomorrow|never|not|without|doesn't|can't|didn't)\b", body):
        return None
    # Looking up a single known word is the ordinary definition/synonym path.
    if len(TOKEN.findall(body)) < 3:
        return None
    domain = next((name for pattern,name in (
        (PERSON + r"\b","person"), (ARTIFACT + r"\b","artifact"),
        (r"(?:an? |the )?(?:animal|bird|mammal|insect)\b","animal"),
        (r"(?:an? |the )?(?:plant|tree|flower)\b","plant"),
        (r"(?:an? |the )?(?:phenomenon|event)\b","phenomenon"),
        (r"(?:an? |the )?(?:place|building|room)\b","place"),
        (r"(?:an? |the )?(?:feeling|emotion)\b","feeling")) if re.match(pattern,body)), None)
    if domain is None and re.match(r"something (?:you |we )?(?:use|used)\b",body):
        domain = "artifact"
    return body, domain


def purpose_term(text):
    match = re.fullmatch(r"(?:what(?:'s| is| are) (.+?) (?:used |good )?for|"
                         r"what (?:do|would|can|could) (?:you|we|people|i) use (.+?) for|"
                         r"what(?:'s| is) the (?:purpose|function|use) of (.+?)|"
                         r"what purpose (?:does|do) (.+?) serve|why (?:do|would) (?:people|you|we) use (.+?)|"
                         r"what does (an? [a-z][a-z -]{0,48}) do)",text)
    return next((term for term in match.groups() if term), None) if match else None


def purpose(graph, term):
    senses = graph.entries(term)
    if not senses:
        return None
    i, pos = senses[0]
    # A tool's stated purpose is evidence. Its material, appearance, location,
    # or a use invented by a learner is not sufficient.
    if graph.nodes[i][1] != 6 or graph.nodes[i][7]:
        return None
    gloss = graph.glosses[i]
    subject = graph.phrase(i,graph.nodes[i][2][pos])
    use = re.search(r"\b(?:used|designed|intended|employed|adapted) (to [^;]+|for [^;]+)",gloss)
    if not use:
        use = re.search(r"\b(?:instrument|tool|device|appliance|machine|gauge|container|vessel) "
                        r"(for [^;]+)", gloss)
    if use:
        return [Fact("property", subject, "used " + use[1])]
    activity = re.search(r"\b(?:device|instrument|machine|tool|gauge|timepiece) (?:that|which) ([a-z]+) ([^;]+)",gloss)
    if activity:
        verb = _normalizer(graph).base(activity[1])
        if any(graph.nodes[idx][0] == "verb" for idx,_ in graph.lookup.get(verb,())):
            return [Fact("property", subject, "used to " + verb + " " + activity[2])]
    if re.search(r"\b(?:magnifier|indicator|recorder|detector|measurer) of\b",gloss):
        return [Fact("definition", graph.nodes[i][2][pos], gloss)]
    return None


@lru_cache(maxsize=1)
def _index():
    with np.load(INDEX,allow_pickle=False) as packed:
        words = packed["terms"].tobytes().decode().splitlines()
        return {term:i for i,term in enumerate(words)}, packed["starts"], packed["postings"], packed["lengths"]


@lru_cache(maxsize=1)
def _normalizer(graph):
    return Normalizer(graph.nodes, graph.exceptions)


def _variants(word, graph, normalizer):
    # Use one sense per part of speech. Expansion only supplies partial evidence,
    # and never earns the same weight as the learner's own words.
    result, seen = {}, set()
    for i,j in graph.entries(word, noun=False):
        part, _, names = graph.nodes[i][:3]
        if part in seen or part not in ("verb","noun","adj"):
            continue
        seen.add(part)
        for lemma in names[:8]:
            if " " not in lemma and lemma.lower() != word:
                base = normalizer.base(lemma.lower())
                if base not in STOP:
                    result[base] = .70
    result[word] = 1.
    return result


def find_word(graph, body, domain):
    normalizer = _normalizer(graph)
    body = re.sub(r"\b(fix(?:es)?|repair(?:s)?|mend(?:s)?) broken\b", r"\1", body)
    query = sorted(normalizer.terms(body))
    if not 2 <= len(query) <= 15:
        return None
    ids, starts, postings, lengths = _index()
    # An unrepresented content word may be an essential qualifier. It must count
    # against coverage even if none of the dictionary senses use that word.
    all_senses = np.count_nonzero(lengths)
    weights, groups = [], []
    for word in query:
        features = {ids[t]:factor for t,factor in _variants(word,graph,normalizer).items() if t in ids}
        direct = ids.get(word)
        df = starts[direct+1] - starts[direct] if direct is not None else 2
        weights.append(min(7., math.log((1. + all_senses)/(1. + int(df)))))
        groups.append(features)
    matched, evidence, exact = {}, {}, {}
    for weight, expansions in zip(weights,groups):
        coverage = {}
        for index,factor in expansions.items():
            for raw in postings[starts[index]:starts[index+1]]:
                i = int(raw)
                if domain and graph.nodes[i][1] not in DOMAINS[domain]:
                    continue
                coverage[i] = max(factor, coverage.get(i,0.))
        for i,factor in coverage.items():
            matched[i] = matched.get(i,0.) + weight * factor
            evidence[i] = evidence.get(i,0) + 1
            exact[i] = exact.get(i,0) + int(factor == 1.)
    total = sum(weights)
    ranked = []
    for i,value in matched.items():
        coverage = value / total
        if coverage < .73 or evidence[i] < 2 or exact[i] < 1 or graph.nodes[i][7]:
            continue
        name = graph.label(i)
        canonical = graph.nodes[i][2][0]
        senses = graph.entries(canonical) if canonical and graph.nodes[i][1] == 18 else ()
        if (senses and canonical.islower() and len(canonical.split()) < len(name.split()) and
                graph.nodes[senses[0][0]][1] == 18):
            name = canonical
        if not name or name[0].isupper() or not graph.glosses[i]:
            continue
        precision = min(1., evidence[i] / max(1,int(lengths[i])))
        frequency = max(graph.nodes[i][3], default=0) // 1000
        score = .66*coverage + .27*precision + .045*min(1.,math.log1p(frequency)/3) + .025/len(name.split())
        ranked.append((score, i, name))
    if not ranked:
        return None
    ranked.sort(reverse=True)
    top, i, name = ranked[0]
    supported_synonym = domain is not None and max(weights) >= 4 and matched[i]/total >= .80
    if top < (.69 if supported_synonym else .77):
        return None
    # Ambiguous clues often equally describe different objects. Recognising
    # one related keyword is insufficient to claim a particular English term.
    for score, j, other in ranked[1:]:
        if top - score >= .055:
            break
        if other != name and i not in graph.ancestors(j):
            return None
    return [Fact("definition", name, graph.glosses[i])]
