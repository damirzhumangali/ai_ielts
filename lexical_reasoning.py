"""Answer lexical questions by traversing local WordNet senses and typed relations."""
from collections import defaultdict, deque
from functools import lru_cache
import gzip
import json
from pathlib import Path
import re

from answer_realizer import Fact
import concept_clues
from question_language import question_body


GRAPH = Path(__file__).resolve().parent / "data" / "lexical_graph.json.gz"
TERM = r"[a-z][a-z' -]{0,61}?"
ARTICLE = re.compile(r"^(?:a|an|the|some)\s+")
MASS = {"food", "music", "software", "hardware", "money", "knowledge", "equipment", "furniture",
        "water", "matter", "information", "clothing", "fruit", "poetry", "literature", "art", "meat",
        "flesh", "footwear", "work", "baggage", "jewelry", "livestock", "cattle", "poultry", "clothes",
        "coffee", "feed", "bread", "fruit", "cutlery", "traffic", "fishing", "lumber", "grass", "rice",
        "butter", "milk", "flour", "sand", "weather", "steel", "metal", "cash", "news"}
PAIRS = {"scissors", "trousers", "pants", "shorts", "glasses", "eyeglasses", "binoculars", "tweezers",
         "pliers", "tongs", "shears", "goggles", "jeans", "pajamas", "headphones"}
GENERAL = {"entity", "physical entity", "abstraction", "abstract entity", "object", "whole",
           "causal agent", "matter", "attribute", "psychological feature", "thing", "group", "relation"}
IRREGULAR_PLURALS = {"person":"people", "child":"children", "man":"men", "woman":"women", "mouse":"mice",
                     "goose":"geese", "tooth":"teeth", "foot":"feet", "fish":"fish", "deer":"deer",
                     "sheep":"sheep", "wolf":"wolves", "leaf":"leaves", "knife":"knives"}


def _term(text):
    return ARTICLE.sub("", text.strip(" \"'“”‘’")).strip()


def noun_phrase(noun):
    """Introduce a bare singular noun, preserving proper, mass and pair nouns."""
    if noun in PAIRS:
        return "a pair of " + noun
    if noun[:1].isupper() or noun.lower() in MASS or noun.endswith(("ness","ism")):
        return noun
    vowel = re.match(r"(?:[aeiou]|hon(?:est|ou?r)|hour|heir)", noun, re.I)
    special = re.match(r"(?:euro|ewe|one\b|once\b|u(?:ni(?:c|f|t|v|on)|se|til))", noun, re.I)
    return ("an " if vowel and not special else "a ") + noun


def _plural(noun):
    if noun.lower() in MASS or noun in PAIRS:
        return noun
    head, marker, complement = noun.partition(" of ")
    if marker:
        return _plural(head) + marker + complement
    prefix, space, last = noun.rpartition(" ")
    plural = IRREGULAR_PLURALS.get(last)
    if not plural:
        if re.search(r"[^aeiou]y$", last):
            plural = last[:-1] + "ies"
        elif re.search(r"(?:s|sh|ch|x|z)$", last):
            plural = last + "es"
        else:
            plural = last + "s"
    return prefix + space + plural


def _join(items):
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


class Lexicon:
    def __init__(self):
        with gzip.open(GRAPH, "rt", encoding="utf-8") as stream:
            data = json.load(stream)
        self.nodes = data["nodes"]
        self.glosses = data["glosses"]
        self.exceptions = data["exceptions"]
        self.similar = {int(k): v for k,v in data["similar"].items()}
        self.memberships = {int(k): v for k,v in data["memberships"].items()}
        self.lookup = defaultdict(list)
        self.children = defaultdict(list)
        self.containers = defaultdict(list)
        for index, (_, _, names, _, parents, parts, _, _) in enumerate(self.nodes):
            for pos, name in enumerate(names):
                if name:
                    self.lookup[name.lower()].append((index, pos))
            for parent in parents:
                self.children[parent].append(index)
            for part in parts:
                self.containers[part].append(index)

    @lru_cache(maxsize=8192)
    def entries(self, word, *, noun=True):
        word = _term(word)
        # WordNet's noun exception table handles teeth, geese, etc. Its
        # productive suffix rules still require a lemma to exist in the index.
        forms = [word, *self.exceptions["noun"].get(word, ())]
        for ending, replacement in (("ies","y"), ("ves","f"), ("ves","fe"), ("men","man"),
                                    ("xes","x"), ("ches","ch"), ("shes","sh"), ("ses","s"), ("s","")):
            if word.endswith(ending):
                forms.append(word[:-len(ending)] + replacement)
        # Some regular plurals double as unusual stand-alone names (e.g.
        # "trumpets" for a plant). Prefer a well-attested singular when the
        # exact spelling is only a secondary, untagged name in its synset.
        exact = [(i,j) for i,j in self.lookup.get(word, ()) if self.nodes[i][0] == "noun"]
        if (noun and word.endswith("s") and word not in PAIRS and word not in MASS and exact and
                all(j > 0 and self.nodes[i][3][j] < 1000 for i,j in exact)):
            forms = forms[1:] + forms[:1]
        for form in dict.fromkeys(forms):
            entries = [(i, j) for i, j in self.lookup.get(form, ()) if not noun or self.nodes[i][0] == "noun"]
            if entries:
                domains = {self.nodes[i][1] for i,_ in entries}
                def preference(entry):
                    i, j = entry
                    score = self.nodes[i][3][j]
                    # Sparse sense counts can put "dolphin" as a regional name
                    # for a fish ahead of the sense whose primary name is dolphin.
                    # A food and the plant yielding it often share a name.
                    # Without a plant qualifier use the edible sense; likewise
                    # prefer a literal animal to a rarely tagged human metaphor.
                    everyday = (self.nodes[i][1] == 13 and 20 in domains or
                                self.nodes[i][1] == 5 and 18 in domains and j == 0)
                    return (self.nodes[i][2][j] == form, max(0, score // 1000 - 2), j == 0, everyday, score)
                return sorted(entries, key=preference, reverse=True)
        return []

    @lru_cache(maxsize=8192)
    def label(self, i):
        # Prefer a sense's unambiguous English label. "String" and "brass"
        # also name instruments, but their frequent standalone senses do not.
        names, ranks = self.nodes[i][2:4]
        usable = [k for k, word in enumerate(names) if word]
        if usable:
            def readability(k):
                named = self.entries(names[k].lower())
                matches = bool(named and named[0][0] == i)
                explains_sense = (matches and len(named) == 1 and " " in names[k] and
                                  any(len(self.entries(w.lower())) > 1 and w.lower() in names[k].lower().split()
                                      for w in names if w and w != names[k]))
                return (names[k][:1].islower(), matches, explains_sense, max(0, ranks[k] // 1000 - 2), -k)
            j = max(usable, key=readability)
            return names[j]
        return ""

    def phrase(self, i, term=None):
        noun = term or self.label(i)
        pair = next((n for n in self.nodes[i][2] if n.lower() == "pair of " + noun.lower()), "")
        if pair:
            return "a " + pair
        # Most substance sense names are mass nouns ("copper", "drinking water").
        return noun if self.nodes[i][1] == 27 else noun_phrase(noun)

    @lru_cache(maxsize=2048)
    def ancestors(self, start):
        seen, todo = {start: 0}, deque([start])
        while todo:
            node = todo.popleft()
            for parent in self.nodes[node][4]:
                if parent not in seen:
                    seen[parent] = seen[node] + 1
                    todo.append(parent)
        return seen

    def language_relation(self, term, other, opposite):
        left = self.entries(term, noun=False)
        right = self.entries(other, noun=False) if other else None
        for index, position in (left if other or opposite else left[:1]):
            _, _, names, ranks, _, _, antonyms, marked = self.nodes[index]
            if marked:
                continue
            if opposite:
                candidates = [(i, j) for src, i, j in antonyms if src == position]
            else:
                candidates = [(index, j) for j in sorted(range(len(names)), key=lambda j:-ranks[j]) if j != position]
                satellites = [(i,j) for i in self.similar.get(index,()) for j in range(len(self.nodes[i][2]))]
                def clarity(s):
                    i,j = s
                    peers = [idx for idx,_ in self.entries(self.nodes[i][2][j].lower(), noun=False) if self.nodes[idx][0] == self.nodes[i][0]]
                    return (bool(peers and peers[0] == i), self.nodes[i][3][j])
                candidates.extend(sorted(satellites, key=clarity, reverse=True))
            word = names[position]
            for i, j in candidates:
                dest = self.nodes[i][2][j]
                if not dest or dest.lower() == word.lower() or self.nodes[i][7] or (right is not None and (i, j) not in right):
                    continue
                # Synonyms of alternate senses can be misleading in isolation.
                # The contextualized predicate always presents similarity as a
                # possible word sense, rather than interchangeability everywhere.
                return [Fact("opposite" if opposite else "similar", word, dest, polarity=True if other else None)]
        return None

    def membership(self, left, right, assertion=True):
        subjects = self.entries(left)
        targets = dict(self.entries(right))
        for index, pos in subjects[:1]:
            for parent in sorted(targets, key=lambda i:self.ancestors(index).get(i, 999)):
                if parent != index and parent in self.ancestors(index):
                    return [Fact("is_a", self.phrase(index, self.nodes[index][2][pos]),
                                 self.phrase(parent, self.nodes[parent][2][targets[parent]]), polarity=True if assertion else None)]
        return None

    def category(self, word, qualifier=None, definition=False):
        entries = self.entries(word)
        if not entries:
            return None
        if qualifier:
            valid = {n for n,_ in self.entries(qualifier)}
            entries = [(n,p) for n,p in entries if valid.intersection(self.ancestors(n))]
            if not entries:
                return None
        return self.category_sense(*entries[0], definition=definition)

    def category_sense(self, index, pos, definition=False):
        if definition and self.glosses[index]:
            return [Fact("definition", self.nodes[index][2][pos], self.glosses[index])]
        for parent in self.nodes[index][4]:
            if self.label(parent) and self.label(parent) not in GENERAL:
                return [Fact("is_a", self.phrase(index, self.nodes[index][2][pos]), self.phrase(parent))]
        return None

    def compare(self, a, b, difference=False):
        first, second = self.entries(a), self.entries(b)
        if not first or not second:
            return None
        # One unambiguous neighbor can select a different sense, e.g. "viola"
        # in a comparison with a cello. Keep at least one primary sense as the
        # anchor and require a close common category in the same domain.
        i, left_pos = first[0]
        j, right_pos = second[0]
        if self.nodes[i][1] != self.nodes[j][1]:
            pairs = [(left,right) for left in first[:3] for right in second[:3]
                     if (left == first[0] or right == second[0]) and
                     self.nodes[left[0]][1] == self.nodes[right[0]][1] != 18]
            near = []
            for (a_idx, a_pos), (b_idx, b_pos) in pairs:
                a_path, b_path = self.ancestors(a_idx), self.ancestors(b_idx)
                closeness = min((max(a_path[p], b_path[p]) for p in a_path.keys() & b_path.keys()
                                 if self.label(p) not in GENERAL), default=99)
                if closeness <= 3:
                    near.append((closeness, a_idx, a_pos, b_idx, b_pos))
            if near:
                _, i, left_pos, j, right_pos = min(near)
        if i == j:
            return self.language_relation(a, b, False)
        if difference:
            left, right = self.category_sense(i,left_pos), self.category_sense(j,right_pos)
            if left and right and left[0].object != right[0].object:
                return left + right
            if self.nodes[i][1] in (5,20) and self.nodes[j][1] in (5,20):
                families = []
                for idx, p in ((i,left_pos),(j,right_pos)):
                    for group in self.memberships.get(idx,()):
                        taxonomy = next((name for name in self.nodes[group][2] if re.match(r"(?:order|family|genus) ", name)), "")
                        if taxonomy:
                            phrase = self.phrase(idx, self.nodes[idx][2][p])
                            families.append(Fact("is_a", phrase, "a member of the " + taxonomy))
                            break
                if len(families) == 2 and families[0].object != families[1].object:
                    return families
            return None
        left, right = self.ancestors(i), self.ancestors(j)
        common = [node for node in left.keys() & right.keys() if node not in (i,j) and self.label(node) and self.label(node) not in GENERAL]
        if not common:
            return None
        node = min(common, key=lambda n:(max(left[n],right[n]), left[n]+right[n], -len(self.ancestors(n)), n))
        if max(left[node],right[node]) > 9:
            return None
        subject = self.phrase(i, self.nodes[i][2][left_pos]) + " and " + self.phrase(j, self.nodes[j][2][right_pos])
        return [Fact("common_kind", subject, _plural(self.label(node)))]

    def examples(self, term, size=3):
        roots = self.entries(term)
        if not roots:
            return None
        root, pos = roots[0]
        # A shallow descendant search lets "name a fruit" return an everyday
        # example even when the direct children are formal taxonomic categories.
        descendants, frontier = set(), [root]
        for _ in range(6):
            frontier = [child for i in frontier for child in self.children.get(i, ()) if child not in descendants]
            descendants.update(frontier)
        options = []
        for i in descendants:
            name = self.label(i)
            entries = self.entries(name.lower()) if name else []
            if not entries or self.nodes[i][7] or name[:1].isupper() or i != entries[0][0] or name.lower() in MASS:
                continue
            score = max(self.nodes[i][3]) // 1000
            options.append((-score, len(name.split()), name, i))
        chosen = []
        chosen_nodes = []
        for _, _, _, node in sorted(options):
            if any(other in self.ancestors(node) or node in self.ancestors(other) for other in chosen_nodes):
                continue
            chosen_nodes.append(node)
            chosen.append(self.phrase(node))
            if len(chosen) == size:
                break
        if not chosen or len(chosen) < size and size != 3:
            return None
        return [Fact("examples", _plural(self.nodes[root][2][pos]), _join(chosen), object_plural=len(chosen)>1)]

    def parts(self, whole, part=None, *, inverse=False):
        entries = self.entries(whole)
        if not entries:
            return None
        i, pos = entries[0]
        # Only actual part-meronym edges are used. A thing's substance or
        # membership of a group does not imply that it physically has the part.
        options = set(self.containers.get(i, ()) if inverse else self.nodes[i][5])
        if part:
            allowed = options if inverse else {ancestor for candidate in options for ancestor in self.ancestors(candidate)}
            target = next(((n,p) for n,p in self.entries(part)[:1] if n in allowed), None)
            if not target:
                return None
            n,p = target
            value = self.phrase(n,self.nodes[n][2][p])
        else:
            options = [n for n in options if self.label(n) and not self.nodes[n][7]]
            if not options:
                return None
            n = max(options,key=lambda n:(max(self.nodes[n][3]), -n))
            value = self.phrase(n)
        return [Fact("part_of" if inverse else "has_part", self.phrase(i,self.nodes[i][2][pos]), value,
                     polarity=True if part else None)]


@lru_cache(maxsize=1)
def _lexicon():
    return Lexicon()


def answer(question):
    """Return supported propositions, or None if the wording or evidence is insufficient."""
    norm = question_body(question).replace("’", "'").strip(" .?!")
    if len(norm) <= 200 and (clue := concept_clues.clue_description(norm)):
        result = concept_clues.find_word(_lexicon(), *clue)
        if result:
            return result
    if len(norm) <= 160 and (tool := concept_clues.purpose_term(norm)):
        result = concept_clues.purpose(_lexicon(), tool)
        if result:
            return result
    norm = re.sub(r"^(?:(?:could|can|would) you (?:please )?|please )(?=(?:name|give|list|compare|classify|explain)\b)", "", norm)
    norm = re.sub(r"^(?:can|could|would) you (?:please )?(?:tell me|explain) ", "", norm)
    norm = re.sub(r"^(?:please )?(?:tell me|explain) (?=(?:what|how|the difference)\b)", "", norm)
    norm = norm.removesuffix(", please").removesuffix(" please").strip()
    if len(norm) > 185:
        return None
    norm = norm.replace('"', '').replace("“","").replace("”","")
    indirect = re.fullmatch(rf"(?:whether|if) ({TERM}) (is|are) (.+)", norm)
    if indirect:
        norm = f"{indirect[2]} {indirect[1]} {indirect[3]}"
    opposite = re.fullmatch(r"what(?:'s| is) (?:a |one )?(?:word|term) (?:that |which )?means the opposite of (.+)", norm)
    if opposite:
        return _lexicon().language_relation(opposite[1], None, True)
    term = re.fullmatch(r"(?:how else (?:can|could) i say|what (?:can|could) i say instead of|"
                        r"what(?:'s| is) another way (?:to say|of saying)|what word means the same as) (.+)", norm)
    if term:
        return _lexicon().language_relation(term[1], None, False)
    lang = re.fullmatch(rf"(?:what(?:'s| is| are)|name|give me|list) (?:an? |the |some )?"
                        rf"(synonyms?|antonyms?|opposites?|another (?:word|term)|different word) (?:for|of|to) (.+)", norm)
    if not lang:
        lang = re.fullmatch(r"(?:what (?:word|term) (?:means|has) (the opposite (?:meaning )?|the same (?:meaning )?)"
                            r"(?:of|as) |(another word|a synonym|an antonym|the opposite) (?:for|of) )(.+)", norm)
        if lang:
            kind, term = next(x for x in lang.groups()[:2] if x), lang[3]
            return _lexicon().language_relation(term, None, "opposite" in kind or "antonym" in kind)
    if lang:
        return _lexicon().language_relation(lang[2], None, bool(re.search("antonym|opposite", lang[1])))
    match = re.fullmatch(rf"(?:are|would you call) ({TERM}) and ({TERM}) (synonyms|antonyms|opposites)", norm)
    if match:
        return _lexicon().language_relation(match[1], match[2], match[3] != "synonyms")
    match = re.fullmatch(rf"(?:what do|what might) ({TERM}) and ({TERM}) (?:have|share) in common|"
                         rf"(?:how are|in what way are) ({TERM}) and ({TERM}) (?:alike|similar|related)|"
                         rf"how (?:is|are) ({TERM}) different from ({TERM})|"
                         rf"(?:what(?:'s| is) (?:the |a )?(?:difference|similarity) between|compare|"
                         rf"are there (?:any )?similarities between) ({TERM}) and ({TERM})", norm)
    if match:
        a,b = [value for value in match.groups() if value]
        return _lexicon().compare(a,b, "difference between" in norm or " different from " in norm)
    match = re.fullmatch(rf"(?:what (?:are|is)|give me|give|name|list|show me) (?:(?:me )?(?:some |a few |an? |one |two |three |\d+ )?)"
                         rf"(?:examples?|types?|kinds?|varieties) of ({TERM})", norm)
    if match:
        count = re.search(r"\b(one|an?|two|three|\d+) (?:examples?|types?|kinds?)", norm)
        size = {"one":1,"a":1,"an":1,"two":2,"three":3}.get(count[1],0) if count else 3
        if count and count[1].isdigit():
            size = int(count[1]) if len(count[1]) < 2 else 0
        return _lexicon().examples(match[1],size) if 1 <= size <= 5 else None
    match = re.fullmatch(rf"(?:does|do) ({TERM}) (?:have|contain|include) ({TERM})", norm)
    if match:
        return _lexicon().parts(match[1],match[2])
    match = re.fullmatch(rf"(?:what(?:'s| is) (?:a |one )?part of|name (?:a |one )?part of) ({TERM})",norm)
    if match:
        return _lexicon().parts(match[1])
    match = re.fullmatch(rf"what (?:is|are) ({TERM}) part of",norm)
    if match:
        return _lexicon().parts(match[1],inverse=True)
    match = re.fullmatch(rf"(?:is|are) ({TERM}) (?:a |an )?part of ({TERM})",norm)
    if match:
        facts = _lexicon().parts(match[2],match[1])
        if facts:
            return [Fact("part_of", facts[0].object, facts[0].subject, polarity=True)]
        return None
    alternatives = re.fullmatch(rf"(?:is|are) ({TERM}) or ({TERM})",norm)
    if alternatives:
        words = alternatives[1].split()
        for cut in range(1,len(words)):
            subject, target = " ".join(words[:cut]), " ".join(words[cut:])
            if not _lexicon().entries(subject) or not _lexicon().entries(target) or not _lexicon().entries(alternatives[2]):
                continue
            facts = []
            for option in (target, alternatives[2]):
                facts.extend(_lexicon().membership(subject, option, assertion=False) or [])
            if facts:
                return facts
        return None
    match = re.fullmatch(rf"(?:is|are) ({TERM}) (?:a |an )?(?:type|kind|sort|example|species|form) of ({TERM})|"
                         rf"(?:is|are) ({TERM}) (?:also )?(?:considered |classified as |classed as )?((?:a|an) {TERM})|"
                         rf"(?:do|does) ({TERM}) (?:count|qualify) as ({TERM})|"
                         rf"(?:(?:would you |can (?:i|we) )?(?:classify|describe|count)) ({TERM}) as ({TERM})|"
                         rf"(?:can|could) ({TERM}) be (?:called|classed as|classified as|considered) ({TERM})",norm)
    if match:
        a,b = [value for value in match.groups() if value]
        return _lexicon().membership(a,b)
    match = re.fullmatch(rf"(?:are|is) ({TERM})",norm)
    if match:
        words = match[1].split()
        for cut in range(1,len(words)):
            facts = _lexicon().membership(" ".join(words[:cut]), " ".join(words[cut:]))
            if facts:
                return facts
    match = re.fullmatch(rf"what (?:kind|type|sort) of (animal|plant|thing|object|instrument|organism|vehicle|bird|tool|food) "
                         rf"(?:is|are) ({TERM})|(?:what(?:'s| is) (?:a|an)|how would you class(?:ify)?|classify) ({TERM})",norm)
    if match:
        qualifier, term, simple = match.groups()
        scope = qualifier if qualifier not in (None,"thing","object") else None
        return _lexicon().category(term or simple, scope, definition=bool(simple and norm.startswith("what")))
    match = re.fullmatch(rf"what (?:exactly |precisely )?(?:is an?|are) ({TERM})|"
                         rf"what (?:an? )?({TERM}) (?:is|are)|"
                         rf"(?:could you |can you )?(?:explain|describe) (?:what )?(?:an? )?({TERM}) (?:is|are)", norm)
    if match:
        word = next(term for term in match.groups() if term)
        return _lexicon().category(word, definition=True)
    return None


def verb_lemma(word):
    """The exact verb form if it is a dictionary lemma, otherwise None."""
    lex = _lexicon()
    return word if any(lex.nodes[i][0] == "verb" for i, _ in lex.lookup.get(word, ())) else None


def is_kind(term: str, category: str) -> bool:
    """Confirm a primary noun sense's class. False means no evidence for this inference."""
    graph = _lexicon()
    subjects = graph.entries(term.lower())
    if not subjects:
        return False
    index, _ = subjects[0]
    ancestors = graph.ancestors(index)
    return any(i in ancestors for i, _ in graph.entries(category.lower()))
