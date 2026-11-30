"""Learn short, fact-preserving bilingual rewrites from local parallel examples.

Run python3 web_explainer.py to fit and evaluate the phrase transducer. The
segments that vary across examples must be copied into every learned answer.
"""
from difflib import SequenceMatcher
from functools import lru_cache
from itertools import combinations
from pathlib import Path
import csv
import json
import re
import unicodedata

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "web_explainer_pairs.tsv"
MODEL = ROOT / "models" / "web_explainer.json"
TOKEN = re.compile(r"@@|\d+(?:[.,:/]\d+)*|[^\W_]+(?:[’'‐-][^\W_]+)*|[^\s]", re.U)
SPLIT = re.compile(r"(?<=[.!?])\s+(?=[«“\"(А-ЯЁA-Z0-9])")
PROTECTED = re.compile(r"\d+(?:[.,:/]\d+)*|\b(?:no|not|never|without|only|usually|may|might|не|нет|ни|никогда|без|лишь|только|обычно|может)\b", re.I)
NEGATION = re.compile(r"\b(?:no|not|never|without|не|нет|никогда|без)\b", re.I)

# English article selection for dictionary-style descriptions. Unknown noun
# heads keep their source wording in quotation marks, without guessing.
COUNT_NOUNS = set("""activity animal area artist band bay body book building
    business city collection company concept constellation country current dance
    device disease event family field film form genre group habit instrument
    island lake language machine material method mineral mountain movement
    novel object ocean organization period person phenomenon plant planet policy
    principle process product program project province region river rock school
    sea series settlement site song species star state story structure style
    substance system team technique technology theory tool town tradition tree
    type unit village volcano word writer year zone""".split())
MASS_NOUNS = set("""advice agriculture air art behavior behaviour biology commerce
    communication computing damage education electricity energy evidence food
    fuel heat history ice information infrastructure knowledge light literature
    mathematics matter music physics poetry rain research rice science software
    traffic training transport water weather wildlife wood work""".split())
PLURAL_NOUNS = set("""animals bodies books cities countries devices events families
    groups islands languages machines materials methods minerals mountains people
    phenomena plants processes regions rocks structures tools trees types waves""".split())
LOWERCASE_OPENINGS = set("""ancient annual artificial atmospheric biological
    chemical coastal cold deep distant early economic electrical electronic
    environmental fictional geological global historical industrial large local
    long mechanical modern natural northern optical organic physical political
    popular public religious scientific short small social southern traditional
    warm western eastern twice once""".split())


def _english_noun_phrase(description):
    """Return the noun phrase and whether it fits after a singular 'is'."""
    opening = description.split(maxsplit=1)[0]
    base = opening.casefold().split("-")[0]
    if base in (COUNT_NOUNS | MASS_NOUNS | PLURAL_NOUNS | LOWERCASE_OPENINGS |
                {"a", "an", "the", "some", "two", "three", "one"}):
        description = description[:1].lower() + description[1:]
    if re.match(r"^(?:a|an|one)\b", description, re.I):
        return description, True
    if re.match(r"^(?:the|some|two|three|many|several|any|no|\d+)\b", description, re.I):
        return description, False
    head_phrase = re.split(r"\s+(?:of|with|in|on|for|at|near|from|to|by|and|that|"
                           r"when|which|where|used|made|formed|found|located|"
                           r"produced|caused|created|involving|containing)\b",
                           description, maxsplit=1, flags=re.I)[0]
    head = head_phrase.lower().strip(", ").split()[-1]
    if head in COUNT_NOUNS:
        first = description.split()[0]
        vowel = bool(re.match(r"(?:[aeiou]|hour|honest|heir)", first, re.I))
        if re.match(r"(?:uni(?:t|v)|eu|one)", first, re.I):
            vowel = False
        if first.isupper() and len(first) > 1:
            # Initialisms and pronounced acronyms can share a spelling pattern.
            return None, False
        return ("an " if vowel else "a ") + description, True
    if head in MASS_NOUNS or head in PLURAL_NOUNS:
        return description, head in MASS_NOUNS
    return None, False


def _tokens(text):
    return TOKEN.findall(text)


def _join(tokens):
    text = " ".join(tokens)
    text = re.sub(r"\s+([,.;:!?%»”\)])", r"\1", text)
    return re.sub(r"([«“\(])\s+", r"\1", text)


def _example(row):
    # @@ denotes an article's supplied title, not an answer to memorize.
    return _tokens(row["source"]), _tokens(row["target"])


def _induce(left, right):
    """Align two independent pairs; infer which source spans the writer reused."""
    first, answer = left
    second, _ = right
    source, slots = [], []
    for op, a, b, c, d in SequenceMatcher(None, first, second, autojunk=False).get_opcodes():
        if op == "equal":
            source.extend(first[a:b])
        elif op == "replace":
            slot = first[a:b]
            if any(t in ".,;:!?" for t in slot):
                return None
            source.append(len(slots))
            slots.append(slot)
        else:
            return None
    if not slots or not any(isinstance(t, str) for t in source):
        return None
    target = list(answer)
    for n, slot in enumerate(slots):
        starts = [i for i in range(len(target) - len(slot) + 1) if target[i:i+len(slot)] == slot]
        if len(starts) != 1:
            return None
        i = starts[0]
        target[i:i+len(slot)] = [n]
    return source, target


def _apply(rule, tokens):
    source, target = rule
    cursor, bound = 0, {}
    for i, item in enumerate(source):
        if isinstance(item, str):
            if cursor >= len(tokens) or tokens[cursor].casefold() != item.casefold():
                return None
            cursor += 1
        else:
            delimiter = source[i+1] if i+1 < len(source) else None
            stop = next((n for n in range(cursor + 1, len(tokens))
                         if isinstance(delimiter, str) and tokens[n].casefold() == delimiter.casefold()), len(tokens))
            group = tokens[cursor:stop]
            if not group or len(group) > 38 or "@@" in group or any(t in (".", "!", "?", ";") for t in group):
                return None
            bound[item] = group
            cursor = stop
    if cursor != len(tokens):
        return None
    result = []
    for t in target:
        result.extend(bound[t] if isinstance(t, int) else [t])
    return result


def train():
    with DATA.open(encoding="utf8") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    model = {"en": [], "ru": []}
    for language, family in sorted({(row["language"], row["family"]) for row in rows}):
        pairs = [_example(row) for row in rows if (row["language"], row["family"], row["split"]) == (language, family, "train")]
        rules = []
        for left, right in combinations(pairs, 2):
            rule = _induce(left, right)
            if rule and all(_apply(rule, src) == dst for src, dst in pairs):
                rules.append(rule)
        if not rules:
            raise ValueError("Could not fit " + family)
        # Prefer the most specific construction that still covers every training pair.
        best = max(rules, key=lambda r: sum(isinstance(x, str) for x in r[0]))
        model[language].append(best)
    for rules in model.values():
        rules.sort(key=lambda rule: -sum(isinstance(x, str) for x in rule[0]))
    return model, rows


@lru_cache(maxsize=1)
def _model():
    return json.loads(MODEL.read_text(encoding="utf8"))


def _rewrite(text, language, model):
    original = _tokens(text)
    protected = sorted(PROTECTED.findall(text.casefold()))
    for rule in model[language]:
        tokens = _apply(rule, original)
        if tokens:
            result = _join(tokens)
            if sorted(PROTECTED.findall(result.casefold())) == protected:
                return result
    return None


def _clean(text):
    text = unicodedata.normalize("NFC", text.replace("\u0301", ""))
    return " ".join(re.sub(r"\[\d+\]", "", text).split()).strip()


def _language_matches(text, language):
    russian = len(re.findall(r"[а-яё]", text, re.I))
    english = len(re.findall(r"[a-z]", text, re.I))
    return russian > english if language == "ru" else english > russian


def _lead(text, title):
    # Remove only alternate spellings/pronunciation between the term and its
    # definition. Parenthetical qualifications in the predicate remain intact.
    named = re.compile(r"^(?:(?:a|an|the) )?" + re.escape(title) + r"(?=[\s,;:'’–—-]|$)", re.I)
    match = named.match(text)
    if not match:
        return None
    predicate = re.sub(r"^\s+\([^()]*\)\s+(?=—|–|is\b|are\b)", " ", text[match.end():])
    return "@@" + predicate, match[0]


def _restore(text, title):
    head, mark, tail = text.partition("@@")
    if not mark:
        return text
    if head and head[-1] not in ".!?":
        title = re.sub(r"^(A|An|The) ", lambda m: m[0].lower(), title)
    return head + title + tail


def explain(title, description, extract, language, *, simpler=False):
    """Realize a grounded definition, or abstain when the source is unsuitable."""
    if language not in ("ru", "en") or not title:
        return None
    title, description = _clean(title), _clean(description)
    sentences = SPLIT.split(_clean(extract)[:3500])
    rules = _model()
    first = _lead(sentences[0], title) if sentences and sentences[0] else None
    rewritten = None
    if first and not simpler and _language_matches(first[0], language):
        source, annotated_title = first
        if len(source) <= 330 and len(source.split()) <= 29:
            rewritten = _rewrite(source.rstrip(".") + ".", language, rules)
            if rewritten:
                rewritten = _restore(rewritten, annotated_title)
    if not rewritten and description and len(description) < 200 and _language_matches(description, language):
        description = description.rstrip(".")
        if first and NEGATION.search(first[0]) and not NEGATION.search(description):
            return None
        if language == "en" and re.match(r"^[A-Z][a-z]+ process to convert ", description):
            description = description[:1].lower() + description[1:]
        # A description field is a grounded noun phrase even if the article has
        # a complicated lead. Its type marker is present in the training data.
        form = _rewrite("@@ :: " + description + ".", language, rules)
        label = title
        if language == "en" and not form:
            noun_phrase, singular = _english_noun_phrase(description)
            if singular and first and re.match(r"^@@ is\b", first[0], re.I):
                marker, label = "noun", first[1]
            elif noun_phrase:
                marker = "gloss"
            else:
                marker = "label"
            form = _rewrite("@@ :: " + marker + " " + (noun_phrase or description) + ".", language, rules)
        if form:
            rewritten = _restore(form, label)
    if not rewritten:
        return None
    if simpler or re.search(r"[.!?]\s", rewritten):
        return rewritten
    if first and len(sentences) > 1 and 8 <= len(sentences[1]) <= 180:
        second = sentences[1].rstrip(".") + "."
        # Standalone continuations refer back to this subject. Do not fish for
        # a sentence about a new entity elsewhere on the page.
        if re.match(r"(?:It |They |Он[аои]? |Его |Её |Их )", second):
            detail = _rewrite(second, language, rules)
            if detail and detail.casefold() not in rewritten.casefold():
                return rewritten + " " + detail
    return rewritten


if __name__ == "__main__":
    trained, rows = train()
    MODEL.write_text(json.dumps(trained, ensure_ascii=False, indent=1) + "\n", encoding="utf8")
    for language in ("ru", "en"):
        heldout = [r for r in rows if r["split"] == "test" and r["language"] == language]
        correct = sum((_rewrite(r["source"], language, trained) or "") == _join(_tokens(r["target"])) for r in heldout)
        print(language, "learned constructions", len(trained[language]), "held out", correct, "/", len(heldout))
