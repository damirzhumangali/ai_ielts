"""Clause and numeric boundaries used by the span ranker on contrastive stories."""
import re

# Related words align a question with a clause even when one side uses another
# grammatical form. These are input features; their weights are learned.
_FAMILIES = (
    r"expect\w*|estimat\w*|quot(?:e|ed)|budget\w*|predict\w*|suppos\w*|thought|assum\w*|"
    r"ожида\w*|рассчитыва\w*|думал\w*|предполага\w*|считал\w*|прогноз\w*|планир\w*|собирал\w*",
    r"initial\w*|original\w*|first|before|previous\w*|первонач\w*|поначалу|сначала|изначал\w*|прежн\w*|стар\w*",
    r"eventual\w*|final\w*|actual\w*|instead|correct\w*|ultimat\w*|оказал\w*|итоге|итогов\w*|"
    r"фактичес\w*|точнее|вместо|окончатель\w*",
    r"paid|pay\w*|spent|spend\w*|charged|заплат\w*|платил\w*|уплат\w*|оплат\w*|потрат\w*|обош\w*",
    r"hand(?:ed)?|gave|give\w*|pass(?:ed)?|deliver\w*|переда\w*|отда\w*|дал[аи]?|вручи\w*",
    r"receiv\w*|collect\w*|pick(?:ed)?|получи\w*|забра\w*|забир\w*|приня\w*",
    r"depart\w*|left|leav\w*|отправ\w*|выеха\w*|уш[её]л|ушла",
    r"arriv\w*|reach\w*|приеха\w*|добр\w*|прибыл\w*|прибыли|приш[её]л|пришла",
    r"cancel\w*|postpon\w*|delay\w*|отмени\w*|отлож\w*|перенес\w*",
    r"label\w*|advertis\w*|poster\w*|sign|ticket|printed|listed|claimed|stated|schedule\w*|"
    r"этикет\w*|ярлык\w*|объявлен\w*|афиш\w*|надпис\w*|указан\w*|напечатан\w*|расписани\w*",
    r"measur\w*|weigh\w*|recount\w*|counted|scales?|thermometer|verified|checked|"
    r"взвес\w*|измер\w*|замер\w*|помер\w*|пересчит\w*|провери\w*|весах|термометр\w*",
    r"commut\w*|rode|rid(?:e|ing)|drove|driv\w*|travel\w*|подв[её]з\w*|ехал\w*|ездил\w*|добира\w*",
    r"cho(?:se|sen|ose)|select\w*|pick(?:ed)?|выб\w*|остановил\w*",
    r"borrow\w*|lent|lend\w*|одолж\w*|взаймы",
    r"return\w*|возвра\w*|верну\w*",
)
_FAMILIES = tuple(re.compile(pattern, re.I) for pattern in _FAMILIES)
_BREAKS = set(", ; : . ! ? — – but whereas instead although because however но а зато однако хотя потому поскольку вместо".split())
_SWITCH = {"but", "instead", "however", "но", "зато", "однако", "вместо"}
_NUMBER = re.compile(
    r"\d[\d.,:]*|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|\w+teen|"
    r"twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand|million|"
    r"один|одна|одно|одну|дв[ае]|три|четыре|пять|шесть|семь|восемь|девять|десять|"
    r"[а-я]+(?:надцать|дцать|десят|сот)|сорок|девяносто|сто|двести|триста|четыреста|тысяч\w*|миллион\w*")

CONTRAST_FEATURES = ("clause_overlap", "clause_family", "mentioned_before", "mentioned_after",
                     "family_before", "family_after", "cross_clause", "clause_start", "clause_end",
                     "split_number_left", "split_number_right", "previous_semantics", "outcome_semantics",
                     "stage_alignment", "source_alignment", "sentence_source_alignment")


def _families(word):
    return {i for i, pattern in enumerate(_FAMILIES) if pattern.fullmatch(word)}


def _stages(surfaces, families):
    # In reported expectations a comma may introduce the expected value:
    # «Я думал, билет стоит ...». Carry the expectation through the complement.
    stage = 0
    stages = []
    for word, family in zip(surfaces, families):
        if word in {".", "!", "?", ";"}:
            stage = 0
        elif family & {0, 1}:
            stage = -1
        elif 2 in family or word in _SWITCH and stage == -1:
            stage = 1
        elif 3 in family and not stage:
            stage = 1
        stages.append(stage)
    return stages


def _nearby(matches, positions):
    return max((1 / distance for distance, i in enumerate(positions, 1) if matches[i]), default=0.)


def numeric_pair(words, tags, clauses, indices, names):
    """Locate an explicitly staged pair of complete amounts within a single sentence."""
    units = [names.index(n) for n in ("currency", "unit", "measure")]
    by_sentence = []
    current = []
    i = 0
    while i < len(words):
        if words[i][0] in {".", "!", "?", ";"}:
            by_sentence.append(current)
            current = []
        if not clauses.numbers[i]:
            i += 1
            continue
        left = i
        while i + 1 < len(words) and clauses.numbers[i + 1]:
            i += 1
        unit = ()
        if i + 1 < len(words) and tags[i+1, units].any():
            i += 1
            unit = tuple(tags[i, units])
        # Preserve inequalities and approximations; a bare numeral would
        # silently change a bound such as "under thirty" into an exact price.
        qualifier = left > 0 and words[left-1][0].casefold() in {
            "under", "over", "about", "around", "than", "least", "most", "примерно", "почти",
            "около", "больше", "меньше", "дороже", "дешевле", "минимум", "максимум",
        }
        index = None if qualifier else indices.get((left, i))
        if index is not None:
            current.append((index, clauses.alignment[left], unit))
        i += 1
    by_sentence.append(current)
    matches = []
    for items in by_sentence:
        if len(items) != 2:
            continue
        first, second = items
        if first[1] * second[1] != -1 or first[2] != second[2]:
            continue
        matches.append((first[0], second[0]) if first[1] == 1 else (second[0], first[0]))
    return matches


class ClauseEvidence:
    def __init__(self, words, keys, question, question_keys):
        surfaces = [m[0].casefold().replace("ё", "е") for m in words]
        self.numbers = [all(_NUMBER.fullmatch(part) for part in w.lstrip("$£€₽₸ ").split("-"))
                        for w in surfaces]
        # British English can link hundreds and tens with "and".
        for i in range(1, len(words) - 1):
            if surfaces[i] == "and" and surfaces[i-1] in {"hundred", "thousand"} and self.numbers[i+1]:
                self.numbers[i] = True
        qfamilies = set().union(*(_families(m[0].casefold()) for m in question))
        families = [_families(w) for w in surfaces]
        # A measured value and a value printed on a label can be equally
        # plausible number spans. The source often precedes a subordinate clause.
        requested_source = 1 if 10 in qfamilies else -int(9 in qfamilies)
        source = 0
        self.source = []
        self.sentence_source = []
        sentence_start = 0
        for i, family in enumerate(families):
            if 10 in family:
                source = 1
            elif 9 in family:
                source = -1
            self.source.append(source * requested_source)
            if surfaces[i] in {".", ";", "?", "!"} or i == len(families)-1:
                mentioned = set().union(*families[sentence_start:i+1])
                match = requested_source * (int(10 in mentioned) - int(9 in mentioned))
                self.sentence_source.extend([match] * (i+1-sentence_start))
                sentence_start, source = i+1, 0
        intent = -1 if qfamilies & {0, 1} else int(bool(qfamilies & {2, 3}))
        self.alignment = [intent * phase for phase in _stages(surfaces, families)]
        lexical = [bool(k and k in question_keys) for k in keys]
        semantic = [bool(f & qfamilies) for f in families]
        self.before = []
        self.after = []
        self.context = [None] * len(words)
        starts = [0] + [i for i in range(1, len(words)) if surfaces[i] in _BREAKS or surfaces[i-1] in ".!?;"]
        for lo, hi in zip(starts, starts[1:] + [len(words)]):
            clause_keys = set(keys[lo:hi])
            clause_families = set().union(*families[lo:hi])
            coverage = len(clause_keys & question_keys) / max(1, len(question_keys))
            related = len(clause_families & qfamilies) / max(1, len(qfamilies))
            context = (lo, hi, coverage, related, bool(clause_families & {0, 1}), 2 in clause_families)
            self.context[lo:hi] = [context] * (hi-lo)
            for i in range(lo, hi):
                before = range(i - 1, max(lo - 1, i - 9), -1)
                after = range(i + 1, min(hi, i + 9))
                self.before.append((_nearby(lexical, before), _nearby(semantic, before)))
                self.after.append((_nearby(lexical, after), _nearby(semantic, after)))

    def span(self, left, right):
        lo, hi, coverage, related, previous, outcome = self.context[left]
        end = self.context[right][1]
        numeric_left = left > 0 and self.numbers[left-1] and self.numbers[left]
        numeric_right = right+1 < len(self.numbers) and self.numbers[right+1] and self.numbers[right]
        return (coverage, related, self.before[left][0], self.after[right][0],
                self.before[left][1], self.after[right][1], hi != end,
                left == lo, right == end - 1, numeric_left, numeric_right, previous, outcome,
                (self.alignment[left] + self.alignment[right]) / 2,
                self.source[left], self.sentence_source[left])
