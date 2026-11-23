"""Word-level grammar for a local Russian speaking tutor.

The acoustic search traverses a deterministic word graph; complete questions are
never expanded into a catalogue. Each slot consumes actual spoken words.
"""
from collections import defaultdict, deque
from functools import lru_cache
import re


def _options(choices):
    return tuple(choices.split("|"))


# The geography questions use different cases after "у" and "в", even for a
# single country. Limit the acoustic lexicon to common learning examples.
_COUNTRIES = (
    ("Япония", "Японии", "Японии"), ("Канада", "Канады", "Канаде"),
    ("Казахстан", "Казахстана", "Казахстане"), ("Перу", "Перу", "Перу"),
    ("Китай", "Китая", "Китае"), ("Италия", "Италии", "Италии"),
    ("Россия", "России", "России"), ("Германия", "Германии", "Германии"),
    ("Испания", "Испании", "Испании"), ("Бразилия", "Бразилии", "Бразилии"),
    ("Индия", "Индии", "Индии"), ("Турция", "Турции", "Турции"),
)
_NOM, _GEN, _LOC = (tuple(country[i].lower() for country in _COUNTRIES) for i in range(3))
_NAMES = {form.lower(): form for country in _COUNTRIES for form in country}
_NAMES["сэм"] = "Сэм"

_INTRO = _options("|слушай|скажи|подскажи|напомни|кстати|сэм|пожалуйста|можешь сказать|можешь подсказать")
_PARTICLE = _options("|а|ну")
_HOW = _options("как|как мне|как можно|как бы мне|что мне нужно сделать чтобы")
_JOBS = _options("врачом|учителем|поваром|пилотом|инженером|художником|музыкантом|программистом")
_SKILLS = _options("читать|готовить|плавать|рисовать|путешествовать|играть в шахматы|играть в футбол")
_LANGUAGE = _options("английский|разговорный английский|произношение")
_REVERSE_WORDS = {
    "уотер":"water", "эпл":"apple", "амбрелла":"umbrella", "бук":"book",
    "брэд":"bread", "тикет":"ticket", "мьюзик":"music", "трэйн":"train",
}
_OBJECTS = _options("кофе|чай|книгу|музыку|билет|воду|хлеб")
_EXPR = _options("привет|спасибо|доброе утро|до свидания")
_TO_EN = _options("по-английски|на английском")
_TOPIC = _options("учёбу|спорт|музыку|работу|путешествия")
_MEASURES = (
    ("минут|секунд", "часах|минутах"),
    ("метров|сантиметров", "километрах|метрах"),
    ("миллилитров", "литрах"),
)
_DIGITS = _options("двух|трёх|четырёх|пяти|десяти")


def _families():
    """Each family is a sequence of slots; each slot is a tuple of word sequences."""
    # Goals can be questions or descriptions of the learner's own plans.
    for goal in (_HOW, _options("я хочу|я мечтаю")):
        yield (goal, ("стать",), _JOBS + _options("богатым|миллионером"))
        yield (goal, ("разбогатеть",))
        yield (goal, _options("начать|научиться"), _options("копить|откладывать"), ("деньги",))
        yield (goal, _options("выучить|учить"), _options("английский|разговорный английский"))
        yield (goal, ("улучшить",), _LANGUAGE)
        yield (goal, ("научиться",), _SKILLS + ("говорить по-английски",))

    field = _options("столица|валюта")
    yield (_options("какая|какова"), field, _options("|у"), _GEN)
    yield (_options("какая|какова"), field, ("в",), _LOC)
    yield (_options("как называется столица|какой город является столицей"), _GEN)
    yield (_options("назови столицу|назови валюту"), _GEN)
    yield (_options("на каком материке|на каком континенте"), _options("|находится"), _NOM)
    yield (("у",), _GEN)
    yield (("в",), _LOC)

    statements = (
        (_options("я хочу|я не хочу|мы хотим|мы не хотим"), _OBJECTS + _SKILLS),
        (_options("я люблю|я не люблю|мы любим|мы не любим"), _OBJECTS + _SKILLS),
        (_options("мне нравится|мне не нравится"), _SKILLS + _options("музыка|кофе|чай")),
    )
    for statement in ((_EXPR + _OBJECTS,), *statements):
        yield (("как сказать", "как будет"), *statement, _TO_EN)
        yield (("как сказать", "как будет"), _TO_EN, *statement)
        yield (("переведи",), *statement, ("на английский",))
    for statement in statements:
        yield statement
    yield (("что значит", "что означает", "как переводится"), _options("|слово|английское слово"),
           tuple(_REVERSE_WORDS))
    yield (("как переводится",), tuple(_REVERSE_WORDS), ("по-русски",))

    for dest, source in _MEASURES:
        yield (("сколько",), _options(dest), ("в",), _DIGITS, _options(source))

    yield (_options("с чего|когда|зачем"), _options("начать|начинать"))
    yield (("что",), _options("|мне"), _options("делать|сделать"), _options("сегодня|дальше"))
    yield (_options("почему|зачем"), ("это",), _options("важно|нужно"))
    yield (_options("расскажи|расскажи мне"), ("про",), _TOPIC)
    yield (_options("можешь привести|приведи|дай"), _options("|ещё один"), ("пример",))
    yield (_options("повтори|повтори пожалуйста"), _options("вопрос|пример|слово"))
    yield (_options("давай|давай поговорим|говори"), _options("по-русски|по-английски"))
    yield (("давай",), _options("дальше|сменим тему"))
    yield (("останови разговор",),)


@lru_cache(maxsize=1)
def vocabulary():
    groups = (_INTRO, _PARTICLE, ("пожалуйста",))
    words = {word for group in groups for choice in group for word in choice.split()}
    words.update(word for family in _families() for slot in family for choice in slot for word in choice.split())
    return tuple(sorted(words))


def _strip_punctuation(text):
    return re.findall(r"[а-яёa-z]+(?:-[а-яёa-z]+)*", text.casefold())


def acoustic_words(text):
    """Recover the decoder's spoken tokens from a transcript containing English glosses."""
    readings = {english:russian for russian, english in _REVERSE_WORDS.items()}
    return [readings.get(word, word) for word in _strip_punctuation(text)]


def display(words):
    """Format a decoded word path without changing its lexical content."""
    if isinstance(words, str):
        words = _strip_punctuation(words)
    words = list(words)
    if not words:
        return ""
    visible = [_NAMES.get(w, _REVERSE_WORDS.get(w, w)) for w in words]
    intro = next((phrase.split() for phrase in sorted(_INTRO, key=len, reverse=True)
                  if phrase and words[:len(phrase.split())] == phrase.split()), [])
    if intro and len(words) > len(intro):
        visible[len(intro)-1] += ","
    body = words[len(intro):]
    if body and body[0] in {"а", "ну"}:
        body = body[1:]
    if len(body) > 1 and body[-1] == "пожалуйста":
        visible[-2] += ","
    for i, word in enumerate(words):
        if word == "чтобы" and i:
            visible[i-1] += ","
    sentence = " ".join(visible)
    question = body and body[0] in {
        "а", "у", "в", "как", "какая", "какова", "какой", "что", "сколько", "с", "на",
        "когда", "зачем", "почему", "можешь",
    }
    return sentence[:1].upper() + sentence[1:] + ("?" if question else ".")


@lru_cache(maxsize=1)
def graph():
    """Return (arcs, final_states); arcs[0] is the start of the minimal word DFA."""
    nfa, epsilon = [], []

    def state():
        nfa.append(defaultdict(set))
        epsilon.append(set())
        return len(nfa) - 1

    def slot(start, choices, end):
        # An empty choice is an epsilon arc. Multiword choices still require
        # an acoustic observation for every word, including short prepositions.
        for phrase in choices:
            words = phrase.split()
            if not words:
                epsilon[start].add(end)
                continue
            source = start
            for word in words[:-1]:
                target = state()
                nfa[source][word].add(target)
                source = target
            nfa[source][words[-1]].add(end)

    begin, intro, after_intro, after_body, complete = (state() for _ in range(5))
    slot(begin, _INTRO, intro)
    slot(intro, _PARTICLE, after_intro)
    slot(after_body, ("", "пожалуйста"), complete)
    for family in _families():
        source = after_intro
        for i, choices in enumerate(family):
            target = after_body if i == len(family)-1 else state()
            slot(source, choices, target)
            source = target

    def closure(active):
        seen = set(active)
        stack = list(seen)
        while stack:
            for neighbour in epsilon[stack.pop()]:
                if neighbour not in seen:
                    seen.add(neighbour)
                    stack.append(neighbour)
        return frozenset(seen)

    first = closure({begin})
    counts = {first: 0}
    pending = deque([first])
    transitions = []
    accepting = set()
    while pending:
        current = pending.popleft()
        neighbours = defaultdict(set)
        for node in current:
            for word, targets in nfa[node].items():
                neighbours[word].update(targets)
        if complete in current:
            accepting.add(len(transitions))
        row = {}
        for word in sorted(neighbours):
            reached = closure(neighbours[word])
            if reached not in counts:
                counts[reached] = len(counts)
                pending.append(reached)
            row[word] = counts[reached]
        transitions.append(row)

    # The language is acyclic. Merge states whose entire remaining languages
    # coincide; this keeps a country slot shared across optional preambles.
    interned = {}
    minimized = []

    @lru_cache(maxsize=None)
    def minimize(node):
        key = node in accepting, tuple((word, minimize(other)) for word, other in transitions[node].items())
        if key not in interned:
            interned[key] = len(minimized)
            minimized.append(key)
        return interned[key]

    root = minimize(0)
    order = [root] + [n for n in range(len(minimized)) if n != root]
    renumber = {old: new for new, old in enumerate(order)}
    arcs = tuple({word: renumber[child] for word, child in minimized[n][1]} for n in order)
    finals = frozenset(i for i, n in enumerate(order) if minimized[n][0])
    return arcs, finals


def accepts(text):
    """Check a spoken-token sequence using the same transitions as the decoder."""
    words = _strip_punctuation(text) if isinstance(text, str) else text
    arcs, finals = graph()
    node = 0
    for word in words:
        node = arcs[node].get(word)
        if node is None:
            return False
    return node in finals
