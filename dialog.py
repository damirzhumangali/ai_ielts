"""Small offline A1 lesson and a supervised intent classifier trained locally."""
from __future__ import annotations

import argparse
import json
import os
import re
import tempfile
import unicodedata
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np

import cafe_revision
import travel_lessons
from lessons import LESSONS, coach_reply, valid_order

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "dialogs.json"
MODEL = ROOT / "models" / "dialog.npz"
QUESTIONS = {
    "name": "Hi! What's your name?",
    "city": "Nice to meet you. Where are you from?",
    "question": "Now ask me my name or where I'm from.",
}
EXAMPLES = {
    "name": "Представься, например: My name is Alex.",
    "city": "Скажи, откуда ты, например: I'm from Almaty.",
    "question": "Задай встречный вопрос, например: Where are you from?",
}
CLOSING = "Nice talking with you. Goodbye!"
REPLIES = {
    "ask_name": "My name is Sam.",
    "ask_city": "I'm from London.",
    "ask_back": "I'm Sam. I'm from London.",
}
REPAIRS = {
    "name": "Try saying: My name is Alex.",
    "city": "Try saying: I am from Almaty.",
}
REPAIR_HINTS = {
    "name": "После My name добавь is и подставь своё имя.",
    "city": "После I добавь am. Оставь в ответе свой город или страну.",
}


CAFE_DATA = ROOT / "data" / "cafe_dialogs.json"
CAFE_MODEL = ROOT / "models" / "cafe_dialog.npz"
CAFE_STATES = ("cafe_order", "cafe_milk", "cafe_milk_last", "cafe_place", "cafe_done")
CAFE_LEARNER_LINES = [
    "I would like a coffee.", "Tea, please.", "Milk, please.", "No milk, please.",
    "For here, please.", "To go, please.", "Could you repeat that?",
]
CAFE_PRACTICE_ERRORS = ["I am want a coffee."]
CAFE_LINES = {
    "cafe_order": "Hello! What would you like to drink?",
    "cafe_milk": "Would you like milk?",
    "cafe_place": "For here or to go?",
    "cafe_done": "Thank you. Your order will be ready soon.",
    "repair": "Try saying: I would like a coffee.",
    "menu": "You can order coffee or tea.",
    "bye": "No problem. Goodbye!",
}
CAFE_HINTS = {
    "cafe_order": "Закажи кофе или чай. Например: Tea, please.",
    "cafe_milk": "Скажи, добавить ли молоко. Например: No milk, please.",
    "cafe_place": "Выбери здесь или с собой. Например: To go, please.",
}


def cafe_examples(state):
    examples = {"cafe_order": CAFE_LEARNER_LINES[:2], "cafe_milk": CAFE_LEARNER_LINES[2:4],
                "cafe_milk_last": CAFE_LEARNER_LINES[2:4], "cafe_place": CAFE_LEARNER_LINES[4:6]}
    return [*examples[state], CAFE_LEARNER_LINES[-1]] if state in examples else []


def spoken_lines(lesson=None) -> list[str]:
    """All possible teacher lines in the lesson, including questions after interruptions."""
    if lesson == "cafe":
        return list(CAFE_LINES.values())
    if lesson in travel_lessons.COURSES:
        return travel_lessons.teacher_lines(lesson)
    if lesson not in (None, "intro"):
        raise ValueError("Неизвестный урок")
    lines = [*QUESTIONS.values(), *REPAIRS.values(), CLOSING]
    for answer in REPLIES.values():
        lines.extend(f"{answer} {next_line}" for next_line in [*QUESTIONS.values(), CLOSING])
    if lesson is None:
        lines.extend(CAFE_LINES.values())
        for course in travel_lessons.COURSES:
            lines.extend(travel_lessons.teacher_lines(course))
    return list(dict.fromkeys(lines))


def _reply(state, text, hint, action):
    return {"state": state, "text": text, "hint": hint, "action": action}


def start(lesson="intro") -> dict:
    if lesson in travel_lessons.COURSES:
        return travel_lessons.start(lesson)
    if lesson == "cafe":
        return {**_reply("cafe_order", CAFE_LINES["cafe_order"], CAFE_HINTS["cafe_order"], "start"), "order": {}}
    if lesson != "intro":
        raise ValueError("Неизвестный урок")
    return _reply("name", QUESTIONS["name"], EXAMPLES["name"], "start")


def _words(text: str) -> list[str]:
    text = unicodedata.normalize("NFKC", text).replace("’", "'")
    return re.findall(r"[^\W\d_]+(?:['-][^\W\d_]+)*", text, re.UNICODE)


def _features(text: str) -> set[str]:
    original = _words(text)
    tokens = [w.lower() for w in original]
    if not tokens:
        return set()
    keys = {"word:" + t for t in tokens}
    padded = ["^", *tokens, "$"]
    keys.update("pair:" + " ".join(pair) for pair in zip(padded, padded[1:]))
    keys.update("stem:" + t[:max(3, len(t) - 1)] for t in tokens if len(t) >= 4)
    keys.add("first:" + tokens[0])
    for i in range(min(3, len(tokens))):
        keys.add("prefix:" + " ".join(tokens[:i+1]))
    if len(tokens) <= 3 and all(t[0].isupper() for t in original):
        keys.add("shape:proper-noun")
    sentence = " ".join(tokens)
    content = re.sub(r"^(?:(?:well|hi|there|hello|hey) )+", "", sentence)
    raw_tail = original[-1]
    # Separate the variable name slot from the few ways of introducing oneself.
    # This lets examples with one name teach the same construction with another.
    introduction = re.fullmatch(r"(?:my (?:first |full )?name (?:is|was)|my name's|"
                                r"(?:please )?call me|.*?calls? me|i go by|it's|i am|i'm) (.+)", content)
    if introduction and len(introduction[1].split()) <= 2:
        keys.add("shape:intro-short-complete")
        if raw_tail[0].isupper():
            keys.add("shape:intro-to-name")
        if re.match(r"(?:my (?:first |full )?name (?:is|was)|my name's|.*calls? me|i go by)", content):
            keys.add("shape:explicit-introduction")
    if re.match(r"^(?:i am |i'm |i come |i |i was born |originally i'm )?(?:originally )?from .+", content):
        keys.add("shape:origin-complete")
    if re.search(r"\bfrom$", content) or content in {"my name is", "my name", "i am", "i'm"}:
        keys.add("shape:incomplete")
    if re.match(r"^my (?:friend|brother|sister|mother|father|teacher|cat|dog) ", content):
        keys.add("shape:third-person")
    if re.search(r"\b(?:i (?:usually )?go by|call(?:s)? me|my nickname is)\b", content):
        keys.add("meaning:my-name")
    if re.search(r"\b(?:from|born|raised|grew up|live[sd]?|hometown|home town)\b", content):
        if re.search(r"\b(?:i|i'm|my (?:home|hometown|family|country))\b", content):
            keys.add("meaning:my-place")
        elif re.search(r"\b(?:your|you're|you)\b", content):
            keys.add("meaning:your-place")
        elif not re.match(r"(?:originally )?from\b", content):
            keys.add("meaning:other-place")
    if re.search(r"\b(?:not|never|isn't|wasn't|don't|didn't)\b", content):
        keys.add("meaning:negative")
    if re.search(r"\b(?:name|nickname|call|address)\b", content):
        if re.search(r"\b(?:you|your)\b", content):
            keys.add("meaning:your-name")
        if re.search(r"\b(?:he|she|his|her|their)\b", content):
            keys.add("meaning:other-name")
    if re.search(r"\b(?:live|grew up|was born|live in|hometown is)$", content):
        keys.add("shape:incomplete")
    if re.fullmatch(r"(?:i am|i'm|i feel|it's) (?:very |so )?(?:busy|cold|excited|fine|glad|good|happy|"
                    r"hungry|ill|okay|pleased|raining|ready|sad|sick|sleepy|thirsty|tired|well)", content):
        keys.add("meaning:condition")
    if re.search(r"\b(?:repeat|again|slow\w*|one more time|once more|pardon|say that|"
                 r"hear|understand|catch|missed|what did you say)\b", content):
        keys.add("meaning:repeat")
    return keys


@lru_cache(maxsize=2)
def _load(path=MODEL):
    with np.load(path, allow_pickle=False) as model:
        return ({word: i for i, word in enumerate(model["vocab"].tolist())},
                model["labels"].tolist(), model["weights"], model["bias"],
                float(model["threshold"]))


def _encode(texts, vocab, features=_features):
    matrix = np.zeros((len(texts), len(vocab)), dtype=np.float32)
    for row, text in enumerate(texts):
        for feature in features(text):
            if feature in vocab:
                matrix[row, vocab[feature]] = 1
    return matrix


def _probabilities(x, weights, bias):
    logits = x @ weights + bias
    exponentials = np.exp(logits - logits.max(axis=1, keepdims=True))
    return exponentials / exponentials.sum(axis=1, keepdims=True)


def _rows(split):
    return [(sentence, label) for label, sentences in split.items() for sentence in sentences]


def _fit_intents(data, path, features):
    train_rows = _rows(data["train"])
    texts, targets = zip(*train_rows)
    labels = sorted(set(targets))
    vocab = sorted(set.union(*(features(t) for t in texts)))
    index = {w: i for i, w in enumerate(vocab)}
    x = _encode(texts, index, features)
    y = np.array([labels.index(t) for t in targets])
    onehot = np.eye(len(labels), dtype=np.float32)[y]

    # Multinomial logistic regression; Xavier-style initialization, full-batch descent.
    rng = np.random.default_rng(43)
    weights = rng.normal(0, 1 / np.sqrt(len(vocab)), (len(vocab), len(labels))).astype(np.float32)
    bias = np.zeros(len(labels), dtype=np.float32)
    for _ in range(720):
        delta = (_probabilities(x, weights, bias) - onehot) / len(y)
        weights -= 0.7 * (x.T @ delta + 0.0003 * weights)
        bias -= 0.7 * delta.sum(axis=0)

    valid_texts, valid_targets = zip(*_rows(data["validation"]))
    probs = _probabilities(_encode(valid_texts, index, features), weights, bias)
    best = (-1.0, 0.5)
    for cutoff in np.arange(0.32, 0.81, 0.02):
        predicted = [labels[int(np.argmax(p))] if max(p) >= cutoff else "other" for p in probs]
        score = np.mean([np.mean([a == b for a, b in zip(predicted, valid_targets) if b == label])
                         for label in labels])
        # On a tie, prefer asking for clarification.
        best = max(best, (score, cutoff))
    threshold = round(float(best[1]), 2)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as handle:
        temp = handle.name
    try:
        np.savez_compressed(temp, vocab=vocab, labels=labels, weights=weights, bias=bias,
                            threshold=threshold)
        os.replace(temp, path)
    finally:
        Path(temp).unlink(missing_ok=True)
    _load.cache_clear()
    print(f"Обучено на {len(y)} репликах. Признаков: {len(vocab)}, намерений: {len(labels)}.")
    print(f"Порог уверенности {threshold:.2f} подобран по отдельной проверочной выборке.")


def _intent(text: str, path=MODEL, features=_features) -> str:
    vocab, labels, weights, bias, threshold = _load(path)
    x = _encode([text], vocab, features)
    if not np.any(x):
        return "other"
    probabilities = _probabilities(x, weights, bias)[0]
    return labels[int(np.argmax(probabilities))] if max(probabilities) >= threshold else "other"


def _normalized(text):
    return " ".join(word.lower() for word in _words(text))


def _safe_repair(state, text):
    # Correction is allowed only when the exact learner error is present.
    prefix = r"(?:(?:well|hi|hello|hey) )?"
    core = {"name": r"my name (?!is\b|was\b|means\b|has\b|can\b|sounds\b|comes\b)([^ ]+(?: [^ ]+)?)",
            "city": r"i from .+"}
    if state == "name":
        words = _words(text)
        if not words or not words[-1][0].isupper():
            return False
    return bool(re.fullmatch(prefix + core[state], _normalized(text)))


def _gives_location(norm):
    if re.match(r"^(?:my|our) (?:family|relatives|parents|grandparents) (?:is|are|comes?|came|live[sd]?|was|were)\b", norm):
        return False
    relation = re.search(r"\b(?:from|live|grew up|was born|was raised)\b", norm)
    if not relation:
        return True  # Other learned constructions include "My hometown is …".
    detail = norm[relation.start():]
    if re.search(r"\b(?:nearby|downtown|abroad|overseas|here|there)\b", detail):
        return True
    # Check each place complement separately. "In a hospital" is vague, but
    # "in a hospital in Quito" contains a second complement that names a city.
    complements = re.split(r"\b(?:from|in|near|outside|around|along|beside|at|on|by)\s+", detail)[1:]
    for phrase in complements:
        phrase = re.split(r"\s+(?:with|where)\s+", phrase, maxsplit=1)[0]
        if re.search(r"\b(?:team|department|company|office|club|school|hospital|clinic|household|family|background|apartment)\b",
                     phrase):
            continue
        if re.search(r"\b(?:town|village|city|suburbs?|neighbou?rhood|region|country|states?|island|area|county|"
                     r"district|province|part|farm|port|settlement|countryside|coast|sea|mountains|valley)\b", phrase):
            return True
        if re.match(r"(?:a|an|my|our|his|her|their)\b", phrase):
            continue
        if re.match(r"(?:(?:the|early|late|last|next) )?(?:spring|summer|autumn|winter|monday|tuesday|wednesday|thursday|friday|saturday|sunday|"
                     r"january|february|march|april|may|june|july|august|september|october|november|december|"
                     r"morning|night|birthday|week|year|age|end)\b", phrase):
            continue
        if phrase.strip():
            return True  # A bare place name can be unfamiliar or typed in lowercase.
    return False


def _intro_intent(text):
    intent = _intent(text)
    norm = _normalized(text)
    if intent == "short" and norm in {"hi", "hey", "hello", "thanks", "fine", "here", "there", "sure"}:
        return "other"
    if intent in {"name", "city", "short"} and re.match(r"(?:am|is|are|was|were|do|does|did|who|when|where|what)\b", norm):
        return "other"
    if intent in {"name", "city"} and re.search(
            r"\b(?:i(?: am| was| do| did|'m)? (?:not|never|don't|didn't|wasn't)|"
            r"my (?:name|hometown) (?:is not|isn't))\b", norm):
        return "other"
    if intent in REPLIES:
        asks_about_self = re.search(r"\b(?:am i|was i|do i (?:live|come)|where i (?:live|come)|where i'm from|tell you my name)\b", norm)
        asks_about_others = re.search(r"\b(?:his|her|their|your [\w-]+'s) (?:first |last )?(?:name|hometown)\b|"
                                      r"\byour (?:friend|aunt|uncle|sister|brother|cousin|father|mother|parents?)\b", norm)
        if asks_about_self or asks_about_others:
            return "other"
    if intent == "city" and not _gives_location(norm):
        return "other"
    return intent


def turn(state: str, text: str, order=None, *, attempts=0) -> dict:
    return coach_reply(state, _interpret_turn(state, text, order), attempts)


def _interpret_turn(state: str, text: str, order=None) -> dict:
    if state in travel_lessons.STATES:
        return travel_lessons.turn(state, text.strip()[:400], _intro_intent)
    if state in CAFE_STATES:
        return _cafe_turn(state, text.strip()[:400], order)
    if state == "done":
        return _reply("done", CLOSING, "Урок завершён.", "done")
    if state not in QUESTIONS:
        raise ValueError("Неизвестный шаг урока")
    text = text.strip()[:400]
    if _normalized(text) in {"goodbye", "good bye", "bye", "bye bye", "see you", "see you later"}:
        return _reply("done", CLOSING, "Урок завершён.", "done")
    # Split an attached reciprocal question only when a substantive answer precedes it.
    reciprocal = re.search(r"(?<!\w)(?:(?:and )?(?:how|what) about|and) (?:you|yourself)\s*[?.!]*$", text, re.I)
    answer = text[:reciprocal.start()].strip() if reciprocal else ""
    statement = answer or text
    # Classify distinct clauses separately, so two matching introductions can
    # answer both questions and another person's birthplace can't fill a slot.
    clauses = re.split(r"(?:[,;.!]+(?:\s*(?:and|but)\b)?|\b(?:and|but)\b)\s*(?=(?:i|my|he|she|his|her|they|their)\b)",
                       statement, flags=re.I)
    intent = "ask_back" if reciprocal and not answer else _intro_intent(statement)
    if len(clauses) > 1:
        details = {_intro_intent(clause) for clause in clauses} & {"name", "city"}
        if details == {"name", "city"}:
            if state != "question":
                line = (REPLIES["ask_back"] + " " if answer else "") + QUESTIONS["question"]
                return _reply("question", line, EXAMPLES["question"], "advance")
            if answer:
                return _reply("done", REPLIES["ask_back"] + " " + CLOSING, "Урок завершён.", "answer")
        if len(details) == 1 and intent not in REPLIES and intent != "repeat":
            intent = details.pop()
    if intent == "repeat":
        return _reply(state, QUESTIONS[state], EXAMPLES[state], "repeat")
    if intent in REPLIES:
        following = CLOSING if state == "question" else QUESTIONS[state]
        new_state = "done" if state == "question" else state
        return _reply(new_state, f"{REPLIES[intent]} {following}",
                      "Урок завершён." if new_state == "done" else EXAMPLES[state], "answer")
    if state != "question" and intent == f"fix_{state}" and _safe_repair(state, statement):
        reply = _reply(state, REPAIRS[state], REPAIR_HINTS[state], "repair")
        reply["grammarQuestion"] = ("Почему в My name is Alex нужно is?" if state == "name"
                                    else "Как сказать, откуда я?")
        return reply
    if state in {"name", "city"} and intent in {state, "short"}:
        next_state = "city" if state == "name" else "question"
        reply = QUESTIONS[next_state]
        if answer:
            reply = REPLIES["ask_" + state] + " " + reply
        return _reply(next_state, reply, EXAMPLES[next_state], "advance")
    if intent in {"name", "city"}:
        if state == "question" and answer:
            return _reply("done", REPLIES["ask_" + intent] + " " + CLOSING, "Урок завершён.", "answer")
        understood = "Ты назвал своё имя." if intent == "name" else "Ты рассказал, откуда ты."
        reply = QUESTIONS[state]
        if answer:
            reply = REPLIES["ask_" + intent] + " " + reply
        return {**_reply(state, reply, understood + " " + EXAMPLES[state], "wrong_step"),
                "understood": understood}
    return _reply(state, QUESTIONS[state], "Уточни, пожалуйста. " + EXAMPLES[state], "clarify")


def _evaluate_intents(data, path, features):
    samples = _rows(data["test"])
    per_label = Counter()
    failures = []
    for text, desired in samples:
        label = _intent(text, path, features)
        per_label[desired] += label == desired
        if label != desired:
            failures.append((text, desired, label))
    for label, total in sorted(Counter(y for _, y in samples).items()):
        print(f"{label:10s} {per_label[label]}/{total}")
    print(f"Независимая тестовая выборка реплик: {len(samples)-len(failures)}/{len(samples)}")
    for sentence, expected, predicted in failures:
        print(f"  {sentence!r}: {expected} → {predicted}")


def _cafe_dataset():
    raw = json.loads(CAFE_DATA.read_text())
    result = {}
    families, sentences = set(), set()
    for split in ("train", "validation", "test"):
        grouped = {}
        for family in raw[split]:
            name = family["family"]
            normalized = {_normalized(line) for line in family["lines"]}
            if name in families or sentences & normalized or len(normalized) != len(family["lines"]):
                raise ValueError("Повтор семейства или реплики в корпусе кафе")
            families.add(name)
            sentences.update(normalized)
            grouped.setdefault(family["intent"], []).extend(family["lines"])
        result[split] = grouped
    return result


def _cafe_features(text):
    original = _words(text)
    words = [w.lower() for w in original]
    if not words:
        return set()
    keys = {"w:" + w for w in words}
    keys.update("p:" + a + " " + b for a, b in zip(words, words[1:]))
    sentence = " ".join(words)
    drink = bool(re.search(r"\b(coffee|tea)\b", sentence))
    milk = bool(re.search(r"\b(milk|black|dairy)\b", sentence))
    place = bool(re.search(r"\b(here|to go|take ?out|take ?away|take it away|with me|eat in)\b", sentence))
    for present, key in ((drink, "drink"), (milk, "milk"), (place, "place")):
        if present:
            keys.add("topic:" + key)
    if drink and milk:
        keys.add("combination:drink-milk")
    if drink and place:
        keys.add("combination:drink-place")
    if re.search(r"\b(please|thanks|thank you|could i|can i|may i|i would like|i'd like|i want|i'll have|make mine|make it)\b", sentence):
        keys.add("form:request")
    if re.fullmatch(r"(?:yes|yeah|no|nope)(?: (?:please|thanks|thank you))*", sentence):
        keys.add("form:yes-no")
    if re.search(r"\b(repeat|again|slower|slowly|more time|missed your question|didn't (?:hear|catch)|what did you say|pardon)\b", sentence):
        keys.add("form:request-repetition")
    if re.match(r"(?:do you|are |is |where |who |what time|how much|my (?:friend|sister|brother|uncle|dad))", sentence):
        keys.add("form:information")
    if re.search(r"\b(sandwich(?:es)?|juice|cakes?|milkshake|pizza|muffin|bill|bus|toilet)\b", sentence):
        keys.add("topic:other-product")
    if drink and re.search(r"\b(?:no|not|don't|can't|cannot|neither)\b.{0,14}\b(?:coffee|tea)\b", sentence):
        keys.add("form:declined-drink")
    return keys


# The classifier identifies the speech act. The menu parser preserves the concrete
# options and negation so that a noun mention alone never counts as an order.
CAFE_OFF_TOPIC = re.compile(
    r"^(?:please )?(?:she|he|they|come here|i (?:love|like) it here|it(?:'s| is) time to go)\b|"
    r"^i (?:really )?(?:like|love) (?:black |green |hot |iced )?(?:tea|coffee)\b|"
    r"\brecommend\b|\bto go (?:home|to|shopping|back)\b|"
    r"\b(?:milk|tea|coffee) (?:chocolate|cake|cookies?|machine)\b"
)


def _cafe_statement(text):
    # A question about a product, or a third person's habit, must not place an order.
    norm = _normalized(text)
    if CAFE_OFF_TOPIC.search(norm):
        return False
    if re.search(r"\b(?:ice cream|milkshake|sandwich(?:es)?|cakes?|pizza|latte|cappuccino|espresso|juice|"
                 r"oat milk|soy milk|almond milk|lactose free|decaf|allergic|allergies|allergy|intoleran(?:ce|t))\b", norm):
        return False
    if re.match(r"(?:what|where|why|how|who|when|which|will|would you|could you tell|do you|"
                r"can you tell|does|are|is|was|were|my (?:friend|brother|dog|wife|sister|father|dad)|"
                r"i (?:had|drank|spilled|spilt|bought|read|saw)|(?:my|this|that) (?:coffee|tea|milk))\b", norm):
        return False
    if re.search(r"\b(?:i like to|read about|tastes?|smells?|costs?|price|or|whether|not sure|don't know|do not know|don't mind|don't forget)\b", norm):
        return False
    return True


def cafe_slots(text, current):
    drink, milk, place = set(), set(), set()
    # Clauses distinguish "no milk, coffee please" and "no coffee, tea instead".
    spoken = re.sub(r"\b(?:instead of|rather than)\b", ", not ", text.lower().replace("’", "'"))
    for clause in re.split(r"[,;.!?]|\b(?:but|and)\b", spoken):
        words = _normalized(clause)
        if not words:
            continue
        if current in {"cafe_milk", "cafe_milk_last"} and re.fullmatch(r"(?:yes|yeah|no|nope)(?: (?:please|thanks|thank you))*", words):
            milk.add("yes" if words.split()[0] in {"yes", "yeah"} else "no")
        for match in re.finditer(r"\b(coffee|tea)\b", words):
            prefix = words[:match.start()]
            if not re.search(r"(?:\b(?:no|not|never|neither|nor|without|except|skip|anything but|don't|doesn't|can't|cannot|hate|avoid|allergic)\b)(?!.*\b(?:milk|dairy)\b)", prefix):
                drink.add(match[0])
        if re.search(r"\b(?:milk|dairy)\b", words):
            # Order language only: "I have a milk allergy" and "Milk costs too much"
            # are not requests to add milk. Negation must govern the milk itself.
            negative = re.search(r"\b(?:no|without|skip|omit|avoid|hold|leave out|"
                                 r"don't (?:want|add|use)|do not (?:want|add|use)|can't have|cannot have)"
                                 r" (?:any |the |added )?(?:milk|dairy)\b|\bleave the milk out\b", words)
            positive = re.search(r"\b(?:with|some|a little|a (?:drop|dash|splash) of|extra|add|put|like|want)"
                                 r" (?:a little |some )?milk\b|^milk(?: please)?$", words)
            if negative:
                milk.add("no")
            elif (positive and not re.search(r"\b(?:doesn't|does not|don't|do not) wants?\b", words)
                  and not re.search(r"\b(?:not|don't|never|no)\b.*\b(?:coffee|tea)\b", words)):
                milk.add("yes")
        if re.search(r"\bblack\b", words) and not re.search(r"\b(?:tea|no|not|don't|isn't|is not)\b", words):
            milk.add("no")
        neg_place = re.search(r"\b(?:not|never|don't want|do not want) (?:it )?(?:for here|here|to go|to take away)\b", words)
        if not neg_place:
            if re.search(r"\b(?:for here|drink (?:it )?here|stay(?:ing)? here|have it here|eat in|here$|^here please$)", words):
                place.add("here")
            if re.search(r"\b(?:to go|take ?out|take ?away|take it away|take it with me)\b", words):
                place.add("to_go")
    if current in {"cafe_milk", "cafe_milk_last"} and not milk:
        yn = re.fullmatch(r"(yes|yeah|no|nope)(?: (?:thanks|please|thank you))*", _normalized(text))
        if yn:
            milk.add("yes" if yn[1] in {"yes", "yeah"} else "no")
    return {key: next(iter(vals)) for key, vals in (("drink",drink),("milk",milk),("place",place)) if len(vals) == 1}


def _cafe_turn(state, text, order):
    if order is not None and not valid_order(order):
        raise ValueError("Неизвестные параметры заказа")
    choice = dict(order or {})
    step = "cafe_milk" if state == "cafe_milk_last" else state
    def response(next_state, line, hint, action):
        return {**_reply(next_state, CAFE_LINES[line], hint, action), "order": choice.copy()}
    if state == "cafe_done":
        return response(state, state, "Урок завершён.", "done")
    norm = _normalized(text)
    if norm in {"goodbye", "good bye", "bye", "bye bye", "cancel my order"}:
        return response("cafe_done", "bye", "Ты закончил разговор.", "done")
    if step == "cafe_order":
        order_error = re.fullmatch(r"(?:please )?(?:(?:i am|i'm) want|i would) (?:a |some )?(coffee|tea)(?: please)?", norm)
        if order_error:
            tea = order_error[1] == "tea"
            drink = "tea" if tea else "a coffee"
            hint = f"Для вежливого заказа соедини would и like. Попробуй I would like {drink}. С want можно сказать I want {drink}."
            result = response(state, "menu" if tea else "repair", hint, "repair")
            result["grammarQuestion"] = "Как вежливо заказать напиток с would like?"
            return result
    if step == "cafe_milk" and re.fullmatch(r"i (?:(?:doesn't|does not) wants?|(?:don't|do not) wants) (?:any )?milk(?: please)?", norm):
        result = response(state, step, "С I скажи don't want. Попробуй I don't want milk. Можно короче — No milk, please.", "repair")
        return {**result, "grammarQuestion": "В чём разница между do и does?"}
    if step == "cafe_place" and re.fullmatch(r"i want (?:take it to go|stay here)(?: please)?", norm):
        example = "I want to stay here." if "stay" in norm else "I want to take it to go."
        result = response(state, step, f"Перед следующим действием после want добавь to. Попробуй {example}", "repair")
        return {**result, "grammarQuestion": "Почему после want нужно to?"}
    intent = _intent(text, CAFE_MODEL, _cafe_features)
    if intent == "repeat":
        return response(state, step, CAFE_HINTS[step], "repeat")
    revision = cafe_revision.respond(text, state, choice, CAFE_LINES, CAFE_HINTS)
    if revision is not None:
        return revision
    slots = cafe_slots(text, state)
    if step == "cafe_order":
        expected = "drink"
    elif step == "cafe_milk":
        expected = "milk"
    else:
        expected = "place"
    if intent not in {"order", "milk", "place"} or expected not in slots or not _cafe_statement(text):
        line = "menu" if step == "cafe_order" else step
        return response(state, line, CAFE_HINTS[step], "clarify")
    choice.update(slots)
    if step == "cafe_order" and "milk" not in choice:
        following = "cafe_milk_last" if "place" in choice else "cafe_milk"
    elif step != "cafe_place" and state != "cafe_milk_last" and "place" not in choice:
        following = "cafe_place"
    else:
        receipt = cafe_revision.describe_order(choice)
        return response("cafe_done", "cafe_done", "Твой заказ: " + receipt + "." if receipt else "Заказ принят.", "done")
    line = "cafe_milk" if following == "cafe_milk_last" else following
    return response(following, line, CAFE_HINTS[line], "advance")


def train():
    for title, data, path, features in (
        ("Знакомство", json.loads(DATA.read_text()), MODEL, _features),
        ("Кафе", _cafe_dataset(), CAFE_MODEL, _cafe_features),
    ):
        print(title)
        _fit_intents(data, path, features)


def evaluate():
    for title, data, path, features in (
        ("Знакомство", json.loads(DATA.read_text()), MODEL, _features),
        ("Кафе", _cafe_dataset(), CAFE_MODEL, _cafe_features),
    ):
        print(title)
        _evaluate_intents(data, path, features)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("command", choices=["train", "eval", "chat"])
    cli.add_argument("--lesson", choices=list(LESSONS), default="intro")
    args = cli.parse_args()
    command = args.command
    if command == "train":
        train()
    elif command == "eval":
        evaluate()
    else:
        result = start(args.lesson)
        while True:
            print(f"Tutor: {result['text']}\n      {result['hint']}")
            if result["state"] == LESSONS[args.lesson]["doneState"]:
                break
            try:
                answer = input("You: ")
            except (KeyboardInterrupt, EOFError):
                break
            result = turn(result["state"], answer, result.get("order"), attempts=result.get("attempts", 0))


if __name__ == "__main__":
    main()
