"""Read a learner's explicit change to an unfinished café order."""
import re
import unicodedata


_OPTIONS = {
    "drink": {"coffee": ("coffee", "a coffee", "a cup of coffee"),
              "tea": ("tea", "a tea", "a cup of tea")},
    "milk": {"yes": ("milk", "with milk", "some milk", "add milk"),
             "no": ("no milk", "without milk", "hold the milk", "skip the milk")},
    "place": {"here": ("for here", "here", "to stay", "eat in"),
              "to_go": ("to go", "takeaway", "take away", "takeout", "take it away")},
}
_PHRASES = {phrase: (slot, value) for slot, options in _OPTIONS.items()
            for value, phrases in options.items() for phrase in phrases}
_ITEM = re.compile("(?:" + "|".join(sorted(_PHRASES, key=len, reverse=True)) + r")(?= |$)")
_CUE = re.compile(r"\b(?:actually|sorry|instead|rather than|on second thought|i mean|"
                  r"changed my mind|change|switch|make (?:it|that))\b")
_LEAD = re.compile(r"^(?:(?:actually|sorry|on second thought|i mean|i changed my mind) )*")
_REQUEST = re.compile(r"^(?:(?:(?:could|can|may) i )?(?:change (?:my order|it|that) to|switch to)|"
                      r"make (?:it|that)|i(?:'d| would) like|i(?:'ll| will) have|"
                      r"(?:could|can|may) i (?:have|get)) ")
_DENIAL = re.compile(r"\b(?:didn't|did not|never) (?:ask for|want|order|say)\b")
_RECEIPT = {"coffee": "кофе", "tea": "чай", "yes": "с молоком", "no": "без молока",
            "here": "здесь", "to_go": "с собой"}


def describe_order(order):
    return ", ".join(_RECEIPT[order[key]] for key in ("drink", "milk", "place") if key in order)


def _options(words):
    """Consume every word so an unrelated statement cannot alter an order."""
    values = {}
    while words:
        match = _ITEM.match(words)
        if not match:
            return {}
        key, value = _PHRASES[match[0]]
        if key in values and values[key] != value:
            return {}
        values[key] = value
        words = words[match.end():].strip()
        if words.startswith("and "):
            words = words[4:]
    return values


def _changes(words, prior):
    # The option after "instead of" denotes the old choice, not the new one.
    words = _LEAD.sub("", words)
    words = _REQUEST.sub("", words).removeprefix("please ")
    words = words.removesuffix(" please")
    before, *after = re.split(r"\b(?:instead of|rather than)\b", words)
    before = before.strip().removesuffix(" instead").removesuffix(" actually").removesuffix(" please")
    chosen = _options(before)
    if after:
        if len(after) != 1:
            return {}
        old = _PHRASES.get(after[0].strip())
        if not old or old[0] not in chosen or prior.get(old[0], old[1]) != old[1]:
            return {}
    return chosen


def respond(text, state, order, lines, hints):
    """Return the café turn for a revision or early detail, or defer to the intent model."""
    clean = unicodedata.normalize("NFKC", text).lower().replace("’", "'")
    words = " ".join(re.sub(r"[,;.!?]+", " ", clean).split())
    denial = _DENIAL.search(words)
    explicit = bool(_CUE.search(words))
    step = "cafe_milk" if state == "cafe_milk_last" else state
    # Leave the learner's first drink request to the regular classifier.
    initial = state == "cafe_order" and "drink" not in order
    if not denial and not explicit and not initial and state != "cafe_place":
        return None
    chosen = _changes(words, order)
    if not denial and initial and explicit and "drink" in chosen:
        return None
    if not denial and not explicit:
        early_detail = initial and chosen and "drink" not in chosen
        milk_edit = state == "cafe_place" and "milk" in order and set(chosen) == {"milk"}
        if not early_detail and not milk_edit:
            return None
    if (denial or not chosen or
            ("?" in clean and not re.match(r"^(?:could|can|may) i ", _LEAD.sub("", words)))):
        return {"state": state, "order": dict(order), "text": lines[step], "action": "clarify",
                "hint": "Уточни, какой вариант ты выбираешь. " + hints[step]}

    updated = {**order, **chosen}
    details = describe_order(updated)
    if "drink" not in updated:
        following = "cafe_order"
    elif "milk" not in updated:
        following = "cafe_milk_last" if "place" in updated else "cafe_milk"
    elif "place" not in updated:
        following = "cafe_place"
    else:
        return {"state": "cafe_done", "order": updated, "text": lines["cafe_done"],
                "action": "done", "hint": f"Твой заказ: {details}."}
    next_question = "cafe_milk" if following == "cafe_milk_last" else following
    changed = any(key in order and order[key] != value for key, value in chosen.items())
    note = f"Теперь в заказе {details}."
    if initial:
        notes = {"yes": "Добавлю молоко.", "no": "Приготовлю без молока.",
                 "to_go": "Заказ будет с собой.", "here": "Заказ будет здесь."}
        note = " ".join(notes[updated[key]] for key in ("milk", "place") if key in updated)
    return {"state": following, "order": updated, "text": lines[next_question],
            "action": "revise" if changed else "acknowledge",
            "hint": note + " " + hints[next_question]}
