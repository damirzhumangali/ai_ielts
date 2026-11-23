"""Lesson titles and the speaking prompts used by the browser."""
import travel_lessons

LESSONS = {
    "intro": {
        "id":"intro", "title":"Знакомство", "doneState":"done",
        "description":"Представься, расскажи, откуда ты, и задай встречный вопрос.",
        "steps":[
            {"state":"name", "label":"Назвать имя", "placeholder":"My name is…", "example":"My name is Alex.",
             "recoveryExamples":["My name is Alex.", "My name is Sam."]},
            {"state":"city", "label":"Назвать город", "placeholder":"I’m from…", "example":"I'm from London.",
             "recoveryExamples":["I'm from London.", "I'm from Almaty."]},
            {"state":"question", "label":"Задать вопрос", "placeholder":"Where are you…?", "example":"Where are you from?",
             "recoveryExamples":["Where are you from?", "What is your name?"]},
        ],
    },
    "cafe": {
        "id":"cafe", "title":"В кафе", "doneState":"cafe_done",
        "description":"Закажи кофе или чай, уточни, нужно ли молоко, и скажи, возьмёшь ли заказ с собой.",
        "steps":[
            {"state":"cafe_order", "slot":"drink", "label":"Выбрать напиток", "placeholder":"I would like…", "example":"I would like a coffee.",
             "recoveryExamples":["Coffee, please.", "Tea, please."]},
            {"state":"cafe_milk", "slot":"milk", "label":"Уточнить про молоко", "placeholder":"Milk or no milk?", "example":"No milk, please.",
             "recoveryExamples":["Yes, please.", "No, thanks."]},
            {"state":"cafe_place", "slot":"place", "label":"Здесь или с собой", "placeholder":"For here or to go?", "example":"To go, please.",
             "recoveryExamples":["For here, please.", "To go, please."]},
        ],
    },
}

LESSONS.update(travel_lessons.COURSES)
STEP_ALIAS = {"cafe_milk_last":"cafe_milk", **travel_lessons.ALIASES}
STATES = {s["state"] for lesson in LESSONS.values() for s in lesson["steps"]}
STATES.update(lesson["doneState"] for lesson in LESSONS.values())
STATES.update(STEP_ALIAS)
ORDER_VALUES = {"drink":{"coffee","tea"}, "milk":{"yes","no"}, "place":{"here","to_go"}}

RETRY_HINTS = {
    **travel_lessons.HINTS,
    "name": "My name is означает «меня зовут». Произнеси эти три слова и добавь своё имя.",
    "city": "I’m from означает «я из». Добавь после from свой город или страну, например Almaty.",
    "question": "Начни с Where, добавь are you и закончи словом from. Получится вопрос «Откуда ты?».",
    "cafe_order": "Сначала назови напиток, затем добавь please. Например, Tea, please означает «Чай, пожалуйста».",
    "cafe_milk": "Milk, please означает «с молоком». Чтобы попросить без молока, добавь no в начало.",
    "cafe_place": "For here означает «здесь», а to go — «с собой». Выбери один вариант и добавь please.",
}


def coach_reply(state, reply, attempts):
    """Carry a bounded retry count for the current question across turns."""
    if reply["state"] != state:
        attempts = 0
    elif reply["action"] in {"wrong_step", "clarify", "repair"}:
        attempts = min(2, attempts + 1)
        if attempts == 2:
            guidance = RETRY_HINTS.get(state) or RETRY_HINTS[STEP_ALIAS.get(state, state)]
            if reply["action"] == "clarify":
                reply["hint"] = guidance
            elif reply.get("understood"):
                reply["hint"] = reply["understood"] + " " + guidance
            else:
                reply["hint"] += " " + guidance
    elif reply["action"] not in {"repeat", "answer"}:
        attempts = 0
    return {**reply, "attempts": attempts}


def valid_order(value):
    return isinstance(value, dict) and all(
        key in ORDER_VALUES and isinstance(item, str) and item in ORDER_VALUES[key]
        for key, item in value.items()
    )
