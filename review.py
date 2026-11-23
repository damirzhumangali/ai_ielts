"""Short review exercises graded against the same local dialogue as the lessons."""
import re
from functools import lru_cache

import dialog
import starter
from lessons import LESSONS, RETRY_HINTS, STEP_ALIAS


STEPS = {step["state"]: step for lesson in LESSONS.values() for step in lesson["steps"]}
PROMPTS = {
    "name": "Ты впервые встречаешь соседа. Представься по-английски целой фразой.",
    "city": "Расскажи новому знакомому целой фразой, откуда ты, где живёшь или где вырос.",
    "question": "Узнай у нового знакомого, как его зовут, откуда он или где живёт. Уточни в вопросе, что именно хочешь узнать.",
    "cafe_order": "Ты в кафе. Закажи себе кофе или чай по-английски.",
    "cafe_milk": "Ты заказал кофе. Бариста спрашивает, добавить ли молоко. Ответь ему по-английски.",
    "cafe_place": "Твой чай без молока почти готов. Скажи бариста, будешь пить его здесь или возьмёшь с собой.",
    **{key: step["reviewPrompt"] for key, step in STEPS.items() if "reviewPrompt" in step},
}
LISTENING_STATES = {"review_friend_city"}

# Follow-up cards change one fact in the situation, so remembering yesterday's
# example alone is insufficient. The microphone keeps its lesson vocabulary.
CAFE_CHALLENGES = {
    "cafe_order": (
        ("Подруга просит заказать ей чай. Обратись к бариста.", "Tea, please.", "tea"),
        ("В новом кафе закажи кофе для себя.", "Coffee, please.", "coffee")),
    "cafe_milk": (
        ("Ты хочешь кофе с молоком. Бариста спрашивает, добавить ли молоко. Ответь ему.", "Milk, please.", "yes"),
        ("Сегодня ты хочешь кофе без молока. Ответь бариста на его вопрос о молоке.", "No milk, please.", "no")),
    "cafe_place": (
        ("Вы с другом нашли свободный столик. Скажи бариста, что выпьете чай здесь.", "For here, please.", "here"),
        ("Тебе пора на поезд. Попроси упаковать напиток с собой.", "To go, please.", "to_go")),
}
FRIEND_ORIGIN = re.compile(r"^(?:(?:my friend|she|he)(?: is|'s| comes) from) (.+?)[.!?]*$")
SEED_ORDERS = {"cafe_order": {}, "cafe_milk": {"drink": "coffee"},
               "cafe_place": {"drink": "tea", "milk": "no"}}
SUCCESS = {
    "name": "Теперь собеседник знает, как тебя зовут.",
    "city": "Теперь собеседник знает, откуда ты или где живёшь.",
    "question": "Ты задал вопрос и дал собеседнику возможность рассказать о себе.",
    "coffee": "Бариста понял, что ты заказываешь кофе.",
    "tea": "Бариста понял, что ты заказываешь чай.",
    "yes": "Бариста добавит молоко.",
    "no": "Бариста приготовит напиток без молока.",
    "here": "Бариста понял, что ты будешь пить здесь.",
    "to_go": "Бариста приготовит напиток с собой.",
}

# The lesson also accepts a reciprocal “And you?”. Here there is no previous
# exchange, so the question itself must identify the topic.
QUESTION_PREFIX = re.compile(
    r"^(?:(?:and|so|hi|hello|please) )*(?:(?:(?:can|could|may|might) i (?:ask|know)|"
    r"(?:can|could|would|will) you (?:please )?(?:tell me|give me|share)|would you mind telling me|"
    r"tell me|i(?:'d| would) like to know) )?"
)
QUESTION_TOPIC = re.compile(
    r"(?:who are you|(?:what(?:'s| is) )?your (?:(?:first|full|last|preferred|given) )?(?:name|nickname)|"
    r"(?:what|how) (?:name )?(?:shall|should|do|can|may|would) (?:i|we|people|you like me to) (?:call|address) you|"
    r"what name (?:do you go by|should i call you by)|do you have a nickname|"
    r"(?:where|(?:in )?(?:what|which) (?:country|city|town|place)) (?:(?:do|did|are|were) )?you(?:'re)? "
    r"(?:(?:are|were|originally|currently|now|usually) )*(?:from|c[oa]me from|live|born|raised|gr[oe]w up)(?: in)?|"
    r"(?:(?:what(?:'s| is)|where is|the name of) )?your (?:hometown|home town|home)|"
    r"(?:are you (?:originally )?from|did you grow up|do you live in) .+)"
    r"(?: (?:please|now|originally|then|as a kid))*"
)


def _canonical(skill):
    if not isinstance(skill, str) or STEP_ALIAS.get(skill, skill) not in PROMPTS:
        raise ValueError("Неизвестное упражнение.")
    return STEP_ALIAS.get(skill, skill)


def _assess(skill, text):
    reply = dialog.turn(skill, text, SEED_ORDERS.get(skill))
    norm = dialog._normalized(text)
    if "reviewPrompt" in STEPS[skill]:
        if skill == "hotel_name" and " " not in norm:
            return False, False, "На стойке можно назвать только имя. Для упражнения представься целой фразой."
        if reply["action"] in ("advance", "done") and reply["state"] != skill:
            return True, True, "Собеседник понял твой ответ."
        if reply["action"] in ("wrong_step", "repair"):
            return False, True, reply["hint"]
    elif skill in SEED_ORDERS:
        # Every other required slot is seeded. Even a completed or revised
        # order only earns credit when the learner supplied this specific slot.
        selection = reply["order"].get(STEPS[skill]["slot"])
        if selection:
            return True, True, SUCCESS[selection]
    elif skill == "question":
        if reply["action"] == "answer" and QUESTION_TOPIC.fullmatch(QUESTION_PREFIX.sub("", norm)):
            return True, True, SUCCESS[skill]
    elif reply["action"] == "advance":
        # Unlike the dialogue the exercise explicitly asks for a full phrase.
        # A name or city alone cannot distinguish the skills, even with capitals.
        subject = r"\b(?:i|my|me|it's|the name is)\b" if skill == "name" else r"\b(?:i|my|we)\b"
        if len(norm.split()) > 1 and re.search(subject, norm) and not re.search(r"\bmy name is from\b", norm):
            return True, True, SUCCESS[skill]
    if reply["action"] == "repair":
        return False, True, reply["hint"]
    if reply.get("understood"):
        return False, True, reply["understood"] + " " + RETRY_HINTS[skill]
    return False, False, RETRY_HINTS[skill]


@lru_cache(maxsize=len(PROMPTS))
def _voice_lines(skill):
    lines = starter.candidate_lines(skill)
    return tuple(line for line in lines if line in starter.PRACTICE_ERRORS or _assess(skill, line)[0])


def _level(value):
    if type(value) is not int or value not in (0, 1, 2):
        raise ValueError("Неизвестный этап повторения.")
    return value


def exercise(skill, level=0):
    skill = _canonical(skill)
    step = STEPS[skill]
    level = _level(level)
    prompt, example, state = PROMPTS[skill], step["example"], skill
    if skill == "hotel_name":
        prompt = "Представься администратору гостиницы целой фразой."
    lines = _voice_lines(skill)
    if level and skill == "city":
        place = "Лондона" if level == 1 else "Алматы"
        prompt = f"Твой друг из {place}. Расскажи об этом новому знакомому по-английски."
        example = "My friend is from London." if level == 1 else "He is from Almaty."
        state = "review_friend_city"
        lines = starter.candidate_lines(state)
    elif level and skill in CAFE_CHALLENGES:
        prompt, example, _ = CAFE_CHALLENGES[skill][level - 1]
    return {"skill": skill, "level": level, "state": state, "title": step["label"], "prompt": prompt,
            "example": example, "recognizableLines": list(lines),
            "practiceErrors": [line for line in lines if line in starter.PRACTICE_ERRORS]}


def evaluate(skill, text, level=0):
    skill = _canonical(skill)
    level = _level(level)
    if not isinstance(text, str) or not text.strip() or len(text) > 400:
        raise ValueError("Введи ответ длиной от 1 до 400 символов.")
    example = STEPS[skill]["example"]
    if level and skill == "city":
        example = "My friend is from London." if level == 1 else "He is from Almaty."
        target = "london" if level == 1 else "almaty"
        norm = dialog._normalized(text)
        match = FRIEND_ORIGIN.fullmatch(norm)
        correct = bool(match and match[1] == target)
        graded = correct or bool(match or re.match(r"^(?:i(?: am|'m) from|(?:she|he|my friend) (?:am |are )?from)\b", norm))
        if correct:
            feedback = "Ты представил друга и назвал нужный город."
        elif match:
            feedback = "Ты верно построил фразу. Проверь, из какого города друг в задании."
        else:
            feedback = "Расскажи о друге. Начни с My friend is from и добавь его город."
    else:
        correct, graded, feedback = _assess(skill, text)
        if level and skill in CAFE_CHALLENGES:
            _, example, choice = CAFE_CHALLENGES[skill][level - 1]
            if correct and dialog.turn(skill, text, SEED_ORDERS[skill])["order"].get(STEPS[skill]["slot"]) != choice:
                correct, feedback = False, "Бариста понял твой выбор. Проверь, какой вариант нужен в этом задании."
    return {"skill": skill, "correct": correct, "graded": graded, "feedback": feedback,
            "example": example}
