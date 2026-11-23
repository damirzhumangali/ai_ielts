"""Three short A1 role plays. The current step also identifies the branch taken."""
import re
import unicodedata


def step(state, label, prompt, answers):
    return {"state": state, "label": label, "reviewPrompt": prompt,
            "placeholder": answers[0].split()[0] + "…", "example": answers[0],
            "recoveryExamples": list(answers)}


COURSES = {
    "shop": {"id": "shop", "title": "В магазине", "doneState": "shop_done",
             "description": "Узнай цену сумки или шляпы и реши, покупать ли вещь.",
             "steps": [
                 step("shop_price", "Спросить цену", "На витрине сумка и шляпа. Спроси цену одной из вещей.",
                      ("How much is this bag?", "How much is this hat?")),
                 step("shop_buy", "Принять решение", "Сумка стоит десять долларов. Скажи продавцу, что берёшь её, или вежливо откажись.",
                      ("I'll take it.", "No, thank you."))]},
    "directions": {"id": "directions", "title": "Спросить дорогу", "doneState": "directions_done",
                   "description": "Узнай, как пройти к вокзалу или банку, и проверь, правильно ли ты понял поворот.",
                   "stepVariants": {"directions_check_bank": {
                       "example": "Turn right.", "recoveryExamples": ["Turn right.", "Right at the station."]}},
                   "steps": [
                       step("directions_ask", "Узнать дорогу", "Ты ищешь вокзал или банк. Спроси прохожего, где находится нужное место.",
                            ("Where is the station?", "Where is the bank?")),
                       step("directions_check", "Уточнить поворот", "Прохожий сказал Turn left at the bank. Повтори по-английски, куда повернуть.",
                            ("Turn left.", "Left at the bank."))]},
    "hotel": {"id": "hotel", "title": "В гостинице", "doneState": "hotel_done",
              "description": "Заселись в гостиницу. Сообщи, есть ли бронь, представься и укажи число ночей.",
              "steps": [
                  step("hotel_checkin", "Попросить номер", "Ты у стойки гостиницы. Сообщи, что у тебя есть бронь, или попроси свободный номер.",
                       ("I have a reservation.", "I need a room.")),
                  step("hotel_name", "Назваться на стойке", "Администратор спросил, на какое имя оформить номер. Представься.",
                       ("My name is Alex.", "My name is Sam.")),
                  step("hotel_nights", "Назвать срок", "Администратор спрашивает, сколько ночей ты останешься. Попроси одну или две ночи.",
                       ("One night, please.", "Two nights, please."))]},
}

# A branch retains its spoken question when the learner asks to hear it again.
ALIASES = {"shop_buy_hat": "shop_buy", "directions_check_bank": "directions_check",
           "hotel_name_walkin": "hotel_name"}
QUESTIONS = {
    "shop_price": "Hello! Can I help you?",
    "shop_buy": "The bag is ten dollars. Would you like it?",
    "shop_buy_hat": "The hat is five dollars. Would you like it?",
    "directions_ask": "Hello! Where would you like to go?",
    "directions_check": "Turn left at the bank. Which way will you turn?",
    "directions_check_bank": "Turn right at the station. Which way will you turn?",
    "hotel_checkin": "Welcome! Do you have a reservation?",
    "hotel_name": "What name is the reservation under?",
    "hotel_name_walkin": "We have a room. What is your name?",
    "hotel_nights": "How many nights will you stay?",
}
HINTS = {
    "shop_price": "Спроси How much is this bag? Для шляпы замени bag на hat.",
    "shop_buy": "Чтобы купить, скажи I'll take it. Для вежливого отказа подойдёт No, thank you.",
    "directions_ask": "Начни с Where is the и добавь station для вокзала или bank для банка.",
    "directions_check": "Тебе сказали повернуть налево у банка. Повтори Turn left.",
    "directions_check_bank": "Тебе сказали повернуть направо у вокзала. Повтори Turn right.",
    "hotel_checkin": "Бронь — a reservation. Можно сказать I have a reservation или попросить номер фразой I need a room.",
    "hotel_name": "Начни с My name is и добавь своё имя.",
    "hotel_nights": "Для одной ночи скажи One night, для двух — Two nights.",
}
CLOSINGS = {
    "shop": {"buy": ("Here you are. Thank you!", "Ты узнал цену и купил вещь."),
             "decline": ("No problem. Have a nice day!", "Ты узнал цену и вежливо отказался от покупки.")},
    "directions": {"station": ("That's right. The station is on your left.", "Маршрут до вокзала уточнён — поворот налево у банка."),
                   "bank": ("That's right. The bank is on your right.", "Маршрут до банка уточнён — поворот направо у вокзала.")},
    "hotel": {"one": ("One night. Here is your key.", "Номер оформлен на одну ночь. Ты получил ключ."),
              "two": ("Two nights. Here is your key.", "Номер оформлен на две ночи. Ты получил ключ.")},
}
STEPS = {item["state"]: item for course in COURSES.values() for item in course["steps"]}
STATES = {*QUESTIONS, *(course["doneState"] for course in COURSES.values())}
CONTROLS = ["Could you repeat that?", "Goodbye!"]


def examples(state):
    if state.endswith("_done"):
        return []
    course = COURSES[state.split("_")[0]]
    step_info = course.get("stepVariants", {}).get(state, STEPS[ALIASES.get(state, state)])
    return [*step_info["recoveryExamples"], *CONTROLS]


def learner_lines(course):
    return list(dict.fromkeys(line for state in QUESTIONS if state.startswith(course + "_")
                              for line in examples(state)))


def teacher_lines(course):
    return [*(q for state, q in QUESTIONS.items() if state.startswith(course + "_")),
            *(text for text, _ in CLOSINGS[course].values()), "Goodbye!"]


def question(state, action, hint=None):
    return {"state": state, "action": action, "text": QUESTIONS[state],
            "hint": hint or HINTS.get(state) or HINTS[ALIASES[state]]}


def start(course):
    return question(COURSES[course]["steps"][0]["state"], "start")


def finish(course, choice):
    text, hint = CLOSINGS[course][choice]
    return {"state": COURSES[course]["doneState"], "action": "done", "text": text, "hint": hint}


def repair(state, hint, grammar):
    return {**question(state, "repair", hint), "grammarQuestion": grammar}


def turn(state, text, interpret_intro):
    course = state.split("_")[0]
    clean = unicodedata.normalize("NFKC", text).lower().replace("’", "'")
    words = " ".join(re.findall(r"[^\W_]+(?:[-'][^\W_]+)*", clean))
    if state.endswith("_done") or words in {"goodbye", "good bye", "bye", "bye bye", "see you"}:
        return {"state": COURSES[course]["doneState"], "text": "Goodbye!",
                "action": "exit", "hint": "Разговор окончен."}
    if words in {"repeat", "repeat please", "please repeat", "can you repeat", "could you repeat that",
                 "can you repeat that", "could you say that again", "say that again please", "pardon"}:
        return question(state, "repeat")
    words = words.removeprefix("excuse me ").removeprefix("please ").removesuffix(" please")
    current = ALIASES.get(state, state)

    if current == "shop_price":
        match = re.fullmatch(r"(?:how much (?:is|for) (?:this|the|that) (bag|hat)|"
                             r"how much does (?:this|the|that) (bag|hat) cost)", words)
        if match:
            item = match[1] or match[2]
            return question("shop_buy_hat" if item == "hat" else "shop_buy", "advance")
        missing_is = re.fullmatch(r"how much (?:this|the|that) (bag|hat)", words)
        if missing_is:
            return repair(state, f"После How much добавь is. Получится How much is this {missing_is[1]}?",
                          "Как спросить цену с How much is this?")
    elif current == "shop_buy":
        item = "hat" if state == "shop_buy_hat" else "bag"
        if words in {"yes", "yes thank you", "i'll take it", "i will take it", "i'll buy it",
                     "i would like it", "i want to buy it", f"i'll take the {item}"}:
            return finish(course, "buy")
        if words in {"no", "no thanks", "no thank you", "not today", "not today thanks", "it's too expensive",
                     "it is too expensive", "i won't take it", "i don't want it"}:
            return finish(course, "decline")
        if words in {"i will takes it", "i'll takes it"}:
            return repair(state, "После will используй take. Скажи I'll take it.", "Почему после will глагол без s?")
    elif current == "directions_ask":
        match = re.fullmatch(r"(?:(?:where is|where's|how (?:do|can) i get to) the (station|train station|bank)|"
                             r"(?:can|could) you tell me (?:how to get to the (station|bank)|where the (station|bank) is))", words)
        if match:
            target = next(value for value in match.groups() if value)
            return question("directions_check_bank" if target == "bank" else "directions_check", "advance")
        if re.fullmatch(r"where the (?:station|bank)", words):
            return repair(state, "После Where добавь is, затем the и название места.", "Как спросить дорогу с Where is?")
    elif current == "directions_check":
        match = re.fullmatch(r"(?:(?:(?:so )?i (?:will |should )?|(?:so )?i'll |do i |should i )?turn |go )?"
                             r"(left|right)(?: at the (bank|station))?", words)
        if match:
            bank = state == "directions_check_bank"
            direction, landmark = ("right", "station") if bank else ("left", "bank")
            if match[1] == direction and match[2] in {None, landmark}:
                return finish(course, "bank" if bank else "station")
            understood = "Ты уточнил маршрут, но назвал другой поворот или ориентир."
            return {**question(state, "wrong_step", understood + " " + HINTS[state]), "understood": understood}
    elif current == "hotel_checkin":
        if words in {"yes", "yes i do", "yes i have a reservation", "i have a reservation", "i've got a reservation",
                     "i have a booking", "i booked a room", "i have reserved a room", "i'd like to check in"}:
            return question("hotel_name", "advance")
        if words in {"no", "no i don't", "i need a room", "i would like a room", "i'd like a room",
                     "i don't have a reservation", "do you have a room", "do you have any rooms"}:
            return question("hotel_name_walkin", "advance")
        if words in {"i have reservation", "i have booking"}:
            return repair(state, "Перед reservation или booking добавь a. Скажи I have a reservation.",
                          "Как сказать, что у меня есть бронь?")
    elif current == "hotel_name":
        intent = interpret_intro(text)
        name = re.fullmatch(r"(?:the name is|the reservation is under|it is under|it's under|under) "
                            r"([^\W\d_]+(?:[-'][^\W\d_]+)*(?: [^\W\d_]+(?:[-'][^\W\d_]+)*){0,2})", words)
        if (intent == "name" or (intent == "short" and text.strip()[:1].isupper()) or
                (name and not {"a", "the", "not", "is", "from", "and", "you", "unknown"}.intersection(name[1].split()))):
            return question("hotel_nights", "advance")
        if intent == "fix_name" and re.fullmatch(r"my name [^\W\d_]+", words):
            return repair(state, "Между My name и именем добавь is.", "Почему в My name is Alex нужно is?")
    elif current == "hotel_nights":
        match = re.fullmatch(r"(?:(?:i(?:'m| am) staying|i(?:'ll| will) stay|i need|i(?:'d| would) like) )?(?:for )?"
                             r"(one night|a night|1 night|two nights|2 nights)", words)
        if match:
            return finish(course, "two" if match[1] in {"two nights", "2 nights"} else "one")
        if words in {"two night", "2 night", "one nights", "1 nights"}:
            return repair(state, "Одна ночь — one night. Для двух добавь s и скажи two nights.",
                          "Почему two nights, а не two night?")
    return question(state, "clarify")
