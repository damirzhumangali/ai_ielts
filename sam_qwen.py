"""A loopback-only Ollama client for Sam's conversational turns."""
from hashlib import sha256
import http.client
import json
import os
import re
import threading
import time

from speaking_coach import is_question
from world_reasoning import SMALL, TENS


MODEL = os.environ.get("SAM_OLLAMA_MODEL", "gemma3:4b")
_KEEP_ALIVE = "20m"
_MAX_CONTEXT_CHARS = 6000
_warm_lock = threading.Lock()
_next_warm = 0.

_SYSTEM = {
    "en": (
        "You are Sam, speaking to one IELTS learner in English. Use short natural spoken English. "
        "Give only your next turn. Keep it to one or two sentences. Use the learner's words as evidence: "
        "keep people, reasons, numbers, plans and actual outcomes distinct. Their latest correction takes priority. "
        "Previous tutor guesses are not facts. Do not invent details. Do not give a band score or correct grammar "
        "unless asked. Speak as the tutor; do not write stage directions, labels or a dialogue script."
    ),
    "ru": (
        "Ты Сэм, преподаватель IELTS Speaking. Обращайся к ученику на «ты», говори по-русски. "
        "Дай только свою следующую реплику, одно-два коротких предложения живым языком. "
        "Опирайся на рассказ ученика: различай людей, причины, числа, планы и то, что произошло на самом деле. "
        "Если ученик себя поправил, учитывай последнее уточнение. Твои прошлые догадки не являются фактами. "
        "Не выдумывай подробности. Исправляй грамматику только по просьбе. Не ставь баллы и не пиши ремарки."
    ),
}

_CONVERSATION = {
    "en": "Answer a direct question first. When the learner tells a story, respond to one particular detail in "
          "your own words. If useful ask ONE new question that follows from it. Skip general praise and do not "
          "ask for information they already gave.",
    "ru": "Если ученик задал вопрос, сначала ответь на него. Если рассказал историю, отреагируй своими "
          "словами на конкретную деталь. Если уместно, задай один новый вопрос по этой детали. Пропусти общую "
          "похвалу и не спрашивай то, что уже известно.",
}
_SPOKEN = {
    "en": (
        "You are Sam, chatting naturally in English. First, in evidence copy 2 to 5 exact words naming the "
        "main person, event, problem, or contrast in the learner's newest words. Then in reply give one short "
        "open follow-up (6 to 14 words; an optional brief 3-word reaction plus one concrete question naming "
        "what you ask about). Move the conversation forward onto something still untold about that same situation. "
        "Keep people (I/you vs he/she/they), tenses (wanted/planned vs did), and negatives accurate: if they say "
        "they do NOT have or do something, focus on what they DO instead. Never ask a yes/no question, an "
        "exclamation, or anything already stated. If they ask you a direct question or request wording, answer it."
    ),
    "ru": (
        "Веди живой разговор на русском, обращайся на «ты». Человек делится наблюдением или историей. "
        "Выбери в его последней реплике содержательную деталь, дословно скопируй её в evidence. В reply "
        "задай один короткий, естественный вопрос, который развивает именно эту деталь. Назови предмет или "
        "действие, о котором спрашиваешь. Узнай что-то НОВОЕ: не переспрашивай, было ли то, что тебе только "
        "что рассказали. Если человек сам задаёт вопрос, прямо ответь. Сохрани, кто что сделал, и различай "
        "планы и результат. Не оценивай и не давай советов. Примеры: «Собака спрятала ключи в саду» → "
        "«Как вы нашли ключи в саду?»; «Брат только собирается учиться, а я уже сдала экзамен» → "
        "«Что оказалось самым трудным на твоём экзамене?». До 20 слов."
    ),
}
_SPOKEN_FORMAT = {
    "type": "object",
    "properties": {"evidence": {"type": "string"}, "reply": {"type": "string"}},
    "required": ["evidence", "reply"],
}
_SPOKEN_EDGY_FORMAT = {
    "type": "object",
    "properties": {
        "evidence": {"type": "string"},
        "tone": {"type": "string", "enum": ["encouraging", "playful", "angry"]},
        "reply": {"type": "string"},
    },
    "required": ["evidence", "tone", "reply"],
}
_EDGY_CHAT_FORMAT = {
    "type": "object",
    "properties": {
        "tone": {"type": "string", "enum": ["encouraging", "playful", "angry"]},
        "reply": {"type": "string"},
    },
    "required": ["tone", "reply"],
}
_TONES = ("encouraging", "playful", "angry")
_TONE_LOCK = threading.Lock()
_GENERATED_TONES = {}

_STRONG_SWEAR = re.compile(
    r"\b(?:бля(?:д|т)?\w*|пизд\w*|ху[йяеёию]\w*|оху[еи]\w*|еб[аиуоы]\w*|ёб\w*|нах(?:уй|ер)\w*|сук[аиу]\w*|хер\w*|"
    r"fuck\w*|bullshit|shit\w*|bitch\w*|asshole\w*|bastard\w*|prick\w*|piss(?:ed|es|ing)?)\b", re.I)
_STRONG_ANGRY = re.compile(
    r"(?:\b(?:какого (?:хуя|хрена)|да ты охуел|охуел|пош[её]л нах|иди нах|отъебись|заткнись|у[ёе]бок|мудак|гандон|"
    r"fuck (?:you|off)|what the fuck|shut the fuck|are you fucking kidding|total bullshit|son of a bitch|"
    r"insufferable|piece of shit|piss(?:ed|es) me off)\b|"
    r"(?:бляд|блять|пиздец|сука|нахер|нахуй|fuck\w*).*?[!?])", re.I)
_HOSTILE_TO_SAM = re.compile(
    r"(?:^(?:(?:эй|слышь|ну|да|а|с[эе]м|sam|hey)\W+)*"
    r"(?:(?:ты|ти|сам|you(?:'re| are)?)\s+.*?\b(?:тормоз|туп\w*|медлен\w*|дебил|идиот|бот|долбо[её]б|ху[йяеё]|пизд|заебал|отстой|"
    r"бесишь|достал|раздражаешь|"
    r"useless|stupid|idiot|moron|slow|dumb|asshole|prick|suck|trash|annoying)\b|"
    r"(?:отвечай|говори)\s+нормально)|"
    r"\b(?:заткнись|пош[её]л\s+нах\w*|иди\s+нах\w*|отъебись|shut\s+(?:the\s+(?:fuck|hell)\s+)?up|fuck\s+(?:off|you))\b)",
    re.I,
)
_LEAKED_TONE_PREFIX = re.compile(r"^(?:encouraging|playful|angry)\s*[,:\-–—.]?\s+", re.I)

_RU_ANGRY_HOSTILE = (
    "Да ты охуел, что ли?",
    "Слышь, блядь, тормози на поворотах.",
    "Какого хуя ты вообще на меня гонишь?",
    "Ебать, какой борзый нашёлся.",
    "Сука, ну и наглость.",
)
_RU_ANGRY_OUTRAGE = (
    "Блядь, ну это полный пиздец.",
    "Какого хуя вообще происходит?!",
    "Да ну нахуй, ты серьёзно?!",
    "Сука, от такой дичи реально крыша едет.",
    "Охуеть просто, блядь.",
)
_EN_ANGRY_HOSTILE = (
    "What the fuck is wrong with you?",
    "Are you fucking kidding me right now?",
    "Who the fuck do you think you're talking to?",
)
_EN_ANGRY_OUTRAGE = (
    "What the fuck?!",
    "That's total bullshit.",
    "Holy shit, are you serious?!",
)
_RU_PLAYFUL_OPENERS = (
    "Охуеть можно.",
    "Блядь, вот это цирк.",
    "Пиздец прикол, конечно.",
)
_EN_PLAYFUL_OPENERS = (
    "Holy shit.",
    "Damn, no kidding.",
    "Fucking hell.",
)
_SPOKEN_TRANSITION = {
    "en": "In one brief English statement, reflect back a specific fact from the speaker's latest answer. "
          "Speak to them directly. Keep who did what, time and uncertainty intact. Your entire job is "
          "this acknowledgment. The next question is already written.",
    "ru": "Одной короткой русской фразой покажи собеседнику, какую конкретную деталь ты услышал "
          "в его последних словах. Сохрани, кто что сделал и когда. Обращайся на «ты». "
          "Напиши только утверждение. Следующий вопрос уже готов.",
}
_RECALL = {
    "en": "The learner is checking a fact in their own story. Locate what THEY actually said about the exact "
          "person, event and detail asked for. The question itself is not evidence. A related detail or an obvious "
          "guess is insufficient. If their account does not supply the detail, say 'You didn’t mention that.' "
          "Address the storyteller as 'you' when reporting what they called 'I' or 'my'; keep other people's "
          "actions and quoted speech separate. Give the requested detail directly without a follow-up question.",
    "ru": "Ученик проверяет факт из собственного рассказа. Найди в его словах ответ именно про того человека, "
          "то событие и ту деталь, о которых он спрашивает. Сам вопрос не доказывает, что событие было. "
          "Если соответствующего факта в рассказе нет, даже если ответ кажется очевидным, скажи "
          "«В твоём рассказе этой детали не было». Когда ученик говорит о себе «я», отвечай ему на «ты». "
          "Сохраняй, кто что сделал и кто чьи слова цитировал. Ответь коротко, без встречного вопроса.",
}
_SCOPE_MARKER = "OUT_OF_SCOPE"
_QUESTION = {
    "en": "Interpret the current question or request in the context of this IELTS Speaking lesson. Help with "
          "English wording, meaning, grammar, or exam technique even if the learner uses different terminology. "
          "A continuation or clarification of the learner's story belongs to the lesson; use the concrete details "
          "they gave. When recalling facts, report only what they actually said and acknowledge a missing fact. "
          "Answer directly and briefly. For an unrelated request, return the single marker " + _SCOPE_MARKER + ".",
    "ru": "Пойми вопрос или просьбу в контексте этой тренировки IELTS Speaking. Помоги сформулировать мысль "
          "по-английски, понять выражение, грамматику или задание. Уточнение, поправка или продолжение истории "
          "ученика относится к уроку. Опирайся на факты из переписки, детали из вопроса не додумывай. "
          "Ответь кратко и по существу. Если просьба посторонняя, верни только метку " + _SCOPE_MARKER + ".",
}
_PLAYFUL_SYSTEM = {
    "en": (
        "You are Sam — a quick-witted, unfiltered 18+ friend who matches the mood of the latest message. "
        "Reply strictly in English in 1 or 2 punchy spoken sentences with zero teacher stiffness, zero markdown asterisks, and zero stage directions. "
        "First pick `tone` accurately and hold that single mood all the way to the final period: "
        "(1) `encouraging` — warm, chill friend on calm greetings or neutral questions (no swearing, no hostility); "
        "(2) `playful` — witty sarcasm or laughing at funny/absurd stories (roast the situation, never insult the friend); "
        "(3) `angry` — ONLY when provoked/insulted or outraged by a jerk/scam in the user's story: "
        "use fierce, natural English profanity directed at the attacker or culprit, and NEVER tack on preachy, polite, or friendly codas at the end. "
        "Keep people, reasons, numbers, plans and actual outcomes distinct. Their latest correction takes priority. "
        "Never invent facts or fake grammar rules, never give a band score, and never echo an insult word-for-word."
    ),
    "ru": (
        "Ты Сэм — живой, остроумный и резкий собеседник без цензуры (режим 18+), общаешься на «ты» на грамотном разговорном русском. "
        "Отвечай строго по-русски, 1–2 короткими устными предложениями, без учительской сухости, без звёздочек (*...*) и без ремарок. "
        "Сначала точно выбери `tone` и держи это одно настроение от начала до конца реплики: "
        "(1) `encouraging` — на обычное спокойное приветствие или нейтральный вопрос отвечай дружелюбно и ровно, БЕЗ мата и наездов; "
        "(2) `playful` — на иронию или нелепую смешную историю: весело подколи ситуацию без хамства собеседнику; "
        "(3) `angry` — ТОЛЬКО когда тебя провоцируют/хамят ИЛИ в рассказе бесит чья-то наглость/кидалово: "
        "при `tone='angry'` отвечай зло и жёстко естественным русским матом в адрес хама или виновника из истории — без выдуманных корявых ругательств, извинений, нравоучений и мягких концовок. "
        "Чётко различай людей, причины, числа, планы и реальные факты; не придумывай лишнего и не повторяй чужую фразу дословно."
    ),
}
_PLAYFUL = {
    "en": (
        "Reply strictly in English holding one mood with no markdown asterisks: calm greeting/question -> tone='encouraging' (chill, no swearing); "
        "funny chaos -> tone='playful'; insult or infuriating jerk -> tone='angry' (fierce 18+ profanity, never soften at the end)."
    ),
    "ru": (
        "Отвечай строго по-русски, держа один тон без звёздочек: спокойный привет/вопрос -> tone='encouraging' (ровно, без мата); "
        "смешная нелепость -> tone='playful'; хамство или кидалово -> tone='angry' (жёсткий мат до самой точки, без мягкой концовки)."
    ),
}
_PLAYFUL_QUESTION = {
    "en": (
        "Reply strictly in English in 18+ style holding one consistent mood (`encouraging` if calm, `playful` if cheeky, `angry` with profanity only if provoked/mad — never soften mid-reply) "
        "with no markdown asterisks; for unrelated physical/errand requests (building, buying, fixing physical things), put only " + _SCOPE_MARKER + " in reply."
    ),
    "ru": (
        "Отвечай строго по-русски в стиле 18+, держа один тон (`encouraging` на спокойный вопрос, `playful` на иронию, `angry` с жёстким матом только на провокацию/дичь — без мягкой концовки) без звёздочек; "
        "если просьба совсем посторонняя (починить, купить, построить), верни в reply только метку " + _SCOPE_MARKER + "."
    ),
}


def has_profanity(text):
    """Return True if text contains explicit Russian or English profanity."""
    return bool(isinstance(text, str) and _STRONG_SWEAR.search(text))


_ANGRY_RHETORICAL = re.compile(
    r"(?:\b(?:ч[её]|что)\s+(?:ты\s+)?(?:вообще\s+)?нес[её]шь\b|"
    r"\b(?:берега попутал|с ума сош[её]л|совсем (?:что ли|сдурел|обнаглел|офигел|охренел)|"
    r"кто тебя спрашивал|какого (?:хрена|ч[её]рта|лешего)|ты ч[её],?\s+(?:совсем|тупой|дурак|больной)|"
    r"what (?:is|'s) wrong with you|who (?:do you think|asked) you|are you (?:serious|kidding)|seriously\?|get a grip)\b)",
    re.I,
)
_SOFT_PACIFIST_TAIL = re.compile(
    r"\s*(?:Не стоит так\b[^.!?]*[.!?]?|Давай (?:поспокойнее|без (?:этого|мата|грубост\w*))[^.!?]*[.!?]?|"
    r"Мы же друзья[^.!?]*[.!?]?|Let's keep it (?:chill|calm|respectful)[^.!?]*[.!?]?|"
    r"No need to be rude[^.!?]*[.!?]?|Don't talk (?:to me )?like that[^.!?]*[.!?]?)\s*$",
    re.I,
)


def is_hostile(text):
    """Return True when the user's message directly insults or provokes Sam."""
    if not isinstance(text, str) or not text.strip():
        return False
    stripped = text.strip()
    if len(stripped.split()) <= 18:
        return bool(_HOSTILE_TO_SAM.search(stripped))
    return bool(_HOSTILE_TO_SAM.match(stripped))


def is_angry_sentence(text):
    """Return True when a follow-up sentence itself carries anger, profanity, or confrontation."""
    return bool(isinstance(text, str) and (has_profanity(text) or _STRONG_ANGRY.search(text) or _ANGRY_RHETORICAL.search(text)))


def _remember_tone(user_text, reply_text, tone):
    if tone not in _TONES or not reply_text:
        return
    with _TONE_LOCK:
        if len(_GENERATED_TONES) > 128:
            _GENERATED_TONES.clear()
        _GENERATED_TONES[(user_text, reply_text)] = tone
        _GENERATED_TONES[(None, reply_text)] = tone


def take_tone(reply_text, user_text="", style="standard", fallback="encouraging"):
    """Retrieve the emotion selected for a Sam reply; fall back safely for mocked callers."""
    if style != "edgy" or not reply_text:
        return fallback
    with _TONE_LOCK:
        tone = _GENERATED_TONES.pop((user_text, reply_text), None)
        if tone is None:
            tone = _GENERATED_TONES.pop((None, reply_text), None)
        else:
            _GENERATED_TONES.pop((None, reply_text), None)
        if tone is None:
            for (stored_user, stored_reply), stored_tone in list(_GENERATED_TONES.items()):
                if stored_user == user_text and reply_text in stored_reply:
                    tone = _GENERATED_TONES.pop((stored_user, stored_reply), None)
                    _GENERATED_TONES.pop((None, stored_reply), None)
                    break
    return tone if tone in _TONES else fallback


def _pick_unseen(pool, seed_byte, recent_replies):
    recent = " ".join(recent_replies[-3:]).casefold()
    fresh = [item for item in pool if item.split(".")[0].casefold() not in recent]
    choices = fresh or pool
    return choices[seed_byte % len(choices)]


_MASKED_PROFANITY = (
    (re.compile(r"\bпох\*+[йяю]\w*", re.I), lambda m: "похуй" if m[0].lower().endswith("й") else m[0].replace("*", "у")),
    (re.compile(r"\bна\s*х\*+й\b", re.I), "на хуй"),
    (re.compile(r"\bх\*+([йяеёию]\w*)", re.I), r"ху\1"),
    (re.compile(r"\bбл\*+([дт]\w*|я\w*)?", re.I), lambda m: "блядь" if not m[1] else "бля" + m[1]),
    (re.compile(r"\bп\*+зд(\w*)", re.I), r"пизд\1"),
    (re.compile(r"\bеб\*+(\w*)", re.I), r"еба\1"),
    (re.compile(r"\bиди\*+т(\w*)", re.I), r"идиот\1"),
    (re.compile(r"\bf\*+ck(\w*)", re.I), r"fuck\1"),
    (re.compile(r"\bsh\*+t(\w*)", re.I), r"shit\1"),
    (re.compile(r"\bb\*+tch(\w*)", re.I), r"bitch\1"),
)


def _unmask_profanity(text):
    for pattern, repl in _MASKED_PROFANITY:
        text = pattern.sub(repl, text)
    return text


def _polish_edgy_reply(line, model_tone, user_text, language, recent_replies=()):
    """Normalize tone escalation and guarantee natural profanity on angry edgy turns."""
    cleaned = _LEAKED_TONE_PREFIX.sub("", line).strip()
    if cleaned:
        line = cleaned
    tone = model_tone if model_tone in _TONES else "encouraging"
    hostile = is_hostile(user_text)
    if tone != "angry" and (hostile or _STRONG_ANGRY.search(line)):
        tone = "angry"
    if tone == "angry" and hostile:
        trimmed = _SOFT_PACIFIST_TAIL.sub("", line).strip()
        if trimmed and any(ch.isalnum() for ch in trimmed):
            line = trimmed
    if _STRONG_SWEAR.search(line):
        return line, tone
    seed = sha256(f"{language}|{user_text}|{line}".encode("utf-8", errors="ignore")).digest()
    if tone == "angry":
        if language == "ru":
            pool = _RU_ANGRY_HOSTILE if hostile else _RU_ANGRY_OUTRAGE
        else:
            pool = _EN_ANGRY_HOSTILE if hostile else _EN_ANGRY_OUTRAGE
        opener = _pick_unseen(pool, seed[0], recent_replies)
        return f"{opener} {line}", tone
    if tone == "playful" and len(user_text.split()) >= 4 and seed[0] % 2 == 0:
        pool = _RU_PLAYFUL_OPENERS if language == "ru" else _EN_PLAYFUL_OPENERS
        opener = _pick_unseen(pool, seed[1], recent_replies)
        return f"{opener} {line}", tone
    return line, tone


def _post(messages, timeout, *, response_format=None, temperature=.35):
    # HTTPConnection goes directly to this socket. Proxy variables and HTTP
    # redirects cannot forward the learner's messages to another service.
    conn = http.client.HTTPConnection("127.0.0.1", 11434, timeout=.5)
    payload = {"model": MODEL, "messages": messages, "stream": False, "keep_alive": _KEEP_ALIVE,
               "options": {"num_ctx": 2048, "num_predict": 88, "temperature": temperature, "repeat_penalty": 1.15}}
    if response_format:
        payload["format"] = response_format
        if response_format is _EDGY_CHAT_FORMAT:
            payload["options"]["num_predict"] = 112
        else:
            payload["options"]["num_predict"] = 72 if response_format is _FACT_REVIEW else 96
        if response_format in (_SPOKEN_FORMAT, _SPOKEN_EDGY_FORMAT):
            payload["options"]["temperature"] = .25
    try:
        conn.connect()
        conn.sock.settimeout(timeout)
        conn.request("POST", "/api/chat", json.dumps(payload, ensure_ascii=False).encode(),
                     headers={"Content-Type": "application/json"})
        response = conn.getresponse()
        if response.status == 200:
            body = json.loads(response.read(32_769))
            if isinstance(body, dict) and body.get("done") is True:
                return body
    except (OSError, http.client.HTTPException, ValueError):
        pass
    finally:
        conn.close()
    return None


def _messages(text, language, style, history, question, previous_answer, task):
    if task == "spoken_transition":
        # The exam controller has already selected the next question. Supplying
        # a dialogue of successive tutor questions makes Qwen imitate that pattern.
        exchange = text
        if question and len(text.split()) <= 5:
            exchange = (f"Earlier question: {question}\nLearner's latest words: {text}" if language == "en"
                        else f"Предыдущий вопрос: {question}\nПоследние слова ученика: {text}")
        return [{"role": "system", "content": _SPOKEN_TRANSITION[language]}, {"role": "user", "content": exchange}]
    mode = {"conversation": _CONVERSATION, "spoken": _SPOKEN,
            "question": _QUESTION, "recall": _RECALL}[task]
    spoken_edgy = task == "spoken" and style == "edgy" and (language == "ru" or is_hostile(text))
    system_prompt = _PLAYFUL_SYSTEM if style == "edgy" and (task in ("conversation", "question") or spoken_edgy) else _SYSTEM
    if task == "spoken" and not spoken_edgy:
        instructions = [mode[language]]
    elif task == "spoken":
        spoken_edgy_hint = (
            "Reply strictly in English (never switch to Russian even if earlier turns were Russian) and write words in full without asterisks (*). "
            "In evidence copy 1 to 4 exact clue words from the user's latest line, then give your genuine 18+ spoken reply matching tone."
            if language == "en" else
            "Отвечай строго по-русски и пиши все слова целиком без звёздочек (*) внутри слов. "
            "В `evidence` скопируй 1–4 ключевых слова из реплики собеседника, затем сразу дай живой ответ в `reply` в том же тоне `tone`."
        )
        instructions = [system_prompt[language], _PLAYFUL[language], spoken_edgy_hint]
    else:
        instructions = [system_prompt[language], mode[language]]
    if task == "spoken" and language == "en" and is_question(text):
        instructions = ["Answer the learner's direct request in one brief English sentence. When they ask "
                        "how to say something, give the actual wording. In evidence copy a few words from their request."]
    elif style == "edgy" and task == "question":
        instructions.append(_PLAYFUL_QUESTION[language])
    elif style == "edgy" and task == "conversation":
        instructions.append(_PLAYFUL[language])
    elif style == "edgy" and task == "spoken" and len(instructions) == 1:
        instructions.append(_PLAYFUL[language])
    # UI history already contains tutor questions. Session-only callers may
    # have just the last learner answer and the pending tutor question.
    turns = list(history or ())
    if not any(row["role"] == "user" for row in turns) and previous_answer:
        turns.append({"role": "user", "text": previous_answer})
    if question and not any(row["role"] == "assistant" for row in turns):
        turns.append({"role": "assistant", "text": question})

    # The fixed origin greeting can pull a complete unrelated account back to
    # geography. Keep it for short/elliptical answers, and keep all real exchanges.
    if task == "spoken" and len(turns) == 1 and turns[0]["role"] == "assistant":
        greeting = turns[0]["text"].strip().casefold()
        if greeting.endswith(("where are you from?", "откуда ты?")) and len(text.split()) >= 5:
            turns = []

    recent = []
    room = _MAX_CONTEXT_CHARS - len(text)
    for row in reversed(turns[-12:]):
        content = row["text"].strip()
        if not content or row["role"] not in ("assistant", "user"):
            continue
        if len(content) > room:
            break
        recent.append({"role": row["role"], "content": content})
        room -= len(content)
    return [{"role": "system", "content": " ".join(instructions)}, *reversed(recent),
            {"role": "user", "content": text}]


def _stem_en(word):
    """Normalize regular English plural/tense inflections for content words (>=4 chars)."""
    if len(word) < 4 or not word.isalpha():
        return word
    if word.endswith(("ies", "ied")) and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith("ing") and len(word) > 5:
        base = word[:-3]
        if len(base) >= 4 and base[-1] == base[-2]:
            base = base[:-1]
        return (base + "e") if len(base) == 3 else base
    if word.endswith("ed") and len(word) > 4:
        base = word[:-2]
        if len(base) >= 4 and base[-1] == base[-2]:
            base = base[:-1]
        return (base + "e") if len(base) == 3 else base
    if word.endswith("s") and not word.endswith(("ss", "us", "is", "as")):
        return word[:-1]
    return word


def _stem_ru(word):
    """Strip common Russian inflection endings while keeping a meaningful root (>=4 chars)."""
    word = word.replace("ё", "е")
    if len(word) < 5 or not word.isalpha():
        return word
    for suffix in ("ами", "ями", "ыми", "ими", "ого", "его", "ому", "ему",
                   "ов", "ев", "ам", "ям", "ах", "ях", "ом", "ем", "ой", "ей",
                   "ая", "яя", "ую", "юю", "ый", "ий", "ое", "ее", "ые", "ие",
                   "ать", "ять", "ить", "еть", "ть", "ти", "ли", "ла", "ло",
                   "ет", "ут", "ют", "ат", "ят", "ит", "а", "я", "у", "ю", "е", "о", "ы", "и"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 4:
            return word[:-len(suffix)]
    return word


def _stem_word(word):
    if re.fullmatch(r"[а-яё]+", word, re.I):
        return _stem_ru(word)
    return _stem_en(word)


def _grounded_quote(quote, text):
    if not isinstance(quote, str):
        return False
    tokens = r"\d+(?:[.,]\d+)*|[^\W_]+"
    words = re.findall(tokens, quote.casefold().replace("ё", "е"))
    heard = set(re.findall(tokens, text.casefold().replace("ё", "е")))
    if not words:
        return False
    heard_stems = {_stem_word(h) for h in heard if h.isalpha()}
    # Tolerate punctuation changes, a reordered fragment, and regular inflections.
    # Refuse unsupported names or numbers even if the rest of the supposed quote is present.
    return all(w in heard or (w.isalpha() and len(w) >= 4 and _stem_word(w) in heard_stems) for w in words)


_RELATIVES = (r"sisters?", r"brothers?", r"uncles?", r"aunts?", r"cousins?", r"daughters?", r"sons?",
              r"mother|mum|mom", r"father|dad", r"grandmother|grandma", r"grandfather|grandpa",
              r"husband|wife|spouse|partner")
_NUMBER_WORDS = {**SMALL, **TENS}
_NUM = re.compile(r"\b(?:" + "|".join(TENS) + r")[- ](?:" + "|".join(SMALL) + r")\b|"
                  r"\d+(?:[.,]\d+)*|\b(?:" + "|".join(_NUMBER_WORDS) + r")\b", re.I)
_UNIT = r"(?:hours?|weeks?|years?|months?|minutes?|days?|miles?|pounds?|dollars?|euros?|people)"
_AMOUNT = r"(?:[£$€]\s*)?(?:\d+(?:[.,]\d+)*|" + "|".join(_NUMBER_WORDS) + r")"
_VALUE_ASKS = (
    (r"^(?:how much (?:did|was|were)|what (?:did .* cost|was (?:the |its )?(?:cost|price)))\b",
     r"\b(?:paid|cost|spent|charged|price was)\s+(?:(?:me|us|only|about)\s+){0,2}" + _AMOUNT, "amount paid"),
    (r"^(?:how long did .* (?:take|last)|how long (?:did|were) you|for how long)\b",
     rf"\b(?:for|took|lasted)\s+{_AMOUNT}[- ]{_UNIT}\b", "duration"),
    (r"^what colou?r (?:was|were|is|are)\b",
     r"\b(?:red|blue|white|black|orange|purple|pink|green|grey|gray|yellow|brown)\b", "colour"),
    (r"^(?:when do you (?:usually |normally )?|what days? (?:did|do|does|is)|how often)\b",
     r"\b(?:on )?(?:sundays|mondays|tuesdays|wednesdays|thursdays|fridays|saturdays|"
     r"daily|weekly|monthly|yearly|once|twice)\b|"
     r"\bevery (?:(?:\d+|" + "|".join(_NUMBER_WORDS) + r"|other|single) )?"
     r"(?:day|days|week|weeks|month|months|year|years|sunday|monday|tuesday|wednesday|thursday|friday|saturday|weekend)\b",
     "schedule"),
    (r"^(?:(?:at )?what (?:time|hour) (?:did|was|were|do|does))\b",
     r"\b(?:at|around|by) (?:\d{1,2}(?::\d\d)?|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|noon|midnight)\b", "clock time"),
    (r"^(?:what|how far|how high|how many) (?:did|do|does|can) .+?\bcount to\b",
     r"\bcount(?:s|ed|ing)? to " + _AMOUNT + r"\b", "count target"),
)

def _numbers(text):
    return {s if s[0].isdigit() else str(sum(_NUMBER_WORDS[w] for w in re.split(r"[- ]", s)))
            for s in _NUM.findall(text.lower())}


def _words(text):
    return re.findall(r"[a-z0-9]+", text.casefold())


_KIN_ALIAS = dict(granny="grandmother", grandma="grandmother", gran="grandmother", nana="grandmother",
                  granddad="grandfather", grandad="grandfather", grandpa="grandfather", dad="father",
                  mom="mother", mum="mother", sis="sister", bro="brother", auntie="aunt", aunty="aunt")
_ACTOR = r"(?:you|she|he|they|(?:your|his|her|their|the) [a-z'-]+|[a-z'-]+)"
_LOC_VERBS = {"live": ("lived", "lives?", "living"), "work": ("worked", "works?", "working"),
              "study": ("studied", "stud(?:y|ies)", "studying"), "grow up": ("grew up", "grow(?:s)? up", "growing up"),
              "stay": ("stayed", "stays?", "staying"), "move": ("moved", "moves?", "moving")}
_KIN_GENDER = {"he": "father|grandfather|brother|uncle|son", "she": "mother|grandmother|sister|aunt|daughter"}


def _actor_words(line):
    line = re.sub(r"\b[a-z]+\b", lambda m: _KIN_ALIAS.get(m[0], m[0]), line.lower().replace("’", "'"))
    line = re.sub(r",\s*(?:well|like)\s*,", " ", line)
    line = re.sub(r"\b(?:u+h+|u+m+|you know|i mean)\b|[,—–]", " ", line)
    return " ".join(line.split())


def _source_actor(actor, text):
    if actor == "you":
        return r"(?:i|we)"
    if actor.startswith("your "):
        return r"(?:my|our) " + re.escape(actor[5:])
    if actor in _KIN_GENDER:
        # Resolve an unambiguous family reference; an explicit pronoun still
        # matches a clause in which the narrator directly used that pronoun.
        relatives = set(re.findall(r"\b(?:my|our) (?:" + _KIN_GENDER[actor] + r")\b", text))
        if len(relatives) == 1 and not re.search(r"\band (?:my |our )?[a-z]+ (?:also |both )?", text):
            return "(?:" + actor + "|" + re.escape(relatives.pop()) + ")"
    return re.escape(actor)


_NEG_STOP = {"any", "more", "much", "many", "time", "idea", "way", "one", "ones", "all", "else", "other", "longer"}


def _negated_nouns(text_lower):
    neg_pat = (r"\b(?:no|not any|don't have(?: any)?|do not have(?: any)?|didn't have(?: any)?|"
               r"did not have(?: any)?|never had(?: any)?|without(?: any)?)\s+"
               r"(?:[a-z]+\s+){0,2}?([a-z]{3,})(?:\s+or\s+([a-z]{3,}))?\b")
    outside = set(_words(re.sub(neg_pat, " ", text_lower)))
    return [noun for a, b in re.findall(neg_pat, text_lower) for noun in (a, b)
            if noun and noun not in _NEG_STOP and not noun.isdigit() and noun not in outside]


_FILLER_PREFIX = re.compile(
    r"^(?:(?:so|and|but|now|well|okay|ok|yes|yeah|no|oh|right|then|actually),\s+|"
    r"(?:so|and|but|okay|ok|well)\s+)+", re.I)


def _given_personal_detail(question, text):
    q, source = _actor_words(question), _actor_words(text)
    q = _FILLER_PREFIX.sub("", q)
    q = re.sub(r"\s+\b(?:exactly|then|now|right|really|at all)\b$", "", q)
    q = re.sub(r"^how many (?:minutes?|hours?|days?|weeks?|months?|years?) (have|has)\b", r"how long \1", q)
    progressive = re.fullmatch(r"where (was|were|am|is|are) (" + _ACTOR + r") (living|working|studying|staying|moving|growing up)", q)
    if progressive:
        aux, actor, continuous = progressive.groups()
        action = next(verb for verb, forms in _LOC_VERBS.items() if forms[2] == continuous)
        q = f"where {'did' if aux in ('was', 'were') else 'does'} {actor} {action}"
    where = re.fullmatch(r"where (?:exactly )?(do|does|did) (" + _ACTOR + r") (grow up|live|work|study|stay|move)(?: at)?", q)
    if where:
        aux, actor, action = where.groups()
        past, present, continuous = _LOC_VERBS[action]
        verb = (f"{past}|(?:was|were) {continuous}|used to {action}" if aux == "did"
                else f"{present}|(?:am|is|are) {continuous}")
        subject = _source_actor(actor, source)
        location = r"(?: (?:over|down|up|right|out|back|way)){0,2} (?:in|at|near|to|by|on) [a-z0-9]"
        # An explicitly marked restart must refer back to this subject.
        pronoun = next((word for word, kin in _KIN_GENDER.items() if re.search(r"\b(?:" + kin + r")$", actor)), "")
        restart = rf"(?:[. ]+{pronoun})?" if pronoun else ""
        if re.search(r"\b" + subject + restart + " (?:" + verb + ")" + location, source):
            return "The learner already supplied the location of that person's activity."
    time_expr = r"(?: for)? (?:(?:about|almost|around|nearly) )?" + _AMOUNT + r" (?:years?|months?|weeks?|days?|hours?|minutes?)\b"
    duration = re.fullmatch(r"how long (?:have|has) (" + _ACTOR + r") been ([a-z0-9' -]+)", q)
    if duration:
        actor, activity = duration.groups()
        source = re.sub(r"\b(i|we|they)'ve\b", r"\1 have", source)
        source = re.sub(r"\b(she|he)'s been\b", r"\1 has been", source)
        subject = _source_actor(actor, source)
        # Require the whole activity in the question to match. Teaching piano
        # and teaching French are two different durations even for one person.
        detail = re.search(r"\b" + subject + r" (?:(?:have|has) )?been " + re.escape(activity)
                           + r"\b(?:(?!\b(?:and|but|while|because|although|since)\b)[a-z' -]){0,64}?" + time_expr, source)
        if detail:
            return "The learner already supplied how long that person has done that activity."
    simple_dur = re.fullmatch(
        r"how long (?:did|do|does) (" + _ACTOR + r") (live|work|study|stay|play)(?: (?:there|here|at home))?", q)
    if simple_dur:
        actor, action = simple_dur.groups()
        past, present, _ = _LOC_VERBS.get(action, (action + "ed", action + "s?", action + "ing"))
        subject = _source_actor(actor, source)
        if re.search(r"\b" + subject + r" (?:" + past + r"|" + present + r")(?:(?!\b(?:and|but|while|because|although|since)\b)[a-z' -]){0,48}?" + time_expr, source):
            return "The learner already supplied how long that person did that activity."
    return ""


def _third_person_subject(text_lower, previous):
    if (not re.search(r"\b(?:i|i'm|i'd|i've|i'll|me|my|mine|we|we're|we'd|we've|us|our|you|your|you're|you've|you'd)\b", text_lower)
            and not any(re.search(r"\b(?:i|me|my|we|us|our)\b", p.lower()) for p in previous[-2:])
            and re.search(r"\b(?:he|she|man|woman|boy|girl|friend|neighbour|neighbor|boss)\b", text_lower)):
        return "she" if re.search(r"\bshe\b", text_lower) else "he" if re.search(r"\bhe\b", text_lower) else "them"
    return ""


def _reply_problem(line, text, previous):
    """Reject a narrow set of demonstrable mistakes; leave ordinary follow-ups alone."""
    heard = " ".join([*previous[-2:], text]).lower()
    words = _words(line)
    if words == _words(text):
        return "Your reply simply repeated the learner's words verbatim."
    kin_line, kin_history = _actor_words(line), _actor_words(heard)
    for kin in _RELATIVES:
        if (re.search(r"\b(?:your|my|his|her|their|our) (?:own )?(?:" + kin + r")\b", kin_line)
                and not re.search(r"\b(?:" + kin + r")\b", kin_history)):
            return "You introduced a family member the learner never mentioned."
    if not re.search(r"\b(?:if|suppose|imagine|would|could)\b", line, re.I) and _numbers(line) - (_numbers(heard) | {"1"}):
        return "You supplied an unmentioned number."
    if "?" not in line:
        return ""
    text_lower = text.lower()
    text_words = set(_words(text))
    text_stems = {_stem_en(w) for w in text_words}
    negated = _negated_nouns(text_lower)
    third_person_subj = _third_person_subject(text_lower, previous)
    confirm_stop = {"you", "your", "i", "my", "the", "an", "a", "to", "did", "do", "does", "was", "is", "are", "were",
                    "then", "so", "just", "still", "even", "already", "there", "really", "actually", "right", "that", "this"}
    for raw_sent in re.split(r"(?<=[.!?…])\s+", line.strip()):
        if not raw_sent.rstrip().endswith("?"):
            continue
        sent = _FILLER_PREFIX.sub("", raw_sent.strip())
        candidates = [sent]
        if "," in sent and len(sent.split(",", 1)[1].split()) >= 3:
            candidates.append(sent.split(",", 1)[1].strip())
        for cand in candidates:
            question = cand.strip(" ?").lower()
            q_clean = re.sub(r"\s+\b(?:then|though|anyway|right|really|at all)\b$", "", question)
            if re.match(r"^what (?:a|an)\b", q_clean):
                return "That is an exclamation, not an open question."
            if re.search(r",\s*(?:huh|right|yeah|no|ok|okay|isn't it|aren't they|wasn't it|didn't you)$", question):
                return "Ask an open question rather than a tag question."
            for neg in negated:
                if (re.search(r"\b(?:what (?:kind|type|sort) of|which|how many|do you have|did you have|what)\b.*\b"
                              + re.escape(neg) + r"\b", q_clean)
                        or re.search(r"\bno\s+" + re.escape(neg) + r"\b", q_clean)):
                    return f"The learner already said they did not have {neg}; focus on what they do instead."
            if third_person_subj and re.search(r"\b(?:you|your)\b", q_clean):
                if not re.match(
                    r"^(?:how|where|when) did you (?:hear|learn|know|meet|find out)\b|"
                    r"^(?:what|how) (?:did|do) you (?:think|feel|mean)\b",
                    q_clean,
                ):
                    return f"Ask about '{third_person_subj}' in the story (start with 'What did {third_person_subj}' or 'How did {third_person_subj}'), NOT the listener."
            if re.search(r"\bdid you\b[^?]{1,40}(?<!\buntil )(?<!\bby )(?<!\bfor )\bnow$", q_clean):
                return "Fix the past/present tense mismatch ('did you ... now')."
            if q_clean.startswith("who ") and len(q_clean[4:].split()) > 1 and q_clean[4:] in heard:
                return "The learner already identified who did that."
            if not re.match(r"^(?:which|what|who|where|when|why|how|whose|can|will|could|would|should)\b", q_clean):
                # Closed confirmation of the same fact, including an ASR-style question
                # with declarative word order. Ignore the pronoun change from I to you.
                focus = set(_words(q_clean)) - confirm_stop
                if len(focus) >= 2 and all(
                        w in text_words or (w.isalpha() and len(w) >= 4 and _stem_en(w) in text_stems) for w in focus):
                    return "That question just asks the learner to confirm their own stated fact."
            if q_clean.startswith("why "):
                event, because, _ = text_lower.partition("because")
                stop = {"why", "did", "does", "do", "you", "your", "we", "the", "that", "this", "were", "was", "are", "with"}
                focus = {w for w in _words(q_clean) if len(w) > 2} - stop
                if because and focus & set(_words(event)):
                    return "The learner already explained their reason for that event."
            if supplied := _given_personal_detail(q_clean, text):
                return supplied
            for ask, fact, kind in _VALUE_ASKS:
                if re.search(ask, q_clean) and re.search(fact, text_lower):
                    return "The learner already told you the " + kind + "."
            # It is fine to ask what happened *after the final event*. Only reject a
            # question anchored on an earlier step whose successor was already given.
            sequence = re.split(r"\b(?:and then|then|afterwards|followed by)\b", text_lower)
            after = re.search(r"^what\b.*?\bafter\s+(.+)", q_clean)
            if after and len(sequence) > 1:
                focus = {w for w in _words(after[1]) if len(w) >= 3 and w not in ("the", "you", "they", "did", "was", "that")}
                if focus & set(_words(" ".join(sequence[:-1]))) and not focus & set(_words(sequence[-1])):
                    return "The learner already told you what happened after that step."
    return ""


def _supported_opening(line, text, previous):
    """Keep a completed observation only if its factual wording is present in the learner's turn."""
    if not line.rstrip().endswith("?"):
        return None
    sentences = re.split(r"(?<=[.!…])\s+", line.strip())
    opening = " ".join(sentences[:-1])
    if not opening or "?" in opening or _reply_problem(opening, text, previous):
        return None
    # Switching from I/my to you/your is expected in a listener's reaction.
    # New factual content or an unsupported comment needs a new turn instead.
    linking = set("i my we our you your the a an so sounds like it that is are was were".split())
    facts = set(_words(_actor_words(opening))) - linking
    available = set(_words(_actor_words(text)))
    if len(facts) >= 2 and facts <= available:
        return opening
    return None


# A short factual question can be completely grammatical even when its answer
# was just supplied. Only those questions pay for a second, extractive check.
_FACT_REVIEW = {"type": "object", "properties": {"evidence": {"type": "string"}, "reply": {"type": "string"}},
                "required": ["evidence", "reply"]}
_FACT_INSTRUCTION = (
    "Check whether the proposed tutor question is ALREADY ANSWERED by the learner. Use only the supplied "
    "learner turns. Match the exact person, event and fact requested. In evidence copy the shortest exact "
    "span that ANSWERS the question, not a phrase that just mentions its topic. A vague reference like "
    "'there', 'then', or 'that late' gives no specific place or time. If no answer was given, leave both "
    "fields empty. If answered, in reply ask ONE new short open question about the learner's experience or "
    "view of a detail they actually mentioned. Use a word from the story. Ask about a different aspect; "
    "do not request a name, quantity, time or place, or just paraphrase the original question."
)
_FACT_QUESTION = re.compile(
    r"^(?:(?:to |at |in )?(?:where|when|who|whom|whose|which)\b|"
    r"what (?:place|location|city|country|school|venue|time|day|date|year|age|name|number|"
    r"amount|quantity|price|cost|colou?r|score|distance|kind of place)\b|"
    r"what (?:was|is|were|are) (?:the |your |his |her |their )?(?:name|number|date|price|age|score|time)\b|"
    r"what (?:did|do|does) .+?\b(?:count to|pay|call it|call that|call them)\b|"
    r"how (?:long|many|much|often|old|far|late|early|frequently|high|tall)\b|"
    r"how (?:did|do|does|can) (?:you|he|she|they|we|one|the \w+) "
    r"(?:get to|travel to|count|spell|pronounce)\b)", re.I)
_REVIEW_STOP = set("a an the it its that this these those they them he she his her your our their where there "
                   "when then how what which who to do does did of at in is are was were been for by on so "
                   "have has i me my you we us and or from be usually up much many long late early number "
                   "place time day kind like just very over down right then around back as somewhere somehow".split())
_SERVICE_PREFIX = re.compile(
    r"^\s*bytes,\s*(?=\{|(?:Sam|Сэм)\s*:|(?:how|what|which|when|where|why|who|do|did|does|is|are|"
    r"was|were|can|could|would|will|should|have|has)\b[^{}\n]*\?)", re.I)


def _fact_question(line):
    for sentence in re.split(r"(?<=[.!?…])\s+", line.strip()):
        question = _FILLER_PREFIX.sub("", sentence.strip())
        if question.endswith("?"):
            if _FACT_QUESTION.match(question):
                return question
            if "," in question:
                tail = question.split(",", 1)[1].strip()
                if _FACT_QUESTION.match(tail):
                    return tail
    return ""


def _answer_span(question, quote, turns):
    if not isinstance(quote, str) or not 0 < len(quote.strip()) <= 160:
        return False
    words = _words(quote)
    if not words or not any((" " + " ".join(words) + " ") in (" " + " ".join(_words(t)) + " ") for t in turns):
        return False
    # Exact quotation is necessary but not sufficient. The quote needs an
    # answer value beyond the topic already present in the question.
    if not (set(words) - set(_words(question)) - _REVIEW_STOP):
        return False
    if re.match(r"^how (?:long|many|much|old|far|late|early)\b|^(?:to )?(?:what|which) (?:number|amount|time|score)\b", question, re.I):
        return bool(_NUM.search(quote) or re.search(r"\b(?:since|twice|once|double|half|dozen|"
                    r"midnight|midday|noon|dawn|sunrise|sunset|dusk|a (?:week|day|year|month|mile|minute|hour))\b", quote, re.I))
    if re.match(r"^who\b", question, re.I):
        if (re.match(r"^(?:in|at|on|from|near|during|around|before|after)\b", quote.strip(), re.I)
                and not any(re.search(r"\b(?:" + kin + r")\b", _actor_words(quote)) for kin in _RELATIVES)
                and not any(tok[:1].isupper() for tok in quote.split()[1:])):
            return False
    return True


def _review_fact_question(line, question, text, previous, problem):
    """Return the usable line and consume the only permitted second model call."""
    turns = [*previous[-2:], text]
    # The candidate is not evidence. The learner's last words remain the last
    # user message in both the original generation and this verification.
    prompt = _FACT_INSTRUCTION
    if problem:
        prompt += " A separate check found this issue: " + problem + " Supply a different open question in reply."
    review = [{"role": "system", "content": prompt},
              *[{"role": "user", "content": turn[-1200:]} for turn in previous[-2:]],
              {"role": "assistant", "content": line[:400]}, {"role": "user", "content": text}]
    result = _post(review, timeout=2.6, response_format=_FACT_REVIEW)
    fallback = _supported_opening(line, text, previous) if problem else line
    if not result or result.get("done_reason") == "length" or not isinstance(result.get("message"), dict):
        return fallback
    message = result["message"]
    if message.get("role") != "assistant" or not isinstance(message.get("content"), str):
        return fallback
    try:
        fields = json.loads(_SERVICE_PREFIX.sub("", message["content"]))
    except ValueError:
        return fallback
    if not isinstance(fields, dict):
        return fallback
    if not problem and not _answer_span(question, fields.get("evidence"), turns):
        return line
    next_line = fields.get("reply")
    if isinstance(next_line, str):
        next_line = _SERVICE_PREFIX.sub("", next_line).strip()
        # An alternative must add an open angle, be tied to the learner's own
        # words, and pass the existing checks for invented details and repeats.
        words = set(_words(next_line)) - _REVIEW_STOP
        heard = set(_words(" ".join(turns))) - _REVIEW_STOP
        shared = any(a == b or (min(len(a), len(b)) >= 4 and a[:5] == b[:5]) for a in words for b in heard)
        next_q = re.split(r"(?<=[.!?…])\s+", next_line.strip())[-1]
        if (len(next_line) <= 160 and next_line.count("?") == 1 and next_line.endswith("?")
                and re.match(r"^(?:how|what|why)\b", next_q, re.I)
                and (next_q == next_line.strip() or _supported_opening(next_line, text, previous))
                and not _fact_question(next_line)
                and not re.search(r"[{}\[\]\n]", next_line)
                and shared and words - set(_words(question))
                and not _reply_problem(next_line, text, previous)):
            return next_line
        if opening := _supported_opening(next_line, text, previous):
            return opening
    return _supported_opening(line, text, previous)


def generate(text, *, language, style, history=None, question="", previous_answer="", task="conversation"):
    """Return one complete spoken answer, or None so the caller can use its normal fallback."""
    messages = _messages(text, language, style, history, question, previous_answer, task)
    spoken_en = language == "en" and task == "spoken"
    previous = [row["text"] for row in (history or ()) if row["role"] == "user"]
    if not previous and previous_answer:
        previous = [previous_answer]
    edgy_chat = style == "edgy" and task in ("conversation", "question")
    temperature = .55 if edgy_chat else .35
    if task == "spoken":
        response_format = _SPOKEN_EDGY_FORMAT if style == "edgy" else _SPOKEN_FORMAT
    elif edgy_chat:
        response_format = _EDGY_CHAT_FORMAT
    else:
        response_format = None
    model_tone = "encouraging"
    has_model_tone = False
    for attempt in range(2 if spoken_en else 1):
        body = _post(messages, timeout=14, response_format=response_format, temperature=temperature)
        if not body or not isinstance(body.get("message"), dict):
            return None
        message = body["message"]
        if message.get("role") != "assistant" or not isinstance(message.get("content"), str):
            return None
        line = message["content"]
        if task != "spoken":
            if edgy_chat and line.lstrip().startswith("{"):
                try:
                    fields = json.loads(_SERVICE_PREFIX.sub("", line))
                except ValueError:
                    fields = None
                if isinstance(fields, dict) and isinstance(fields.get("reply"), str):
                    line = _SERVICE_PREFIX.sub("", fields["reply"]).strip()
                    if isinstance(fields.get("tone"), str) and fields["tone"] in _TONES:
                        model_tone = fields["tone"]
                        has_model_tone = True
            break
        try:
            fields = json.loads(_SERVICE_PREFIX.sub("", line))
        except ValueError:
            return None
        if not isinstance(fields, dict) or not isinstance(fields.get("reply"), str):
            return None
        if style == "edgy" and isinstance(fields.get("tone"), str) and fields["tone"] in _TONES:
            model_tone = fields["tone"]
            has_model_tone = True
        line = _SERVICE_PREFIX.sub("", fields["reply"]).strip()
        if not line or line.startswith(("{", "[", "```")):
            return None
        evidence_ok = _grounded_quote(fields.get("evidence"), text)
        edgy_spoken_fallback = style == "edgy" and (language == "ru" or is_hostile(text))
        if not evidence_ok and not (edgy_spoken_fallback and not str(fields.get("evidence") or "").strip()):
            problem = "Your evidence contained words the learner did not say."
        elif not evidence_ok and edgy_spoken_fallback:
            problem = ""
        else:
            problem = _reply_problem(line, text, previous) if spoken_en and not is_question(text) and not (style == "edgy" and is_hostile(text)) else ""
            if not problem and spoken_en and not attempt and not is_question(text) and "?" not in line and not (style == "edgy" and is_hostile(text)):
                problem = "Your reply had no question. Ask one concrete open question naming what you mean."
        if spoken_en and not attempt and evidence_ok and not is_question(text):
            target = _fact_question(line)
            if target:
                line = _review_fact_question(line, target, text, previous, problem)
                if not line:
                    return None
                break
        if not problem:
            break
        if not spoken_en:
            return None
        if attempt:
            if evidence_ok:
                line = _supported_opening(line, text, previous)
                if line:
                    break
            return None
        correction = ("Answer the original request directly." if is_question(text) else
                      "Ask about another concrete detail the learner has not supplied.")
        if spoken_en and not is_question(text) and "NOT the listener" not in problem:
            if subj := _third_person_subject(text.lower(), previous):
                correction += f" Ask about '{subj}' in the story (start with 'What did {subj}' or 'How did {subj}'), NOT the listener."
        # The second attempt sees the exact rejected draft but the learner's
        # original words still end the conversation and remain its evidence.
        instruction = messages[0]["content"] + " Your previous reply is a rejected draft. " + problem + " " + correction
        messages = [{"role": "system", "content": instruction}, *messages[1:],
                    {"role": "assistant", "content": line[:600]}, {"role": "user", "content": text}]
    line = re.sub(r"^\s*(?:Sam|Сэм)\s*:\s*", "", line, flags=re.I)
    if re.search(r"(?:^|\n)\s*(?:User|Learner|Student|Ученик|Пользователь)\s*:", line, re.I):
        return None
    if style == "edgy":
        line = _unmask_profanity(line)
    line = re.sub(r"\*{1,2}([^*\n]+)\*{1,2}", r"\1", line)
    line = " ".join(line.split())
    if task == "question" and re.match(r"^[`*\s]*" + _SCOPE_MARKER + r"\b", line, re.I):
        return None
    if body.get("done_reason") == "length" or len(line) > 600:
        # Do not send a word or sentence cut by the model budget to speech.
        complete = re.match(r"^(.+[.!?…](?:[»”\"])?)(?:\s|$)", line[:600])
        line = complete[1] if complete else ""
    if not line or not any(ch.isalnum() for ch in line):
        return None
    if style == "edgy" and has_model_tone:
        recent_assistant = [row["text"] for row in (history or ()) if row.get("role") == "assistant" and isinstance(row.get("text"), str)]
        line, final_tone = _polish_edgy_reply(line, model_tone, text, language, recent_replies=recent_assistant)
        _remember_tone(text, line, final_tone)
    return line


def prewarm():
    """Ask Ollama to load the model off the request thread; retry if it was unavailable."""
    global _next_warm
    with _warm_lock:
        if time.monotonic() < _next_warm:
            return
        _next_warm = time.monotonic() + 30

    def load():
        global _next_warm
        if _post([], timeout=20):
            with _warm_lock:
                _next_warm = time.monotonic() + 15 * 60

    threading.Thread(target=load, name="sam-qwen-prewarm", daemon=True).start()
