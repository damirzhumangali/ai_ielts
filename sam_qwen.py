"""A loopback-only Ollama client for Sam's conversational turns."""
import http.client
import json
import re
import threading
import time

from speaking_coach import is_question
from world_reasoning import SMALL, TENS


MODEL = "qwen2.5:3b"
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
        "You are listening to someone tell a story in English. In evidence copy a few exact words naming "
        "a concrete person, object, action or feeling in the learner's newest speech. In reply ask a "
        "brief, natural open question about one still missing detail of that same thing. Say which thing "
        "you mean. Use 6 to 14 words. Let them supply the answer. Avoid guessing what happened, assuming "
        "they felt anything, or naming a new person, activity or event. Read their whole answer before "
        "you ask. If they are asking you a question or requesting wording, answer that request directly."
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
_PLAYFUL = {
    "en": "A quick dry joke is welcome when something specific in the story earns it. Be kind about setbacks.",
    "ru": "Если в самой истории есть забавное противоречие, можно коротко и по-доброму подколоть. "
          "К неприятностям отнесись с пониманием.",
}


def _post(messages, timeout, *, response_format=None):
    # HTTPConnection goes directly to this socket. Proxy variables and HTTP
    # redirects cannot forward the learner's messages to another service.
    conn = http.client.HTTPConnection("127.0.0.1", 11434, timeout=.5)
    payload = {"model": MODEL, "messages": messages, "stream": False, "keep_alive": _KEEP_ALIVE,
               "options": {"num_ctx": 4096, "num_predict": 88, "temperature": .35}}
    if response_format:
        payload["format"] = response_format
        payload["options"]["num_predict"] = 72 if response_format is _FACT_REVIEW else 144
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
    instructions = [mode[language]] if task == "spoken" else [_SYSTEM[language], mode[language]]
    if task == "spoken" and language == "en" and is_question(text):
        instructions = ["Answer the learner's direct request in one brief English sentence. When they ask "
                        "how to say something, give the actual wording. In evidence copy a few words from their request."]
    elif style == "edgy" and task in ("conversation", "spoken"):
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


def _grounded_quote(quote, text):
    if not isinstance(quote, str):
        return False
    tokens = r"\d+(?:[.,]\d+)*|[^\W_]+"
    words = re.findall(tokens, quote.casefold().replace("ё", "е"))
    heard = set(re.findall(tokens, text.casefold().replace("ё", "е")))
    if not words:
        return False
    # Tolerate punctuation changes and a reordered fragment. Refuse unsupported
    # names or numbers even if the rest of the supposed quote is present.
    return all(word in heard for word in words)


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
     r"\b(?:on )?(?:sundays|mondays|tuesdays|wednesdays|thursdays|fridays|saturdays)\b", "schedule"),
    (r"^(?:(?:at )?what (?:time|hour) (?:did|was|were|do|does))\b",
     r"\b(?:at|around|by) (?:\d{1,2}(?::\d\d)?|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|noon|midnight)\b", "clock time"),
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


def _given_personal_detail(question, text):
    q, source = _actor_words(question), _actor_words(text)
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
    duration = re.fullmatch(r"how long (?:have|has) (" + _ACTOR + r") been ([a-z0-9' -]+)", q)
    if duration:
        actor, activity = duration.groups()
        source = re.sub(r"\b(i|we|they)'ve\b", r"\1 have", source)
        source = re.sub(r"\b(she|he)'s been\b", r"\1 has been", source)
        subject = _source_actor(actor, source)
        # Require the whole activity in the question to match. Teaching piano
        # and teaching French are two different durations even for one person.
        time = r"(?: for)? (?:(?:about|almost|around|nearly) )?" + _AMOUNT + r" (?:years?|months?|weeks?|days?|hours?|minutes?)\b"
        detail = re.search(r"\b" + subject + r" (?:(?:have|has) )?been " + re.escape(activity)
                           + r"\b(?:(?!\b(?:and|but|while|because|although|since)\b)[a-z' -]){0,64}?" + time, source)
        if detail:
            return "The learner already supplied how long that person has done that activity."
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
    # A question already asked verbatim needs no semantic guesswork.
    question = re.split(r"[.!?…]\s+", line.strip())[-1].strip(" ?").lower()
    if question.startswith("who ") and len(question[4:].split()) > 1 and question[4:] in heard:
        return "The learner already identified who did that."
    if not re.match(r"^(?:which|what|who|where|when|why|how|whose|can|will|could|would|should)\b", question):
        # Closed confirmation of the same fact, including an ASR-style question
        # with declarative word order. Ignore the pronoun change from I to you.
        stop = {"you","your","i","my","the","an","a","to","did","do","does","was","is","are","were"}
        focus = set(_words(question)) - stop
        if len(focus) >= 2 and focus <= set(_words(text)):
            return "That question just asks the learner to confirm their own stated fact."
    if question.startswith("why "):
        event, because, _ = text.lower().partition("because")
        stop = {"why","did","does","do","you","your","we","the","that","this","were","was","are","with"}
        focus = {w for w in _words(question) if len(w) > 2} - stop
        if because and focus & set(_words(event)):
            return "The learner already explained their reason for that event."
    if supplied := _given_personal_detail(question, text):
        return supplied
    for ask, fact, kind in _VALUE_ASKS:
        if re.search(ask, question) and re.search(fact, text.lower()):
            return "The learner already told you the " + kind + "."
    # It is fine to ask what happened *after the final event*. Only reject a
    # question anchored on an earlier step whose successor was already given.
    sequence = re.split(r"\b(?:and then|then|afterwards|followed by)\b", text.lower())
    after = re.search(r"^what\b.*?\bafter\s+(.+)", question)
    if after and len(sequence) > 1:
        focus = {w for w in _words(after[1]) if len(w) >= 3 and w not in ("the","you","they","did","was","that")}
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
        question = re.sub(r"^(?:so|and|okay|well)[, ]+", "", sentence.strip(), flags=re.I)
        if question.endswith("?") and _FACT_QUESTION.match(question):
            return question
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
    result = _post(review, timeout=2.2, response_format=_FACT_REVIEW)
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
        if (len(next_line) <= 160 and next_line.count("?") == 1 and next_line.endswith("?")
                and re.match(r"^(?:how|what|why)\b", next_line, re.I) and not _fact_question(next_line)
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
    for attempt in range(2 if spoken_en else 1):
        body = _post(messages, timeout=14, response_format=_SPOKEN_FORMAT if task == "spoken" else None)
        if not body or not isinstance(body.get("message"), dict):
            return None
        message = body["message"]
        if message.get("role") != "assistant" or not isinstance(message.get("content"), str):
            return None
        line = message["content"]
        if task != "spoken":
            break
        try:
            fields = json.loads(_SERVICE_PREFIX.sub("", line))
        except ValueError:
            return None
        if not isinstance(fields, dict) or not isinstance(fields.get("reply"), str):
            return None
        line = _SERVICE_PREFIX.sub("", fields["reply"]).strip()
        if not line or line.startswith(("{", "[", "```")):
            return None
        evidence_ok = _grounded_quote(fields.get("evidence"), text)
        if not evidence_ok:
            problem = "Your evidence contained words the learner did not say."
        else:
            problem = _reply_problem(line, text, previous) if spoken_en and not is_question(text) else ""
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
        # The second attempt sees the exact rejected draft but the learner's
        # original words still end the conversation and remain its evidence.
        instruction = messages[0]["content"] + " Your previous reply is a rejected draft. " + problem + " " + correction
        messages = [{"role": "system", "content": instruction}, *messages[1:],
                    {"role": "assistant", "content": line[:600]}, {"role": "user", "content": text}]
    line = re.sub(r"^\s*(?:Sam|Сэм)\s*:\s*", "", line, flags=re.I)
    if re.search(r"(?:^|\n)\s*(?:User|Learner|Student|Ученик|Пользователь)\s*:", line, re.I):
        return None
    line = " ".join(line.split())
    if task == "question" and re.match(r"^[`*\s]*" + _SCOPE_MARKER + r"\b", line, re.I):
        return None
    if body.get("done_reason") == "length" or len(line) > 600:
        # Do not send a word or sentence cut by the model budget to speech.
        complete = re.match(r"^(.+[.!?…](?:[»”\"])?)(?:\s|$)", line[:600])
        line = complete[1] if complete else ""
    return line if line and any(ch.isalnum() for ch in line) else None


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
