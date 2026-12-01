"""Free conversation for the local tutor. Retrain question intents with python3 conversation.py train."""
import argparse
import gzip
import json
import re
import unicodedata
from datetime import datetime
from dataclasses import replace
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import dialog
import tutor_search
import english_rephrase
import lexical_reasoning
import session_reasoning
import world_reasoning
from answer_realizer import Fact, realize
from question_language import asks_about_question_scope, question_body


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data/conversation_intents.json"
MODEL = ROOT / "models/conversation.npz"
FIELDS = ("name", "origin", "home", "interest", "sport", "food", "color", "work", "age", "mood", "day", "company", "dislike")
PROMPTS = {
    "name": "What should I call you?", "home": "Where do you live?",
    "origin": "Where are you from?", "interest": "What do you enjoy doing?",
    "sport": "What's your favorite sport?", "food": "What's your favorite food?",
    "color": "What's your favorite color?", "work": "What do you do for a living?",
    "age": "How old are you?", "mood": "How are you feeling today?", "day": "What did you do today?",
    "company": "Where do you work?", "dislike": "What don't you like?",
}
BOT = {
    "name": "You can call me Sam. I'm your English practice partner.",
    "home": "I run on your computer, so I don't live in a city.",
    "origin": "I'm a local English tutor without a hometown.",
    "interest": "I can talk about your interests in English. Tell me about one of yours.",
    "sport": "I don't play sports, but I can talk about the sport you like.",
    "food": "I don't eat, so I don't have a favorite food.",
    "color": "I don't have a favorite color. You could say, “My favorite color is blue.”",
    "work": "I help people practise English by having conversations with them.",
    "age": "I'm software, so I don't have an age like a person.",
    "company": "I run locally as part of this English tutor.",
    "dislike": "I don't have personal likes or dislikes.",
    "mood": "I'm ready to chat. Thanks for asking!",
    "day": "I don't have a daily routine, but I'm here to listen to yours.",
}
BOT_ALTERNATIVES = {
    "name": ("I'm Sam. What name do you go by?", "Sam is my name. What should I call you?"),
    "home": ("My home is right here on your computer. Which city do you live in?", "I don't have a city of my own. Where do you call home?"),
    "origin": ("I don't have a hometown. Where did you grow up?", "I'm a program that runs locally. Where are you from?"),
    "interest": ("I'm here to help you practise. What do you like to do for fun?", "My role is to chat with you in English. What do you enjoy outside class?"),
    "sport": ("I'm a program, so I don't play a sport myself. Do you play one?", "I don't play sports myself. What's your favorite sport?"),
    "food": ("I don't eat. What's a dish you love?", "I have no favorite dish. What would you order for yourself?"),
    "color": ("I have no favorite color. Which color do you like best?", "I don't have a color preference. What's yours?"),
    "work": ("My job is to practise spoken English with you. What do you do?", "I’m your English conversation partner. What kind of work do you do?"),
    "company": ("I work right here on your computer. Where do you work?", "This English tutor runs locally. Where's your workplace?"),
    "age": ("I don't have a birthday or a human age. How old are you?", "I’m a computer program, so I don't have an age in years like you do. What's your age?"),
    "dislike": ("I have no personal dislikes. Is there something you dislike?", "I don't have preferences of my own. What do you try to avoid?"),
    "mood": ("I'm ready for a conversation. How are you feeling?", "I'm here and ready to practise. How's your day going?"),
    "day": ("I don't have a daily routine. What happened in your day?", "My days don't work like yours. What did you do today?"),
}
STATEMENTS = {
    "name": "Your name is {}.", "home": "You live in {}.", "origin": "You're from {}.",
    "interest": "You told me you enjoy {}.", "sport": "Your favorite sport is {}.",
    "food": "Your favorite food is {}.", "color": "Your favorite color is {}.",
    "age": "You're {} years old.", "work": "You described your work as {}.",
    "company": "You work at {}.", "dislike": "You said you don't like {}.",
    "mood": "You said you felt {}.", "day": "You told me: “{}.”",
}
FACT_ALTERNATIVES = {
    "name": ("You go by {}.", "You introduced yourself as {}."),
    "home": ("You told me you live in {}.", "Your home is in {}."),
    "origin": ("You come from {}.", "You said you're from {}."),
    "interest": ("You enjoy {}.", "You mentioned {} as an interest."),
    "sport": ("You like {} best.", "You named {} as your favorite sport."),
    "food": ("Your favorite dish is {}.", "You said you like {} best."),
    "color": ("You like {} best.", "You told me your favorite color is {}."),
    "age": ("Your age is {}.", "You told me you're {} years old."),
    "work": ("You said your work is {}.", "You gave this description of your work: {}."),
    "company": ("You told me you work at {}.", "Your workplace is {}."),
    "dislike": ("You don't like {}.", "You mentioned disliking {}."),
    "mood": ("You mentioned feeling {}.", "The feeling you described was {}."),
    "day": ("You described it this way: “{}.”", "In your own words: “{}.”"),
}
MOODS = r"(?:very |really |a little |quite |so )?(?:fine|good|great|okay|ok|happy|excited|tired|sad|nervous|anxious|upset|bored|exhausted|sleepy|stressed|angry|worried|sick|hungry|busy|relaxed)"
VALUE = r"([\w][\w '’&-]{0,69})"
PLACE = r"([\w][\w '\-]{0,62})"
FACT_PATTERNS = (
    ("origin", rf"(?:i(?: am|'m| come) (?:originally )?from|i (?:grew up|was born) in|my hometown is) {PLACE}"),
    ("home", rf"(?:i (?:currently |now )?(?:live|reside) in|i(?: am|'m) based in|i moved to|my home is in) {PLACE}"),
    ("age", r"(?:i(?: am|'m)|my age is) (\d{1,3})(?: years old)?"),
    ("mood", rf"(?:i(?: am|'m| feel)|i(?: am|'m) feeling) ({MOODS})(?: today| right now)?"),
    ("name", rf"(?:my (?:first |full )?name(?: is|'s)|i go by|(?:you can |please )?call me) {VALUE}"),
    ("food", rf"my favou?rite (?:food|dish|meal) is {VALUE}"),
    ("color", rf"my favou?rite colou?r is {VALUE}"),
    ("sport", rf"my favou?rite sport is {VALUE}"),
    ("interest", rf"(?:i (?:really )?(?:like|love|enjoy)|i(?: am|'m) (?:really )?(?:into|interested in)|my hobby is) {VALUE}"),
    ("dislike", rf"i (?:don(?:'t|’t)|do not|no longer) (?:like|enjoy) {VALUE}"),
    ("company", rf"i work (?:at|for|in(?= (?:an?|the) )) {VALUE}"),
    ("work", rf"(?:i work as|my job is|i work in|i study(?! english$)) {VALUE}"),
    ("interest", rf"i (play (?:the )?{VALUE})"),
    ("day", r"(?:today |yesterday |last weekend )?((?:i|we) (?:went|worked|cooked|played|read|visited|studied|walked|met|watched|had|bought|ran|finished|spent|saw) .{1,75})"),
)
QUESTION_START = r"(?:what|who|where|when|why|how|which|whose|can|could|would|do|does|did|is|are|am|tell me|may i|have you|let's|let us|i'd like to (?:talk|chat|discuss)|and (?:you|how|what)|(?:got )?any (?:tips|advice|ideas|suggestions)|сколько|како[йея]|как|где|откуда|ты помнишь|что|кто|чем)"
TEACHING = {
    "practice": ("Pick something you did today. Describe it out loud in two sentences, then say it again in a different way. What did you do today?", "day"),
    "vocabulary": ("Put a new word in a sentence about your own life. Tomorrow, try to recall it before you look it up. Which word would you like to practise?", "practice_word"),
    "ability": ("You can ask me a question, tell me about yourself, or teach me an answer. If you tell me something about yourself, you can ask me about it later in this chat.", ""),
}
BASE_SPEECH = ("What is your name?", "Where do you live?", "How are you?", "What can you do?",
               "My name is Alex.", "I live in London.", "I like football.", "And you?")
SPOKEN_REPLIES = {
    "name":["My name is Sam.", "Alex.", "Maya.", "Damir."],
    "origin":["I am from Almaty.", "Almaty.", "London.", "New York.", "Paris."],
    "home":["I live in London.", "London.", "Astana.", "New York.", "Paris."],
    "interest":["I like music.", "I like football."], "sport":["I like football."],
    "color":["My favorite color is blue."], "food":["My favorite food is pizza."],
    "age":["I'm twenty."], "mood":["I'm tired.", "I'm happy."], "day":["I played football today."],
    "work":["I am a teacher."], "detail":["With my friends.", "Because it is fun."],
    "practice_word":["Borrow.", "Commute.", "Confident.", "Affordable."],
    "teach_answer":["Cancel.", "Never mind."],
}


def _clean(text):
    return " ".join(unicodedata.normalize("NFKC", text).replace("’", "'").split())


def _allowed_text(text):
    return all(ch.isprintable() or ch in "\n\r\t" for ch in text)


def _memory(value, *, allow_multiline=False):
    if value is None:
        value = {}
    if not isinstance(value, dict) or set(value) - {"facts", "reasons", "attributes", "entity", "topic", "awaiting", "last", "unanswered", "wordings", "relations", "focus", "banter", "webTopic"}:
        raise ValueError("Неверная история разговора.")
    facts, topic, waiting, last = (value.get(k, default) for k, default in
                                   (("facts", {}), ("topic", ""), ("awaiting", ""), ("last", "")))
    reasons = value.get("reasons", {})
    attributes, unanswered = value.get("attributes", {}), value.get("unanswered", "")
    entity = value.get("entity", "")
    wordings = value.get("wordings", {})
    focus = value.get("focus", {})
    if (not isinstance(focus, dict) or set(focus) - {"question", "anchor", "country"} or
            any(not isinstance(v, str) or not v or not v.isprintable() or len(v) > 400 for v in focus.values())):
        raise ValueError("Неверный контекст вопроса.")
    if (not isinstance(wordings, dict) or len(wordings) > 32 or any(
            not isinstance(k, str) or not re.fullmatch(r"[a-f0-9]{32}", k) or type(v) is not int or not 0 <= v <= 100
            for k, v in wordings.items())):
        raise ValueError("Неверная история формулировок.")
    valid = _allowed_text if allow_multiline else str.isprintable
    if (not isinstance(facts, dict) or not isinstance(reasons, dict) or any(
            k not in FIELDS or not isinstance(v, str) or not v.strip() or len(v) > 120 or not v.isprintable()
            for record in (facts, reasons) for k, v in record.items())
            or not isinstance(attributes, dict) or len(attributes) > 24 or any(
                not isinstance(k, str) or not re.fullmatch(r"[a-z0-9][a-z0-9 '-]{0,94}", k)
                or not isinstance(v, str) or not v or not v.isprintable() or len(v) > 96
                for k, v in attributes.items())
            or not isinstance(unanswered,str) or len(unanswered) > 400 or (unanswered and not valid(unanswered))
            or not isinstance(topic, str) or topic not in (*FIELDS, "")
            or not isinstance(entity, str) or (entity and not re.fullmatch(r"[a-z][a-z -]{0,49}",entity))
            or not isinstance(waiting, str) or waiting not in (*FIELDS, "detail", "weekend_company", "learning_reason", "travel_destination", "pet_age", "practice_word", "word_sentence", "discuss", "discuss_reason", "teach_answer", "")
            or not isinstance(last, str) or len(last) > 600 or (last and not valid(last))):
        raise ValueError("Неверная история разговора.")
    scene = value.get("banter")
    web = value.get("webTopic")
    if web is not None and (not isinstance(web, dict) or set(web) != {"subject", "kind", "language"}
            or web["language"] not in ("ru", "en") or web["kind"] not in ("ielts", "definition", "search", "author", "capital", "country", "mechanism", "purpose")
            or not isinstance(web["subject"], str) or not web["subject"].isprintable() or not 1 <= len(web["subject"]) <= 200):
        raise ValueError("Неверная тема поиска.")
    if "banter" in value and (not isinstance(scene, dict) or set(scene) != {"scene", "beat", "image"} or
            scene["scene"] not in ("wealth", "gotham", "stage", "object", "gadget", "tease", "heckle") or
            type(scene["beat"]) is not int or not 1 <= scene["beat"] <= 3 or
            not isinstance(scene["image"], str) or len(scene["image"]) > 70 or
            (scene["image"] and not scene["image"].isprintable())):
        raise ValueError("Неверное состояние диалога с Сэмом.")
    return {"facts": dict(facts), "reasons": dict(reasons), "attributes":dict(attributes), "entity":entity, "wordings":dict(wordings),
            "relations": session_reasoning.validate(value.get("relations", [])), "focus": dict(focus),
            "topic": topic, "awaiting": waiting, "last": last, "unanswered":unanswered,
            **({"banter": dict(scene)} if scene is not None else {}),
            **({"webTopic": dict(web)} if web is not None else {})}


def _reply(memory, text, hint="", *, source="dialogue", understood=True, topic=None, awaiting=None, unanswered="", keep_banter=False):
    memory["focus"] = {}
    memory.pop("webTopic", None)
    if not keep_banter:
        memory.pop("banter", None)
    if topic is not None:
        memory["topic"] = topic
    if awaiting is not None:
        memory["awaiting"] = awaiting
    memory["last"] = text[:600]
    memory["unanswered"] = unanswered
    return {"text":text, "hint":hint, "memory":memory, "understood":understood, "source":source}


def _vary(memory, *options, key=None):
    """Rotate equivalent wordings within this chat, including nonconsecutive repeats."""
    options = tuple(dict.fromkeys(options))
    if len(options) == 1:
        return options[0]
    digest = sha256((key or options[0]).encode()).hexdigest()[:32]
    history = memory["wordings"]
    index = history.pop(digest, 0) % len(options)
    if options[index] == memory["last"]:
        index = (index + 1) % len(options)
    history[digest] = (index + 1) % len(options)
    if len(history) > 32:
        del history[next(iter(history))]
    return options[index]


def _learner_fact(memory, field, value):
    return _vary(memory, *(form.format(value) for form in (STATEMENTS[field], *FACT_ALTERNATIVES[field])))


def _partner_answer(memory, field, *, ask):
    first = BOT[field] + (" " + PROMPTS[field] if ask and field != "interest" else "")
    other = BOT_ALTERNATIVES[field]
    if not ask:
        other = tuple(text.rpartition(". ")[0] + "." if text.endswith("?") and ". " in text else text for text in other)
    return _vary(memory, first, *other, key="partner " + field)


def _ask_for_fact(memory, field):
    return _vary(memory, "You haven't told me yet. " + PROMPTS[field], PROMPTS[field],
                 "I'd like to know that about you. " + PROMPTS[field])


def _learned_reply(memory, answer, question):
    # The student's own answer may contain a name, a quote, or a negation.
    # Rephrase only simple known constructions and quote arbitrary wording intact.
    hours = re.fullmatch(r"It (opens|closes) at ([\w ':-]+?)\.?", answer, re.I)
    if hours:
        event = "Opening" if hours[1].lower() == "opens" else "Closing"
        options = (f"{event} time is {hours[2]}.", f"The {event.lower()} time you gave me is {hours[2]}.")
    elif (question_body(question).startswith("where ") and
          re.fullmatch(r"(?:next to|across from|beside|behind|under|on|in|at) [\w '-]+[.!]?", answer, re.I)):
        place = answer[0].lower() + answer[1:].rstrip(".!")
        options = (f"It's {place}.", f"You'll find it {place}.")
    else:
        options = (f'You taught me this answer: “{answer}”', f'The answer you saved was “{answer}”')
    return _reply(memory, _vary(memory, answer, *options, key="learned " + question + "\n" + answer),
                  source="learned", topic="", awaiting="")


def start():
    return _reply(_memory(None), "Hi! What would you like to talk about?",
                  "Задай вопрос по-английски или расскажи о себе своими словами.")


def speech_examples(memory=None):
    session = _memory(memory)
    return list(dict.fromkeys([*SPOKEN_REPLIES.get(session["awaiting"], []), *BASE_SPEECH]))


def _features(text):
    body = question_body(_clean(text))
    body = re.sub(r"\b(?:spare time|leisure time|time off)\b", "free time", body)
    words = re.findall(r"[a-zа-яё]+", body)
    features = {"w:" + w for w in words} | {"p:" + a + " " + b for a, b in zip(words, words[1:])}
    sentence = " ".join(words)
    for group, pattern in (
        ("identity",r"\bname\b|people call|should i (?:call|address)|\bзовут\b"),
        ("reside",r"\blive\b|\bbased\b|call home|\bжив[уеё]"),
        ("origin",r"\bfrom\b|hometown|gr[oe]w up|were born|откуда"),
        ("activity",r"hobb|for fun|(?:free|spare) time|leisure|time off|favou?rite|enjoy doing|do you like|любим"),
        ("profession",r"living|\bjob\b|occupation|kind of work|for work|profession|професси"),
        ("age",r"how old|your age|my age|сколько.*лет"),
        ("day",r"\b(?:day|today|weekend|yesterday)\b|прош[её]л.*день"),
        ("feelings",r"how are you|feeling|how.*going|как дела"),
        ("speaking",r"spoken english|speak(?:ing)? english|english speaking|speaking skills|speak more|fluenc|разговорн|спикинг"),
        ("words",r"vocab|new (?:english )?(?:words|phrases)|word[s ]+.*(?:stick|remember)|новые слова"),
        ("third_party",r"\b(?:my|your) (?:friend|relative|sister|brother|neighbou?r|boss|uncle|cousin)\b"),
    ):
        if re.search(pattern, sentence):
            features.add("concept:" + group)
    return features


def _fact(clause, waiting=""):
    line = re.sub(r"^(?:actually|well|by the way|hi|hello|hey)[, ]+", "", clause, flags=re.I).strip(" .!")
    if line.endswith("?") or not line:
        return None
    for field, pattern in FACT_PATTERNS:
        match = re.fullmatch(pattern, line, re.I)
        if match:
            value = match[1].strip()
            if field == "interest" and value.lower().startswith("play "):
                value = "playing " + value[5:]
            if field in {"origin", "home"}:
                value = re.sub(r" (?:now|these days)$", "", value, flags=re.I)
                if not dialog._gives_location("i am from " + value.lower()):
                    return None
            if field == "name" and (len(value.split()) > 4 or not re.fullmatch(r"[^\W\d_]+(?:[ '-][^\W\d_]+)*", value)):
                return None
            if field == "age" and not 1 <= int(value) <= 120:
                return None
            return field, value
    number_words = {"eighteen":"18", "nineteen":"19", "twenty":"20", "thirty":"30", "forty":"40"}
    m = re.fullmatch(r"i(?: am|'m) (" + "|".join(number_words) + r")(?: years old)?", line, re.I)
    if m:
        return "age", number_words[m[1].lower()]
    m = re.fullmatch(r"i(?: am|'m) (an? [a-z-]+(?: [a-z-]+)?)", line, re.I)
    if m and m[1].split()[-1].lower() in {"teacher","student","doctor","nurse","developer","engineer","designer","cook","chef","driver","artist","programmer","manager","writer","lawyer"}:
        return "work", m[1]
    m = re.fullmatch(r"(?:I'm|I am) ([A-Z][a-z]+(?:[- ][A-Z][a-z]+)?)", line)
    if m and dialog._intro_intent(line) == "name":
        return "name", m[1]
    if waiting in ("name", "home", "origin") and re.fullmatch(r"[^\W\d_]+(?:[- ][^\W\d_]+){0,2}", line):
        omitted = {"i", "it", "you", "my", "the", "yes", "no", "not", "maybe", "sure", "somewhere",
                   "hello", "hi", "hey", "okay", "thanks", "thank", "sorry", "bye", "goodbye"}
        known_place = waiting != "name" and line.lower() in {"the hague", "the netherlands", "the united states", "the united kingdom"}
        if known_place or not omitted.intersection(line.lower().split()):
            return waiting, " ".join(part.capitalize() if part.islower() else part for part in line.split())
    if waiting in ("interest","color","sport","food") and re.fullmatch(r"[\w'-]+(?: [\w'-]+){0,2}", line) and not re.match(r"(?:i |no|yes|how|what|maybe|thank|fine|hello|ok\b|hi\b|goodbye)", line, re.I):
        return waiting, line
    if waiting == "age" and re.fullmatch(r"(?:[1-9]\d?|1[01]\d|120)(?: years old)?", line):
        return "age", line.split()[0]
    if waiting == "mood" and re.fullmatch(MOODS, line, re.I):
        return "mood", line
    return None


def _acknowledge(memory, updates):
    field, value = updates[-1]
    if field == "name":
        return _reply(memory, f"Nice to meet you, {value}! {PROMPTS['interest']}", topic=field, awaiting="interest")
    if field in ("origin", "home"):
        question = f"What do you like about {value}?"
    elif field == "mood":
        feeling = value.lower()
        question = ("What's been making you feel that way?" if re.search("sad|upset|stressed|anxious|angry|worried|sick", feeling)
                    else "What made you feel that way today?")
    elif field == "day":
        question = "What happened next?"
    elif field in ("work", "company"):
        question = "What do you enjoy most about it?"
    elif field == "dislike":
        question = "What do you prefer instead?"
    elif field == "age":
        question = PROMPTS["interest"]
    else:
        question = f"What do you like most about {value}?"
    acknowledgement = STATEMENTS[field].format(value)
    if len(updates) > 1:
        earlier, previous = updates[-2]
        acknowledgement = STATEMENTS[earlier].format(previous) + " " + acknowledgement
    return _reply(memory, acknowledgement + " " + question, topic=field, awaiting="interest" if field == "age" else "detail")


CAPITALS = {"france":"Paris", "italy":"Rome", "japan":"Tokyo", "germany":"Berlin", "spain":"Madrid",
            "kazakhstan":"Astana", "the uk":"London", "the united kingdom":"London", "canada":"Ottawa",
            "the united states":"Washington, D.C.", "australia":"Canberra"}
MEANINGS = {"library": ("a place where you can read or borrow books", "I borrowed a book from the library."),
            "reservation": ("an arrangement to keep something for you, like a hotel room", "I have a reservation for two nights."),
            "receipt": ("a record that shows what you paid for", "Can I have the receipt, please?"),
            "borrow": ("to take something for a while and give it back", "Can I borrow your pen?"),
            "lend": ("to give someone something for a while", "I'll lend you my pen."),
            "hometown": ("the town or city where you grew up or feel you come from", "Almaty is my hometown."),
            "appointment": ("an agreed time to meet someone", "I have an appointment at ten."),
            "affordable": ("priced low enough for someone to pay for it", "This room is affordable."),
            "commute": ("to travel regularly between home and work or school", "I commute by bus."),
            "curious": ("wanting to know or learn about something", "I'm curious about how this works."),
            "fluent": ("able to speak a language smoothly and easily", "My sister is fluent in English."),
            "confident": ("feeling sure that you can do something", "I feel more confident every time I speak."),
            "awkward": ("uncomfortable or difficult to handle", "There was an awkward silence.")}
SMALL_NUMBERS = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty".split()
CALC = re.compile(r"(?:what(?:'s| is)|what do you get (?:for|if you calculate)|calculate|сколько (?:будет|получится))?\s*"
                  r"(-?\d{1,7}|[a-z]+)\s*(plus|minus|times|multiplied by|divided by|[+*/×÷-])\s*(-?\d{1,7}|[a-z]+)")


@lru_cache(maxsize=1)
def _glossary():
    with gzip.open(ROOT / "data/english_glossary.tsv.gz", "rt", encoding="utf-8") as entries:
        return dict(line.rstrip("\n").split("\t", 1) for line in entries)


def _explain_word(memory, word):
    if word in MEANINGS:
        description, example = MEANINGS[word]
        return _vary(memory, f"{word.capitalize()} means {description}. For example: {example}",
                     f"Here is how to use {word}: “{example}” In that sentence, {word} means {description}.",
                     f"When someone says {word}, they can mean {description}.")
    gloss = _glossary().get(word)
    if gloss:
        return _vary(memory, f"One meaning of {word} is “{gloss}.”", f"{word.capitalize()} can mean “{gloss}.”",
                     f"The dictionary gives this meaning for {word}: “{gloss}.”")
    return None


_TERM = r"['\"]?([a-z][a-z-]*(?: [a-z][a-z-]*){0,3})['\"]?"
_DEFINITION = re.compile(
    rf"(?:what does (?:the (?:word|phrase) )?{_TERM} mean|what (?:the (?:word|phrase) )?{_TERM} means|"
    rf"(?:define |what do you mean by |what(?:'s| is) (?:the meaning of |another way (?:to say|of saying) )){_TERM}|"
    rf"what(?:'s| is) (?:an? |the (?:word|phrase) ){_TERM}|what(?:'s| is) ['\"]?([a-z][a-z-]*)['\"]?)"
)


def _knowledge(memory, text):
    norm = text.lower().strip(" .!?").replace("’", "'")
    norm = re.sub(r"^(?:please |(?:can|could|would) you (?:please )?tell me )", "", norm)
    calc = CALC.fullmatch(norm)
    if calc:
        a, op, b = calc.groups()
        if all(x.lstrip("-").isdigit() or x in SMALL_NUMBERS for x in (a,b)):
            a,b = (int(x) if x.lstrip("-").isdigit() else SMALL_NUMBERS.index(x) for x in (a,b))
            if op in ("plus","+"):
                out = a+b
            elif op in ("minus","-"):
                out = a-b
            elif op in ("times","*","×","multiplied by"):
                out = a*b
            elif b == 0:
                return _vary(memory, "Division by zero is undefined.", "There is no defined result for division by zero.",
                             "Dividing by zero does not give a defined number.")
            else:
                out = a/b
            value = f"{out:g}" if isinstance(out, float) else str(out)
            operation = {"plus":"+","minus":"-","times":"*","multiplied by":"*","×":"*","divided by":"/","÷":"/"}.get(op, op)
            return _vary(memory, f"{a} {op} {b} is {value}.", f"The answer is {value}.", f"You get {value}.",
                         key=f"calculate {a} {operation} {b}")
    for country, city in CAPITALS.items():
        if norm in (f"what's the capital of {country}", f"what is the capital of {country}",
                    f"what is the capital city of {country}", f"the capital of {country}",
                    f"which city is the capital of {country}", f"what the capital of {country} is",
                    f"what is {country}'s capital", f"what's {country}'s capital"):
            place = country.title().replace('The ', 'the ').replace('Uk', 'UK')
            return _vary(memory, f"The capital of {place} is {city}.", f"{city} is the capital of {place}.",
                         f"It's {city}.", key="capital " + country)
    word = _DEFINITION.fullmatch(norm)
    if word:
        return _explain_word(memory, next(value for value in word.groups() if value))
    if norm in ("what time is it", "what's the time", "what is the time", "what time is it now",
                "what time it is", "the time", "what time is it right now", "do you have the time", "который час"):
        now = datetime.now().strftime("%H:%M")
        return _vary(memory, f"On this computer, it's {now}.", f"The local time is {now}.",
                     f"The clock here says {now}.", key="clock time")
    if norm in ("what's the date today","what day is it today","what is today's date","what is the date today","what day is it","what is the date","what's the date"):
        date = datetime.now().strftime("%A, %B %d, %Y")
        return _vary(memory, f"On this computer, today is {date}.", f"It's {date} today.",
                     f"Today's date here is {date}.", key="calendar date")
    if norm in ("why is the sky blue", "why does the sky look blue"):
        return _vary(memory, "Air scatters the shorter wavelengths of sunlight more strongly. Blue light reaches your eyes from many directions, so the daytime sky usually looks blue.",
                     "Sunlight contains many colors. Molecules in the air scatter blue light more strongly than red light, so we see blue across the sky.",
                     "When you look away from the sun, you still see blue light scattered toward you by the air.")
    if norm in ("what's the difference between borrow and lend", "what is the difference between lend and borrow",
                "what is the difference between borrow and lend", "how do i use borrow and lend"):
        return _vary(memory, "You borrow something from its owner. The owner lends it to you. If I lend you a pen, you borrow it from me.",
                     "Think of a book. If you take it for a while, you borrow it. The person who gives it to you lends it.",
                     "The same exchange has two sides: you lend me your pen, and I borrow it from you.")
    return None


def _own_field(topic, text):
    if topic == "work" and re.search(r"\b(?:where|company|employer)\b", text):
        return "company"
    if topic == "interest" and re.search(r"don.t like|dislike|hate", text):
        return "dislike"
    if topic == "interest":
        for field, expr in (("sport", "sport"), ("color", "colou?r|цвет"), ("food", "food|dish|meal|ед[ауы]")):
            if re.search(r"\b(?:" + expr + r")\b", text):
                return field
    return topic


THING = r"[a-z][a-z0-9-]*(?: [a-z][a-z0-9-]*){0,3}"
ATTRIBUTE_VALUE = r"([\w][\w '’-]{0,69})"
DISCUSS = re.compile(rf"(?:let's|let us|(?:can|could|shall) we|i'd like to) (?:talk (?:a (?:little|bit) )?about|chat about|discuss) ({THING})")
DISCUSSION_PROMPTS = {
    "music": ("What kind of music do you listen to?", "What do you enjoy about that music?"),
    "movies": ("What was the last movie you enjoyed?", "What did you like about it?"),
    "books": ("What are you reading these days?", "Would you recommend it? What do you like about it?"),
    "sports": ("Which sport do you enjoy watching or playing?", "How did you get interested in it?"),
    "food": ("What's a dish you really enjoy?", "When do you usually have it?"),
    "travel": ("Where would you like to go next?", "What would you like to do there?"),
}


def _preference_key(left, right):
    return "prefer " + " or ".join(sorted((left.lower(), right.lower())))


def _store_attribute(memory, key, value):
    if len(key) > 95 or len(value) > 96:
        return
    entries = memory["attributes"]
    entries.pop(key, None)
    if len(entries) == 24:
        entries.pop(next(iter(entries)))
    entries[key] = value


PET = {"dog","cat","kitten","puppy","hamster","rabbit","bird","parrot","fish","turtle","guinea pig","pony"}
AGE_DURATION = r"(?:\d{1,2}|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen)(?: and a half)?"


def _attribute_statement(memory, clause, reason):
    line = re.sub(r"^(?:(?:actually|well|now)[, ]+)+", "", clause, flags=re.I).strip(" .!")
    waiting = memory["awaiting"]
    learning = re.fullmatch(r"i(?:(?: am|'m) (?:learning|studying|practising|practicing)| (?:learn|study|practi[cs]e)) english", line, re.I)
    if learning or (waiting == "learning_reason" and not line and reason):
        motivation = reason.strip(" .!?")
        if not motivation or len(motivation) > 96:
            memory["awaiting"] = "learning_reason"
            return "What made you decide to learn English?"
        _store_attribute(memory, "learning english reason", motivation)
        if re.search(r"\b(?:travel|trip|visit|abroad)\b", motivation, re.I):
            memory["awaiting"] = "travel_destination"
            return "Where would you like to travel?"
        memory["awaiting"] = ""
        return "Knowing your goal helps. What is one conversation you would like to practise in English?"
    if waiting == "travel_destination":
        destination = re.fullmatch(r"(?:I(?:'d| would) like to (?:visit |go to |travel to )|I want to (?:visit |go to |travel to )|[Tt]o )?([A-Z][a-z]+(?: [A-Z][a-z]+){0,2})",line)
        if destination and destination[1] not in ("Hello", "Yes", "No", "Thanks"):
            place = destination[1]
            _store_attribute(memory, "travel destination", place)
            memory["awaiting"] = ""
            return f"You'd like to go to {place}. One useful travel question is “Where is the station?”"
    if waiting == "pet_age" and memory["entity"]:
        age = re.fullmatch(rf"(?:(?:he|she|it)(?: is|'s) |(?:about |around ))?({AGE_DURATION})(?: (years?|months?|weeks?)(?: old)?)?", line, re.I)
        if age:
            amount, units = age[1].lower(), age[2]
            value = amount + " " + (units.lower() if units else "year" if amount in ("1","one") else "years") + " old"
            entity = memory["entity"]
            name = memory["attributes"].get(entity + "'s name", "Your " + entity)
            _store_attribute(memory, entity + "'s age", value)
            memory["awaiting"] = ""
            return f"{name} is {value}. Thanks for telling me about your {entity}."
    weekend = re.fullmatch(r"i(?:(?:'m| am) (?:planning|going)| plan) to ([\w '’-]{1,68}?)(?: this weekend| over the weekend)", line, re.I)
    if weekend:
        plan = weekend[1].strip()
        _store_attribute(memory, "weekend plan", plan)
        memory["attributes"].pop("weekend companion", None)
        memory["awaiting"] = "weekend_company"
        return f"You're planning to {plan} this weekend. Who's joining you?"
    if memory["awaiting"] == "weekend_company":
        who = re.fullmatch(r"(?:with )?(my (?:[a-z]+ ){0,2}(?:friends?|sister|brother|family|parents?|colleagues?)|nobody|no one|just me|alone)", line, re.I)
        if who:
            company = re.sub(r"^my ", "your ", who[1].lower())
            company = "on your own" if company in ("nobody", "no one", "just me", "alone") else "with " + company
            _store_attribute(memory, "weekend companion", company)
            memory["awaiting"] = ""
            return f"You're going {company}. Enjoy your weekend!"
    options = re.fullmatch(rf"I (?:now )?prefer ({THING}) (?:to|over|rather than) ({THING})", line, re.I)
    if options:
        a, b = options.groups()
        _store_attribute(memory, _preference_key(a, b), a)
        return f"You prefer {a} to {b}."
    named = re.fullmatch(rf"(?:I have (?:a|an) ({THING}) (?:named|called)|my ({THING}) (?:is named|is called|goes by)) {ATTRIBUTE_VALUE}", line, re.I)
    prop = re.fullmatch(rf"my ({THING})'s ({THING}) is {ATTRIBUTE_VALUE}", line, re.I)
    fav = re.fullmatch(rf"my favou?rite ({THING}) is {ATTRIBUTE_VALUE}", line, re.I)
    if named:
        key, value = (named[1] or named[2]).lower() + "'s name", named[3]
    elif prop:
        key, value = f"{prop[1].lower()}'s {prop[2].lower()}", prop[3]
    elif fav:
        key, value = "favorite " + fav[1].lower(), fav[2]
    else:
        return None
    _store_attribute(memory, key, value)
    if key.endswith("'s name") and key[:-7] in PET:
        memory["entity"] = key[:-7]
        memory["awaiting"] = "pet_age"
        return f"How old is {value}?"
    return f"Your {key} is {value}."


def _attribute_question(memory, norm):
    entries = memory["attributes"]
    line = re.sub(r"^(?:do you (?:know|remember)|can you remember|could you tell me) ", "", norm)
    if line in ("why am i learning english","why do i study english","why am i studying english","what is my reason for learning english"):
        reason = entries.get("learning english reason")
        return (_vary(memory, f"You said: “{reason}.”", f"Your reason was “{reason}.”") if reason else
                _vary(memory, "You haven't told me what made you decide to learn English.", "What got you interested in learning English?"))
    if line in ("where do i want to travel","where would i like to go","where did i say i wanted to go"):
        destination = entries.get("travel destination")
        return (_vary(memory, f"You'd like to go to {destination}.", f"{destination} is the place you mentioned.") if destination else
                _vary(memory, "You haven't named a destination yet.", "Where would you most like to travel?"))
    age = re.fullmatch(rf"how old is (?:my )?({THING})", line)
    if age:
        for key, name in entries.items():
            if key.endswith("'s name") and age[1] in (key[:-7], name.lower()):
                value = entries.get(key[:-7] + "'s age")
                return (_vary(memory, f"{name} is {value}.", f"You said {name} was {value}.") if value else
                        _vary(memory, f"You haven't told me how old {name} is.", f"How old is {name}?"))
    if line in ("who am i going with this weekend", "who's coming with me this weekend", "who is joining me this weekend"):
        company = entries.get("weekend companion")
        return (_vary(memory, f"You're going {company}.", f"You said you'd go {company}.") if company else
                _vary(memory, "You haven't said who's coming.", "Who's joining you this weekend?"))
    if line in ("what am i doing this weekend", "what are my plans for the weekend", "what is my weekend plan", "what did i plan for the weekend"):
        plan = entries.get("weekend plan")
        return (_vary(memory, f"You're planning to {plan} this weekend.", f"You said you'd like to {plan} this weekend.") if plan else
                _vary(memory, "You haven't told me your weekend plans yet. What are you planning to do?", "What have you got planned for the weekend?"))
    if line in ("what can i do this weekend", "what should i do this weekend", "any ideas for the weekend"):
        interest = memory["facts"].get("interest")
        if interest:
            return _vary(memory, f"You mentioned {interest}. Could you spend an hour on that with a friend this weekend?",
                         f"How about making time for {interest}? Who would you invite?")
        return _vary(memory, "You could visit a park, cook a new dish, or call a friend. Which would you enjoy?",
                     "How about a walk somewhere new, or a meal with a friend? What sounds good?")
    if line in ("what are you doing this weekend", "what are your plans for the weekend", "what will you do this weekend"):
        return _vary(memory, "I don't make weekend plans myself. What would you like to do this weekend?",
                     "I have no weekend plans. What's on your list?")
    comparison = re.fullmatch(rf"(?:which (?:one )?do i prefer[:, ]+|do i prefer )({THING}) or ({THING})", line)
    if comparison:
        a, b = comparison.groups()
        value = entries.get(_preference_key(a, b))
        return (_vary(memory, f"You prefer {value}.", f"You said you'd choose {value}.") if value else
                _vary(memory, f"You haven't told me whether you prefer {a} or {b}.", f"Which do you like better, {a} or {b}?"))
    likes = re.fullmatch(rf"(?:do i|whether i) (?:like|enjoy) ({THING})", line)
    if likes:
        value = likes[1]
        response = entries.get("like " + value)
        if response:
            if response == "yes":
                return _vary(memory, f"Yes. You said you like {value}.", f"Yes, you mentioned liking {value}.")
            return _vary(memory, f"No. You said you don't like {value}.", f"No, you mentioned disliking {value}.")
        return _vary(memory, f"You haven't said whether you like {value}.", f"Do you like {value}? You haven't said yet.")
    fav = re.fullmatch(rf"(?:what(?:'s| is)|who(?:'s| is)) my favou?rite ({THING})|which ({THING}) do i (?:like best|like most|prefer)", line)
    prop = re.fullmatch(rf"(?:what(?:'s| is)|who(?:'s| is)) my ({THING})'s ({THING})", line)
    name = re.fullmatch(rf"(?:what(?:'s| is) the name of my ({THING})|what (?:do i call|did i (?:name|call)) my ({THING})|what is my ({THING}) called)", line)
    embedded = re.fullmatch(rf"what my ({THING})'s ({THING}) is", line)
    if fav:
        key = "favorite " + (fav[1] or fav[2])
    elif prop or embedded:
        matched = prop or embedded
        key = f"{matched[1]}'s {matched[2]}"
    elif name:
        key = (name[1] or name[2] or name[3]) + "'s name"
    else:
        return None
    if key in entries:
        return _vary(memory, f"Your {key} is {entries[key]}.", f"You told me your {key} is {entries[key]}.", f"It's {entries[key]}.")
    return None


def _remembered_detail(memory, norm):
    if norm in ("what don't i like", "what do i dislike", "what did i say i dislike"):
        return (_learner_fact(memory, "dislike", memory["facts"]["dislike"]) if "dislike" in memory["facts"] else
                _vary(memory, "You haven't told me about that yet.", "What do you dislike?"))
    if re.fullmatch(r"who (?:did i (?:go|play|meet|have lunch|have dinner) with|was i with)", norm):
        event = memory["facts"].get("day", "")
        match = re.search(r"\bwith (.+?)(?: today| yesterday| last (?:night|weekend))?$", event, re.I)
        if match:
            companion = re.sub(r"^my\b", "your", match[1], flags=re.I)
            return _vary(memory, f"You were with {companion}.", f"You said you went with {companion}.")
        return _vary(memory, "You haven't told me who was with you.", "Who joined you?")
    if re.fullmatch(r"where did i go(?: today| yesterday| last weekend)?", norm):
        event = memory["facts"].get("day", "")
        match = re.search(r"\b(?:went|walked|ran) to (.+?)(?: with | today| yesterday| last (?:night|weekend)|$)", event, re.I)
        return (_vary(memory, f"You went to {match[1]}.", f"The place you mentioned was {match[1]}.") if match else
                _vary(memory, "You haven't told me where you went.", "Where did you go?"))
    if re.match(r"why (?:do|did|am|was) i\b", norm):
        for field, value in memory["facts"].items():
            if value.lower() in norm:
                reason = memory["reasons"].get(field)
                return (_vary(memory, f"You said: “Because {reason}.”", f"The reason you gave was “{reason}.”") if reason else
                        _vary(memory, "You told me about it, but you haven't said why.", "What was your reason?"))
    return None


def _generated_reply(memory, plan, basis, question):
    # The semantic plan stays fixed when we select another surface form.
    if basis == "chat":
        plan = [replace(fact, subject=re.sub(r"^my ", "your ", fact.subject, flags=re.I),
                        object=re.sub(r"^my ", "your ", fact.object, flags=re.I)) for fact in plan]
    options = (" ".join(realize(fact, variant=i) for fact in plan) for i in range(3))
    text = _vary(memory, *options, key=repr(plan))
    reply = _reply(memory, text, source="knowledge", topic="", awaiting="")
    if len(plan) == 1:
        fact = plan[0]
        anchors = []
        for arg in (fact.subject, fact.object):
            name = re.sub(r"^(?:a|an|the) ", "", arg.lower())
            if re.search(r"(?<!\w)" + re.escape(name) + r"(?!\w)", question):
                anchors.append(name)
        focus = memory["focus"]
        if len(anchors) == 1 and len(question) <= 400:
            focus.update(question=question, anchor=anchors[0])
        if basis == "world" and fact.relation in {"capital", "uses_currency"} and fact.polarity is not False:
            focus["country"] = fact.subject
    return {**reply, "generation": "local", "basis": basis}


def _followup_question(question, focus):
    if focus.get("country"):
        country = focus["country"].lower()
        if question in ("what about the currency", "what currency do they use", "what currency is used there",
                        "what currency do they use there", "what currency would i use there"):
            return "what is the currency of " + country
        if question in ("what about its capital", "what's its capital", "what is its capital"):
            return "what is the capital of " + country
    new = re.fullmatch(r"(?:and )?(?:what about|how about) ([a-z][a-z '-]{0,62})", question)
    if (new and focus.get("question") and focus.get("anchor")
            and not re.match(r"(?:you|me|us|your|my|it|that|this|them)\b", new[1])):
        return re.sub(r"(?<!\w)" + re.escape(focus["anchor"]) + r"(?!\w)", new[1],
                      focus["question"], count=1)
    return question


def _question(memory, clause, lookup, original_turn=None):
    norm = question_body(clause)
    if lookup and re.search(r"\w", clause):
        answer = lookup(clause)
        original = answer.get("question", clause) if isinstance(answer, dict) else clause
        answer = answer.get("answer") if isinstance(answer, dict) else answer
        if isinstance(answer, str) and answer:
            return _learned_reply(memory, answer, original)
    if original_turn is not None:
        travel = world_reasoning.answer(original_turn)
        if travel:
            return _generated_reply(memory, travel, "world", norm)
    norm = _followup_question(norm, memory["focus"])
    if asks_about_question_scope(norm):
        answer = _vary(memory,
                       "You can ask me anything. I can help with English, remember what you tell me in this chat, and answer some factual questions. If I don't know, I'll tell you.",
                       "Try asking what a word means, or ask me about something you told me. Some questions are outside what I know. You can teach me an answer to use next time.",
                       "I know some facts and can practise English with you. If a question is new to me, you can give me an answer to remember.",
                       key="question_scope")
        return _reply(memory, answer, topic="", awaiting="")
    discussion = DISCUSS.fullmatch(norm)
    if discussion and len(discussion[1]) <= 80:
        subject = discussion[1]
        _store_attribute(memory, "discussion topic", subject)
        prompts = DISCUSSION_PROMPTS.get(subject if subject != "sport" else "sports")
        prompt = prompts[0] if prompts else f"What interests you most about {subject}?"
        return _reply(memory, _vary(memory, prompt, f"What would you like to tell me about {subject}?",
                                     f"What's your own experience with {subject}?"), topic="", awaiting="discuss")
    recall = re.fullmatch(rf"what (?:did i (?:tell you|say)|have i (?:told you|said)) about ({THING})", norm)
    if recall:
        detail = memory["attributes"].get("said about " + recall[1])
        answer = (_vary(memory, f'You said, “{detail}.”', f'Your words were “{detail}.”') if detail else
                  _vary(memory, f"You haven't told me what you think about {recall[1]} yet.", f"What do you think about {recall[1]}?"))
        return _reply(memory, answer, awaiting="")
    if norm in ("what's up", "what is up", "what's new", "what is new"):
        return _reply(memory, _vary(memory, "I'm ready to chat. What's new with you?", "I'm here for a chat. How's your day going?"), topic="day", awaiting="day")
    if norm in ("what's that", "what is that", "what's it", "what is it", "what does that mean", "what does it mean"):
        word = memory["attributes"].get("practice word")
        if word and memory["awaiting"] in {"word_sentence", "practice_word"} and (definition := _explain_word(memory, word)):
            return _reply(memory, definition, source="knowledge")
        return _reply(memory, _vary(memory, "Which word or phrase would you like me to explain?", "What word are you asking about?"), topic="", awaiting="practice_word")
    if norm in ("what's next", "what is next"):
        return _reply(memory, _vary(memory, "We can keep chatting. What would you like to practise next?",
                                     "What shall we work on now?"), topic="", awaiting="")
    facts = session_reasoning.answer(memory["relations"], norm)
    if facts:
        return _generated_reply(memory, facts, "chat", norm)
    facts = world_reasoning.answer(norm)
    if facts:
        return _generated_reply(memory, facts, "world", norm)
    facts = lexical_reasoning.answer(norm)
    if facts:
        if len(facts) == 1 and facts[0].relation == "similar" and facts[0].subject in MEANINGS:
            word = facts[0].subject
            facts = [*facts, Fact("definition", word, MEANINGS[word][0])]
        return _generated_reply(memory, facts, "wordnet", norm)
    knowledge = _knowledge(memory, norm)
    if knowledge:
        return _reply(memory, knowledge, source="knowledge", topic="", awaiting="")
    detail = _attribute_question(memory, norm) or _remembered_detail(memory, norm)
    if detail:
        return _reply(memory, detail, awaiting="")
    if re.search(r"\b(?:grammar|грамматик\w*|разница|почему|when (?:do|should)|how (?:do|should) (?:i|you) (?:say|use)|why|правило|difference between)\b", norm):
        result = tutor_search.lookup(clause)
        if not result["found"] and re.search(r"\ba (?:and|or|или|и) an\b", norm):
            result = tutor_search.lookup("a or an")
        if result["found"]:
            examples = [item["en"] for item in result["examples"]]
            example = _vary(memory, *examples, f'Try saying “{examples[0]}”', key="grammar " + result["answer"])
            return _reply(memory, example, result["answer"], source="grammar", topic="", awaiting="")
    reciprocal = norm.removeprefix("and ")
    if reciprocal in ("you", "what about you", "how about you", "what's yours", "what is yours", "а ты", "а у тебя"):
        topic = memory["topic"]
        if topic:
            return _reply(memory, _partner_answer(memory, topic, ask=False), topic=topic, awaiting=topic if topic not in memory["facts"] else "")
    if reciprocal in ("what about me", "how about me", "what about mine") and memory["topic"]:
        topic = memory["topic"]
        value = memory["facts"].get(topic)
        if value:
            return _reply(memory, _learner_fact(memory, topic, value), topic=topic, awaiting="")
        return _reply(memory, _ask_for_fact(memory, topic), topic=topic, awaiting=topic)
    if norm in ("what do you remember about me", "what do you know about me", "what have i told you about myself"):
        facts = memory["facts"]
        if facts:
            response = " ".join(_learner_fact(memory, field, value) for field, value in facts.items())
        else:
            response = _vary(memory, "You haven't told me about yourself yet.", "What would you like me to know about you?")
        return _reply(memory, response, topic="", awaiting="")
    if norm in ("how's it going", "how are things", "how are you doing today"):
        return _reply(memory, _partner_answer(memory, "mood", ask=True), topic="mood", awaiting="mood")
    if re.fullmatch(r"(?:can|do) you (?:speak|teach|understand) english(?: (?:well|fluently))?|"
                    r"(?:what|which) languages? (?:do|can) you (?:speak|teach)", norm):
        return _reply(memory, _vary(memory, "I speak English. We can practise together. What would you like to talk about?",
                                    "Yes, we can have a conversation in English. Pick a topic you enjoy.",
                                    "English is the language I can help you practise. Shall we start with your day?"),
                      topic="", awaiting="")
    if norm in ("can you hear me", "did you hear me", "are you there"):
        return _reply(memory, _vary(memory, "I got your message. What would you like to say?", "I'm here. What would you like to talk about?"), topic="", awaiting="")
    physical = re.fullmatch(r"can you (swim|dance|ski|skate|run|ride a bike|play tennis|play football)", norm)
    if physical:
        action = physical[1]
        return _reply(memory, _vary(memory, f"I can't {action} myself. If you're practising that question, one possible answer is “I'm learning to {action}.”",
                                    f"I don't have a body, so I can't {action}. Can you {action}?",
                                    f"I can't {action}. How would you answer that question about yourself?"),
                      topic="", awaiting="")
    if norm in ("what do you want", "what would you like", "what would you like to do", "what are you hoping to do"):
        return _reply(memory, _vary(memory, "I'd like to help you get comfortable speaking English. What would you like to talk about?",
                                    "I'd like to practise a conversation with you. Which topic sounds interesting?"),
                      topic="", awaiting="")
    if re.fullmatch(r"are you (?:very |really )?(?:hungry|thirsty)", norm):
        _store_attribute(memory, "discussion topic", "food" if norm.endswith("hungry") else "drinks")
        return _reply(memory, _vary(memory, "I don't need food or drinks. What do you usually have when you feel that way?",
                                    "I don't feel hunger or thirst. What sounds good to you right now?", key=norm.split()[-1]),
                      topic="", awaiting="discuss")
    if re.fullmatch(r"are you (?:very |really )?(?:tired|sleepy|exhausted|ready|awake)", norm):
        return _reply(memory, _vary(memory, "I'm ready to talk. How are you feeling?", "I'm here and ready to practise. How about you?"), topic="mood", awaiting="mood")
    intent = dialog._intent(norm, MODEL, _features)
    about_someone = re.search(r"\b(?:my|your) (?:old |new |best )?(?:friend|neighbou?r|boss|cousin|dog|cat|teacher|uncle|brother|sister|mother|father|child|parents?|colleagues?)\b", norm)
    if about_someone:
        intent = "other"
    if intent in TEACHING:
        answer, waiting = TEACHING[intent]
        alternatives = {
            "practice": ("Choose one thing you did today and tell me about it. Try using the past tense.", "Let's practise with a real example. What happened to you today?"),
            "vocabulary": ("Pick a word you want to remember. We'll use it in a sentence about you. Which word shall we try?", "Which new word would you like to use today? Let's put it in a sentence together."),
            "ability": ("We can talk about you, practise English questions, or work on vocabulary. You can also teach me an answer.", "Tell me about your day or ask me something in English. I can use details you've shared in this chat."),
        }
        answer = _vary(memory, answer, *alternatives[intent])
        return _reply(memory, answer, topic=waiting if waiting in FIELDS else "", awaiting=waiting)
    # Do not turn questions about a different person or a city/job attribute
    # into autobiographical answers simply because the words look familiar.
    personal = re.search(r"\b(?:you|your|my|i|me|ты|теб[ея]|тво\w*|мне|меня|мо[йёяеи]|я)\b", norm)
    unrelated = re.search(r"\b(?:what if|birthday|tomorrow|weather|temperature|population|postal|area code|address of)\b", norm)
    if intent in FIELDS and personal and not unrelated:
        field = _own_field(intent, norm)
        is_self = re.search(r"\b(?:my|i|мне|меня|мо[йёяеи]|я)\b", norm)
        if ("your" in norm.split() and "my" not in norm.split()) or re.search(r"\bi (?:call|address) you\b", norm):
            is_self = False
        if is_self:
            value = memory["facts"].get(field)
            if value:
                return _reply(memory, _learner_fact(memory, field, value), topic=field, awaiting="")
            return _reply(memory, _ask_for_fact(memory, field), topic=field, awaiting=field)
        return _reply(memory, _partner_answer(memory, field, ask=True), topic=field, awaiting=field)
    hint = "Чтобы научить тренажёр, скажи «Remember this answer», затем продиктуй ответ. Можно также написать «Запомни ответ: …»."
    if re.search(r"\b(?:weather|forecast|latest|news|price today)\b", norm):
        message = _vary(memory, "I don't have live data for that question.", "I'd need current information to answer that.",
                        "I can't verify that with the information I have here.", key="live " + norm)
    else:
        message = _vary(memory, "I don't know that one yet. If you'd like to teach me, say “Remember this answer.”",
                        "I don't have an answer to that yet. Do you know it?",
                        "That's still an open question for me. You can teach me the answer.", key="unknown " + norm)
    return _reply(memory, message, hint,
                  source="unknown", understood=False, unanswered=clause)


def turn(text, memory=None, *, lookup=None):
    if not isinstance(text, str) or not 1 <= len(text.strip()) <= 400:
        raise ValueError("Введи реплику от 1 до 400 символов.")
    memory = _memory(memory)
    awaiting = memory["awaiting"]
    text = _clean(text)
    if not text.isprintable():
        raise ValueError("Реплика должна содержать обычный текст.")
    norm = text.lower().strip(" .!?")
    if lookup and re.search(r"\w", text):
        answer = lookup(text)
        original = answer.get("question", text) if isinstance(answer, dict) else text
        answer = answer.get("answer") if isinstance(answer, dict) else answer
        if isinstance(answer, str) and answer:
            return _learned_reply(memory, answer, original)
    if re.fullmatch(r"(?:(?:can|could|would) you (?:please )?)?(?:repeat(?: (?:that|it|please))?|"
                    r"say (?:that|it) (?:again|once more))(?: please)?", norm):
        focus = memory["focus"]
        replay = _reply(memory, memory["last"] or start()["text"], unanswered=memory["unanswered"])
        memory["focus"] = focus
        return replay
    wordings = english_rephrase.variants(text)
    if wordings:
        return {**_reply(memory, _vary(memory, *wordings), source="grammar", topic="", awaiting=""),
                "generation": "syntax"}
    if norm in ("hello", "hi", "hey", "good morning", "good evening", "привет"):
        name = memory["facts"].get("name")
        greeting = ("Hi, " + name + "!" if name else "Hi!") + " What's on your mind?"
        return _reply(memory, _vary(memory, greeting, "Hello! What would you like to talk about?", "Good to hear from you. How are you today?"), topic="", awaiting="")
    if norm in ("thanks","thank you","thanks a lot","спасибо"):
        return _reply(memory, _vary(memory, "You're welcome!", "My pleasure!", "Anytime."))
    if norm in ("bye","goodbye","see you later"):
        return _reply(memory, _vary(memory, "Goodbye! Come back whenever you'd like to talk.", "See you next time!", "Bye for now."), topic="", awaiting="")
    # Read each clause with its own subject. A fact and a follow-up question
    # may arrive in a single human turn, in either order.
    boundaries = (r"[!?]+\s+(?=\w)|[.;,]\s+(?=(?:i\b|my\b|and you|what|where|how|can|do|who))|"
                  r"\s+(?:and|but)\s+(?=(?:i\b|my\b|what|where|how|do|you\s*[?!.]*$))")
    clauses = [clause for part in session_reasoning.split_statements(text)
               for clause in re.split(boundaries, part, flags=re.I)]
    updates, question, new_attribute, relations_added = [], None, None, False
    for clause in clauses:
        clause = clause.strip(" ,;")
        if len(clauses) > 1 and clause.lower().strip("!.?") == "you":
            clause = "And you?"
        body = question_body(clause)
        if (clause.endswith("?") or re.match(QUESTION_START + r"\b", body) or asks_about_question_scope(body)
                or re.match(r"^(?:give me|list|name (?:an?|two|three|some)|convert|compare|define|explain|on which)\b", body)):
            question = clause
            continue
        parts = re.split(r"\bbecause\s+", clause, maxsplit=1, flags=re.I)
        statement, reason = parts[0], parts[1] if len(parts) > 1 else ""
        attribute = _attribute_statement(memory, statement, reason)
        if attribute:
            new_attribute = attribute
        fact = _fact(statement, memory["awaiting"] if len(clauses) == 1 else "")
        if fact:
            key, value = fact
            if memory["facts"].get(key) != value:
                memory["reasons"].pop(key, None)
            if reason.strip(" .!?") and len(reason) <= 120:
                memory["reasons"][key] = reason.strip(" .!?")
            opposite = "interest" if key == "dislike" else "dislike" if key == "interest" else None
            if opposite and memory["facts"].get(opposite, "").lower() == value.lower():
                memory["facts"].pop(opposite)
                memory["reasons"].pop(opposite, None)
            if key in ("interest", "dislike") and re.fullmatch(THING, value, re.I):
                _store_attribute(memory, "like " + value.lower(), "yes" if key == "interest" else "no")
            memory["facts"][key] = value
            memory["topic"] = key
            updates.append(fact)
        relation = session_reasoning.extract_statement(clause, memory["relations"])
        if relation:
            moved = bool(re.search(r"\b(?:now|actually)\b", clause, re.I))
            session_reasoning.remember(memory["relations"], relation, new_location=moved)
            relations_added = True
    if question:
        return _question(memory, question, lookup if len(clauses) > 1 else None,
                         text if len(clauses) > 1 else None)
    subject = memory["attributes"].get("discussion topic")
    if subject and awaiting == "discuss" and len(text) <= 96 and re.search(r"\w", text):
        _store_attribute(memory, "said about " + subject, text.rstrip(" .!?"))
        if not updates and not new_attribute:
            prompts = DISCUSSION_PROMPTS.get(subject if subject != "sport" else "sports")
            return _reply(memory, prompts[1] if prompts else "What makes you say that?", awaiting="discuss_reason")
    practice_word = memory["attributes"].get("practice word")
    if awaiting == "word_sentence" and practice_word and re.search(r"\b" + re.escape(practice_word) + r"\b", norm):
        return _reply(memory, f'You used “{practice_word}” in a sentence. Is there another word you would like to practise?',
                      topic="", awaiting="practice_word")
    if updates:
        return _acknowledge(memory, updates)
    if new_attribute:
        return _reply(memory, new_attribute, topic="", awaiting=memory["awaiting"] if memory["awaiting"] in
                      ("weekend_company", "learning_reason", "travel_destination", "pet_age") else "")
    if relations_added:
        return _reply(memory, _vary(memory, "Got it.", "I'll remember that in this chat.", "Okay, I've got that."),
                      topic="", awaiting="")
    knowledge = _knowledge(memory, text)
    if knowledge:
        return _reply(memory, knowledge, source="knowledge", topic="", awaiting="")
    if memory["awaiting"] == "practice_word":
        term = re.fullmatch(r"(?:(?:i(?:'d| would) like to practi[cs]e )?(?:the (?:word|phrase) |an? )?)" + _TERM, norm)
        if term and (definition := _explain_word(memory, term[1])):
            _store_attribute(memory, "practice word", term[1])
            return _reply(memory, definition + " Can you use it in a sentence?", source="knowledge", awaiting="word_sentence")
    if subject and awaiting == "discuss_reason":
        return _reply(memory, f"What else would you like to tell me about {subject}?", awaiting="discuss")
    if memory["awaiting"] == "detail" and memory["topic"] in FIELDS and norm.startswith("because ") and len(norm) <= 120:
        memory["reasons"][memory["topic"]] = text[8:].strip(" .!?")
        return _reply(memory, "That makes sense. Thanks for explaining. " + PROMPTS["day"], awaiting="day")
    if memory["awaiting"] == "detail" and re.match(r"^(?:with |at |every |on |once |twice |my friends? |it (?:is|was|makes)|it's |i usually )", norm):
        return _reply(memory, f"Thanks for telling me. {PROMPTS['day']}" if memory["topic"] != "day" else
                      "Thanks for sharing that. How did it make you feel?", awaiting="day" if memory["topic"] != "day" else "mood")
    return _reply(memory, _vary(memory, "I didn't quite follow that. Could you say it another way?",
                                "Could you explain what you mean in a few more words?", key="unclear " + norm),
                  "Попробуй уточнить, о ком или о чём ты говоришь, или научи тренажёр своему варианту ответа.",
                  source="unknown", understood=False)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("train", "eval"))
    action = cli.parse_args().action
    data = json.loads(DATA.read_text())
    if action == "train":
        dialog._fit_intents(data, MODEL, _features)
    else:
        rows = dialog._rows(data["test"])
        wrong = [(line, label, prediction) for line,label in rows
                 if (prediction := dialog._intent(line, MODEL, _features)) != label]
        print(f"Вопросы на отложенных письменных примерах: {len(rows)-len(wrong)}/{len(rows)}")
        for item in wrong:
            print(" · ".join(item))


if __name__ == "__main__":
    main()
