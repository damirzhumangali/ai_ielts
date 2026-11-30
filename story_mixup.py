"""Comic asides for an explicitly stated case of mistaken identity in a story."""
import re

from conversation import _vary
from coach_situation_joke import _find, _PET, nickname_scene


# The two complements have different jobs. Keep their order even if the
# narrator isn't the person who made the mistake.
_MIXUP = {
    "en": re.compile(r"\b(?:mistook|had mistaken) (?P<real>[^,.!?;]{1,65}?) for (?P<apparent>[^,.!?;]+)", re.I),
    "ru": re.compile(r"\b(?:принял[аи]?|принимал[аи]?|приняв) (?P<real>[^,.!?;]{1,65}?) за (?P<apparent>[^,.!?;]+)", re.I),
}
_PASSIVE = {
    "en": re.compile(r"(?:^|[.!;]\s+|\bbut )(?P<real>I|we|(?:my|our|the|a|an) [A-Za-z'-]+(?: [A-Za-z'-]+){0,3}?) "
                     r"(?:got|was|were) mistaken for (?P<apparent>[^,.!?;]+)", re.I),
    "ru": re.compile(r"\b(?P<real>меня|нас|(?:мой|мою|моего|наш|нашу|нашего) [а-яё-]+(?: [а-яё-]+){0,2}?) "
                     r"(?:(?:все|там|поначалу|даже|тоже) )*приняли за (?P<apparent>[^,.!?;]+)", re.I),
}
_REVEAL = {
    "en": re.compile(r"\b(?:thought|assumed|was sure) (?:it|that|this) was (?P<apparent>[^,.!?;]{1,55}?)[,.!; ]+"
                     r"(?:but |when )?(?:it (?:was actually|was really|turned out to be)|in fact it was) (?P<real>[^,.!?;]+)", re.I),
    "ru": re.compile(r"\b(?:думал[аи]?|подумал[аи]?|решил[аи]?),? (?:что )?это (?P<apparent>[^,.!?;]{1,55}?)[,.!; ]+"
                     r"(?:а |но )?(?:на самом деле это|оказалось,? (?:что )?это|это оказал(?:ся|ась|ось|ись)) (?P<real>[^,.!?;]+)", re.I),
}
_NOUN_TAIL = re.compile(r"\s+(?:during|when|before|after|at|until|near|while|because|and|but|who|which|that|"
                        r"пока|когда|перед|возле|вчера|потому|затем|потом|и|но|хотя|котор\w*)\b", re.I)
_UNASSERTED = re.compile(r"\b(?:if|unless|almost|nearly|maybe|perhaps|might|could|would|never|not|nobody|no one|without|"
                         r"если|может быть|чуть не|едва не|почти|не|бы|вряд ли|никогда|представь)\b|n['’]t\b", re.I)
_SERIOUS = re.compile(r"\b(?:death|died|dead|hurt|injur\w*|surgery|cancer|ambulance|hospital\w*|funeral|grief|"
                      r"poison\w*|medicine|allerg\w*|weapon|gun|knife|victim|abuse\w*|danger\w*|"
                      r"умер\w*|погиб\w*|болезн\w*|лечени\w*|больниц\w*|скорую|похорон\w*|ранен\w*|"
                      r"травм\w*|аллерги\w*|отрав\w*|лекарств\w*|оружи\w*|нож\w*|опасн\w*)\b", re.I)
_UNRESOLVED = re.compile(r"^(?:it|that|this|them|her|him|something|someone|one|these|those|"
                         r"он[аои]?|его|е[её]|их|это|что-то|кого-то|кто-то|такое)$", re.I)
_PROP = re.compile(r"\b(?:toys?|cardboard|wooden|plastic|knitted|rubber|boxes|box|props?|hats?|scarves|bags?|mugs?|"
                   r"bottles?|lamps?|bowls?|spoons?|umbrellas?|cushions?|balls?|зонт\w*|коробк\w*|"
                   r"игруш\w*|картон\w*|деревянн\w*|пластик\w*|резинов\w*|шапк\w*|сумк\w*|"
                   r"кружк\w*|ламп\w*|ложк\w*|шарф\w*|подушк\w*|мяч\w*)\b", re.I)

# Each imagined consequence belongs to the mistaken identity, not to the
# object itself. Use a broad physical-disguise reading for unfamiliar objects.
_USES = (
    (r"\b(?:desserts?|cakes?|brownies?|cookies?|biscuits?|doughnuts?|donuts?|muffins?|chocolates?|pastr\w*|"
     r"десерт\w*|пирож\w*|торт\w*|булоч\w*|печень\w*|пончик\w*|шоколад\w*|кекс\w*)\b",
     ("Хорошо, что меню пока печатать не начали.", "В меню я бы всё-таки оставил мелким шрифтом состав."),
     ("I'd give the dessert menu a very careful second read.", "I might skip seconds if that's on the dessert trolley.")),
    (r"\b(?:singers?|buskers?|musicians?|performers?|actors?|пев\w*|певиц\w*|музыкант\w*|артист\w*|акт[её]р\w*)\b",
     ("Ещё минута, и пришлось бы выходить на бис.", "Осталось выучить одно движение — как кланяться на бис."),
     ("One more minute and there'd have been calls for an encore.", "I'd have been backstage practising my bow by then.")),
    (r"\b(?:guides?|экскурсовод\w*|гида?)\b",
     ("Главное теперь случайно не махнуть рукой — ещё вся группа пойдёт следом.", "С таким началом хоть зонтик поднимай и собирай группу."),
     ("One wave in the wrong direction and there goes the whole tour group.", "I'd be very careful where I pointed. The whole tour might follow.")),
    (r"\b(?:waiters?|waitress\w*|baristas?|официант\w*|бариста)\b",
     ("Я бы на всякий случай убрал блокнот, пока у столика не попросили раздельный счёт.", "Тут главное вовремя уйти, пока не попросили счёт."),
     ("I'd hide the notepad before somebody asked for separate bills.", "That's my cue to leave before anyone asks for the bill.")),
    (r"\b(?:microphones?|микрофон\w*)\b",
     ("Теперь даже сказать «раз, раз» хочется шёпотом.", "Проверка звука в этот раз могла удивить звукорежиссёра."),
     ("I'd whisper the 'one, two' at that sound check.", "That would make for an interesting sound check.")),
)
_PERSPECTIVE = {
    "en": {"i": "you", "we": "you", "me": "you", "my": "your", "our": "your", "us": "you", "myself": "yourself"},
    "ru": {"меня": "тебя", "нас": "вас", "мой": "твой", "мою": "твою", "моё": "твоё", "мое": "твоё",
           "мои": "твои", "моего": "твоего", "нашу": "вашу", "наш": "ваш", "наши": "ваши"},
}

_REPORT = re.compile(r"\b(?:ask(?:ed)?(?: me| us)?(?: whether| if)?|called|dubbed|joked|thought|as if|"
                     r"спросил[аи]?|спрашива\w*|назвал[аи]?|пошутил[аи]?|подумал[аи]?|как будто)\b", re.I)
_DISH = re.compile(r"\b(?:soups?|broth|stew|curry|porridge|gravy|sauce|smoothie|"
                   r"суп(?:а|у|ом|е|ы|ов)?|борщ\w*|пюре|бульон\w*|каш[ау]|соус\w*)\b", re.I)
_CUP = re.compile(r"\b(?:flask|thermos|tumbler|mug|coffee cup|coffee pot|beaker|"
                  r"термос\w*|кружк\w*|кофейник\w*|стакан\w*)\b", re.I)
_DRINK = re.compile(r"\b(?:[\w-]+\s+)?(?:lattes?|cappuccinos?|espressos?|macchiatos?|milkshakes?|lemonades?|"
                    r"латте|капучино|эспрессо|(?:молочн\w+ )?коктейл\w*|лимонад\w*)\b", re.I)
_SOUND = re.compile(r"\b(?:(?:one|two|three|four|five|a few|две|три|четыре) )?"
                    r"(?:(?:piano|guitar|violin|flute|trumpet|drum|гитарн\w*|фортепианн\w*) )?"
                    r"(?:notes?|chords?|scales?|tunes?|melod(?:y|ies)|riffs?|violin|piano|flute|trumpet|drums|"
                    r"нот[аыу]|аккорд\w*|мелоди\w*|гамм\w*|скрипк\w*|роял\w*|флейт\w*|пианино)\b", re.I)
_PLAYED = re.compile(r"\b(?:practi[sc]\w*|rehears\w*|play\w*|repeat\w*|kept hitting|sound\w*|hum\w*|sing\w*|sang|"
                     r"игра\w*|репетир\w*|разучива\w*|наигрыва\w*|повторя\w*|звуч\w*)\b", re.I)
_SIGNALS = (
    (r"door ?bell|дверн\w* звон\w*", "doorbell", "дверной звонок", "go and answer the door", "бежать открывать дверь"),
    (r"alarm clock|будильник\w*", "alarm clock", "будильник", "look for the snooze button", "искать кнопку «ещё пять минут»"),
    (r"(?:kitchen |oven )?timer|таймер\w*", "timer", "таймер", "check the oven", "проверять духовку"),
    (r"ringtone|phone (?:ringing|ring)|рингтон\w*", "ringtone", "рингтон", "pick up the phone", "брать трубку"),
)
_BADGE = re.compile(r"\b(?:badge|name ?tag|lanyard|uniform|бейдж\w*|жетон\w*|значок|значка|форму)\b", re.I)
_ENTRANCE = re.compile(r"\b(?:gate|doorway|entrance|(?:front|shop|kitchen) door|(?:front|reception) desk|"
                       r"вход\w*|прихож\w*|двери|дверей|ворот\w*|стойк\w*)\b", re.I)
_SALUTE = re.compile(r"\b(?:salute[ds]?|отда(?:л[аи]?|ёт|ет) (?:ему |ей )?честь|козырнул[аи]?)\b", re.I)
_STAMP = re.compile(r"\b(?:lick(?:ed|ing|s)? (?:the |an? |my |our )?(envelope|letter|stamp|parcel)|"
                    r"(?:лизнул[аи]?|облизал[аи]?|лизнув) (?:сам\w+ )?(конверт|письмо|марку|посылку))\b", re.I)


def _reported_joke(text, ru, memory):
    for report in _REPORT.finditer(text):
        setup, claim = text[:report.start()], text[report.end():]
        dish, drink = _DISH.search(setup), _DRINK.search(claim)
        if dish and drink and (_CUP.search(setup) or re.match(r"\s+(?:it|that|это|его)\b", claim, re.I)):
            name = re.sub(r"^(?:a|an|the|served?|sell|sold|called|it|это|как)\s+", "", drink[0], flags=re.I)
            comparison = re.search(r"\b(?:sold|served|sells|serves|was|as|buy|прода\w*|пода\w*|это|как)\b", claim[:drink.end()], re.I)
            if not comparison and report[0].lower() not in ("called", "dubbed", "назвал", "назвала", "назвали"):
                continue
            lines = ((f"«{name}» звучит как заказ в кофейне. Если уж «{dish[0]}» в меню напитков, то мне с ложкой вместо трубочки.",
                      f"«{name}»! С таким названием за «{dish[0]}» ещё попросят доплату за рисунок на пенке.")
                     if ru else (f"{name[:1].upper() + name[1:]}! If {dish[0]} is on the coffee menu, I'll take mine with a spoon and a little crouton in the foam.",
                                 f"{name[:1].upper() + name[1:]} would look good on the specials board. Finally, a {dish[0]} you can order with latte art."))
            return _vary(memory, *lines, key="story menu " + str(ru))
        if _PLAYED.search(setup) and (sound := _SOUND.search(setup)):
            for pattern, en, russian, action, job in _SIGNALS:
                signal = re.search(r"\b(?:" + pattern + r")\b", claim, re.I)
                if not signal:
                    continue
                # Reporting a fault or explicitly comparing the noise supports
                # the misunderstanding. An unrelated request to borrow a timer does not.
                comparison = re.search(r"\b(?:it was|that was|it sounded like|это|будто)\b", claim[:signal.start()], re.I)
                fault = re.match(r"\s+(?:was |had |kept |is |wasn't |не )?(?:broken|stuck|ring\w*|going off|"
                                 r"слом\w*|звен\w*|заел\w*|заеда\w*)", claim[signal.end():], re.I)
                if comparison or fault or report[0].lower() in ("as if", "как будто"):
                    lines = ((f"«{sound[0]}» в роли сигнала «{russian}»! Мне теперь после каждого повтора {job}?",
                              f"Сигнал «{russian}» получил живое исполнение. Теперь под «{sound[0]}» можно {job}.")
                             if ru else (f"If {sound[0]} can pass for {'an' if en[0] in 'aeiou' else 'a'} {en}, I'd have to {action} after every encore.",
                                         f"The {en} has a live soundtrack! I'd hear {sound[0]} and {action} on cue."))
                    return _vary(memory, *lines, key="story signal " + str(ru))
    return None


def _honorary_job(text, ru, memory):
    pet, names = _find(_PET, text)
    if not pet:
        return None
    en, russian = names
    badge, post = _BADGE.search(text), _ENTRANCE.search(text)
    if badge and post and badge.end() < pet.start() and re.fullmatch(
            r"\s+(?:(?:for|on|onto|для|на)\s+)?(?:(?:my|our|the|his|her|нашей|моей|своей|нашего|своего)\s+)?", text[badge.end():pet.start()], re.I):
        lines = ((f"{russian.capitalize()} на посту, и даже «{badge[0]}» имеется. Я бы на входе предъявил паспорт и съедобный пропуск.",
                  f"При таком пропускном режиме я бы сначала узнал, берёт ли {russian} взятки кормом.")
                 if ru else (f"A {en} on duty at the {post[0]}, complete with a {badge[0]}! I'll keep my ID handy and a treat clipped to it.",
                             f"With a {badge[0]} and a post at the {post[0]}, that {en} could make visitors queue for a sniff check."))
        return _vary(memory, *lines, key="story animal post " + str(ru))
    salute, stamp = _SALUTE.search(text), _STAMP.search(text)
    if salute and stamp and salute.end() < stamp.start() and pet.end() < stamp.start():
        # A response from the animal must be explicit, not a separate human
        # licking an envelope while a pet happens to be nearby.
        animal_action = text[pet.end():stamp.start()]
        if not re.fullmatch(r"[ ,]*(?:(?:respond(?:s|ed)? by|replied by|in return|в ответ|вместо ответа)\s*)?", animal_action, re.I):
            return None
        paper = stamp[1] or stamp[2]
        return (f"{russian.capitalize()} принял честь и поставил мокрую печать. Для «{paper}» чернила всё равно не требовались." if ru else
                f"A salute deserves an official response. The {en} gave the {paper} a wet seal of approval. No ink pad required.")
    return None


def _detail(fragment, language):
    noun = _NOUN_TAIL.split(fragment.strip(), maxsplit=1)[0].strip(" —‘’“”«»\"")
    if not noun or len(noun.split()) > 5 or _UNRESOLVED.fullmatch(noun):
        return ""
    return re.sub(r"\b\w+\b", lambda m: _PERSPECTIVE[language].get(m[0].lower(), m[0]), noun)


_CAST = re.compile(r"\b(?:treat(?:s|ed|ing)?|address(?:ed|es)?|welcome[ds]?|introduced?|promoted?)\s+"
                   r"(?P<en>(?:my|our|the|that) [\w-]+(?: [\w-]+){0,3}?)\s+"
                   r"(?:like|as(?: if it (?:were|was))?|to) (?:an? |the |our |my )?(?P<role>[^,.!?;]{2,55})|"
                   r"\b(?:обраща\w*|разговарива\w*|поздорова\w*) с (?P<ru>[а-яё-]+(?: [а-яё-]+){0,2}?)[, ]+"
                   r"(?:как|словно|будто) с (?P<title>[^,.!?;]{2,45})", re.I)
_OBJECT_CONTEXT = re.compile(r"\b(?:its|it|thing|handmade|home-?made|wooden|cardboard|plastic|broken|battery|"
                             r"механическ\w*|деревянн\w*|самодельн\w*|пластмассов\w*|картонн\w*|слом\w*|устройств\w*|вещь)\b", re.I)
_CREATOR = re.compile(r"\b(?P<actor>I|we|my [a-z-]+|our [a-z-]+|[A-Z][a-z]+) "
                     r"(?:had |actually )?(?:made|built|created|drew|painted|sewed|designed|composed|wrote|sculpted|knitted|carved) "
                     r"(?P<work>[^.,;!?]{2,85})", re.I)
_FALSE_CREDIT = re.compile(r"\b(?:assumed|thought|insisted|believed|guessed) (?:that )?(?:(?:it|that|this) (?:was|had been) "
                          r"(?:(?:made|created|done|painted|written|designed|drawn) )?by (?P<by>[^.,;!?]{2,43})|"
                          r"(?P<made>my [a-z-]+|our [a-z-]+|I|we|[A-Z][a-z]+) (?:had )?(?:made|painted|created|drew|wrote|designed) (?:it|that))\b", re.I)
_LITERAL = re.compile(r"(?:\b(?:said|told (?:me|us)|read|instruct\w*|написано|сказал[аи]?|велел[аи]?|проч[её]л[аи]?)\b[^.!?]{0,24})"
                     r"[«“\"](?P<instruction>[^«»“”\".!?]{3,70})[»”\"]", re.I)
_TOOL = re.compile(r"\b(?:with|using|used|grabbed|took out|достал[аи]?|взял[аи]?|с помощью) "
                  r"(?P<tool>[^,.;!?]{2,55})", re.I)
_LITERAL_MARK = re.compile(r"\b(?:literally|буквально|в прямом смысле)\b", re.I)


def _reinterpret(text, language):
    """Use explicit grammatical roles even for props absent from the topic vocabulary."""
    ru = language == "ru"
    if cast := _CAST.search(text):
        target = _detail(cast["ru"] if ru else cast["en"], language) if bool(cast["ru"]) == ru else ""
        role = _detail(cast["title"] if ru else cast["role"], language) if target else ""
        if target and role and _OBJECT_CONTEXT.search(text):
            if ru:
                return f"С {target} уже здороваются как с {role}. Скоро придётся назначать встречу через секретаря."
            return f"First day as {role} and {target} hasn't even filled in the paperwork. I'd like to see its signature."
    made, credit = _CREATOR.search(text), _FALSE_CREDIT.search(text)
    if not ru and made and credit and made.end("actor") < credit.start() and made.start() < credit.start():
        worker = _detail(made["actor"], language)
        claimed = _detail(credit["by"] or credit["made"], language)
        work = _detail(made["work"][:max(0, credit.start() - made.start("work"))].rstrip(" ,"), language)
        if worker and claimed and work and worker.casefold() != claimed.casefold():
            return (f"I'd put two lines in the credits for {work}. Made by {worker}, "
                    f"autograph requests accidentally forwarded to {claimed}.")
    if quoted := _LITERAL.search(text):
        outcome = text[quoted.end():]
        implement = _TOOL.search(outcome)
        if implement:
            # Either the learner states that it was literal, or the executed
            # action explicitly repeats a content word from the instruction.
            instruction = quoted["instruction"]
            roots = lambda s: {word[:5] for word in re.findall(r"\b[^\W\d_]{4,}\b", s.lower())
                               if word not in {"your", "with", "that", "свой", "этот", "надо"}}
            tool = _detail(implement["tool"], language)
            if tool and (_LITERAL_MARK.search(outcome) or roots(instruction) & roots(outcome[:implement.start()])):
                return (f"К «{instruction}» теперь нужна сноска. Инструмент «{tool}» можно оставить дома." if ru else
                        f"The next edition of “{instruction}” needs a footnote. You can safely leave {tool} at home.")
    return None


def aside(answer, language, memory):
    """React to a concrete case of mistaken identity or a prop with a nickname."""
    # “Asked if” reports what was said. The rest of a hypothetical or a
    # negated report still suppresses a claim that this actually happened.
    asserted = re.sub(r"\b((?:ask(?:ed)?(?: me| us)?|as) )if\b", r"\1whether", answer, flags=re.I)
    if language not in _MIXUP or _SERIOUS.search(answer) or _UNASSERTED.search(asserted):
        return None
    if "?" not in answer or re.search(r"(?:asked|спросил[аи]?)\b[^?]*[«“\"]", answer, re.I):
        if observed := _reported_joke(answer, language == "ru", memory):
            return observed
    if "?" in answer:
        return None
    if scene := _reinterpret(answer, language):
        return scene
    if job := _honorary_job(answer, language == "ru", memory):
        return job
    direct = _MIXUP[language].search(answer) or _PASSIVE[language].search(answer)
    match = direct or _REVEAL[language].search(answer)
    if not match:
        if named := nickname_scene(answer, language == "ru"):
            key, choices, _ = named
            return _vary(memory, *choices, key="IELTS situation " + language + " " + key)
        return None
    actual = _detail(match["real"], language)
    apparent = _detail(match["apparent"], language)
    if not actual or not apparent or actual.casefold() == apparent.casefold():
        return None
    ru = language == "ru"
    if ru:
        if direct:
            opening = f"Выдать {actual} за {apparent} — это ещё уметь надо."
        else:
            # In a reveal the second noun can be instrumental. Reuse the
            # original copula instead of guessing its gender or noun case.
            reveal = answer[match.end("apparent"):match.start("real")].strip(".,;! ")
            reveal = re.sub(r"^(?:а|но)\s+", "", reveal, flags=re.I)
            opening = f"«{apparent}» звучало убедительно. А {reveal} {actual}."
    else:
        opening = f"{actual[0].upper() + actual[1:]} passing for {apparent}?"
    for index, (pattern, russian, english) in enumerate(_USES):
        if re.search(pattern, apparent, re.I):
            tag = _vary(memory, *(russian if ru else english), key=f"story mixup {language} {index}")
            return opening + " " + tag
    # An unfamiliar, free-form expectation may concern personal news. Only
    # apply the generic disguise analogy to explicitly mistaken identities.
    if not direct or not _PROP.search(actual + " " + apparent):
        return None
    choices = ((f"Выдать {actual} за {apparent} без всякого грима — кому тут вручать премию за спецэффекты?",
                f"Если понадобится дублёр, мы уже знаем, что взять. Один раз {actual} уже удалось выдать за {apparent}.")
               if ru else
               (f"{opening} Someone can save the costume department a tidy sum on that disguise.",
                f"{opening} I'd put both names in the credits, just to be on the safe side."))
    return _vary(memory, *choices, key="story mixup disguise " + language)
