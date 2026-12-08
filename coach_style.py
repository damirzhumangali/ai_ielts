"""Sam's optional informal delivery for an IELTS lesson."""
import re

import coach_anecdote
import humor_planner
from humor_wording import leave_the_floor
from humor_grounding import is_narrative_turn
import story_scale
from coach_banter import react as banter
from conversation import _vary
from ielts_support import grammar_note


def validate(value):
    if value not in ("standard", "edgy"):
        raise ValueError("Выбери стиль «Экзаменатор» или «GPT 18+».")
    return value


_TONE_NOUN = r"(?:шуток|шуточек|подшучиваний|подкол(?:ов|ок)|приколов|ст[её]ба|сарказма|насмешек)"
_TONE_DIRECTIVE = re.compile(
    r"^(?:(?:sam|сэм|давай(?:те)?|можно|слушай|поговорим|обойд[её]мся|обойтись|хочу|please|пожалуйста|"
    r"(?:на )?сегодня|сейчас|пока|теперь|ладно|ok(?:ay)?)[ ,]+)*"
    rf"(?P<calm>без {_TONE_NOUN}|не (?:шути|подкалывай|стеби|стебись)(?: (?:пока|сейчас|меня))*|"
    r"(?:(?:можно|можешь|шути) )?(?:чуть |немного )?(?:посерь[её]знее|всерь[её]з|серь[её]зно|помягче|поспокойнее)|"
    r"(?:можно |давай )?не (?:так |слишком )(?:ж[её]стко|резко)|(?:хватит|прекрати) (?:шутить|подкалывать)(?: меня)?|"
    r"(?:no|enough|stop (?:the )?) (?:more )?(?:jokes|teasing|roasting)(?: me)?|"
    r"(?:please )?(?:stop|quit) (?:joking|teasing|roasting)(?: me)?|(?:can|could) (?:you|we) "
    r"(?:please )?(?:be|keep (?:it|this|(?:the |your )?(?:jokes?|teasing|humou?r))) "
    r"(?:a (?:bit|little) )?(?:serious|gentler|gentle|light|kind)|(?:go|take it) easy on me|"
    r"(?:can|could) (?:we|you) (?:please )?(?:skip|drop|stop) (?:the )?(?:teasing|jokes?))"
    r"|^(?:(?:sam|сэм|пожалуйста|давай|можешь|please)[ ,]+)*(?P<play>"
    r"(?:шути|подкалывай)(?: (?:меня|снова|дальше|по ситуации))*|верни (?:шутки|подколы)|"
    r"(?:bring (?:the )?jokes back|you can (?:tease me|joke) again|keep (?:teasing me|joking)))", re.I)


def tone_directive(text):
    """Keep a learner's story when a request about tone precedes it."""
    match = _TONE_DIRECTIVE.match(text.strip())
    if not match:
        return None
    rest = text.strip()[match.end():]
    if rest and rest[0] not in ",.!?:; —–":
        return None
    rest = rest.strip(" ,.!?:;—–")
    if match["calm"]:
        rest = re.sub(rf"^(?:пока |сегодня )?без {_TONE_NOUN}\b", "", rest, flags=re.I).strip(" ,.!?:;—–")
    if re.fullmatch(r"(?:пока|сейчас|сегодня|пожалуйста|for (?:now|a moment)|please)", rest, re.I):
        rest = ""
    return ("standard" if match["calm"] else "edgy"), rest


def style_request(text):
    """Only direct requests to Sam change the setting, never a quoted learner answer."""
    key = text.casefold().strip(" .!?").replace("’", "'")
    questions = [part.strip() for part in re.split(r"[?!\n]+", key) if part.strip()]
    if len(questions) > 1:
        return "status" if all(style_request(part) == "status" for part in questions) else None
    key = re.sub(r"^(?:(?:sam|сэм|пожалуйста|please)[, ]+)+", "", key)
    if re.fullmatch(r"(?:говори|общайся|давай) (?:со мной )?(?:с матом|без цензуры)|"
                    r"(?:включи|верни) (?:режим )?(?:gpt|гпт)[ -]?18\+|"
                    r"(?:turn on|enable|switch to) (?:gpt[ -]?)?18\+(?: mode)?|"
                    r"(?:you can swear|start swearing|swear when you talk to me)", key):
        return "edgy"
    if re.fullmatch(r"(?:говори|давай|общайся) (?:со мной )?без мата|не матерись|"
                    r"включи (?:режим )?экзаменатора|(?:отключи|выключи) (?:режим )?(?:gpt|гпт)[ -]?18\+|"
                    r"(?:stop swearing|don't swear|switch to examiner mode|turn off (?:gpt[ -]?)?18\+(?: mode)?)", key):
        return "standard"
    if re.fullmatch(r"почему (?:ты |он |сэм )?не матер(?:ишься|ится|иться)|куда (?:пропал|делся) (?:gpt|гпт)[ -]?\(?18\+\)?|"
                    r"ты (?:умеешь|можешь) материться|(?:why (?:don't|won't) you swear|can you swear)", key):
        return "status"
    return None


def explain(style, language):
    if style == "edgy":
        if language == "kk":
            return "«GPT 18+» қосулы. Орынды жерінде еркін сөйлей аламын. Әрі қарай кеттік."
        return ("«GPT 18+» включён. Могу сказать «ебать», когда к месту. Погнали дальше."
                if language == "ru" else "GPT 18+ is on. I can say fuck when it fits. Let's keep going.")
    if language == "kk":
        return "Қазір «Экзаменатор» режиміндемін. Еркін стиль үшін чаттың үстінен «GPT 18+» таңда."
    return ("Сейчас я в режиме «Экзаменатор». Для мата выбери «GPT 18+» над чатом."
            if language == "ru" else "Examiner style is on. Choose GPT 18+ above the chat for swearing.")


def opening(language):
    if language == "kk":
        return "Сәлем! Жаттанды сөзсіз еркін сөйлесейік. Қайдансың?"
    return ("Привет! Давай без заученной хуйни. Откуда ты?" if language == "ru" else
            "Skip the memorized bullshit. Where are you from?")


# These are events, not banned subjects. A story about enjoying a bus ride is
# different from missing the last bus, and neither calls for an angry voice.
_WORD = r"[\w]+(?:[-'’][\w]+)*"
_ONES = r"one|two|three|four|five|six|seven|eight|nine"
_RU_ONES = r"один|одну|два|две|три|четыре|пять|шесть|семь|восемь|девять"
_TIME = re.compile(rf"\b(?:\d+(?:[.,]\d+)?|(?:twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)(?:[- ](?:{_ONES}))?|"
                   rf"{_ONES}|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|"
                   rf"(?:двадцать|тридцать|сорок|пятьдесят)(?: (?:{_RU_ONES}))?|{_RU_ONES}|десять|пятнадцать)\s+"
                   r"(?:minutes?|hours?|days?|weeks?|years?|минут\w*|час\w*|дн(?:я|ей)|лет|год\w*)\b", re.I)
_ORIGIN = re.compile(r"\b(?:grew up in|was (?:born|raised) in|(?:i'm|i am|i come) (?:originally )?from|"
                     r"(?:i|we) (?:live|lived) in|(?:вырос(?:ла)?|родил(?:ся|ась)|живу|живём|живем) в|я (?:родом )?из)\s+", re.I)
_LOSS = re.compile(r"\b(?:funeral|grie(?:f|ving)|bereavement|passed away|cancer|hospitali[sz]ed|"
                   r"(?:friend|wife|husband|mother|father|mum|mom|dad|sister|brother|cat|dog|pet|grand\w+|someone) (?:had |has )?died|"
                   r"suicid\w*|depress(?:ed|ion)|panic attacks?|"
                   r"похорон\w*|горюю|умер(?:ла|ли)?|болеет раком|тяжело бол\w*|депресс\w*|паническ\w+ атак\w*)\b", re.I)
_LOST_PERSON = re.compile(
    r"\b(?:lost (?:my|our|his|her|their) (?:best |close |only )?(?:mother|father|parents?|mom|mum|dad|"
    r"grandparents?|grandmother|grandfather|brother|sister|friend|son|daughter|wife|husband|partner|baby)(?!['’]s\b)|"
    r"(?:потерял[аи]?|лишил(?:ся|ась)) (?:своего |свою |моего |близк\w+ |любим\w+ )*"
    r"(?:мать|маму|папу|отца|родител\w*|бабушку|дедушку|друга|подругу|сестру|брата|жену|мужа|сына|дочь|реб[её]нка)|"
    r"скончал(?:ся|ась|ись))\b", re.I)
_DISTRESS = re.compile(
    r"\b(?:тяжело (?:об этом )?говорить|(?:не хочу|не могу) (?:сейчас |снова )?(?:говорить|вспоминать) об этом|"
    r"(?:больно|трудно) (?:вспоминать|об этом говорить)|(?:hard|painful|difficult) (?:for me )?to talk about|"
    r"(?:can't|cannot|don't want to) talk about (?:it|that) (?:yet|right now))\b", re.I)
_WORRIED = re.compile(r"\b(?:i (?:was|am|felt) (?:really |so )?(?:afraid|anxious|ashamed|scared)|"
                      r"я (?:очень |снова )?(?:боюсь|боял(?:ся|ась)|переживал[аи]?)|мне (?:из-за этого |очень )?стыдно)\b", re.I)
_HOSPITAL = re.compile(r"\b(?:hospital|having surgery|operation|больниц\w*|операци\w*)\b", re.I)


def sensitive_reply(answer, language):
    loss = _LOST_PERSON.search(answer)
    if loss:
        clause = re.split(r"[.,;!?]", answer[:loss.start()])[-1]
        ambiguous = re.search(r"\b(?:never|almost|nearly|if|едва не|чуть не|не|если бы)\b[^.!?,;]{0,28}$", clause, re.I)
        temporary = re.match(r"\s+(?:in (?:the|a) (?:crowd|shop|mall)|из виду|в толпе)\b", answer[loss.end():], re.I)
        if ambiguous or temporary:
            loss = None
    if not (_LOSS.search(answer) or loss or _DISTRESS.search(answer)):
        if not _WORRIED.search(answer):
            return ""
        if _HOSPITAL.search(answer):
            return ("Как тревожно ехать в больницу в такой момент. Я слушаю." if language == 'ru' else
                    "That sounds like an anxious trip to the hospital. Take your time. I’m listening.")
        if re.search(r"\b(?:interviews?|собеседован\w*|экзамен\w*|exams?)\b", answer, re.I):
            return ("Понимаю, почему тяжело решиться попробовать ещё раз. Если захочешь, можем спокойно разобрать одну фразу вместе."
                    if language == 'ru' else "It sounds hard to face that again. If you’d like, we can practise one phrase together at your pace.")
        return ""
    if loss or re.search(r"похорон|умер|скончал|\bdied\b|passed away|funeral|bereavement", answer, re.I):
        return ("Сочувствую твоей потере. Можем помолчать или выбрать другую тему, как тебе удобнее."
                if language == "ru" else "I'm sorry for your loss. We can leave it there, or talk about something else when you're ready.")
    return ("Не спеши. Расскажи столько, сколько тебе удобно. Можем и сменить тему."
            if language == "ru" else "Take your time. Share as much or as little as you like. We can change the subject, too.")
_UNCERTAIN = re.compile(r"\b(?:never|not|didn't|wasn't|weren't|haven't|wouldn't|no one|nobody|"
                        r"if|unless|hypothetic\w*|suppose|imagine|almost|nearly|might|could have|may have|"
                        r"не|никто|никогда|едва не|чуть не|если|якобы|представ\w*)\b", re.I)
_UNFAIR = re.compile(
    r"\b(?:stole|withheld|pocketed|kept) (?:all (?:of )?)?(?:(?:my|our|the workers'|the staff's) )"
    r"(?:wages|deposit|tips|pay\b|salary|money|bike|wallet|phone)\b|"
    r"\b(?:refused to pay|bullied|humiliated|harassed|mocked) (?:me|us|my (?:friend|brother|sister))\b|"
    r"\b(?:украл[аи]?|забрал[аи]?|присвоил[аи]?|зажал[аи]?|задержал[аи]?) (?:у меня |у нас |нам |мне )?"
    r"(?:(?:мо[ийюёе]|наш[иуа]?) )?(?:чаевые|зарплату|залог|деньги|кошел[её]к|велосипед)\b|"
    r"\b(?:травил[аи]?|унизил[аи]?) (?:меня|моего друга|мою сестру)|\bиздевал(?:ись|ся|ась) надо мной", re.I)
_UNPAID = re.compile(r"\b(?:didn't|did not|never) pay (?:me|us) (?:my |our |for )?(?:wages|salary|overtime|the shift)|"
                     r"\bне (?:выплатил[аи]?|отдал[аи]?) (?:мне |нам )?(?:зарплату|чаевые|залог)\b", re.I)
_VICTIM = re.compile(
    r"\b(?:(?:I was|we were|I got|we got) (?:robbed|scammed|pickpocketed|harassed|bullied)|"
    r"(?:my|our) (?:bike|phone|bag|wallet|savings|belongings|wages) (?:got|was|were) (?:stolen|withheld)|"
    r"(?:меня|нас) (?:обокрали|ограбили|обманули|травили))\b", re.I)
_SHARED_LAUGH = re.compile(
    r"\b(?:(?:we (?:both |all )?|I )(?:burst out laughing|cracked up|couldn't stop laughing)|"
    r"we (?:both|all) (?:laughed|had a good laugh)|"
    r"(?:мы (?:оба |обе |все )?(?:расхохотались|рассмеялись)|я (?:расхохотался|расхохоталась)))\b", re.I)
_MISREAD = re.compile(r"\b(?:dreamt|dreamed|imagined|thought|worried|боял(?:ся|ась)|приснилось|показалось)\b", re.I)
_APPRAISAL = re.compile(
    r"\b(?:(?P<anger>(?:I (?:was|felt)|we (?:were|felt)) (?:so |really |absolutely |both )?(?:furious|outraged|livid)"
    r"|(?:it|that) (?:really )?(?:made my blood boil|pissed me off))"
    r"|(?P<fun>(?:I|we) (?:both |all )?(?:found (?:it|that) (?:absolutely |really )?(?:hilarious|hysterical)"
    r"|(?:had to|couldn't (?:help but|stop)) (?:laugh|laughing) at (?:myself|ourselves)"
    r"|(?:could|can) laugh about it now)))\b", re.I)
_CREDIT = re.compile(
    r"\b(?:stole (?:my|our) (?P<work>ideas?|work|designs?|jokes?|songs?)|"
    r"took (?:all the |the )?credit for (?:my|our) (?P<credit>ideas?|work|designs?|research|project)|"
    r"(?:украл[аи]?|присвоил[аи]?) (?:мою|нашу|мой|наш) (?P<ruwork>идею|работу|проект|шутку))\b", re.I)
_POSSESSION = r"(?:(?!(?:while|when|and|but|from|in|on|at|during|before|after|last|this|that|yesterday|was|were|got)\b)[a-z]+(?:-[a-z]+)*\b\s*){1,4}"
_THEFT = re.compile(
    rf"\bstole (?:my|our) (?P<active>{_POSSESSION})|"
    rf"\b(?:my|our) (?P<passive>{_POSSESSION})\s*(?:was|were|got) stolen\b", re.I)
_FORGOT_ITEM = re.compile(
    r"\b(?:(?:I|we) (?:forgot|left behind) (?:my|our|the) (?P<item>purse|wallet|keys|umbrella|lunch|charger|headphones)|"
    r"(?:я|мы) забыл[аи]? (?:дома )?(?P<ruitem>ключи|кошел[её]к|зонт|наушники|зарядку|обед))\b", re.I)
_SERIOUS_CONSEQUENCE = re.compile(
    r"\b(?:stranded|locked out|danger\w*|injur\w*|emergency|medicin\w*|police|panic\w*|couldn['’]t (?:pay|get home)|"
    r"полици\w*|опасн\w*|травм\w*|паник\w*|лекарств\w*|не смог\w* (?:заплатить|вернуться))\b", re.I)
_BUS = re.compile(r"\b(?:bus|train|tram|автобус\w*|поезд\w*|электричк\w*|трамва\w*)\b", re.I)
_WAIT = re.compile(r"\b(?:wait(?:ed|ing)|missed|ran late|never came|was late|didn't (?:come|show)|"
                   r"опоздал\w*|ждал[аи]?|прождал[аи]?|не (?:приш[её]л|приехал)|задержал\w*)\b", re.I)
_BURNT = re.compile(r"\b(?:burnt|burned|scorched|сж[её]г|сожгла|подгорел\w*|сгорел\w*|пересолил[аи]?)\b", re.I)
_FOOD = re.compile(r"\b(?:toast|bread|dinner|pancakes?|pizza|cookies?|cake|soup|rice|omelette|"
                   r"тост\w*|пицц\w*|пирог\w*|блин\w*|суп\w*|омлет\w*|ужин\w*|хлеб\w*)\b", re.I)


def _affirmed(match, sentence):
    return match is not None and not _UNCERTAIN.search(sentence[:match.start()].replace("’", "'"))


def _stolen_object(sentence):
    event = _THEFT.search(sentence)
    if not _affirmed(event, sentence):
        return ""
    before = sentence[:event.start()]
    if _MISREAD.search(before) or re.search(r"\b(?:I|we)\s+(?:had\s+)?$", before, re.I):
        return ""
    # The local dictionary distinguishes physical belongings from idioms
    # such as “stole my heart”. Preserve the speaker's own description.
    from lexical_reasoning import is_kind
    description = (event["active"] or event["passive"]).strip()
    if is_kind(description, "artifact") or is_kind(description.split()[-1], "artifact"):
        return description
    return ""


def _scene(answer):
    if _LOSS.search(answer) or _LOST_PERSON.search(answer) or _DISTRESS.search(answer):
        return "sensitive", ""
    mishap = appraisal = None
    for sentence in re.split(r"(?<=[.!?;])\s+", answer.replace("’", "'")):
        credit = _CREDIT.search(sentence)
        if _affirmed(credit, sentence) and not _MISREAD.search(sentence[:credit.start()]):
            direct = re.search(r"\b(?:you|ты|вы)\s+$", sentence[:credit.start()], re.I)
            return "credit", "direct" if direct else "reported"
        stolen = _stolen_object(sentence)
        if stolen:
            return "theft", stolen
        unjust = _UNFAIR.search(sentence) or _UNPAID.search(sentence) or _VICTIM.search(sentence)
        if (_affirmed(unjust, sentence)
                and not re.search(r"\b(?:I|we|я|мы)\s+(?:had\s+)?$", sentence[:unjust.start()], re.I)
                and not _MISREAD.search(sentence[:unjust.start()])
                and not re.match(r"\s+(?:safe|charged|for me|в сохранности|для меня)\b", sentence[unjust.end():], re.I)):
            if re.search(r"\b(?:deposit|залог)\b", unjust[0], re.I):
                clean = re.search(r"\b(?:(?:i|we) (?:had )?left (?:it|(?:the|my|our) (?:flat|house|apartment|room|place)) spotless|"
                                  r"(?:я|мы) (?:отмыл[аи]?|драил[аи]?|нат[её]р(?:ла|ли)?) (?:квартиру|комнату|дом) до блеска)\b", sentence, re.I)
                if clean and _affirmed(clean, sentence):
                    return "deposit", unjust[0]
            return "unfair", unjust[0]
        # A learner may describe their own reaction to any event. In a
        # retrospective account, the most recent stated appraisal takes precedence.
        for clause in re.split(r"[,;]|\bbut\b", sentence, flags=re.I):
            for feeling in _APPRAISAL.finditer(clause):
                if (_affirmed(feeling, clause) and not _MISREAD.search(clause[:feeling.start()])
                        and not re.match(r"\s+(?:with|at) (?:myself|ourselves)\b", clause[feeling.end():], re.I)):
                    appraisal = ("frustration" if feeling["anger"] else "laugh", "")
        if mishap or _SERIOUS_CONSEQUENCE.search(answer):
            continue
        item = _FORGOT_ITEM.search(sentence)
        if _affirmed(item, sentence) and not _MISREAD.search(sentence[:item.start()]):
            mishap = "forgot", item["item"] or item["ruitem"]
        bus, wait = _BUS.search(sentence), _WAIT.search(sentence)
        if bus and _affirmed(wait, sentence):
            # Only associate a duration with the wait in its own clause. An age
            # in a childhood story, for example, is not a delay in years.
            after_wait = re.split(r"[.!?;,]|\b(?:because|then|when|although|but|и потом|потому|когда|зато)\b",
                                  sentence[wait.end():], maxsplit=1, flags=re.I)[0]
            duration = _TIME.search(after_wait)
            if re.search(r"missed|опоздал\w*\s+на", sentence, re.I):
                mishap = "missed", bus[0]
            elif not re.search(r"\b(?:love|like|enjoy|люблю|нравится)\b", sentence, re.I):
                mishap = "ride", (duration[0] if duration else bus[0])
        food, burnt = _FOOD.search(sentence), _BURNT.search(sentence)
        if food and _affirmed(burnt, sentence):
            mishap = "kitchen", food[0]
        if not mishap and (laugh := _SHARED_LAUGH.search(sentence)) and _affirmed(laugh, sentence):
            if not re.search(r"\b(?:laughed at|laughing at|cruel|hurt|nervous|embarrass\w*|сквозь сл[её]зы|от нервов|смеялись над)\b", sentence, re.I):
                mishap = "laugh", ""
    if appraisal and not _SERIOUS_CONSEQUENCE.search(answer):
        return appraisal
    return mishap or ("", "")


# Extract a short spoken phrase. Its original inflection matters in Russian;
# keep it inside quotes instead of guessing a new case or inventing a noun.
_BOUNDARY = re.compile(
    r"[,!?;:.…]|\b(?:and|but|because|which|where|who|that|before|after|until|when|while|although|so|"
    r"i|we|he|she|they|is|was|were|are|has|have|had|will|could|would|can|never|not|might|may|really|near|with|for|to|"
    r"every|last|on|in|at|from|taught|took|works?|bought|gave|lives?|makes?|showed|told|met|helps?|means?|"
    r"и|но|что|когда|где|потому|котор\w*|чтобы|рядом|возле|кажд\w*|вчера|прошл\w*|"
    r"я|мы|он|она|они|жил[аи]?|был[аи]?|учил\w*|рассказ\w*|работа\w*|ездил\w*|ходил\w*|в|на|с|у|из)\b", re.I)
_FOCUS = re.compile(
    r"\b(?:my favou?rite|my|our|with my|near (?:the|a)|built (?:an?|the)|collect(?:ed)?|play(?:ing)? the|"
    r"(?:i|we) (?:really )?(?:like|love|enjoy|fix(?:ed)?|repair(?:ed)?|restor(?:e|ed)|built|made|bake[ds]?)|"
    r"the|an?|м(?:оя|ои|ой|оё|ое|ою)|наш[аиу]?|мне нравится|"
    r"люблю|коллекционирую|собираю|увлекаюсь|рядом с|у нас есть|научил[аи]? меня)\s+", re.I)
_SKILL = re.compile(r"\b(?:(?:taught|showed) me (?:how to|to)|(?:i|we) (?:learnt|learned) (?:how to|to)|"
                    r"научил[аи]? меня|я научил(?:ся|ась))\s+", re.I)
_FILLER = {"lot", "bit", "time", "way", "thing", "things", "own", "really", "very", "good", "bad", "best", "it",
           "i", "we", "no", "yes", "maybe", "know", "don't", "cannot", "think", "my", "and", "the", "there",
           "так", "это", "всё", "все", "очень", "потому", "своей", "свой", "бы", "там", "тут", "я", "не", "знаю", "да", "нет"}
_GENERIC = {"Can you tell me more?", "What was that like?", "How would you describe it?",
            "Расскажешь подробнее?", "Каким было для тебя это время?", "Как бы ты описал это место?"}
_HESITATION = re.compile(r"(?:i (?:don't know|am not sure|can't (?:remember|think))|i'm not sure|no idea|"
                         r"(?:я )?(?:не (?:знаю|уверен[а]?|помню)|без понятия))[ .!?]*$", re.I)
_NEGATED_PREFERENCE = re.compile(
    r"^(?:honestly[, ]+|actually[, ]+)?I (?:just |really )?(?:don't|do not) (?:really )?"
    r"(?P<verb>love|like|enjoy) (?P<object>[^.!?,;]+)[.!]?$", re.I)
_COMMON = _FILLER | set("""
    about almost also always another because before being both came cannot comes could different doing each else enough
    even every everyone everything fairly from getting going happened having just kind much myself never often once only other
    people perhaps place quite rather since someone something sometimes still such take than that their them then these what
    they think this those though through together told usually whenever where whether which while will with without would
    always sometimes actually probably definitely enjoy liked used felt feels impossible wanted needed talked last much
    больше бывает было всегда вдвоём ведь весьма всего здесь иногда когда конечно который может можно нашей однажды опять
    очень первый просто после раньше самый своей сегодня сейчас снова совсем стал стало такой такая такое тоже только хотел
    через часто чему чтобы этот этого наверное кажется никогда всегда вместе решил тогда поэтому нравится
""".split())
_QUESTION_VARIANTS = {
    "Can you give me an example?": ("What would be a good example from your life?", "When have you actually seen that happen?"),
    "What happened next?": ("Where did it go from there?", "How did things turn out after that?"),
    "How did that work out in practice?": ("What did that look like in real life?", "What was the actual outcome?"),
    "What difference does that distinction make?": ("Why does that difference matter?", "How does the distinction change things?"),
    "Which side of that contrast matters more to you, and why?": ("Which of the two carries more weight for you? Why?",
                                                                  "If you had to pick a side, which would you pick and why?"),
    "What would change if that condition no longer held?": ("Suppose that were no longer true. What would be different?",
                                                            "How would things change without that condition?"),
    "What do you remember most about that change?": ("What part of that change sticks in your mind?", "What stands out about the change?"),
}


def _after(answer, match):
    phrase = _BOUNDARY.split(answer[match.end():], maxsplit=1)[0].strip(' .!?;:,…«»“”"')
    words = re.findall(_WORD, phrase)
    if 1 <= len(words) <= 5 and not all(w.casefold() in _FILLER for w in words):
        return " ".join(words)
    return ""


def _focus(answer, memory):
    place = _ORIGIN.search(answer)
    if _affirmed(place, answer) and (phrase := _after(answer, place)):
        if (re.search(r"\b(?:born|родил(?:ся|ась))\b", place[0], re.I)
                and re.search(r"\d|\b(?:hospital|clinic|ambulance|роддом\w*|больниц\w*)\b", phrase, re.I)):
            return "birth", phrase
        return "place", phrase
    time = _TIME.search(answer)
    if time:
        return "detail", time[0]
    skill = _SKILL.search(answer)
    if _affirmed(skill, answer) and (phrase := _after(answer, skill)):
        return "skill", phrase
    details = [p for match in _FOCUS.finditer(answer) if (p := _after(answer, match))]
    subject = re.match(r"^([\w-]+(?: [\w-]+){0,2}) (?:helps?|brings?|reminds?|means?|помога\w*|напомина\w*)\b", answer, re.I)
    if subject:
        details.append(subject[1])
    if details:
        return "detail", _vary(memory, *details, key="IELTS answer focus")
    # Fallback for unfamiliar words and languages: pick a brief exact fragment
    # and discuss the wording, without asserting that an extracted event happened.
    words = re.findall(_WORD, answer.strip(" .!?"))
    if 1 <= len(words) <= 3 and not all(word.casefold() in _FILLER for word in words):
        return "detail", " ".join(words)
    # A word can be discussed even where the local grammar finds no relation;
    # never infer a sentiment or action from a word by itself.
    terms = sorted((w for w in words if len(w) >= 4 and w.casefold() not in _COMMON), key=len, reverse=True)
    if terms:
        return "word", terms[0]
    return "plain", ""


def _follow_question(line):
    # The examiner already composed the next move (e.g. compare two sides).
    # Remove only its stock quotation of the entire previous answer.
    grounded = re.fullmatch(r'(?:You said “.+?”\.|You said, ".+?\."|'
                            r'(?:Ты говоришь|Ты объяснил это так —) «.+?»\.)\s+(.+\?)', line, re.S)
    return grounded[1] if grounded else line


def _join(reaction, question):
    return reaction + " " + question if reaction else question


# A question can itself be the punchline ("Do I need a ticket for tea?").
# Only separate out a question that actually invites an examiner-style reply.
_INTERVIEW_QUESTION = re.compile(
    r"^(?:how (?:did|do|would|could) you|what (?:made|changed|makes|would|happened|was|did you|do you)|"
    r"which (?:part|detail|option)|why did you|can you (?:tell|describe)|"
    r"как (?:ты|вы)|что (?:ты|вы|помогло|изменилось|запомнилось)|"
    r"какая деталь|почему (?:ты|вы)|по чему ты|чем (?:вс[её]|тебе|вам))\b", re.I)


def before_followup(line, note):
    if not note:
        return line
    # Keep a final examiner question (including a quoted question) after the feedback.
    parts = re.split(r'(?<=[.!?])\s+(?=[A-ZА-ЯЁ«“])', line)
    if parts[-1].rstrip('”»"').endswith("?"):
        parts.insert(-1, note)
    else:
        parts.append(note)
    return " ".join(parts)


def followup(line, memory, language, *, answer, conversational=False, previous_answer="", previous_question="", story_history=None, humor_info=None, recent_replies=()):
    if conversational:
        # In conversation the learner's story supplies the next move. Only the
        # formal examiner keeps an outstanding question from the topic bank.
        line = "Расскажешь подробнее?" if language == "ru" else "Can you tell me more?"
        scene, _ = _scene(answer)
        if (story_history is not None and scene not in {"sensitive", "deposit", "credit", "theft", "unfair", "frustration"}
                and not coach_anecdote._SENSITIVE.search(answer)
                and not coach_anecdote._story_correction(answer, previous_answer)):
            generated = humor_planner.generate(answer, story_history, language, memory)
            if generated:
                reply, evidence = generated
                if humor_info is not None:
                    humor_info.update(evidence)
                note = grammar_note(answer, language)
                return (reply + " " + note if note else reply), "playful"
            # An uncertain reading of a new anecdote should not trigger an unrelated
            # joke from the preference or examiner-prompt repertoire.
            if is_narrative_turn(answer, story_history):
                calm = coach_anecdote.calm_followup(answer, memory, language, previous_answer=previous_answer,
                                                    previous_question=previous_question, story_history=story_history)
                if calm:
                    spoken = leave_the_floor(calm[0], answer, language, memory, history=story_history,
                                             recent=(*recent_replies, previous_question))
                    return before_followup(spoken, grammar_note(answer, language)), "neutral"
    reply, tone = _personal_followup(line, memory, language, answer, conversational, previous_answer, previous_question, story_history)
    if conversational and previous_answer and tone in {"neutral", "playful"}:
        words = re.findall(r"[\w']+", answer.casefold().replace("’", "'"))
        if len(words) >= 3 and words == re.findall(r"[\w']+", previous_answer.casefold().replace("’", "'")):
            from coach_focus_model import select
            detail = select(answer).strip(" .?!")
            if len(detail) > 115:
                detail = detail[:112].rsplit(" ", 1)[0] + "…"
            choices = ((f"«{detail}» — это я уже могу сдать за тебя на IELTS.", f"Теперь «{detail}» мы оба знаем наизусть.")
                       if language == "ru" else
                       (f"“{detail}” — I've heard it twice. I could sit that bit of the exam for you.",
                        f"We both know “{detail}” by heart now."))
            return before_followup(_vary(memory, *choices, key="IELTS repeated story"), grammar_note(answer, language)), "playful"
    if tone == "playful":
        # Sometimes a reaction completes the exchange. Give the learner room to
        # continue, while keeping one-line punchlines and the first prompt intact.
        if conversational and previous_answer and memory["last"].endswith("?") and len(answer.split()) >= 6:
            ending = re.search(r"(?<=[.!…])\s+[^.!?]+\?$", reply)
            if ending and _INTERVIEW_QUESTION.match(ending[0].lstrip()):
                remark = reply[:ending.start()]
                # Keep a follow-up if that is where we first mention, for
                # example, who found the missing item or where it turned up.
                terms = set(re.findall(r"\b\w{4,}\b", answer.casefold()))
                question_terms = set(re.findall(r"\b\w{4,}\b", ending[0].casefold()))
                grounded_only_in_question = (terms & question_terms) - set(re.findall(r"\b\w{4,}\b", remark.casefold()))
                if not grounded_only_in_question and len(remark.split()) >= 8 and not remark.endswith(("— понял.", "— got it.")):
                    if _vary(memory, "listen", "ask", key="IELTS conversational pace") == "listen":
                        reply = remark
        note = grammar_note(answer, language)
        last = re.split(r'(?<=[.!?])\s+', reply)[-1]
        if conversational and note and last.endswith("?") and not _INTERVIEW_QUESTION.match(last):
            reply += " " + note
        else:
            reply = before_followup(reply, note)
    return reply, tone


def _personal_followup(line, memory, language, answer, conversational, previous_answer, previous_question, story_history):
    ru = language == "ru"
    scene, detail = _scene(answer)
    question = _follow_question(line)
    if question in _QUESTION_VARIANTS:
        question = _vary(memory, question, *_QUESTION_VARIANTS[question], key="IELTS prompt " + question)
    if _HESITATION.fullmatch(answer.strip().replace("’", "'")):
        choices = (("Давай с малого. Какой пример первым приходит в голову?", "Можно начать с догадки. Что бы ты сказал другу?")
                   if ru else ("Start small. What example comes to mind first?", "A guess is fine. What would you say to a friend?"))
        lead = _vary(memory, *choices)
        return (lead if question in _GENERIC else question + " " + lead), "encouraging"
    if scene == "sensitive":
        choices = (("Не спеши. Хочешь продолжить эту историю или взять другую тему?", "Что тебе удобно рассказать дальше?",
                    "Можем сменить тему. Или продолжай, я слушаю.")
                   if ru else ("Take your time. Would you like to carry on or switch topics?", "What would you feel comfortable sharing next?",
                               "We can talk about something else. If you want to keep going, I'm listening."))
        return _vary(memory, *choices), "encouraging"
    if scene == "deposit":
        choices = (("После такой уборки тебе ещё и залог зажали? Да какого хрена!",
                    "Вот что меня злит. Квартиру оставляешь чистой, а залог всё равно забирают.",
                    "Ничего себе цена за уборку — целый залог! Меня бы это взбесило.")
                   if ru else ("They kept the deposit after you left the place spotless? That would piss me off.",
                               "You leave the place clean and they keep the damn deposit. That's some thank-you.",
                               "Spotless place, missing deposit. I'd be fucking furious."))
        return _join(_vary(memory, *choices, key="IELTS deposit " + language), question), "angry"
    if scene == "credit":
        if detail == "direct":
            remarks = (("Погоди, ты говоришь, что я присвоил твою работу? Какого хрена так вышло?",
                        "Меня бы это взбесило. Расскажи, где я перетянул на себя заслугу.")
                       if ru else ("You're saying I took the credit? Shit. What happened?",
                                   "I'd be pissed off too if someone passed my work off as theirs. How did it happen?"))
        else:
            remarks = (("Твою работу выдали за свою? Вот это меня злит. Удалось вернуть себе авторство?",
                        "Чертовски обидно, когда заслуга достаётся другому. Чем это закончилось?")
                       if ru else ("Someone took credit for your work? That pisses me off. Did you get the credit back?",
                                   "It's infuriating to see someone else take the credit. What did you do?"))
        remark = _vary(memory, *remarks)
        return (remark if question in _GENERIC else _join(remark, question)), "angry"
    if scene == "forgot":
        remarks = ((f'«{detail}» — тот самый пункт, про который вспоминаешь сразу после выхода.',
                    f'Закон подлости в одном слове — «{detail}».')
                   if ru else (f'Your {detail} took the day off without telling you.',
                               f'The one thing that skipped the trip? Your {detail}. Damn.'))
        if question in _GENERIC:
            question = "Как ты выкрутился?" if ru else "How did you manage without it?"
        return _join(_vary(memory, *remarks, key="IELTS forgotten item " + language), question), "playful"
    if scene == "theft":
        remarks = ((f'У тебя украли «{detail}»? Какого хрена!', "Чёрт, меня бы такая кража взбесила.")
                   if ru else (f'Your {detail}? Damn, I’d be furious.', f'It pisses me off that someone took your {detail}.'))
        if question in _GENERIC:
            question = "Что ты сделал, когда заметил пропажу?" if ru else "What did you do when you realised it was gone?"
        return _join(_vary(memory, *remarks, key="IELTS theft " + language), question), "angry"
    if scene == "unfair":
        choices = ((f'«{detail}»? Вот это уже пиздец.', "Вот это меня по-настоящему злит.",
                    f'Меня задела вот эта часть — «{detail}».', "Да какого хрена с людьми так обращаются!")
                   if ru else (f'The bit about “{detail}” makes me fucking angry.', "That's a hell of a way to treat someone.",
                               f'“{detail}” is the part that gets to me.', "That really pisses me off."))
        return _join(_vary(memory, *choices, key="IELTS unfair " + language), question), "angry"
    if scene == "frustration":
        remarks = (("Чёрт, понимаю, почему тебя это задело.", "Да, от такого можно вскипеть.")
                   if ru else ("Damn, I can hear how much that got to you.", "That sounds fucking frustrating."))
        if question in _GENERIC:
            question = "Что ты сделал в тот момент?" if ru else "What did you do in that moment?"
        return _join(_vary(memory, *remarks), question), "angry"
    if scene == "laugh":
        choices = (("Всё, теперь и мне смешно.", "Чёрт, это хочется услышать в оригинале.", "Вот тут я бы тоже не удержался.")
                   if ru else ("That laugh sounds contagious.", "Damn, I wish I'd been there for that.", "Now I'm grinning too."))
        if question in _GENERIC:
            question = ("Что именно тебя так рассмешило?" if ru else "What was the moment that set you off?")
        return _join(_vary(memory, *choices), question), "playful"
    if scene in {"ride", "missed", "kitchen"}:
        if conversational and (contrast := story_scale.aside(answer, language, memory)):
            return contrast, "playful"
        if scene == "ride":
            choices = ((f'«{detail}» — похоже, расписание у них в жанре фантастики.', f'После «{detail}» я бы на расписание смотрел с подозрением.',
                        "И где тут в расписании пункт «ну хрен его знает»?", "С таким транспортом быстро учишься терпению.")
                       if ru else (f'“{detail}” makes the timetable sound like fiction.', "Someone should file that timetable under fantasy.",
                                   f'At “{detail}” I started doubting the timetable.', "So much for the fucking timetable."))
        elif scene == "missed":
            choices = ((f'Вот тебе и «{detail}». В один момент у поездки появляется совсем другой сюжет.',
                        "В этот момент и начинается настоящее путешествие — придумываешь план Б.", "Блин, ещё минуту назад план был такой простой.")
                       if ru else (f'The bit about the {detail} is where plan A turns into plan B.',
                                   "That's a hell of a way for plan A to end.", "Funny how fast a trip can turn into a puzzle."))
        else:
            choices = ((f'«{detail}» — и вот кулинария уже стала приключением.', "Похоже, поваренная книга пропустила эту часть.",
                        f'Слово «{detail}» теперь звучит как начало байки.', "За такой поворот в рецепте точно не предупреждают.")
                       if ru else (f'The bit about “{detail}” is where the recipe becomes a story.', "Bet the cookbook skips that chapter.",
                                   f'“{detail}” could be the title of this kitchen adventure.', "Well, that went off recipe pretty damn fast."))
        if question in _GENERIC:
            prompts = (("И что ты сделал дальше?", "Как эта история закончилась?", "Как ты вышел из положения тогда?")
                       if ru else ("What did you do next?", "How did the story end?", "How did you deal with it at the time?"))
            question = _vary(memory, *prompts, key="IELTS mishap followup " + language)
        return _join(_vary(memory, *choices, key="IELTS scene " + scene + language), question), "playful"
    school_ferry = re.search(r"\b(?:i|we) (?:used to take|took|take|caught|catch) (?:a|the) ferry to school\b|"
                             r"\b(?:я|мы) (?:ездил[аи]?|доби(?:рался|ралась|рались)|плавал[аи]?) "
                             r"(?:в школу на пароме|на пароме в школу)\b", answer, re.I)
    if school_ferry:
        choices = (("У тебя дорога в школу — уже маленькое плавание. Чем ты занимался на пароме между берегами?",
                    "Я бы на пароме всю дорогу смотрел на воду. А как обычно проходило твоё утро на борту?")
                   if ru else ("My school bus suddenly sounds pretty dull. What did you do on the ferry between stops?",
                               "I think I'd spend the whole crossing looking at the water. What was a normal morning on that ferry like?"))
        return _vary(memory, *choices), "playful"
    if re.fullmatch(r"(?:my (?:favou?rite (?:hobby|sport)|hobby) is (?:sleeping|napping|lying on (?:the|my) (?:sofa|couch))|"
                    r"мо[ей] (?:любим\\w+ )?(?:спорт|хобби) (?:это )?(?:спать|сон|лежать на диване)|я чемпион по (?:сну|лежанию на диване))",
                    answer.casefold().replace("ё", "е").strip(" .!?").replace(" — ", " ")):
        choices = (("Соперник у тебя серьёзный — будильник. Сколько раз ты сегодня отправил его в нокаут?",
                    "Есть шанс на золото. Как выглядит твой тренировочный день?")
                   if ru else ("You've got one serious rival. The alarm clock. Who won this morning?",
                               "Finally, a sport I might qualify for! What's your training schedule like?"))
        return _vary(memory, *choices), "playful"
    if conversational:
        grounded = coach_anecdote.followup(answer, memory, language, previous_answer=previous_answer,
                                           previous_question=previous_question, story_history=story_history)
        if grounded:
            return grounded
    preference = _NEGATED_PREFERENCE.fullmatch(answer.strip().replace("’", "'"))
    if preference:
        subject = preference["object"].strip()
        # Only rephrase a simple noun phrase. Complex objects can have their
        # own negation or subject, for example “nothing more than staying in”.
        if (len(subject.split()) <= 5 and not re.search(
                r"\b(?:never|not|nothing|no|nobody|if|because|but|than|when|that|who|to|I|we|you|me|us)\b", subject, re.I)):
            if ru:
                remarks = (f'Тут важно отрицание в «{preference[0].rstrip(".!")}».',
                           f'Я услышал, как ты говоришь про «{subject}».')
            else:
                subject = re.sub(r"\b(?:our|my)\b", "your", subject, flags=re.I)
                if preference["verb"].lower() == "love":
                    remarks = (f"Love isn't the word you'd use for {subject}.", f"You wouldn't say you love {subject}.")
                else:
                    remarks = (f"Sounds like you're not keen on {subject}.", f"So you're not a fan of {subject}.")
            if question in _GENERIC:
                question = "Что заставляет тебя так говорить?" if ru else "What makes you feel that way?"
            return _join(_vary(memory, *remarks), question), "encouraging"
    kind, focus = _focus(answer, memory)
    if kind == "birth" and question in _GENERIC:
        choices = (("А где ты потом вырос?", "В каком городе прошло твоё детство?")
                   if ru else ("Where did you grow up after that?", "What town did you spend your childhood in?"))
        return _vary(memory, *choices), "encouraging"
    if kind == "place":
        origin = _ORIGIN.search(answer)
        if origin and origin.start() < 4 and len(answer.split()) <= 9 and len(focus.split()) <= 4:
            if ru and origin[0].strip().endswith("в"):
                choices = (f"Представь, мы встретились в {focus}. До моего поезда два часа. Куда ты меня поведёшь?",
                           f"У тебя в {focus} наверняка был свой обычный маршрут. Что попадалось по дороге?",
                           f"А какое место в {focus} ты узнал бы с закрытыми глазами?")
            elif ru:
                choices = (f"Ты говоришь «{focus}», и мне интересно, что за этим стоит. По чему ты сразу узнаёшь свой город?",
                           f"Если бы про «{focus}» снимали фильм о твоей жизни, где бы ты начал первую сцену?")
            else:
                choices = (f"Say I turn up in {focus} with two hours before my train. Where are you taking me?",
                           f"If I walked to school with you in {focus}, what would we pass on the way?",
                           f"What sound would give {focus} away even if I had my eyes closed?")
            return _vary(memory, *choices, key="IELTS hometown visit " + language), "encouraging"
        choices = ((f'«{focus}» на открытке и в жизни — разные вещи. Что осталось бы за кадром?',
                    f'«{focus}» на карте уместится в одну строчку. Что из своего опыта ты бы туда дописал?',
                    f'Представим, что я впервые слышу «{focus}». Что мне стоит представить?',
                    f'Вот у нас есть место — «{focus}». Какая мелочь сразу приходит в голову?')
                   if ru else (f'“{focus}” fits on a map. What bit of life there would never make the postcard?',
                               f'If I only knew “{focus}” from a map, what would I miss?',
                               f'I can look up “{focus}”. What could I only find out from you?',
                               f'Picture “{focus}” for a second. What little detail comes back first?'))
    elif kind == "skill":
        choices = ((f'«{focus}» — звучит легко, пока сам не попробуешь. Что оказалось самым сложным?',
                    f'Слова «{focus}» уместились в одну строчку. А сколько ушло на первую удачную попытку?',
                    f'Мне интересно, как у тебя получилось «{focus}». Что наконец сработало?')
                   if ru else (f'“{focus}” sounds easy when you say it fast. What was the tricky part?',
                               f'It takes a second to say “{focus}”. How long did it take to get the hang of it?',
                               f'Walk me through learning to {focus}. What finally clicked?'))
    elif focus:
        choices = ((f'Зацепило «{focus}». Можешь вспомнить конкретный момент?',
                    f'Если бы «{focus}» было названием главы, с какой сцены она бы началась?',
                    f'«{focus}» я уже запомнил. Какая следующая деталь поможет это представить?',
                    f'Давай задержимся на словах «{focus}». Чем это тебе запомнилось?')
                   if ru else (f'“{focus}” caught my ear. Can you put me in the scene?',
                               f'If “{focus}” were a chapter title, what would the opening scene be?',
                               f'I can picture the bit about “{focus}”. What detail should I add?',
                               f'Let’s stay with “{focus}” for a second. Why did that stand out?'))
    else:
        # Without a reliable anchor, let the lesson lead. No invented detail.
        choices = (("Вспомни один момент, который можно было бы снять на видео. Что попало бы в кадр?",
                    "Как бы ты рассказал об этом другу за чашкой чая?", "Какая деталь приходит в голову первой?")
                   if ru else ("If I filmed ten seconds of that, what would I see?",
                               "How would you tell that story to a friend over coffee?", "What detail comes to mind first?"))
    if question in _GENERIC:
        return _vary(memory, *choices, key="IELTS focus " + kind + language), "playful" if kind == "place" else "encouraging"
    if focus:
        remarks = ((f'Тут зацепило «{focus}».', f'Слова «{focus}» дают точку отсчёта.', f'«{focus}» — вот за что можно зацепиться.')
                   if ru else (f'The bit about “{focus}” sticks with me.', f'“{focus}” gives me something to picture.',
                               f'I want to keep “{focus}” in mind here.'))
        question = _join(_vary(memory, *remarks, key="IELTS focus remark " + language), question)
    else:
        variants = ((question, f"{question} Можешь взять один пример из жизни.", f"Попробуем с другой стороны. {question}",
                     f"{question} Расскажи так, как рассказал бы другу.")
                    if ru else (question, f"{question} One real example will do.", f"Try looking at it this way. {question}",
                                f"{question} Tell it the way you'd tell a friend."))
        question = _vary(memory, *variants, key="IELTS unanchored " + language)
    return question, "encouraging"


def feedback(line, memory, language, *, answer):
    ru = language == "ru"
    scene, detail = _scene(answer)
    if scene == "sensitive":
        choices = (("Можно разобрать английский, даже если тебе хочется опустить часть личной истории.",
                    "Для второй попытки можешь взять только тот момент, о котором легко говорить.",
                    "Если захочешь потренировать эту же фразу на другом примере, это тоже подойдёт.")
                   if ru else ("We can work on the English even if you'd rather leave parts of the story private.",
                               "For a second take, pick just the moment you feel comfortable talking about.",
                               "You can practise the same wording with a different memory if that feels easier."))
        return _join(_vary(memory, *choices, key="IELTS sensitive feedback " + language), line), "encouraging"
    if scene in {"unfair", "deposit", "theft"}:
        if scene == "deposit":
            choices = (("После такой уборки ещё и остаться без залога — меня это, блядь, злит.",
                        "Сначала уборка, потом история с залогом — эту последовательность легко проследить.",
                        "Поставь эти две детали рядом. Так слушатель сразу услышит, при чём тут уборка и залог.")
                       if ru else ("Leaving the place spotless and still losing the deposit would piss me off.",
                                   "The clean flat and the missing deposit give your story a clear contrast.",
                                   "Put those two details together so the listener hears why the deposit matters."))
        elif scene == "theft":
            choices = ((f'История про кражу «{detail}» меня разозлила.', "Расскажи, как ты обнаружил пропажу.",
                        "Можно закончить историю тем, что случилось после кражи.")
                       if ru else (f'It pisses me off that someone took your {detail}.', "Tell us how you discovered the theft.",
                                   "You could finish the story with what happened after the theft."))
        else:
            choices = ((f'Меня злит сам поступок — «{detail}».', f'На словах «{detail}» понятно, почему это важный момент.',
                        f'После «{detail}» можно рассказать, как это отразилось на тебе.')
                       if ru else (f'“{detail}” is the part that pisses me off.', f'The words “{detail}” make the stakes clear.',
                                   f'After “{detail}”, you could explain what it meant for you.'))
        note = _vary(memory, *choices, key="IELTS review " + scene + language)
        return _join(note, line), "angry" if note == choices[0] else "encouraging"
    _, focus = _focus(answer, memory)
    if not focus:
        choices = (("Попробуй добавить один момент, который слушатель сможет представить.",
                    "Во второй попытке можно взять один пример и посвятить ему целую фразу.",
                    "Произнеси ответ ещё раз так, как рассказал бы об этом другу.")
                   if ru else ("Try adding one moment a listener can picture.", "Give one example a sentence of its own on the second take.",
                               "Try saying the answer again as if you were telling a friend."))
        return _join(_vary(memory, *choices, key="IELTS brief feedback " + language), line), "encouraging"
    choices = ((f'«{focus}» звучит живее всей этой заученной хуйни.', f'Сохрани деталь «{focus}» во второй попытке.',
                f'«{focus}» можно взять за основу ещё одного предложения.')
               if language == "ru" else (f'Keep “{focus}”. It beats the usual memorized bullshit.',
                                         f'Hang on to “{focus}” for the second take.',
                                         f'“{focus}” could anchor a whole extra sentence.'))
    return _join(_vary(memory, *choices, key="IELTS feedback " + language), line), "encouraging"
