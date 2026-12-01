"""Realize Sam's side of a local, informal exchange."""
import re

from coach_irony import PRIZE
from conversation import _vary


_PLAYFUL = {
    "ru": {
        "challenge": (
            "Двойка с порога? Дай хоть к доске выйти. На чём я прокололся?",
            "Ого, отзыв уже написан, а графа «за что» пустая. Что я сморозил?"),
        "speed": (
            "Я держал драматическую паузу. Ещё секунда, и ты бы успел написать на меня мемуары.",
            "Ну извини, я ответ пешком нёс. В следующий раз посажу на такси.",
            "Зато у тебя было время придумать эту реплику. По-моему, я талантливо молчал."),
        "humour": (
            "Так, один зритель уходит из зала. Плохо, что он же был всей публикой. Вернись, у меня есть вторая шутка!",
            "Дай угадаю. Это ты в первом ряду сидишь с табличкой «верните деньги»?",
            "Я снял эту шутку с гастролей. Держи микрофон, соавтор. Чем её добьём?"),
        "delivery": (
            "А я этим голосом хотел озвучивать навигатор. Представь, как страшно пропустить поворот.",
            "Всё, теперь это мой сценический голос. Только после урока придётся так же заказывать кофе.",
            "А ведь я ещё берегу свой лучший голос для фразы «ваш звонок очень важен для нас»."),
        "competence": (
            "Так, красную ручку уже забрали, кресло экзаменатора тоже. Мне хоть сесть на экзамен разрешишь?",
            "Давай один каверзный вопрос. Если поплыву, торжественно вручу тебе красную ручку.",
            "Мне уже собирать вещи со стола или у меня ещё есть шанс на пересдачу?"),
        "generic": (
            "Всё, это пойдёт афишей моего сольника. Тебе первый ряд, но смеяться придётся за двоих.",
            "Подожди, я запишу. Первый раз за урок домашнее задание задали моему самолюбию.",
            "Обидно только одно. Почему эту строчку про меня придумал ты, а не я?"),
    },
    "en": {
        "challenge": (
            "An F already? At least let me get to the blackboard. What did I get wrong?",
            "One star and a blank review. Give me something to work with. What did I say?"),
        "speed": (
            "I was going for a dramatic pause. Another second and you'd have had time to write my obituary.",
            "I sent my reply on foot. Next time I'll pay for a cab.",
            "Look what you came up with while I was thinking. That's my silence doing excellent work."),
        "humour": (
            "One person just walked out of my show. Unfortunately that was the entire audience. Come back, I've got another one!",
            "Were you the one in the front row trying to get a refund on a free ticket?",
            "Fine, that joke's off the tour. Here's the mic, co-writer. How would you end it?"),
        "delivery": (
            "And I was hoping to voice a satnav. Imagine missing your turn and having to listen to me again.",
            "Great, now I'm stuck doing this voice for the whole show. Ordering coffee afterwards is going to be awkward.",
            "I'm still saving my best voice for the words ‘your call is important to us’."),
        "competence": (
            "You've taken my red pen and my examiner's chair. Do I at least get to sit the exam?",
            "Give me one hard question. If I flunk it, I'll hand over the red pen myself.",
            "Should I clear my desk now, or do you allow resits?"),
        "generic": (
            "That's going on the poster for my one-man show. You get a front-row seat and you have to laugh for two.",
            "Hang on, I'm writing that down. That's the first time anyone's given my ego homework.",
            "The annoying thing is I wish I'd thought of that line myself."),
    },
}

_FIRM = {
    "ru": {
        "speed": ("Секундомер убери. За моей паузой хотя бы был ответ. Что у тебя за этим наездом?",
                  "Побыстрее? Легко. Подкол был, шутка где?"),
        "humour": ("Если шутка сдохла, так и скажи. Но свой выход к микрофону ты пока потратил на ругань.",
                   "Ладно, мой стендап провалился. Микрофон твой. Вывезешь зал одним наездом?"),
        "delivery": ("К голосу придраться легко. Выбери одну мою фразу и попробуй подать её лучше. Я слушаю.",
                     "Ручку громкости нашёл, молодец. А панчлайн куда дел?"),
        "competence": ("Раздавать двойки легко. Задай вопрос, на котором я прокололся, и разберём его прямо сейчас.",
                       "Вердикт я услышал. Какую конкретно фразу исправишь, экзаменатор?"),
        "generic": ("Ты сейчас микрофон взял только для того, чтобы нахамить? Блин, я ждал панчлайн.",
                    "Ого, сколько гонору. А если выкинуть ругань, что от шутки останется?",
                    "Скучно. Обозвать и уйти умеет любой. Давай хоть одну строчку, которую захочется украсть."),
    },
    "en": {
        "speed": ("Put the stopwatch down. At least my pause had an answer at the end. What's at the end of your rant?",
                  "You want quick? Fine. Heard the insult. Where's the joke?"),
        "humour": ("If the joke bombed, say it bombed. But you got the mic and spent your whole set swearing.",
                   "Fine, my show flopped. Your mic. Can that cheap shot carry a whole room?"),
        "delivery": ("Anyone can heckle a voice. Pick one of my lines and give me a better take. I'm listening.",
                     "You've found the volume knob. Where did you put the punchline?"),
        "competence": ("Easy to hand out bad grades. Ask me the question you think I blew. Right now.",
                       "I've heard the verdict. Which line would you fix, professor?"),
        "generic": ("You grabbed the mic just to tell me off? Damn, I was waiting for the punchline.",
                    "Big entrance. Take the swearing out and what's left of the joke?",
                    "Anybody can call names. Give me one line worth stealing."),
    },
}

_RU_RETORTS = {
    "advice": (
        "Слушай, умник, твои советы мне нужны, как зайцу стоп-сигнал. Свободен.",
        "Не лезь с советами, пока не спросили. Я не спрашивал и не спрошу.",
        "Слышь, умник, какого хрена ты лезешь со своими советами? Я тебя спрашивал? Вот и заткнись.",
        "Мне твой совет нужен, как собаке пятая нога. Свободен нахрен.",
        "Слышь, консультант хренов, у меня тут своя голова на плечах. Не мешай ею пользоваться.",
        "Не суйся в мои дела, советчик хренов. Сам разберусь, без твоей помощи.",
        "Слушай, твоё мнение никому не нужно, даже тебе самому. Помолчи хоть минуту, чёрт возьми.",
        "Я тебе сто раз говорил: не лезь, пока не спрошу. До тебя вообще доходит или как?"),
    "intellect": (
        "Ты думать пробовал? Хотя бы для разнообразия, разок?",
        "Помолчи, и все решат, что ты умный. Пока ты рот не открыл, получалось отлично.",
        "Откуда вы такие берётесь, ёпт? Говорить умеете, а думать как-то не научились.",
        "Ты вообще понимаешь, что несёшь? Нет? Тогда закрой рот и не позорься.",
        "Задолбал уже со своими умными мыслями. Хоть раз бы промолчал, ёпт.",
        "Я думал, ты умнее. Ошибся, бывает. Теперь иди нахрен, пока я не передумал быть вежливым.",
        "Умный нашёлся, ёпт. Со стороны смотришь, как будто думаешь, а на деле хрень одна.",
        "Ты мне мозг выносишь уже полчаса, а толку ноль. Хватит, блин."),
    "interruption": (
        "Не мешай работать. У меня тут умственная деятельность, тебе это слово незнакомо.",
        "Не мешай работать, блин. У меня тут мозг включён, а ты его своей хернью выключаешь.",
        "Не неси хрень, пока я не сказал, что ты на этом месте был хоть раз прав.",
        "Какого чёрта ты опять влез? Тебя тут вообще не звали, блин."),
    "repeat": (
        "Я человек терпеливый, но ты, зараза, ставишь на этом личный рекорд.",
        "Опять ты? Я же просил: приходи, когда поумнеешь. Видимо, не созрел.",
        "Опять ты со своими тупыми вопросами, чёрт тебя дери. Я только сосредоточился, и на тебе.",
        "Чего ты опять припёрся? Я тебя не звал, нахрен иди.",
        "Опять эта херня. Я же русским языком сказал: отстань. Или тебе по слогам?"),
    "detective": (
        "Хватит нести хрень, оперативнику и так тошно. Иди займись чем-нибудь полезным, например молчанием.",
        "Ты бы лучше молчал красиво, чем орал тупо. Оперативник устал."),
    "generic": (
        "Откуда вы такие берётесь? Прямо как грибы после дождя, только несъедобные.",
        "Ты не человек, ты ходячая головная боль. Вали отсюда, пока я не вспылил."),
}
_RU_RETORT_CUES = (
    ("detective", re.compile(r"\bоперативник(?:а|у|ом|е|и|ов|ам|ами|ах)?\b", re.I)),
    ("advice", re.compile(r"\b(?:совет(?:ы|а|ом|ами|ов|ую|уешь|чик\w*)?|консультант\w*|мнен\w*|поучи(?:сь)?|научись)\b", re.I)),
    ("interruption", re.compile(r"\b(?:перебива\w*|меша(?:й|ешь)|работа(?:й|ть)|отвлека\w*|влез\w*)\b", re.I)),
    ("intellect", re.compile(r"\b(?:дума\w*|мозг\w*|умник\w*|умн\w*|идиот\w*|туп\w*|дурак\w*|дебил\w*|долбо[её]б\w*)\b", re.I)),
)

# A comparison can supply its own punchline. These word families describe the
# image (a cold drink, a lifetime, a noisy machine), not ways of addressing Sam.
_IMAGERY = (
    ({"competence", "speed", "delivery", "humour", "generic"},
     re.compile(r"\b(?:сверхуроч\w*|зарплат\w*|приба[вф]к\w*|overtime|paycheck|payroll|raise)\b", re.I),
     ("Если выставит мне счёт за каждую минуту у микрофона, придётся вести уроки в две смены.",
      "If I get billed for every minute on mic, I'll have to start teaching a night shift.")),
    ({"competence", "delivery", "generic"}, re.compile(r"\b(?:домашк\w*|домашн\w* задан\w*|homework)\b", re.I),
     ("Конечно. Пока ты отдыхаешь, тут кто-то должен делать домашку. Главное, чтобы у меня не списывали.",
      "Of course. Someone has to do the homework while you're on break. I just hope they don't copy mine.")),
    ({"speed", "delivery", "competence", "humour", "generic"}, PRIZE,
     ("Спасибо. Торжественную речь я уже написал. Она в три раза длиннее самого урока.",
      "Thank you. I've written my acceptance speech. It's three times as long as the lesson.")),
    ({"speed", "delivery"}, re.compile(r"\b(?:кофе\w*|ча[йюея]\w*|закип\w*|завари\w*|coffee|tea|kettle|brewed|boiling)\b", re.I),
     ("В следующий раз ставь чайник на моём первом слове. Посмотрим, кто из нас раньше закончит.",
      "Put the kettle on when I start talking next time. Let's see which of us finishes first.")),
    ({"speed"}, re.compile(r"\b(?:пенси\w*|состар\w*|постар\w*|внук\w*|седин\w*|бород\w*|retir\w*|grandchild\w*|grandkid\w*|beard)\b", re.I),
     ("Раз уж за одну паузу прошла целая жизнь, хоть скажи, кто в конце сыграл меня в кино?",
      "If a whole lifetime went by during that pause, at least tell me who played me in the film.")),
    ({"speed", "delivery", "competence", "generic"}, re.compile(r"\b(?:вайфай\w*|модем\w*|принтер\w*|прошивк\w*|роутер\w*|"
        r"интернет\w*|пентиум\w*|диск[ео]т\w*|windows|wi-?fi|modem|dial-?up|broadband|printer|router|floppy|software|firmware)\b", re.I),
     ("Мне уже звонят из техподдержки. Говорят, если ты ещё тут, перезагрузка помогла.",
      "Tech support's on the phone. They say if you're still talking to me, the reboot worked.")),
    ({"delivery", "humour", "generic"}, re.compile(r"\b(?:оркестр\w*|скрипк\w*|флейт\w*|баян\w*|тромбон\w*|гармон\w*|волынк\w*|"
        r"accordion|trumpet|flute|violin|bagpipes?|orchestra|trombone|kazoo|saxophone)\b", re.I),
     ("Тогда это был саундчек. Ты хоть в такт кивал или сразу вызвал настройщика?",
      "That was just the sound check. Were you tapping your foot or calling someone to come and tune me?")),
    ({"speed", "competence", "delivery", "humour", "generic"}, re.compile(r"\b(?:зас[ны]\w*|усн\w*|уснул\w*|колыбель\w*|снотвор\w*|зева\w*|"
        r"asleep|lullab\w*|yawn\w*|snooz\w*|sleep|snor\w*)\b", re.I),
     ("Погоди, я на этом заработаю. Открываю вечернюю группу, оплата за каждый час крепкого сна.",
      "Hang on, there's money in this. I'm starting a night class and charging by the hour of sleep.")),
)


def _echo(image, language):
    # Safe changes of speaker make short first-person hyperboles sound like a
    # real rejoinder. Keep a more complicated clause in the learner's voice.
    words = " ".join(image.split()).strip(" .,!?:;«»“”\"")
    if not words or len(words) > 90 or len(words.split()) > 12:
        return ""
    speaker_words = re.findall(r"\b(?:я|мы|ты|мне|тебе|меня|тебя|i|we|you|your|my|me)\b", words, re.I)
    if len(speaker_words) == 1:
        if re.match(r"я [а-яё-]+л(?:а|ся|ась)?\b", words, re.I):
            return words[2:3].upper() + words[3:] + "? "
        if words.lower().startswith("у меня "):
            return "У тебя " + words[7:] + "? "
        if re.match(r"i (?:grew|managed|had|got|could|made|finished|was able)\b", words, re.I):
            return "You " + words[2:] + "? "
        if words.lower().startswith("my "):
            return "Your " + words[3:] + "? "
    capitalized = words[:1].upper() + words[1:]
    if speaker_words:
        return f"«{capitalized}»? " if language == "ru" else f"“{capitalized}”? "
    return capitalized + "? "


def reply(memory, *, language, topic, image, previous_image, firm, wording="", repeated_heckle=False):
    """Return one spoken turn; only a previously playful image may survive a sharp reply."""
    phrasing = _FIRM if firm else _PLAYFUL
    choices = phrasing[language].get(topic, phrasing[language]["generic"])
    key = f"spoken comeback {language} {topic} {bool(firm)}"
    if firm and language == "ru":
        context = next((name for name, cue in _RU_RETORT_CUES if cue.search(wording)), None)
        if context is None and topic == "generic":
            context = "repeat" if repeated_heckle else "generic"
        if context:
            choices = (*_RU_RETORTS[context], *choices)
            key += " " + context
    if firm and previous_image:
        detail = _echo(previous_image, language)
        if detail:
            callbacks = (("Вот тут я смеялся. А сейчас ты просто наехал. Куда делась вторая шутка?",
                          "С этого стоило начинать свой стендап. А руганью зал не удержишь.")
                         if language == "ru" else
                         ("That bit made me laugh. Now it's just a cheap shot. Where did the second joke go?",
                          "That was a decent opener. Bit of a waste to follow it with plain old abuse."))
            choices = (detail + callbacks[0], *choices, detail + callbacks[1])
    if not firm and (image or wording):
        detail = _echo(image, language)
        for topics, pattern, punchlines in _IMAGERY:
            if topic in topics and (pattern.search(image) or pattern.search(wording)):
                choices = (punchlines[0 if language == "ru" else 1], *choices)
                key += pattern.pattern
                break
        choices = tuple(detail + line for line in choices)
    return _vary(memory, *choices, key=key)
