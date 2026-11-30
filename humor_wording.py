"""Limit how much of the learner's wording can pass as Sam's own turn."""
import re

import narrative_choice
import narrative_payoff
import story_detail
import story_relation
from english_rephrase import verb_form
from story_context import resolve
from story_reader_features import _TRANSPORT
from story_reply import _display, _inside, _segments


_WORD = re.compile(r"[^\W_]+(?:['’-][^\W_]+)*", re.UNICODE)
_CHANGE_OF_PLAN = re.compile(r"\b(?:planned|intended|hoped) to ([^.,!?]{3,60}?),? but (?:I|we) ended up (\w+ing [^.!?]{1,50})[.!?]?$", re.I)
_EMPTY_QUESTION = re.compile(
    r'How would you describe this to someone new to it|What matters most to you about that|'
    r'Как бы ты объяснил это человеку|Что здесь важно для тебя лично|'
    r'как ты (?:сам )?(?:на это отреагировал|к этому отн[её]сся)|чем (?:же )?(?:вс[её]|это) закончилось|'
    r'what went through your mind|how did (?:it turn out|you (?:feel about|react to) (?:it|that))|'
    r'ты такого исхода ожидал|was that the outcome you expected|какое чувство у тебя это вызвало', re.I)
_VOICE = {word: key for key, words in (
    ('speaker', 'i we you я мы ты вы'), ('owner', 'my our your мой моя мою твой твоя твою ваш ваша нашу'),
    ('speaker_obj', 'me us меня тебя мне тебе'), ('be', 'am are was were'),
) for word in words.split()}


def _words(line):
    words = _WORD.findall(line.casefold().replace('ё', 'е').replace('’', "'"))
    return [_VOICE.get(word, word) for word in words]


def echoes(reply, story):
    """Allow short names and callbacks. Catch whole clauses, including a POV swap."""
    original, answer = _words(story), _words(reply)
    if len(original) < 5 or len(answer) < 4:
        return False
    # The UI accepts long stories. Only index spans of the length we actually test.
    def windows(tokens, size):
        return {tuple(tokens[i:i+size]) for i in range(len(tokens) - size + 1)}

    if windows(answer, 5) & windows(original, 5):
        return True
    triples = windows(original, 3)
    copied = set()
    for i in range(len(answer) - 2):
        if tuple(answer[i:i+3]) in triples:
            copied.update((i, i+1, i+2))
    return len(copied) >= 6 and len(copied) >= .48 * len(answer)


_SENTENCES = re.compile(r'(?<=[.!?…])\s+')
_WEAK = set('then when only much that they this with your from what just could would there someone really about '
            'только тебя было были этого после когда свою который чтобы которые теперь потом если очень меня '.split())
_PENDING = re.compile(
    r"(?:^|[.!?;]\s*|,\s*(?:а|но|but|and)\s+)"
    r"(?:(?:а |но )?(?:(?:я|мы|вс[её] ещё|до сих пор|пока|теперь|ещ[её])\s+){0,3}"
    r"(?:жду|жд[её]м)\s+(?P<ru>ответа|подтверждения|решения|результатов)|"
    r"(?:я|мы)\s+(?:пока |до сих пор |вс[её] ещё )?(?:не получил[аи]?\s+ответа)|"
    r"(?:мне|нам)\s+(?:пока |до сих пор |вс[её] ещё |так и )+не ответили|"
    r"(?:but |and )?(?:(?:I(?:['’]m| am)|we(?:['’]re| are)) (?:still )?waiting for "
    r"(?:(?:a|an|the|my|our) )?(?P<en>reply|response|confirmation|decision|results?)|"
    r"(?:I|we) (?:still )?(?:haven['’]t|have not) heard back|"
    r"(?:I['’]ve|we['’]ve) (?:still )?not heard back))\b", re.I)
_ANSWERED = re.compile(
    r"\b(?:ответил[аи]?|позвонил[аи]?|приш[её]л|пришла|пришло|получил[аи]?|прислал[аи]?|одобрил[аи]?|отказал[аи]?|"
    r"забрал[аи]?|узнал[аи]?|выяснилось|больше не жду|не пришлось ждать|перестал[аи]? ждать|"
    r"replied|responded|approved|rejected|heard back|arrived|came through|found out|called|stopped waiting|"
    r"got (?:it|the|my|a|an)|no longer waiting)\b", re.I)
_DEADLINE = re.compile(
    r"\b(?:ответ(?:ят|ит|им|ить|а)?|(?:(?:получ[ую]|сообщат|объявят|пришлют)\s+)?(?:решение|результаты|подтверждение))"
    r"\s+(?:будет\s+|будут\s+|дадут\s+|пришлют\s+|обещали\s+)?"
    r"(?P<ru>завтра|послезавтра|(?:в|во|к|до)\s+(?:понедельник[ау]?|вторник[ау]?|сред[уеы]|четверг[ау]?|пятниц[уеы]|суббот[уеы]|воскресень[еяю]))\b|"
    r"\b(?:will (?:reply|respond|hear back)|expect to hear back|promised (?:a|an) (?:reply|answer|decision)|"
    r"(?:reply|decision|results?|confirmation) (?:is|are) due)\s+"
    r"(?P<en>tomorrow|(?:on|by) (?:next )?(?:mon|tues|wednes|thurs|fri|satur|sun)day|next (?:week|month))\b", re.I)


def _shared_detail(reply, story):
    def roots(line):
        return {w[:4] for w in _words(line) if len(w) >= 4 and w not in _WEAK and w not in _VOICE.values()}
    return bool(roots(reply) & roots(story))


def _parts(line):
    keys = []
    for part in _SENTENCES.split(line.strip()):
        words = tuple(_words(part))
        if not words:
            continue
        keys.append(words)
        frame = re.sub(r'[«“"][^»”"]+[»”"]', ' SLOT ', part)
        if frame != part and len(_words(frame)) >= 4:
            keys.append(tuple(_words(frame)))
        if part.endswith('?') and len(words) >= 7:
            keys.append(('question opening', *words[:5]))
    return keys


def _restates(line, story):
    """Catch a short verbatim clause even when it is too short for echoes()."""
    tokens = _words(line)
    source = _words(story)
    return bool(tokens) and any(source[i:i + len(tokens)] == tokens for i in range(len(source)-len(tokens)+1))


_UNCONFIRMED_CAUSE = re.compile(
    r'[?«»“”"]|\b(?:if|would|might|maybe|perhaps|suppose|imagine|apparently|said|says|told|claimed|'
    r'thought|guessed|heard|not (?:only |just )?because|если|бы|возможно|якобы|кажется|наверное|'
    r'дума[люте]\w*|сказа\w*|говорил\w*|спросил\w*|услышал\w*|не (?:только |просто )?потому)\b', re.I)


def _cause_followup(story, language):
    """Ask about the consequence of an explicit cause after stronger story reactions have declined."""
    if _UNCONFIRMED_CAUSE.search(story) or re.search(r"(?<!\w)['‘].+['’](?!\w)", story):
        return None
    parts = _segments(story)
    if len(parts) != 2 or parts[0][0]:
        return None
    action, (bridge, reason) = parts[0][1], parts[1]
    ru = language == 'ru'
    if (bridge not in ('because', 'потому что', 'так как', 'поскольку')
            or not re.match(r'^(?:я|мы)\s' if ru else r'^(?:I|we)\s', action, re.I)
            or re.search(r"\b(?:not|never|не|никогда|планиру\w*|хотелось|хоч\w*|plan(?:ned)?|hope[ds]?|"
                         r"want(?:ed)?|pretend(?:ed)?|dream(?:ed|t)?|dreamt)\b|n['’]t\b", action, re.I)
            or story_relation.classify(action, reason, bridge) != 'cause'):
        return None
    # Use a complete, short cause. Do not shorten it by dropping a negation,
    # the subject of a second clause, or a qualifier about when it was true.
    lead = _display(reason, ru)
    if not 2 <= len(_words(lead)) <= 9 or re.search(r'[,;:«»]|\b(?:но|хотя|but|unless)\b', lead, re.I):
        return None
    lead = lead[:1].upper() + lead[1:] + '.'
    manner = re.search(r'\b(на [а-яё-]+|пешком)$' if ru else r'\b(by [a-z-]+|on foot)$', action, re.I)
    if (manner and (_TRANSPORT.fullmatch(manner[1].lower().split()[-1]) or manner[1].lower() == 'on foot')
            and re.match(r'^(?:я|мы) (?:езжу|ездим|добира\w*|еду|едем|еха\w*|доеха\w*|добра\w*|ходил\w*)\b'
                         if ru else r'^(?:I|we) (?:commute[ds]?|travel(?:led|ed)?|go|went|(?:get|got) (?:to|home|there))\b',
                         action, re.I)):
        question = (f'Сколько времени занимает дорога {manner[1]}?' if ru else
                    f'How long does the trip {manner[1]} take?')
    elif re.match(r'^(?:я|мы) пропустил[аи]?\s' if ru else r'^(?:I|we) missed (?:the|a|an)\s', action, re.I):
        question = ('Получилось потом наверстать пропущенное?' if ru else
                    'Did you get another chance to catch up on what you missed?')
    else:
        # The learner supplied the reason. Ask about the implication of the
        # action they actually named, rather than asking for that reason again.
        if not 2 <= len(_words(action)) <= 14:
            return None
        addressed = _inside(_display(action, ru))
        if not ru:
            speaker, verb, *rest = addressed.split()
            parsed = verb_form(verb.lower())
            if speaker.lower() == 'you' and parsed and parsed[0] not in ('be', 'have', 'do', 'can', 'will', 'must'):
                predicate = ' '.join([parsed[0], *rest])
                question = f'Would you still {predicate} if that weren’t a factor?'
            else:
                question = f'That explains why {addressed}. What does that mean for you day to day?'
        elif addressed.startswith('«'):
            # An unrecognised Russian present-tense verb cannot be safely
            # switched to second person. Keep that clause in the learner's voice.
            question = f'Ты говоришь {addressed}. И что это для тебя меняет?'
        elif re.match(r'^(ты|вы) [а-яё-]+л[аи]?(?:ся|сь)?\b', addressed, re.I):
            person, predicate = addressed.split(' ', 1)
            question = f'А при других обстоятельствах {person} бы всё равно {predicate}?'
        else:
            question = f'Теперь понятно, почему {addressed}. Что это для тебя меняет?'
    if not ru:
        # A passive state can introduce the question directly without repeating
        # the learner's whole sentence. Keep modifiers and negations in place.
        passive = re.fullmatch(r'((?:the|your|their) [\w-]+(?: [\w-]+)?) (?:is|was|were|are) '
                               r'((?:closed|blocked|broken|cancelled|canceled|unavailable)(?: [\w -]+)?)',
                               _display(reason, False), re.I)
        if passive and question.startswith('How long'):
            return f'With {passive[1]} {passive[2]}, {question[:1].lower()}{question[1:]}'
        absent = re.fullmatch(r'((?:the|your|their) [\w-]+(?: [\w-]+)?) (?:never|didn.t) (?:came|arrived|come|arrive)',
                              _display(reason, False), re.I)
        if absent:
            lead = f'No sign of {absent[1]}, then.'
    return lead + ' ' + question


def _relation_reply(story, language):
    """Only use an explicitly stated relation, avoiding invented causes or endings."""
    ru = language == 'ru'
    if re.search(r'[«»“”"]|(?:^|[.:]\s+)[—–]\s|(?<!\w)[\'‘][^\r\n]+[\'’](?!\w)|'
                 r'\b(?:если бы|представь|допустим|suppose|imagine|what if)\b', story, re.I):
        return None
    parts = _segments(story)
    if match := _PENDING.search(story):
        tail = story[match.end():]
        if _ANSWERED.search(tail) or '?' in tail:
            return None
        language_key = 'ru' if ru else 'en'
        subject = match[language_key] or ('ответа' if ru else 'reply')
        # Search the wait itself or a promise next to it. A weekday elsewhere
        # in the story might be when the learner applied, rather than a due date.
        deadline = _DEADLINE.search(story[match.start():])
        if (deadline and deadline[language_key] and
                not re.search(r'\b(?:не|вряд ли|not|never)\s*$',
                              story[match.start():match.start() + deadline.start()], re.I)):
            day = deadline[language_key]
            return (f'Ориентир уже есть — {day.lower()}. От этого срока зависят твои планы?' if ru else
                    f'So you expect to hear back {day}. Does anything hinge on that date?')
        if re.search(r'[.!;…]\s+\w|,\s*(?:но|тут|but|then)\b', tail, re.I):
            # A later event may resolve or supersede the wait without using
            # the word "reply". Leave that story to the ordinary event reader.
            return None
        prep = r'от|по|на|из' if ru else r'from|about|on|to'
        detail = re.match(r'\s+((?:' + prep + r')\s+[\w-]+(?:\s+[\w-]+){0,2})(?=[.,;!?…]|$)', tail, re.I)
        subject = subject.lower()
        if detail and not re.search(r'\b(?:что|и|но|если|как|уже|ещ[её]|and|but|when|that|if|still)\b', detail[1], re.I):
            subject += ' ' + _display(detail[1], ru)
        if ru:
            return f'Что-то приходится отложить до {subject}?'
        return f'Is anything on hold until you get the {subject}?'
    if len(parts) < 2:
        return None
    bridge, right = parts[-1]
    if re.search(r'\b(?:говорил\w*|сказал\w*|написал\w*)\s*,?\s+что\b|'
                 r'\b(?:said|says|told|wrote|claimed|heard)\s+(?:(?:me|us|him|her|them)\s+)?(?:that|[Ii]|she|he|they)\b',
                 story, re.I):
        return None
    # If somebody explicitly chose an alternative, the criterion can still
    # be missing. A generic "because" or "but" does not establish that.
    if bridge in ('но', 'зато', 'but', 'yet') and not re.search(
            r'\b(?:потому|поскольку|так как|из-за|чтобы|because|since|due to|so that)\b', story, re.I):
        choice = re.fullmatch(
            r'(?:(?:я|мы) )?(?:в итоге )?(?:выбрал[аи]?|предпоч[её]л|предпочла) (.+)' if ru else
            r'(?:I|we) (?:finally |eventually )?(?:chose|picked|settled on) (.+)', right, re.I)
        if choice and 1 <= len(_words(choice[1])) <= 4:
            obj = _display(choice[1], ru)
            if not re.search(r'\b(?:не|там|это|их|его|её|как|или|чтобы|not|it|them|that|whether|how|or|to)\b', obj, re.I):
                return (f'Что помогло выбрать именно {obj}?' if ru else
                        f'What tipped the balance in favour of {obj}?')
    return None


_TIME = re.compile(r'\b((?:\d{1,3}|одну?|один|две|два|три|четыре|пять|десять|полчаса|one|two|three|four|five|ten)\s+'
                   r'(?:минут\w*|час(?:а|ов)?|секунд\w*|недел\w*|дней|дня|minutes?|hours?|seconds?|weeks?|days?))\b', re.I)
_BRIDGES = (
    (r'еле успел[аи]?', 'only just made it', 'Маленькое слово “just” передаёт, как мало времени оставалось.'),
    (r'оказалось', 'it turned out', 'Так можно ввести то, что выяснилось позже.'),
    (r'в последний момент', 'at the last minute', 'Эта деталь помогает почувствовать спешку.'),
    (r'по очереди', 'took turns', 'Так будет понятно, что действовали по одному.'),
    (r'тем временем', 'meanwhile', 'Так можно перенести внимание на второе событие.'),
    (r'до сих пор', 'still', 'Это передаёт, что история продолжается и сейчас.'),
    (r'впервые|в первый раз', 'for the first time', 'Так слушатель поймёт, почему этот момент выделяется.'),
    (r'по ошибке', 'by mistake', 'Так сохраняется разница между замыслом и случайностью.'),
    (r'по дороге (?:домой|обратно)', 'on the way back', 'Эта фраза отделяет обратный путь от начала истории.'),
    (r'на следующий день', 'the next day', 'Так слушателю будет легче следить за временем.'),
)


def _outcome(story, language):
    """Use an explicit reveal or recurrence without guessing a missing ending."""
    ru = language == 'ru'
    clauses = _SENTENCES.split(story.strip().rstrip('.!?…'))
    last = clauses[-1]
    if re.search(r'[«“"]|\b(?:what if|if only|suppose|представь|допустим|если бы)\b', story, re.I):
        return None
    # Only the speaker can decide an open choice. Offer a criterion rather
    # than asking them to narrate an outcome which does not exist yet.
    undecided = re.search(r"\b(?:I (?:still )?(?:haven['’]t|have not) decided whether to|"
                          r"(?:я |мы )?(?:пока |ещ[её] )?не решил[аи]?,? (?:стоит ли|буду ли) (?:я )?)\s*"
                          r"([^.,;!?]+)$", last, re.I)
    if undecided:
        action = re.sub(r'\s+(?:yet|пока)$', '', undecided[1], flags=re.I)
        if 1 <= len(_words(action)) <= 5:
            return (f'Что помогло бы решить, стоит ли {action}?' if ru else
                    f'What would make you want to {action} after all?')
    where = re.search(r'\b(?:выбираем|решаем|обсуждаем|choosing|deciding)\s*,?\s*(?:куда|где|where)\b', last, re.I)
    if where:
        return ('А у вас уже есть место на примете? Интересно, что говорит в его пользу.' if ru else
                'Is there a front-runner for the spot? I’m curious what makes it a good fit.')
    if len(clauses) >= 2:
        setup = ' '.join(clauses[:-1])
        if not ru and re.search(r'\b(?:I|we) (?:just |still )?made it (?:in time|before|on time)\b', last, re.I):
            if re.search(r'\b(?:showed (?:us|me) (?:where|the way|the route|the path|the .*bridge)|gave (?:us|me) directions|pointed (?:us|me) towards?)\b', last, re.I):
                return 'Those directions came at just the right moment. Did you have any time to spare when you arrived?'
            return 'You got there in time after all. Did you have a moment to catch your breath?'
        repeated = re.search(r'\b((?:того же|той же|тех же|тем же|том же|та же|те же|тот же|the very same|the same) '
                             r'[\w-]+)\b', last, re.I)
        if repeated and repeated[1].split()[-1].casefold()[:3] in setup.casefold():
            if re.search(r'\b(?:объявлени\w*|advert\w*|listing)\b', last, re.I) and re.search(
                    r'\b(?:купил\w*|продав\w*|покуп\w*|продал\w*|bought|seller|vendor|paid)\b', setup, re.I):
                return ('Мне теперь любопытно, совпала ли цена в объявлении с той, которую назвал продавец.' if ru else
                        'Now I’m curious whether the advertised price matched what the seller asked.')
            return (f'Вот слова «{repeated[1]}» меня удивили. До этого я бы не связал эти две детали.' if ru else
                    f'“{repeated[1]}” is the bit that caught me by surprise. I wouldn’t have connected those dots.')
        if re.search(r'\b(?:обычно|кажд\w+|по утрам|always|usually|every|each)\b', setup, re.I) and re.search(
                r'\b(?:проще (?:вспомнить|не забыть)|напоминает|не забыва\w*|helps me remember|reminds me|so I remember)\b', last, re.I):
            cue = re.search(r'\b((?:перед|после|before|after) [\w-]+(?: (?:breakfast|lunch|dinner|work))?)\b', setup, re.I)
            if cue:
                return (f'«{cue[1]}» — прямо готовая напоминалка. Даже будильник ставить не надо.' if ru else
                        f'“{cue[1]}” does the work of an alarm. One habit reminds you of the other.')
        repurposed = re.search(r'\b(?:turned|repurposed) (?:it|them) (?:in)?to ((?:a |an )?[\w-]+(?: [\w-]+)?)\s*$', setup.strip(' .!'), re.I)
        if not ru and repurposed and not re.search(r"\b(?:never|not|would|wish|if)\b|n['’]t\b", setup, re.I) and re.search(
                r'\b(?:nearly|almost|about to|going to|ready to) (?:throw|threw|bin|discard|toss)\b', setup, re.I):
            return f'A second life as {repurposed[1]}! I’d be looking twice at everything else headed for the bin.'
    lesson = re.search(r"\b(?:научил[аи]? (?:меня|нас)|taught (?:me|us) (?:how )?to) ([^.,;!?—]+)$", last, re.I)
    if lesson and not re.search(r"\b(?:не|бы|never|not|n['’]t|by|because)\b|n['’]t\b", last, re.I):
        skill = lesson[1].strip()
        if 1 < len(_words(skill)) <= 4:
            return (f'Какой совет больше всего помог тебе научиться {skill}?' if ru else
                    f'What was the best tip you got when learning to {skill}?')
    if len(clauses) < 2:
        return None
    reveal = re.match(r'^(?:оказалось,? (?:что )?|(?:it )?turns? out[, ]+(?:that )?|it turned out (?:that )?)', last, re.I)
    if reveal:
        events = resolve(last[reveal.end():], [], language).events
        if events:
            actor = events[0].actor
            if 1 <= len(_words(actor)) <= 3 and _words(actor)[-1] not in {
                    'speaker', 'она', 'они', 'оно', 'он', 'это', 'they', 'she', 'he', 'it'}:
                actor = _display(actor, ru)
                return (f'Я бы до конца не раскрывал, кто за этим стоит. Тогда «{actor}» прозвучит как разгадка.' if ru else
                        f'I’d save “{actor}” for the end. That way the listener gets to discover who was behind it.')
    interval = re.match(r'^(через (?:\w+ ){0,2}(?:час|день|год|минуту|секунду|неделю|месяц)|'
                        r'(?:an? |one )(?:hour|day|minute|second|week|month|year) later)\b', last, re.I)
    if interval and re.search(r'\b(?:опять|снова|again)\b', last[interval.end():], re.I):
        return (f'«{interval[1]}» я бы выделил голосом. Именно столько прошло, прежде чем всё повторилось.' if ru else
                f'I’d stress “{interval[1]}”. It tells me exactly how soon it happened again.')
    return None


def _linked_detail(story, language):
    """Keep the relation between two specific mentions when neither action has a dedicated response."""
    parts = _segments(story)
    if len(parts) < 2 or story.strip().endswith('?'):
        return None
    left, (bridge, right) = parts[-2][1], parts[-1]
    relation = story_relation.classify(left, right, bridge)
    if relation not in ('goal', 'cause', 'result', 'sequence'):
        return None
    first, last = story_detail.focus(left, language), story_detail.focus(right, language)
    if not first or not last or first.casefold() == last.casefold():
        return None
    ru = language == 'ru'
    if relation == 'cause':
        return (f'А, вот при чём здесь «{last}». Без этого мне было бы непонятно, зачем ты упомянул «{first}».' if ru else
                f'Ah, “{last}” explains why you brought up “{first}”. I’d have missed that connection.')
    if relation == 'goal':
        return (f'Теперь понятно, к чему всё шло. «{last}» — то, ради чего стоило рассказывать про «{first}».' if ru else
                f'Now I see why “{first}” came up. You had “{last}” in mind all along.')
    return (f'Я сначала обратил внимание на «{first}». А после финала запомнилось «{last}».' if ru else
            f'“{first}” caught my attention at first. It’s “{last}” that stays with me at the end.')


_ELAPSED = re.compile(
    r'^(?:а )?(?:через|спустя) (?P<time>(?:(?:одну?|дв[ае]|три|четыре|пять|\d+) )?'
    r'(?:час(?:а|ов)?|день|дня|дней|недел[юьи]|недель|месяц(?:а|ев)?|минут[уы]?|минут|полгода|год(?:а)?))[, ]+'
    r'(?:(?:я|мы|она|он|оно|они) )?(?P<fact>[^,.!?;]+)$|'
    r'^(?P<en_time>(?:one|an?|two|three|four|five|six|\d+) (?:hours?|days?|weeks?|months?|minutes?|years?)) later[, ]+'
    r'(?:I|we|he|she|it|they) (?P<en_fact>[^,.!?;]+)$', re.I)


def _change_over_time(story, language):
    """A later observation is evidence of a change in time, not proof of its cause."""
    turns = _SENTENCES.split(story.strip().rstrip('.!?…'))
    if len(turns) < 2 or re.search(r'["«“]|\b(?:if|если|вдруг окажется|suppose|perhaps|maybe)\b', story, re.I):
        return None
    ru = language == 'ru'
    if elapsed := _ELAPSED.fullmatch(turns[-1]):
        fact = elapsed['fact'] if ru else elapsed['en_fact']
        period = elapsed['time'] if ru else elapsed['en_time']
        if fact and 2 <= len(_words(fact)) <= 4 and not re.search(r'\b(?:буд\w*|бы|может|will|might|would)\b', fact, re.I):
            period = period.lower()
            return (f'«{fact}» — {period} спустя. В какой момент стали видны первые признаки?' if ru else
                    f'“{fact}” — {period} later. When did you first notice a change?')
    habit = re.search(r'\b(?:I started|I began) (\w+ing [^,.;!?]{2,75})', turns[0], re.I)
    if habit and re.search(r'\b(?:talk(?:ed|ing)?|chat(?:ted|ting)?|conversation)\b', turns[-1], re.I) and re.search(
            r'\b(?:long after|longer|for hours|hours later|until|for the first time)\b', turns[-1], re.I):
        action = re.split(r'\s+(?:before|after|every|each|whenever|while)\b', habit[1], maxsplit=1, flags=re.I)[0]
        words = _words(action)
        if len(words) > 4:
            # In a locative habit the object and a deictic location suffice.
            loc = re.search(r'\s+(?:by|under|beside|near|at|in|on)\s+', action, re.I)
            if loc and 2 <= len(_words(action[:loc.start()])) <= 3:
                action = action[:loc.start()] + ' there'
        if 1 < len(_words(action)) <= 4:
            return f'Do you think {_display(action, False)} helped keep the conversation going?'
    return None


def _recording(story, language):
    """Distinguish what happened in the room from what actually made it into a recording."""
    if not re.search(r'\b(?:видео|кадр\w*|запис\w*|съ[её]м\w*|камер\w*|record(?:ing|ed)?|video|camera|footage|photo)\b', story, re.I):
        return None
    if re.search(r'\b(?:если|если бы|if|might|would|представь)\b|[«“"]', story, re.I):
        return None
    effect = re.search(r'\b(?:(?:можно )?(?P<ru>слышно|видно) (?:было )?только|'
                       r'(?:you (?:could|can) only|all (?:we|you|I) (?:can|could)) (?P<en>hear|see)(?: (?:was|is))?) '
                       r'(?P<subject>[^,.;!?]+)', story, re.I)
    if not effect or not effect[language]:
        return None
    ru = language == 'ru'
    subject = re.split(r'\s+(?:на видео|на фото|на записи|в кадре|on (?:the )?(?:video|camera|recording|screen)|'
                       r'in (?:the )?(?:shot|recording|video))\b', effect['subject'], flags=re.I)[0]
    if not 1 <= len(_words(subject)) <= 4 or re.search(r'\b(?:that|what|when|что|как|когда)\b', subject, re.I):
        return None
    if ru:
        return (f'Для звуковой дорожки у меня уже есть название — «{subject} соло». В комнате это тоже было так громко?' if
                (effect['ru'] or '').lower() == 'слышно' else f'Так и просится подпись «{subject} крупным планом». А что осталось за кадром?')
    if (effect['en'] or '').lower() == 'hear':
        return f'Apparently {_display(subject, False)} got the speaking part! Was it that loud in the room too?'
    return f'Apparently {_display(subject, False)} got the close-up. Was that what you saw from behind the camera?'


def _listening_turn(story, language, heard):
    """Offer language help tied to a stated detail when its causal role is uncertain."""
    ru = language == 'ru'
    options = []
    if ru:
        for pattern, english, explanation in _BRIDGES:
            if mark := re.search(r'\b(?:' + pattern + r')\b', story, re.I):
                options.append(f'Твоё «{mark[0].lower()}» здесь можно передать как “{english}”. {explanation}')
    if duration := _TIME.search(story):
        value = duration[1]
        options.append(f'«{value}» — хорошая деталь для Speaking. Сразу понятен масштаб времени.' if ru else
                       f'I’d keep “{value}” in there. It gives the timing some scale.')
    clauses = [s for _, s in _segments(story)]
    for clause in reversed(clauses):
        if 2 <= len(_words(clause)) <= 4:
            options.append(f'На фразе «{clause}» я бы сделал короткую паузу. Дай слушателю представить этот момент.' if ru else
                           f'I’d pause after “{clause}”. Give the listener a beat to picture that.')
    # A quoted span needs no guesses about its grammatical role. A name,
    # number or modifier can still support a specific Speaking suggestion.
    for clue in reversed(list(re.finditer(
            r'\b(?:без|вместо|кроме|из-за|вокруг|without|except for|instead of|because of|surrounded by) '
            r'[^,.;:!?«»“”]{2,70}', story, re.I))):
        phrase = re.split(r'\s+(?:а|но|я|мы|и потом|and then|but|when|I|we)\b', clue[0], maxsplit=1, flags=re.I)[0]
        if 2 <= len(_words(phrase)) <= 4:
            options.append(f'Я бы выделил голосом «{phrase}». Здесь слышно, что меняет ситуацию.' if ru else
                           f'I’d put the emphasis on “{phrase}”. That detail changes how the scene plays out.')
    options.append('Я пока упустил главную деталь. Что мне стоит понять про этот случай?' if ru else
                   'I think I missed the main point. What should I understand about this one?')
    for option in options:
        if not heard.intersection(_parts(option)) and not echoes(option, story):
            return option
    return 'Я слушаю.' if ru else 'I’m listening.'


def leave_the_floor(line, story, language, memory, *, history=(), recent=()):
    """Select a new contribution using what the learner said and has already heard."""
    heard = set()
    for reply in (*recent, memory.get('last', '')):
        heard.update(_parts(reply))

    def fresh(candidate):
        return bool(candidate and not _EMPTY_QUESTION.search(candidate) and
                    not echoes(candidate, story) and not heard.intersection(_parts(candidate)))

    segments = _SENTENCES.split(line.strip())
    # A quotation alone is not a contribution. Nor does it ground an unrelated
    # hobby or travel question that happened to follow it.
    ending = segments[-1]
    if len(segments) > 1 and ending.endswith('?') and (
            _EMPTY_QUESTION.search(ending) or heard.intersection(_parts(ending)) or not _shared_detail(ending, story)):
        remark = ' '.join(segments[:-1])
        meaningful = re.sub(r'[«“"][^»”"]+[»”"]', '', remark).strip(' .!?—')
        if fresh(remark) and _shared_detail(meaningful, story) and not _restates(remark, story):
            return remark
    elif fresh(line) and _shared_detail(line, story) and not _restates(line, story):
        return line
    changed = _CHANGE_OF_PLAN.search(story)
    if changed and language == 'en':
        question = f'How did you get from a plan to {changed[1]} to {changed[2]}?'
        if fresh(question):
            return question
    outcome = _outcome(story, language)
    if fresh(outcome):
        return outcome
    relation = _relation_reply(story, language)
    if fresh(relation):
        return relation
    detail = story_detail.respond(story, history, language, memory)
    if fresh(detail):
        return detail
    for listener in (narrative_choice.respond, narrative_payoff.respond, _change_over_time, _recording):
        reaction = listener(story, language)
        if fresh(reaction):
            return reaction
    causal = _cause_followup(story, language)
    if causal and not heard.intersection(_parts(causal)):
        return causal
    linked = _linked_detail(story, language)
    if fresh(linked):
        return linked
    if fresh(ending) and _shared_detail(ending, story) and not _restates(ending, story):
        return ending
    # A short exact mention is safe even when its inflection or actor cannot
    # be resolved. Use it for listening/IELTS feedback rather than guessing.
    ru = language == 'ru'
    clauses = [clause for _, clause in _segments(story)]
    # The event parser can split coordinated subjects even when there is no
    # discourse marker (e.g. «а утром сестра …»).
    clauses += [event.clause for event in resolve(story, history or [], language).events]
    for clause in reversed(clauses):
        if anchor := story_detail.focus(clause, language):
            option = (f'Для Speaking я бы сохранил деталь «{anchor}». С ней легче представить сцену.' if ru else
                      f'I’d keep “{anchor}” in your Speaking answer. It gives the listener something to picture.')
            if fresh(option):
                return option
    return _listening_turn(story, language, heard)
