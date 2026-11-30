"""Map the evidence selected by the local humor model to a speaker's comic viewpoint.

Slots are grounded in two different parts of the account. A role or billing is an
imagined interpretation of what happened, never another event added to the story.
"""
from dataclasses import dataclass
import re

from english_rephrase import verb_form
from story_context import resolve
import story_props
import humor_grounding
import humor_realizer
import humor_contradiction
import wit_analogy
import wit_consequence
import wit_entitlement
import wit_exchange
import wit_misreading
import wit_revaluation
import wit_outcome
from humor_wording import echoes


@dataclass(frozen=True)
class Frame:
    move: str
    slots: dict[str, str]


_WORD = re.compile(r"[^\W_]+(?:[-’'][^\W_]+)*", re.U)
_QUOTE = re.compile(r'''[«“"]([^»”"\r\n]{2,60})[»”"]|(?<!\w)'([^'\r\n]{2,60})'(?!\w)''')
_LEAD = re.compile(r"^(?:(?:well|at first|first|in fact|instead|but|and|so|yet|then|in the end|it turned out that|"
                   r"as it turned out|only to find that|оказалось[,]? что|в итоге|в результате|сначала|тут|зато|но|а|и|потом)\b[ ,]*)+", re.I)
_EMPTY = re.compile(r"^(?:(?:вс[её]|он[аио]?|тебе|тебя|ты|вы|это|так|там|его|её|их|уже|они|я|мы|мне|что|ничего|только|ещ[ёе]|"
                    r"you|your|we|they|she|he|me|it|him|her|them|this|that|one|a|the|some|into|out|up|to|for|of|all|only|there|something)[ ,]*)+$", re.I)
_POV = {"my": "your", "our": "your", "myself": "yourself", "mine": "yours", "i": "you", "we": "you", "я": "ты", "мы": "вы",
        "мой": "твой", "мою": "твою", "моя": "твоя", "мои": "твои", "моё": "твоё", "наш": "ваш", "наша": "ваша",
        "мне": "тебе", "у меня": "у тебя", "нам": "вам", "моего": "твоего", "моей": "твоей",
        "меня": "тебя", "наши": "ваши"}
_PERSONAL = re.compile(r"\b(?:i|we|myself|my|mine|our|у меня|я|мы|мой|мою|моя|мои|моё|наш|наша|наши|мне|меня|нам|моего|моей)\b", re.I)
_WEAK_OBJ = re.compile(r"^(?:it|them|me|him|her|us|each other|itself|something|that|this|one|all|my|your|the|"
                       r"его|е[её]|их|меня|нас|это|что|что-то|себя|там|того|то)\b(?:\s+(?:to|за|на|что|was|that)\b|$)", re.I)
_CUTOFF = re.compile(r"\s+(?:because|although|so that|in order to|which|whereas|who|that was|and (?:i|we|he|she|they|my)|"
                     r"потому|чтобы|котор\w*|хотя|но |так что)\b", re.I)
_NEG = re.compile(r"\b(?:never|not|no|without|off|empty|nothing|nobody|only|instead|alone|"
                  r"ни разу|не|без|выключ\w*|никто|ни одного|пуст\w*|только|одн[иао]|один|снова)\b|n['’]t\b", re.I)
_AIM = re.compile(r"\b(?:in order to|supposed to|planned to|was meant to|came to|hoped to|wanted to|decided to|"
                  r"чтобы|собирал(?:ся|ась|ись)|планировал[аи]?|решил[аи]?|хотел[аи]?|мечтал[аи]?)\s+([^,;.!?]+)", re.I)
_ONLY = re.compile(r"\b(?:only (?:(?:one|thing) (?:left|remaining) was |the )?|nothing (?:left )?but |"
                   r"all that (?:was left|remained) was |всего лишь |(?:остал[а-яё]* |остал[а-яё]*\s+.*? )?только )([^,.!?;]+)", re.I)
_MEASURE = re.compile(r"\b(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten|twelve|twenty|thirty|forty|fifty|a whole|an entire|"
                      r"одну?|один|два|две|три|четыре|пять|шесть|семь|десять|сорок|цел(?:ую|ых|ый|ое))"
                      r"\s+(?:hours?|minutes?|days?|weeks?|times|attempts?|tries|miles?|seconds?|kilometres?|"
                      r"час\w*|минут\w*|недел\w*|день|дня|дней|попыт\w*|километр\w*|раз\w*)\b", re.I)
_REACT = re.compile(r"\b(?:clapped|applaud\w*|cheer\w*|praised?|prefer\w*|liked|photograph\w*|admired|voted|starred|"
                    r"хвал\w*|похвал\w*|аплод\w*|голосова\w*|понравил\w*|лучше|снимал\w*|хлопал\w*)\b", re.I)
# Job titles follow what the accidental participant actually did. The
# performer is extracted separately, so objects of these verbs never get promoted.
_JOBS = (
    (r"\b(?:guards?|guarded|checked tickets|on guard|stood watch|охраня\w*|проверя\w* билеты|дежур\w*)\b", "head of security", "начальник охраны"),
    (r"\b(?:tast(?:ed|es)|lick(?:ed|s)|ate|eats|съе[лш]\w*|доел\w*|пробу\w*|слиза\w*|облиза\w*)\b", "official taste tester", "главный дегустатор"),
    (r"\b(?:woke|wakes|wake|разбудил\w*|будит)\b", "head of the wake-up service", "заведующий побудкой"),
    (r"\b(?:steer(?:ed|s)|drove|navigat\w*|guided|в[её]л\w*|рулил\w*|проложил\w*)\b", "director of navigation", "главный штурман"),
    (r"\b(?:delivered|handed out|carried off|carried away|разносил\w*|доставил\w*|раздал\w*|утащи\w*)\b", "head of deliveries", "начальник доставки"),
    (r"\b(?:sang|danced|performed|snored|пел[аи]?|танцевал\w*|храпел\w*)\b", "headline act", "главный артист"),
    (r"\b(?:collected|sorted|arranged|tidied|сортировал\w*|разложил\w*|собрал[аи]?)\b", "head of collections", "заведующий коллекцией"),
)
_JOBS = [(re.compile(pat, re.I), en, ru) for pat, en, ru in _JOBS]
_ROLE = re.compile(r"\b(?:as (?:a|an|the) |mistook .{1,50}? for (?:a |an |the )?|"
                   r"принял[аи]? .{1,50}? за |в роли |в качестве )([^,.!?;]+)", re.I)
_HYPOTHESIS = re.compile(r"^(?:what if|imagine if|if only|if i were|если бы|представь если|а что если)\b", re.I)
_OPINION = re.compile(r"^(?:i (?:am )?agree|i (?:think|hope) (?:we|i) should|я соглас[еённа]+|я думаю,? (?:нам|мне) стоит)\b", re.I)
_RU_TRANSITIVE = re.compile(
    r"(?:^|\b(?:я|мы)\s+)(?:ис[пс][её]к|испекл[аи]|сварил[аи]?|купил[аи]?|заказал[аи]?|подарил[аи]?|"
    r"нарисовал[аи]?|приготовил[аи]?|зав[её]л|сделал[аи]?|поставил[аи]?|установил[аи]?|прин[её]с|"
    r"снял[аи]?|надел[аи]?|сочинил[аи]?|собрал[аи]?|распечатал[аи]?|взял[аи]?)\s+([^,.!?;]+)", re.I)
_EN_GOAL = re.compile(r"\bto (?!the |my |a |an )((?:save|learn|see|catch|show|keep|help|surprise|film|watch|"
                      r"record|avoid|hang|impress|fix|celebrate|meet|make|buy|pick up) [^.,;!?]+)", re.I)
_EN_WORE = re.compile(r"\b(?:wore|wearing|put on) ((?:a |an |the |my |our )[^,.;!?]+)", re.I)
_UNSEEN = re.compile(r"\b(?:camera (?:stayed|was|remained) off|no ?body (?:saw|watched|looked)|no audience|empty audience|"
                     r"никто не (?:увидел|посмотрел)|(?:камер\w*|экран\w*) .{0,20}выключ\w*)", re.I)
_GOT_ATTENTION = re.compile(r"\b(?:pictures?|photos?|videos?) of (.+?)(?: than | instead|$)|"
                            r"\b(?:asked for|only wanted|wanted only|preferred|applauded|cheered for|voted for) (.{2,60}?)(?: instead| than|$)|"
                            r"\b(?:фотографировали|снимали|похвалили|попросили|обсуждали|оценили) (?:только )?([^,.!?]+)", re.I)
_KEPT = re.compile(r"(?:the )?only (?:thing|part|one) (?:\w+ ){0,4}?(?:was|is) (.+)$|"
                   r"(?:all (?:that )?(?:remained|was left) (?:was|of .+? was)) (.+)$", re.I)
_SETTLED = re.compile(r"\b(?:moved in|set up camp|claimed (?:it|the)|settled in|поселил\w*|заселил\w*|облюбова\w*)\b", re.I)
_PAID = re.compile(r"\b(?:spent|took|waited|queued|struggled|worked|потрат\w*|занял\w*|ждал\w*|ушло|простоя\w*|репетир\w*)\b", re.I)
_NOMINATIVES = {'дворнику':'дворник', 'коту':'кот', 'собаке':'собака', 'брату':'брат', 'сестре':'сестра', 'соседу':'сосед',
                'охраннику':'охранник', 'уборщице':'уборщица', 'папе':'папа', 'маме':'мама',
                'кота':'кот', 'собаку':'собака', 'коробку':'коробка', 'упаковку':'упаковка', 'ленту':'лента'}
_MISDELIVERED = re.compile(r'\b(?:took (?:it|that) as|mistook|claimed it|was the only (?:one|guest)|'
                          r'принял[аи]? (?:это |его |её |их )?за|достал(?:ся|ась|ись)|единственн\w+ гост\w*)\b', re.I)
_PRODUCED = re.compile(r'\b(?:baked?|sent|wrapped|painted|built|brought|dressed|wore|bought|made|set up|put out|prepared|'
                       r'прин[её]с\w*|исп[её]к\w*|сфотографир\w*|сня[лт]\w*|приготови\w*|подарил\w*|репетир\w*|заказал\w*)\b', re.I)


def _label(text):
    text = _CUTOFF.split(_LEAD.sub('', text).strip(' .,!;:?–—«»“”"'), maxsplit=1)[0].strip()
    if (not text or len(text.split()) > 12 or len(text) > 90 or _EMPTY.fullmatch(text) or
            re.search(r"\b(?:and|but|to|for|of|the|from|as|и|но|в|у|для|или|потому что)$", text, re.I)):
        return ''
    text = re.sub(r'\bI (am|was)\b', lambda m: 'you are' if m[1].lower() == 'am' else 'you were', text, flags=re.I)
    return _PERSONAL.sub(lambda m: _POV[m[0].lower()], text)


def _noun(event):
    if event and not _WEAK_OBJ.match(event.object):
        if re.match(r'^(?:until|from|to|by|through|за|от|пока)\s', event.object, re.I):
            return ''
        return _label(event.object)
    return ''


def _topic(view):
    """Keep a whole, short anchored description when a noun loses the point."""
    return _label(view)


def _predicate(view, event, ru):
    # Remove first person only if a natural verb phrase survives; quotations
    # may otherwise need the whole clause to retain tense, negation and actor.
    text = _LEAD.sub('', view.strip(" .,!?;"))
    if not ru:
        match = re.match(r"^(?:I|we)\s+([a-z'-]+)\b(.*)$", text, re.I)
        if match and not re.search(r'\b(?:and|but|while)\b', text, re.I):
            verb, rest = match.groups()
            form = verb_form(verb.lower())
            if form and form[0] not in ('be', 'do', 'have') and rest.strip():
                root = form[0]
                if root.endswith('ie'):
                    root = root[:-2] + 'y'
                elif root.endswith('e') and not root.endswith(('ee','ye','oe')):
                    root = root[:-1]
                elif root in ('run', 'get', 'sit', 'put', 'swim', 'stop', 'plan', 'win'):
                    root += root[-1]
                return _label(root + 'ing' + rest)
    return _topic(text) or _noun(event)


def _event(view, language):
    parsed = resolve(view, [], language).events
    return parsed[-1] if parsed else None


def _nouns(text):
    return {w.lower() for w in _WORD.findall(text) if len(w) > 2 and w.lower() not in ('the','your','our','was','are','you')}


def plan(cue, language):
    """Choose a comic relation and supply newly composed, perspective-safe labels."""
    ru = language == 'ru'
    if not cue or _HYPOTHESIS.match(cue.setup.strip()) or not cue.payoff or _OPINION.match(_LEAD.sub('', cue.payoff)):
        return None
    start, end = cue.setup, cue.payoff
    if semantic := humor_contradiction.infer(start, end, ru):
        move, roles = semantic
        slots = {name: _label(value) for name, value in roles.items()}
        if all(slots.values()):
            return Frame(move, slots)
    first, last = _event(start, language), _event(end, language)
    intended = _AIM.search(start) or (not ru and _EN_GOAL.search(start))
    setup = _label(intended[1]) if intended else ''
    object_phrase = _RU_TRANSITIVE.search(start) if ru else _EN_WORE.search(start)
    if not setup and object_phrase:
        setup = _label(object_phrase[1])
        if ru:
            setup = re.sub(r'^(?:на пикник|домой|на работу|на праздник|с собой|из дома)\s+', '', setup, flags=re.I)
    setup = setup or _noun(first) or _predicate(start, first, ru)
    resolved_payoff = resolve(end, [start], language)
    if resolved_payoff.resolved and not resolved_payoff.ambiguous:
        end = resolved_payoff.text
        last = resolved_payoff.events[-1] if resolved_payoff.events else last
    if _UNSEEN.search(end) and setup:
        if not ru and re.search(r'\bcamera ', end, re.I):
            return Frame('credit', {'extra': setup, 'star': 'the camera that took the day off'})
        if ru and re.search(r'\bкамер', end, re.I):
            return Frame('credit', {'extra': setup, 'star': 'камера, у которой сегодня выходной'})
    outcome = _predicate(end, last, ru) if _NEG.search(end) else _noun(last)
    outcome = outcome or _topic(end) or _noun(last)
    # A quoted name or a small leftover can be the whole payoff. Never
    # remove a negation to get one, or replace the learner's attribution.
    quote = _QUOTE.search(end)
    if quote and not _NEG.search(end[:quote.start()]):
        outcome = _label(quote.group(1) or quote.group(2)) or outcome
    only = _ONLY.search(end)
    if only and not _NEG.search(end[:only.start()]):
        remainder = _label(only[1])
        if remainder and not _WEAK_OBJ.match(remainder):
            outcome = ('только ' if ru else 'only ') + remainder
    if kept := _KEPT.search(end):
        outcome = _label(kept[1] or kept[2]) or outcome
    if not setup or not outcome or _nouns(setup) == _nouns(outcome):
        return None

    star = _label(last.actor) if last else ''
    if star and _SETTLED.search(end) and not _NEG.search(end) and not ru:
        return Frame('promotion', {'worker': star, 'job': 'rent-free tenants of ' + setup})
    target = _GOT_ATTENTION.search(end)
    if target:
        picked = _label(next(part for part in target.groups() if part))
        if picked and _nouns(picked) != _nouns(setup) and not _NEG.search(end[:target.start()]):
            if ru:
                picked = re.sub(r'^\w+', lambda m: _NOMINATIVES.get(m[0].lower(), m[0]), picked)
            return Frame('credit', {'star': picked, 'extra': setup})
    if cue.kind == 'misplaced_role' and last:
        actual_role = _ROLE.search(end)
        if actual_role and (_noun(last) or star):
            worker = _noun(first) or _label(first.actor) if first else ''
            job = _label(actual_role[1])
            if worker and job and job.casefold() not in worker.casefold():
                return Frame('promotion', {'worker': worker, 'job': job})
        # Promote the performer only when the learner explicitly names them.
        if star and not _WEAK_OBJ.match(star) and not _NEG.search(last.clause):
            for verbs, en_job, ru_job in _JOBS:
                if verbs.search(last.action):
                    return Frame('promotion', {'worker': star, 'job': ru_job if ru else en_job})
    if _REACT.search(end) and _noun(last) and not _NEG.search(end):
        recipient = _noun(last)
        return Frame('credit', {'star': _NOMINATIVES.get(recipient.casefold(), recipient), 'extra': setup})
    cost = _MEASURE.search(start)
    if cue.kind == 'disproportion' and cost and _PAID.search(start):
        paid = _predicate(start, first, ru)
        cost_label = paid if paid and cost[0].casefold() in paid.casefold() else _label(cost[0] + ' — ' + setup)
        if cost_label:
            return Frame('price', {'cost': cost_label, 'prize': outcome})
    if cue.kind == 'misplaced_role' and _noun(last) and not _NEG.search(end):
        return Frame('credit', {'star': outcome, 'extra': setup})
    return Frame('review', {'promise': setup, 'delivery': outcome})


def _explicit_reception(text, history):
    """A stated choice by an audience is stronger than an implied punchline.

    Only compare an actual presentation with someone's preference or
    reinterpretation. Two unrelated nouns are insufficient evidence.
    """
    spans = humor_grounding.evidence_spans(text)
    if len(spans) < 2 and history and re.match(r'^(?:но|а |теперь|зато|в итоге|but |instead|then )', text, re.I):
        spans = humor_grounding.evidence_spans(history[-1])[-1:] + spans
    for i in range(len(spans) - 1, 0, -1):
        pay = spans[i]
        attention = _GOT_ATTENTION.search(pay)
        if (not attention and not _MISDELIVERED.search(pay) and not _SETTLED.search(pay)) or _HYPOTHESIS.match(pay) or re.search(
                r"\b(?:didn't|did not|nobody|никто не|не стали)\b", pay, re.I):
            continue
        setup = next((s for s in reversed(spans[max(0, i - 2):i]) if _PRODUCED.search(s)), '')
        if setup:
            return humor_grounding.Cue(setup, pay, 'misplaced_role', 1.)
    # A stated aim followed by an explicitly thwarted outcome can be understood
    # even if none of the nouns occurred in the classifier's training topics.
    for i in range(len(spans) - 1, 0, -1):
        payoff = spans[i]
        if not re.search(r"\b(?:nowhere|nobody|nothing|only|instead|still couldn't|never did|"
                         r"некуда|никому|ничего|никто|только|вместо|так и не)\b", payoff, re.I):
            continue
        setup = next((s for s in reversed(spans[max(0,i-2):i]) if _AIM.search(s) or _EN_GOAL.search(s)), '')
        if setup and not _HYPOTHESIS.match(setup):
            return humor_grounding.Cue(setup, payoff, 'unintended_result', 1.)
    return None


def _new_perspective(pairs, cue, language, memory):
    """Compete candidate readings before the decoder puts any of them into words."""
    options = []
    for a, b, left, right in pairs:
        if _HYPOTHESIS.match(a) or _HYPOTHESIS.match(_LEAD.sub('', b)) or _OPINION.match(_LEAD.sub('', b)):
            continue
        agreed = cue is not None and (a, b) == (cue.setup, cue.payoff)
        # An action that directly cancels its stated goal is also evidence when
        # the statistical event ranker hasn't seen the subject of this story.
        for model, move, origin in ((wit_entitlement, 'consequence', 'inferred_privilege'),
                                    (wit_consequence, 'consequence', 'inferred_consequence'),
                                    (wit_revaluation, 'consequence', 'audience_revaluation'),
                                    (wit_outcome, 'consequence', 'reframed_outcome'),
                                    (wit_analogy, 'riff', 'learned_analogy'),
                                    (wit_misreading, 'consequence', 'projected_activity')):
            idea = model.infer(a, b, language)
            if idea is None or idea.concept.casefold() in (a + ' ' + b).casefold():
                continue
            score = getattr(idea, 'confidence', 1.) + .09 * agreed - .045 * (right - left - 1)
            options.append((score, right, idea, move, origin, a, b, agreed))
            if move == 'riff':
                related = wit_entitlement.role_consequence(idea, b, language)
                if related is not None:
                    options.append((score + .06, right, related, 'consequence', 'role_consequence', a, b, agreed))
    for _, _, idea, move, origin, a, b, agreed in sorted(options, key=lambda o: o[:2], reverse=True):
        slots = {'anchor': idea.anchor, 'twist': idea.concept, 'domain': idea.domain}
        if getattr(idea, 'duty', '') and memory and idea.concept.casefold() in memory['last'].casefold():
            slots.update(twist=idea.duty, domain='obligation')
        line = humor_realizer.render(language, move, slots, memory)
        if line and not echoes(line, a + ' ' + b):
            return line, {'relation': cue.kind if agreed else idea.domain, 'move': move, 'setup': a,
                          'payoff': b, 'grounding': origin, **slots}
    return None


def _generate(text, history, language, memory):
    if humor_grounding.serious_turn(text, history):
        return None
    ru = language == 'ru'
    pairs = humor_grounding.story_pairs(text, history)
    # Compare both legs before classifying an incidental participant or prop.
    # Prefer the newest complete exchange; a preceding message may supply
    # the outward leg when the learner continues the same story.
    exchanges = wit_exchange.event_pairs(text) + [(a, b) for a, b, _, _ in reversed(pairs)]
    for setup, payoff in dict.fromkeys(exchanges):
        exchange = wit_exchange.infer(setup, payoff, language)
        if exchange:
            anchor = exchange.anchor
            if exchange.host:
                anchor = exchange.host + (' ' if ru else ', ') + anchor
            if len(anchor.split()) > 11:
                anchor = exchange.anchor
            slots = {'anchor': anchor, 'twist': exchange.concept, 'domain': exchange.domain}
            if (memory and exchange.anchor.casefold() in memory['last'].casefold()
                    and exchange.concept.casefold() in memory['last'].casefold()):
                next_count = wit_exchange.projected_count(exchange, language)
                if next_count:
                    slots.update(twist=next_count, domain='exchange_next')
            line = humor_realizer.render(language, 'exchange', slots, memory)
            if line and not echoes(line, text):
                return line, {'relation': 'unexpected_gain', 'move': 'exchange', 'grounding': 'exchange_counts',
                              'setup': setup, 'payoff': payoff, 'sent': exchange.sent, 'received': exchange.received,
                              'item': exchange.item, 'filled': exchange.filled, **slots}
    duration = _MEASURE.search(text)
    vehicle = re.search(r'\b(?:bus|tram|train|автобус\w*|трамва\w*|поезд\w*)\b', text, re.I)
    if duration and vehicle and re.search(r'\b(?:waited|ждал[аи]?)\b', text, re.I):
        suggestion = re.search(r'\b(?:should|might as well|лучше|стоило) (?:just |было )?(cycle|walk|пешком|пройтись)\b', text, re.I)
        if suggestion:
            alternative = suggestion[1].lower()
            slots = {'cost': duration[0] + (' ожидания' if ru else ' of waiting'),
                     'prize': ('расписание с советом «' + alternative + '»' if ru else
                               'a ' + vehicle[0].lower() + ' timetable that says “' + alternative + '”')}
            line = humor_realizer.render(language, 'price', slots, memory)
            if line:
                return line, {'relation': 'disproportion', 'move': 'price', 'setup': duration[0],
                              'payoff': suggestion[0], 'grounding': 'explicit_roles'}
    if terms := story_props.ticket_terms(text, language, memory):
        kind, price = terms
        if kind == 'self_service':
            frame = Frame('promotion', {'worker': 'гость выставки' if ru else 'the gallery visitor',
                                        'job': 'ставить чайник' if ru else 'head of the tea service'})
        else:
            frame = Frame('price', {'cost': price or ('ноль рублей' if ru else 'free entry'),
                                    'prize': ('съедобный билет' if ru else 'an edible ticket') if price else
                                    ('частная экскурсия' if ru else 'a private viewing')})
        line = humor_realizer.render(language, frame.move, frame.slots, memory)
        if line:
            return line, {'relation': 'misplaced_role', 'move': frame.move, 'setup': memory['last'],
                          'payoff': text, 'grounding': 'explicit_roles'}
    # Explicit roles or a location in the preceding turn also describe an
    # incongruity within a single sentence, before the pair ranker can fire.
    details = story_props.second_job_details(text, history, language)
    if details:
        tool, job, storage, purpose = details
        if storage and story_props._CUP.search(tool):
            frame = Frame('review', {'promise': 'чашка чая' if ru else 'a cup of tea',
                                     'delivery': '«напиток» — ' + job if ru else 'a cup of ' + job})
        else:
            frame = Frame('promotion', {'worker': _label(tool), 'job': purpose})
        line = humor_realizer.render(language, frame.move, frame.slots, memory)
        if line:
            return line, {'relation': 'misplaced_role', 'move': frame.move, 'setup': tool,
                          'payoff': job, 'grounding': 'explicit_roles'}
    if found := story_props.odd_location_details(text, history, language):
        anchor, kind = found
        shelves = {'shoe': ('обувной отдел', 'the footwear aisle'), 'cold': ('отдел заморозки', 'frozen goods'),
                   'music': ('музыкальные инструменты', 'musical instruments')}
        slots = {'billing': shelves[kind][0 if ru else 1], 'footnote': anchor}
        line = humor_realizer.render(language, 'title', slots, memory)
        if line:
            return line, {'relation': 'misplaced_role', 'move': 'title', 'setup': text,
                          'payoff': anchor, 'grounding': 'explicit_roles'}
    if story_props._HANG.search(text):
        from story_reply import _display
        context = resolve(text, history, language)
        gallery = story_props.gallery_details(context.events, context.previous, language, _display)
        if gallery:
            credit, venue, _ = gallery
            kitchen = bool(re.search(r'кухне|kitchen', venue, re.I))
            fee = ('чай' if kitchen else 'аплодисменты') if language == 'ru' else ('tea' if kitchen else 'applause')
            line = humor_realizer.render(language, 'admission', {'venue': venue, 'fee': fee}, memory)
            if line:
                return credit + line, {'relation': 'misplaced_role', 'move': 'admission',
                                       'setup': (context.events[-2].clause if len(context.events) > 1 else text),
                                       'payoff': context.events[-1].clause, 'grounding': 'explicit_roles'}
    cue = humor_grounding.select(text, history, pairs=pairs)
    source = 'learned'
    # If a classifier picked a colourful incidental clause, an explicit
    # prerequisite or an opposed action can still identify the real payoff.
    if cue is None or not humor_contradiction.infer(cue.setup, cue.payoff, ru):
        spans = humor_grounding.evidence_spans(text)[-8:]
        if len(spans) == 1:
            spans = re.split(r'\s+(?=by \w+ing\b|с советом |с просьбой )', spans[0], maxsplit=1, flags=re.I)
        direct = next(((a, spans[i]) for i in range(len(spans)-1, 0, -1)
                       for a in reversed(spans[max(0, i-2):i])
                       if humor_contradiction.infer(a, spans[i], ru)), None)
        if direct:
            cue = humor_grounding.Cue(direct[0], direct[1], 'reversal', 1.)
            source = 'explicit_roles'
    if cue is None:
        cue = _explicit_reception(text, history)
        source = 'explicit_roles'
    frame = plan(cue, language)
    # Exact, short participant roles already express an interpretation (the
    # gift wrap upstaging the gift). A quoted verdict rarely does. Try to
    # infer an additional role or consequence even if the first ranker abstains.
    if (frame is None or frame.move in {'review', 'backfire', 'price', 'title', 'loop'}
            or frame.move == 'credit' and not _GOT_ATTENTION.search(cue.payoff)
            or any(
                len(value.split()) >= 5 for value in frame.slots.values())):
        if fresh := _new_perspective(pairs, cue, language, memory):
            return fresh
        if fresh := _new_perspective(humor_grounding.linked_pairs(text), cue, language, memory):
            return fresh
    if frame is None or frame.move == 'review':
        return None
    line = humor_realizer.render(language, frame.move, frame.slots, memory)
    if not line:
        return None
    # Keep provenance with this single turn, outside the learner's saved facts.
    return line, {'relation': cue.kind, 'move': frame.move, 'setup': cue.setup, 'payoff': cue.payoff,
                  'grounding': source}


def generate(text, history, language, memory):
    preview = None if memory is None else {**memory, 'wordings': memory['wordings'].copy()}
    generated = _generate(text, history, language, preview)
    if generated and not echoes(generated[0], text):
        if memory is not None:
            memory['wordings'] = preview['wordings']
        return generated
    return None
