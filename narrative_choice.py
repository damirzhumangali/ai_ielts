"""Relate a still-open decision or an explicit contrast to the learner's own details."""
import re


_REPORTED = re.compile(r'''[«»“”"]|\b(?:if only|suppose|imagine if|если бы|допустим|представь)\b''', re.I)
_LEAD = {
    'en': re.compile(
        r"^(?:(?:now|for now|still|but|and|so)\s*,?\s+)*(?:(?:i|we|she|he|they|(?:my|our) \w+)\s+"
        r"(?:still\s+)?(?:haven't|have not|hasn't|has not)\s+(?:yet\s+)?decided|"
        r"(?:i(?:'m| am)|we(?:'re| are)|(?:she|he|they|(?:my|our) \w+)(?:'s|'re| is| are))\s+(?:still\s+)?"
        r"(?:trying to (?:choose|decide)|not (?:yet )?sure|torn|undecided|debating|weighing|choosing|deciding|wondering)|"
        r"(?:i|we)\s+(?:still\s+)?(?:can't|cannot) (?:decide|choose|make up (?:my|our) minds?))\b", re.I),
    'ru': re.compile(
        r"^(?:(?:а|но|теперь|пока|ещ[её]|вс[её] ещё|до сих пор|сам[аи]?|мы|я|он[аи]?|"
        r"(?:мо[йяие]|наш[аи]?) [а-яё-]+)\s*,?\s+)*"
        r"(?:так и не решил[аи]?|не (?:решил[аи]?|определил(?:ся|ась|ись)|зна[юе]м?)|"
        r"не мо(?:гу|жем) (?:решить|выбрать|определиться)|пыта(?:юсь|емся) (?:решить|выбрать)|"
        r"выбира(?:ю|ем|ет|ют)|реша(?:ю|ем|ет|ют)|дума(?:ю|ем|ет|ют)|раздумыва(?:ю|ем|ет|ют)|колебл(?:юсь|емся)|"
        r"осталось решить|предстоит выбрать)\b", re.I),
}
_BOUNDARY = re.compile(r"[.!?;…]+|,\s*(?=(?:but|а|но)\s)", re.I)
_WH = {
    'en': re.compile(r'^(?:how|when|where|who(?:m)?|which|what)\b', re.I),
    'ru': re.compile(r'^(?:как(?:о[еймюя]|ие|ую|им)?|когда|куда|где|откуда|с кем|кому|сколько|что|чем)\b', re.I),
}
_RATIONALE = re.compile(r'\b(?:because|since|so that|the deciding factor|depends on|'
                        r'потому что|поскольку|зависит от|важнее всего)\b', re.I)
_WORDS = re.compile(r"[\w]+(?:[-'][\w]+)*")


def _short(text, limit):
    return bool(0 < len(_WORDS.findall(text)) <= limit and not re.search(r'[,;.!?—]', text))


def _view(text, lang):
    words = ({'my': 'your', 'our': 'your', 'myself': 'yourself', 'me': 'you', 'us': 'you'} if lang == 'en' else
             {'мой': 'твой', 'моя': 'твоя', 'мою': 'твою', 'мои': 'твои', 'моё': 'твоё', 'мне': 'тебе', 'нам': 'вам'})
    return _WORDS.sub(lambda m: words.get(m[0].lower(), m[0]), text)


def _alternative_question(options, ru, between=False):
    """One attested option can anchor a question without repeating both lists."""
    for option in sorted(options, key=lambda s: len(_WORDS.findall(s))):
        action = bool(re.match(r'^(?:to\s|[а-яё-]+(?:ть|ти|чь)(?:ся|сь)?\b)', option, re.I))
        phrase = re.sub(r'^to\s+', '', option, flags=re.I)
        chunks = re.split(r'\s+(?=при |для |из |до |после |перед |пока |когда |на |в |с |у |по |чтобы |'
                          r'from |in |with |before |after |at |near |for |during |to |instead |when |every |all the )',
                          phrase, flags=re.I)
        # Use the action with its object when short, e.g. "book a cabin".
        # A lone verb such as "go" says little; keep its location if possible.
        core = chunks[0]
        if len(chunks) > 1 and len(core.split()) == 1:
            core += ' ' + chunks[1]
        if _short(core, 3) and (not action or len(core.split()) > 1):
            if action:
                return (f'Что говорит в пользу того, чтобы {core}?' if ru else
                        f'What would make it worthwhile to {core}?')
            if between:
                return (f'Чем привлекает вариант с {core}?' if ru else f'What makes {core} worth considering?')
            return (f'Чем привлекает вариант «{core}»?' if ru else f'What draws you to the option of “{core}”?')
        for chunk in chunks[1:]:
            if _short(chunk, 3):
                return (f'А чем привлекает вариант {chunk}?' if ru else f'What appeals about the option {chunk}?')
    return None


def _open_choice(last, lang):
    from humor_wording import echoes
    lead = _LEAD[lang].match(last)
    if not lead:
        return None
    ru = lang == 'ru'
    options = last[lead.end():].strip(' ,—–')
    options = re.sub(r'^(?:пока|ещ[её]|yet)\s*,?\s+|\s+(?:yet|пока)$', '', options, flags=re.I)
    options = _view(options, lang)
    between = re.match(r'^(между|between)\s+(.+?)\s+(?:и|and)\s+(.+)$', options, re.I)
    if between:
        full = (f'Что важнее всего при выборе между {between[3]} и {between[2]}?' if ru else
                f'What would tip the balance between {between[3]} and {between[2]}?')
        if all(_short(x, 5) for x in between.groups()[1:]) and not echoes(full, last):
            return full
        return _alternative_question(between.groups()[1:], ru, between=True)
    options = re.sub(r'^(?:whether(?: or not)?|if)\s+', '', options, flags=re.I)
    options = re.sub(r'^(?:I|we|he|she|they) should\s+', 'to ', options, flags=re.I)
    options = re.sub(r'^(?:стоит|нужно|лучше) ли\s+|\sли\b', '', options, count=1, flags=re.I)
    options = re.sub(r'^(?:что (?:лучше|выбрать)|which to (?:choose|pick))\s*[—–:-]\s*', '', options, flags=re.I)
    pair = re.split(r',?\s+(?:или|либо|or)\s+', options, flags=re.I)
    if re.search(r"\b(?:I|we|я|мы)\b", options, re.I):
        return None
    if len(pair) == 2 and pair[1].lower() in {'нет', 'не стоит', 'not'}:
        options = pair[0]
    elif len(pair) == 2:
        full = (f'Что помогло бы выбрать — {pair[1]} или {pair[0]}?' if ru else
                f'What would make one option work better — {pair[1]} or {pair[0]}?')
        if all(_short(item, 4) for item in pair) and not echoes(full, last):
            return full
        return _alternative_question(pair, ru)
    if not _short(options, 8):
        return None
    if wh := _WH[lang].match(options):
        full = f'Что помогло бы решить, {options}?' if ru else f'What would help narrow down {options}?'
        if not echoes(full, last):
            return full
        tail = re.sub(r'^to ', '', options[wh.end():].strip())
        if _short(tail, 3):
            if wh[0].lower() in {'когда', 'when'}:
                return f'Какое время подошло бы, чтобы {tail}?' if ru else f'When would it be practical to {tail}?'
            if wh[0].lower() in {'куда', 'где', 'where'}:
                return f'Где было бы удобнее {tail}?' if ru else f'What makes a spot a good place to {tail}?'
        return None
    if ru and re.match(r'^[а-яё-]+(?:ть|ти|чь)(?:ся|сь)?\b', options, re.I):
        return f'Что говорит в пользу того, чтобы {options}?'
    if not ru and options.startswith('to '):
        return f'What would make it worthwhile {options}?'
    return None


_EXPECT = re.compile(
    r"^(?:(?:i|we) (?:had )?(?:expected|pictured|imagined|hoped for|planned|intended)|"
    r"(?:я|мы) (?:ожидал[аи]?|представлял[аи]?|рассчитывал[аи]? на|планировал[аи]?|собирал(?:ся|ась|ись))|"
    r"(?:the plan was|по плану|план был такой))[, ]+", re.I)
_PREVIEW = re.compile(r'^(?:in theory|on paper|in rehearsal|during rehearsal|on the (?:drawing|map)|'
                      r'на бумаге|в теории|на чертеже|на карте|на репетиции)[, ]+', re.I)
_OBSERVED = re.compile(
    r"^(?:(?:we|i) (?:actually )?(?:saw|found|got|heard)|there (?:was|were)|it (?:was|turned out to be)|"
    r"(?:мы|я) (?:увидел[аи]?|услышал[аи]?|получил[аи]?)|там (?:был[аио]?|оказал(?:ся|ась|ось|ись)))\s+", re.I)
_CONTRAST = re.compile(r",?\s+(?:but|whereas|yet|зато|но|а)\s+|[.!;]\s+(?=(?:instead|in reality|"
                       r"на деле|вместо этого|на практике|оказалось)\b)", re.I)
_ACTUALLY = re.compile(r'^(?:(?:in reality|in practice|actually|instead|на деле|на практике|вместо этого|'
                       r'в действительности|оказалось(?:,? что)?)[, ]+)+', re.I)
_OPPOSITES = ((r'quiet|silent|тих\w*', r'noisy|loud|шум\w*|громк\w*'),
              (r'empty|пуст\w*', r'full|packed|crowded|полн\w*|переполн\w*'),
              (r'dry|сух\w*', r'wet|soaked|мокр\w*|сыр\w*'),
              (r'cheap|д[её]шев\w*', r'expensive|costly|дорог\w*'),
              (r'worked|passed|удал(?:ся|ась|ось)|сработал[оаи]?', r'failed|broke|сорвал(?:ся|ась|ось)|провал\w*'))


def _contrast(story, lang):
    parts = _CONTRAST.split(story)
    if len(parts) != 2:
        return None
    left = re.split(r'[.!?;]', parts[0])[-1].strip()
    right = _ACTUALLY.sub('', parts[1].strip())
    if re.search(r"\b(?:if|might|could|would|hope|wish|если|может|возможно|надеюсь|хотелось бы)\b", right, re.I):
        return None
    expected = _EXPECT.match(left)
    preview = _PREVIEW.match(left)
    if expected:
        left = re.sub(r'^to (?:see|find|hear|get)\s+|^(?:увидеть|услышать|найти)\s+', '', left[expected.end():], flags=re.I)
        observed = _OBSERVED.match(right)
        if observed:
            right = right[observed.end():]
        right = re.sub(r'\s+instead$', '', right, flags=re.I)
    elif preview:
        if not _ACTUALLY.match(parts[1].strip()):
            return None
        left = left[preview.end():]
    elif not any((re.search(rf'\b(?:{a})\b', left, re.I) and re.search(rf'\b(?:{b})\b', right, re.I))
                 for x, y in _OPPOSITES for a, b in ((x, y), (y, x))):
        return None
    if not all(_short(s, 6) for s in (left, right)) or left.casefold() == right.casefold():
        return None
    if expected or preview:
        if expected and observed and lang == 'en' and re.match(r'^(?:an?|the|no|some|two|three|four)\b', left, re.I):
            return f'From {_view(left, lang)} to {_view(right, lang)} — that\'s quite a change.'
        return (f'Как по-разному звучат замысел «{left}» и результат «{right}».'
                if lang == 'ru' else f'The difference between “{left}” on paper and “{right}” in practice really stands out.')
    return (f'Хорошо чувствуется контраст — «{left}» и «{right}».' if lang == 'ru' else
            f'That contrast comes through clearly — “{left}” alongside “{right}”.')


def respond(story, language):
    if language not in _LEAD or not isinstance(story, str) or _REPORTED.search(story) or '?' in story:
        return None
    story = story.strip().rstrip('.!…').replace('’', "'")
    last = _BOUNDARY.split(story)[-1].strip()
    if not _RATIONALE.search(story):
        choice = _open_choice(last, language)
        if choice:
            return choice
    return _contrast(story, language)
