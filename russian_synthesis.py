"""Small Russian source-filter synthesizer with hand-written pronunciation rules.

Voicing comes from a glottal oscillator. Oral resonances, bursts and shaped noise
are generated locally. The engine has no trained weights or recorded speech.
"""
from dataclasses import dataclass
from functools import lru_cache
import re

import numpy as np

RATE = 16000
_VOWELS = "аеёиоуыэюя"
_PAIRED = dict(zip("бдгзжв", "птксшф"))
_VOICED = {quiet: loud for loud, quiet in _PAIRED.items()}
_IOTATED = {"я": "а", "ё": "о", "ю": "у", "е": "э"}
_VOWEL_FORMANTS = {
    "а": (745, 1270, 2510), "о": (490, 880, 2440), "у": (310, 750, 2270),
    "и": (290, 2240, 3050), "ы": (360, 1390, 2340), "э": (490, 1820, 2590),
    "ə": (470, 1430, 2470),
}
# Peak frequencies and spectral widths distinguish grooved, dental and dorsal noise.
_FRICTION = {"с": (5600, 1450), "з": (5200, 1400), "ш": (2500, 800),
             "ж": (2200, 780), "щ": (3650, 900), "х": (1550, 750),
             "ф": (3600, 2100), "в": (2950, 1600)}
_DIGITS = "ноль один два три четыре пять шесть семь восемь девять".split()
_TEENS = "десять одиннадцать двенадцать тринадцать четырнадцать пятнадцать шестнадцать семнадцать восемнадцать девятнадцать".split()
_TENS = "двадцать тридцать сорок пятьдесят шестьдесят семьдесят восемьдесят девяносто".split()
_HUNDREDS = "сто двести триста четыреста пятьсот шестьсот семьсот восемьсот девятьсот".split()
# Capitalized vowels mark lexical stress; ё and an explicit acute take precedence.
_ACCENTS = """
привЕт слУшай слУшает слУшаю отлИчно здОрово добрО пожАловать менЯ зовУт
тебЯ тебЕ себЯ себЕ какОй какАя какОе какИе такОй тогО когО когдА почемУ
зачЕм потОм давАйте давАй повтОрно повторИ повторИть вопрОс вопрОсы
отвЕт отвЕты отвЕть отвЕте сказАть скажИ говорИ говорИшь говорИть говорИте
попрОбуй сначАла тепЕрь сегОдня вчерА зАвтра всегдА иногдА сейчАс тогдА
напримЕр примЕр примЕра конкрЕтный одИн однА однО однИм двоИх людЕй
потренирУем потренирУемся тренирОвка учИтель ученИк учИться англИйский англИйском
англИйски рУсский рУсском язЫк языкЕ словА словАми своИ своИми твОй твоЯ твоЕй
подрОбнее осОбенно послЕдний свободнОе врЕмя лЮбишь нрАвится полУчится
помОжет помогАет помОчь занимАться изменИлось отношЕние предстАвь
перейдУ перейдИ другОй другИх тЕму затЕм начАть начнИ началОсь
расскажИ жИзни разлИчие назвАть назовИ вспОмни обЫчно
получИл поступИть университЕт развивАть успЕх богАтым дЕньги гОрод городЕ
спасИбо пожАлуйста хорошО готОв готОва интересУет интерЕсно удАчи поддержАть
четЫре вОсемь дЕвять дЕсять двенАдцать тринАдцать четЫрнадцать пятнАдцать
шестнАдцать семнАдцать восемнАдцать девятнАдцать двАдцать трИдцать сОрок
свобОдное дЕлать выбирАешь Именно занЯтие слУчай произошлО досУг
отличАется отдыхАли дЕтстве вчерАшний вЕчер пОсле рабОты читАть игрАю
футбОл друзьЯми запоминАется обращАешь внимАние момЕнт замЕтил райОне
замЕтит мЕстные ужЕ привЫкли Улицу слЫшно научИлся откУда
появИлся интерЕс учИлся случИлось человЕком самостоЯтельных занЯтий
давАлось трудОм получАется учУсь готОвить проводИть осОбенными
послЕднюю вмЕсте вживУю поЕздке увИдеть услЫшать возвращЕния знакОмое
поблИзости кудА тудА добрАлся занимАешься смотрЕть увлекАет
тренирОвку наблюдЕние трибУны игрАл дАльше объяснИ отвечАть
"""
_STRESS = {}
for _marked in _ACCENTS.split():
    for _pos, _letter in enumerate(_marked):
        if _letter.isupper():
            _STRESS[_marked.lower()] = _pos

@dataclass(frozen=True, slots=True)
class _Phone:
    sound: str
    soft: bool = False
    stress: bool = False


def _number(match):
    digits = match[0]
    if len(digits) > 3 or len(digits) > 1 and digits.startswith("0"):
        return " ".join(_DIGITS[int(d)] for d in digits)
    value = int(digits)
    if value < 10:
        return _DIGITS[value]
    words = []
    if value >= 100:
        words.append(_HUNDREDS[value // 100 - 1])
        value %= 100
    if value >= 20:
        words.append(_TENS[value // 10 - 2])
        value %= 10
    if value >= 10:
        words.append(_TEENS[value - 10])
    elif value:
        words.append(_DIGITS[value])
    return " ".join(words)


def _phones(word):
    acute = word.find("\u0301")
    word = word.replace("\u0301", "")
    vowel_indices = [i for i, c in enumerate(word) if c in _VOWELS]
    stress = word.find("ё")
    if stress < 0:
        stress = acute - 1 if acute > 0 else _STRESS.get(word)
    if stress is None or stress < 0:
        stress = vowel_indices[max(0, len(vowel_indices) - 2)] if vowel_indices else -1
    word = {"что": "што", "чтобы": "штобы", "конечно": "конешно",
            "сегодня": "севодня", "сегодняшний": "севодняшний"}.get(word, word)
    if word.endswith(("ого", "его")) and word not in ("много", "немного", "строго", "дорого"):
        word = word[:-2] + "во"
    word = re.sub("ть?ся$", "ца", word)
    phones = []
    for i, char in enumerate(word):
        previous = word[i - 1] if i else ""
        following = word[i + 1:i + 2]
        if char in _VOWELS:
            if char in _IOTATED and (not previous or previous in _VOWELS + "ъь"):
                phones.append(_Phone("й", True))
            vowel = _IOTATED.get(char, char)
            if i != stress:
                if vowel in "ао":
                    vowel = "а" if i < stress else "ə"
                elif vowel == "э":
                    vowel = "и" if previous not in ("ж", "ш", "ц") else "ы"
            if vowel == "и" and previous and previous in "жшц":
                vowel = "ы"
            phones.append(_Phone(vowel, stress=i == stress))
        elif char not in "ьъ":
            soft = char in "чщй" or char not in "жшц" and bool(following) and following in "яёюеиь"
            phones.append(_Phone(char, soft))
    # Russian final devoicing and regressive voicing in obstruent clusters.
    for i in range(len(phones) - 1, -1, -1):
        current = phones[i]
        following = phones[i + 1].sound if i + 1 < len(phones) else ""
        if current.sound in _PAIRED and (not following or following in _VOICED or following in ("х", "ц", "ч", "щ")):
            phones[i] = _Phone(_PAIRED[current.sound], current.soft)
        elif current.sound in _VOICED and following in _PAIRED and following != "в":
            phones[i] = _Phone(_VOICED[current.sound], current.soft)
    return phones


@lru_cache(maxsize=128)
def _resonance(size, formants):
    frequencies = np.fft.rfftfreq(size, 1 / RATE)
    z = np.exp(-2j * np.pi * frequencies / RATE)
    transfer = np.ones_like(z)
    for center, bandwidth in zip((*formants, 3650), (78, 105, 155, 230)):
        radius = np.exp(-np.pi * bandwidth / RATE)
        coef = 2 * radius * np.cos(2 * np.pi * center / RATE)
        transfer *= (1 - coef + radius ** 2) / (1 - coef * z + radius ** 2 * z ** 2)
    return transfer


def _tract(source, formants):
    # Zero padding prevents a vowel's decay from wrapping into its attack.
    size = 1 << (len(source) + 256).bit_length()
    return np.fft.irfft(np.fft.rfft(source, size) * _resonance(size, formants), size)[:len(source)]


def _at_level(sound, rms):
    return sound * (rms / max(.00001, np.sqrt(np.mean(sound * sound))))


def _noise(count, center, width, rng):
    hz = np.fft.rfftfreq(count, 1 / RATE)
    envelope = np.exp(-.5 * ((hz - center) / width) ** 2) * np.minimum(1, hz / 950)
    return np.fft.irfft(np.fft.rfft(rng.standard_normal(count)) * envelope, count)


def _sound(phone, previous, following, f0, clock, rng):
    sym = phone.sound
    count = len(f0)
    phase = (clock + np.cumsum(f0) / RATE) % 1
    # Open then close the glottis over approximately three quarters of a cycle.
    flow = np.where(phase < .53, .5 - .5 * np.cos(np.pi * phase / .53),
                    np.where(phase < .74, np.cos(.5 * np.pi * (phase - .53) / .21), 0.))
    source = np.diff(flow, prepend=flow[0]) + .012 * flow
    if sym in _VOWEL_FORMANTS:
        target = _VOWEL_FORMANTS[sym]
        vowel = _at_level(_tract(source, target), .23 if phone.stress else .17)
        if previous:
            # Place and palatalization of the preceding consonant leave a
            # short, audible transition in the following vowel's formants.
            second = (2300 if previous.soft else 1000 if previous.sound in "бпмфв"
                      else 1810 if previous.sound in "дтнсзлр" else target[1])
            if second != target[1]:
                start = (round(target[0] * .78), second, target[2])
                onset = _at_level(_tract(source, start), .17)
                mix = np.minimum(1., np.arange(count) / (.032 * RATE))
                vowel = (1 - mix) * onset + mix * vowel
        sound = vowel
    elif sym in ("м", "н", "л", "р", "й"):
        centers = {"м": (255, 1010, 2030), "н": (275, 1560, 2360),
                   "л": (360, 1120, 2640), "р": (345, 1430, 2000), "й": (270, 2280, 2980)}[sym]
        if phone.soft:
            centers = (centers[0], max(1940, centers[1]), centers[2])
        sound = _at_level(_tract(source, centers), .14 if sym in ("р", "л") else .12)
        if sym == "р":
            sound *= .26 + .74 * (.5 + .5 * np.cos(2 * np.pi * 28 * np.arange(count) / RATE))
    else:
        fricative = _FRICTION.get(sym)
        affricate = sym in ("ч", "ц")
        if fricative or affricate:
            center, width = fricative or ((3600, 1100) if sym == "ч" else (5400, 1350))
            hiss = _at_level(_noise(count, center + (280 if phone.soft else 0), width, rng), .105)
            if sym in ("в", "ж", "з"):
                hiss = .6 * hiss + _at_level(_tract(source, (300, 1220, 2240)), .095)
            if sym in ("ф", "х"):
                hiss *= .78
            if affricate:
                hiss[:count // 4] = 0
            sound = hiss
        else:
            # Closure, burst and release. Bilabials release at low frequencies;
            # dorsals concentrate near the following vowel's second formant.
            group = _PAIRED.get(sym, sym)
            center = {"п": 1120, "т": 4600, "к": 1970}.get(group, 2200)
            if phone.soft:
                center += 600
            if group == "к" and following and following.sound in ("и", "э"):
                center += 450
            split = round(.60 * count)
            release = _at_level(_noise(count - split, center, center * .46, rng), .25)
            release *= np.exp(-np.arange(len(release)) / (.008 * RATE))
            closure = (_at_level(_tract(source[:split], (250, 1090, 2250)), .055)
                       if sym in _PAIRED else np.zeros(split))
            sound = np.r_[closure, release]
    fade = min(round(.003 * RATE), count // 4)
    sound[:fade] *= np.linspace(0, 1, fade)
    sound[-fade:] *= np.linspace(1, 0, fade)
    return sound


def render(text, tone="neutral"):
    """Render Russian text as mono 16 kHz PCM16. Suitable for direct WAV assembly."""
    if tone not in ("neutral", "playful", "encouraging") or len(text) > 3200:
        raise ValueError("Недопустимые параметры собственной русской озвучки.")
    expanded = re.sub(r"\d+", _number, text.lower())
    tokens = re.findall(r"[а-яё\u0301]+|[.!?,:;…]+", expanded)
    if not any(re.search("[а-яё]", token) for token in tokens):
        raise ValueError("Собственному русскому голосу нужен текст на кириллице.")
    tempo, baseline = {"neutral": (1., 126.), "playful": (.94, 144.), "encouraging": (1.1, 131.)}[tone]
    rng = np.random.default_rng(5791)
    phrase, pieces = [], []
    count = 0
    clock = 0.
    for token in [*tokens, "."]:
        if re.match("[а-яё]", token):
            if phrase:
                phrase.append(None)
            phrase.extend(_phones(token))
            continue
        for index, phone in enumerate(phrase):
            if phone is None:
                pieces.append(np.zeros(round(.020 * RATE)))
                count += len(pieces[-1])
                continue
            sym = phone.sound
            if sym in _VOWEL_FORMANTS:
                seconds = .145 if phone.stress else .085
            elif sym in _FRICTION or sym in ("ч", "ц"):
                seconds = .11 if sym in ("щ", "ч", "ц") else .083
            else:
                seconds = .065
            length = round(seconds * tempo * RATE)
            progress = (index + np.arange(length) / length) / len(phrase)
            pitch = baseline * (1.03 - .13 * progress + .030 * np.sin(7 * progress))
            if phone.stress:
                pitch *= 1 + .09 * np.sin(np.linspace(0, np.pi, length))
            tail = np.clip(1 - (len(phrase) - index - np.arange(length) / length) / 5, 0, 1)
            pitch *= 1 + ( .32 if "?" in token else .1 if "!" in token else -.14) * tail
            sample = _sound(phone, phrase[index - 1] if index else None,
                            phrase[index + 1] if index + 1 < len(phrase) else None, pitch, clock, rng)
            clock = (clock + pitch.sum() / RATE) % 1
            pieces.append(sample)
            count += length
            if count > 300 * RATE:
                raise ValueError("Реплика слишком длинная для озвучки.")
        if phrase:
            silence = .24 if re.search(r"[.!?…]", token) else .11
            pieces.append(np.zeros(round(silence * tempo * RATE)))
            count += len(pieces[-1])
        phrase = []
    # The caller supplies the pause when switching languages.
    if pieces:
        pieces.pop()
    if not pieces:
        raise ValueError("Не удалось собрать русское произношение.")
    samples = np.concatenate(pieces)
    samples *= min(1., .93 / max(.001, np.max(np.abs(samples))))
    return np.rint(samples * 32767).astype("<i2")
