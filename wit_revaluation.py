"""Imagine the price or perks of a detail that the audience unexpectedly values."""
from dataclasses import dataclass
import re

from story_context import _verb


@dataclass(frozen=True)
class Revaluation:
    domain: str
    anchor: str
    concept: str
    confidence: float = .94


_WORDS = re.compile(r"[^\W_]+(?:[-'’][^\W_]+)*", re.U)
_MARKET = re.compile(r'\b(?:sales?|sold|selling|orders?|buyers?|auction|bazaar|market|shop|customers?|bids?|price|'
                     r'продаж\w*|прода[лтв]\w*|раскуп\w*|купил\w*|покупател\w*|ярмарк\w*|магазин\w*|аукцион\w*|заказ\w*)\b', re.I)
_MISSING = re.compile(r"\b(?:forgot|lost|missing|without|blank|unlabelled|unlabeled|unmarked|rubbed off|illegible|unreadable|"
                      r"couldn.t (?:read|tell)|no one knew|забы\w*|потеря\w*|стерл\w*|ст[её]р\w*|без|пропал\w*|"
                      r"неизвестн\w*|неразборчив\w*|не (?:подпис\w*|разобрат\w*|знал\w*))\b", re.I)
_INFO = re.compile(r'\b(?:names?|labels?|titles?|flavou?rs?|tags?|identit\w*|ingredients?|описани\w*|названи\w*|'
                   r'надпис\w*|этикет\w*|вкус\w*|подпис\w*|состав\w*)\b', re.I)
_GAIN = re.compile(r'\b(?:most popular|best.sell\w*|first to (?:sell|go)|sold (?:out|first)|outbid|highest bid|'
                   r'(?:bought|ordered|bid on).{0,35}first|продал\w* перв\w*|первы\w*.{0,25}(?:купил\w*|разобрал\w*|раскуп\w*)|'
                   r'(?:купил\w*|раскуп\w*|схватил\w*).{0,25}перв\w*|дороже всех|сам\w+ популярн\w*)\b', re.I)
_OCCASION = re.compile(r'\b(?:wedding|ceremony|reception|concert|performance|recital|premiere|portrait|exhibition|talent show|birthday|'
                       r'свадьб\w*|церемони\w*|концерт\w*|выступлен\w*|спектакл\w*|портрет\w*|выставк\w*|премьер\w*|праздник\w*)\b', re.I)
_CAMERA = re.compile(r'\b(?:close.ups?|photograph\w*|photos?|pictures?|film\w*|zoom\w*|camera\w*|'
                     r'фотограф\w*|сним\w*|снял\w*|кадр\w*|крупн\w+ план\w*)\b', re.I)
_FOCUS = re.compile(r'\b(?:more|only|mostly|instead|nothing but|everyone|every single|all (?:of |the )?(?:photos?|cameras?)|'
                    r'больше|только|вместо|все|весь|кажд\w*|исключительно)\b', re.I)
_PHOTO_TARGET = re.compile(r'\b(?:close.ups? of|photos? of|pictures? of|zoom(?:ed)? in on|pointed at|photographed|'
                           r'kept filming|kept taking pictures of|only (?:showed|captured))\s+'
                           r'((?:(?:the|my|her|his|our|their|a|an) )?[\w-]+(?: [\w-]+){0,3})', re.I)
_CUT = re.compile(r'\b(?:than|instead|not|rather|while|despite|and|but|who|that|when|by|more|during|because)\b', re.I)
_RU_TARGET = re.compile(r'\b(?:только|именно|в основном|снимали|фотографировали)\s+'
                        r'(?:(?:мой|моя|мои|мою|мое|моё|наши|нашу|наш)\s+)?([а-яё-]+)', re.I)
_RU_NAMES = {'туфли': 'туфли', 'носки': 'носки', 'ботинки': 'ботинки', 'сапоги': 'сапоги', 'тапочки': 'тапочки',
             'ленту': 'лента', 'упаковку': 'упаковка', 'ручку': 'ручка', 'собаку': 'собака', 'кошку': 'кошка',
             'тень': 'тень', 'свет': 'свет', 'фон': 'фон', 'бантик': 'бантик', 'бант': 'бант', 'торт': 'торт'}


def infer(setup, payoff, language):
    if len(payoff.split()) < 3:
        return None
    ru = language == 'ru'
    story = setup + ' ' + payoff
    if _MARKET.search(story) and _GAIN.search(payoff) and _MISSING.search(story) and _INFO.search(story):
        # The seller can monetise the very absence of information that would
        # normally deter a buyer. The product and its category can be new.
        return Revaluation('mystery_sale', 'секретный ассортимент' if ru else 'the mystery range',
                           'брать доплату за сохранение тайны' if ru else 'charge extra for keeping a secret')
    if not (_OCCASION.search(setup) and _CAMERA.search(payoff) and _FOCUS.search(payoff)):
        return None
    if ru:
        anchor = next((_RU_NAMES[m[1].lower()] for m in _RU_TARGET.finditer(payoff)
                       if m[1].lower() in _RU_NAMES), '')
    else:
        focus = _PHOTO_TARGET.search(payoff)
        if not focus:
            return None
        anchor = _CUT.split(focus[1], maxsplit=1)[0].strip()
        if not anchor or len(anchor.split()) > 4 or any(_verb(w, False) for w in anchor.split()[1:-1]):
            return None
        anchor = re.sub(r'^(?:my|our) ', 'your ', anchor, flags=re.I)
    if not anchor or not _WORDS.findall(anchor):
        return None
    return Revaluation('privilege', anchor, 'нанимать агента по рекламе' if ru else 'sign an exclusive modelling deal')
