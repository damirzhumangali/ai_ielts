"""Decide whether a direct question refers back to the learner's active story."""
import re

import coach_history
import ielts_practice
import ielts_support
import speaking_coach
import story_reader_features as features


_OPENING = re.compile(
    r"^(?:(?:ну|а|и|сэм|тогда|напомни|скажи|помнишь|so|and|then|sam|remind me|do you remember)[ ,]+)*"
    r"(?:(?:для|в|во|у|из|от|к|с|со|за|на|о|об|под|над|перед|через|из-за|to|for|at|in|by|from|with) )?"
    r"(?:кто|кого|кому|кем|ком|чей|чья|чью|где|куда|откуда|когда|что|чего|чему|чем|сколько|почему|зачем|"
    r"как\w*|котор\w*|разве|who(?:se|m)?|what|which|when|where|why|how|did|was|were|had|has|is|are)\b", re.I)
_REFERENCE = re.compile(
    r"\b(?:it|there|him|her|them|she|he|they|his|their|that (?:one|time|place|day)|in (?:my|our|the) story|"
    r"did (?:i|we)|was i|were we|это|этот|эту|этом|там|тогда|ему|ей|ему|его|ее|их|ней|нем|"
    r"он|она|они|мы|я|меня|мне|мной|нас|нам|нами|в (?:моем|нашем|том) рассказе)\b")
_OUTCOME = re.compile(r"\b(?:в итоге|в конце концов|в тот (?:день|раз)|изначально|в действительности|"
                      r"ended up|in the end|that (?:day|time))\b")
_PREPOSITIONAL_QUESTION = re.compile(r"^(?:(?:а|и|ну|скажи|напомни|тогда|сэм)[ ,]+)*"
                                     r"(?:на|в|о|к|с|за|у|для|из|по|перед) "
                                     r"(?:како\w*|каки\w*|какую|чем|ком|кем|кого|чего|сколько)\b")
_MODAL_REQUEST = re.compile(r"^(?:(?:how|what|when|where|why|which|who) (?:\w+ )?)?"
                            r"(?:would|will|might|can|could)\b|"
                            r"^(?:как|где|когда|что) (?:мог\w* бы|нужно|можно|будет|буду)\b")
_CURRENT_LOCATION = re.compile(r"^where can [\w '-]{1,36}? (?:find|visit|see|collect|pick up) "
                               r"(?:our|my|that|the same)\b")
_GENERAL = re.compile(
    r"\b(?:should|стоит ли|"
    r"pronounc\w*|translat\w*|спеллинг|произно\w*|перевести|переводится|по-английски|"
    r"what(?:'s| is) (?:a|an|the difference between)|что такое|what does .+ mean|what do you think|"
    r"what(?:'s| is) your take|кто (?:изобрел|придумал) (?:первый|самый)|who invented)\b")
_STOP = {features.key(w) for w in """
    the was were is are has have had did does how when where why what whom whose which how many
    who from with for over into about before after during than being very and but not here there
    my your our was this that their then than thing time tell really be do how old the
    кто когда откуда куда кого какой какая какие какую каким чем чему как что почему сколько
    про для после через при без над под был было была были быть был мой моей мои моя наше мои
    время раз один два кто мы они уже очень или мне нас чем наш тебя тебе
    """.split()}


def _content(text):
    return {features.key(m[0]) for m in features.tokens(text) if len(m[0]) > 2 and m[0][0].isalnum()} - _STOP


def relates(question, evidence, language):
    key = ielts_practice.command(question)
    if not evidence or not _OPENING.match(key):
        return False
    # A speech transcript can omit the question mark. Russian places the
    # interrogative after a preposition in questions such as «на чём».
    if not speaking_coach.is_question(question) and not (
            _PREPOSITIONAL_QUESTION.match(key) and not re.search(r"[,;:]", key)):
        return False
    shared = _content(question) & _content(" ".join(evidence[-5:]))
    personal_location = _CURRENT_LOCATION.match(key) and shared - {"find", "visit", "see", "collect", "now"}
    if ((_MODAL_REQUEST.match(key) and not personal_location) or _GENERAL.search(key) or ielts_support.intent(key)
            or ielts_support.help_request(question, language)
            or coach_history._RECALL.match(key) or coach_history._REVIEW.match(key)
            or any(pattern.search(key) for pattern, _, _ in coach_history._PERSONAL)
            or coach_history.about_answer(question, "", language)):
        return False
    return bool(_REFERENCE.search(key) or _OUTCOME.search(key)
                or shared)


_MISSING_DETAIL = (
    ("color", "цвет", "the colour"), ("age", "возраст", "the age"),
    ("name", "имя или название", "the name"), ("duration", "длительность", "the duration"),
    ("why", "причину", "the reason"), ("where", "место", "the place"),
    ("when", "время", "the time"), ("quantity", "количество", "the amount"),
)


def missing_detail(question, default):
    cues = dict(zip(features.QUESTION_FEATURES, features.question_features(question)))
    for kind, ru, en in _MISSING_DETAIL:
        if cues[kind]:
            return (f"В твоём рассказе я не нашёл {ru}." if re.search("[а-яё]", question, re.I)
                    else f"I couldn't tell {en} from your story.")
    return default
