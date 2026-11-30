"""Turn acoustic measurements into narrowly scoped feedback for the IELTS chat."""
import re

import numpy as np

import ru_question_delivery
import starter


def animated_delivery(samples):
    # Compare vowels within the same utterance, independent of microphone gain
    # and the speaker's usual pitch. Bound the work for long interview answers.
    sound = samples[:8 * 16000]
    if len(sound) < 9600 or np.mean(np.abs(sound) > .99) > .015:
        return False
    track = ru_question_delivery.voiced_track(sound)
    if track is None:
        return False
    pitch, energy, voiced = track
    if len(voiced) < 32 or len(voiced) < .28 * len(pitch):
        return False
    low, high = np.percentile(pitch[voiced], (15, 85))
    quiet, loud = np.percentile(energy[voiced], (15, 85))
    return bool(5 <= high - low <= 17 and (loud - quiet) * 10 / np.log(10) >= 5)


def voice_cues(wav, samples, reading):
    text = reading.get("text", "")
    if not text or reading.get("detailOnly") or reading.get("partialExcerpt"):
        return {}
    cues = {}
    if animated_delivery(samples):
        cues["delivery"] = "animated"
    if reading.get("heardLanguage") != "ru" and re.search(r"\b(?:client|клиент|клайнт)\b", text, re.I):
        from coach_pronunciation import assess_client
        try:
            result = assess_client(wav, text)
        except FileNotFoundError:
            return cues
        if result:
            cues["client"] = result
    return cues


def validate_cues(cues, spoken):
    if cues is None:
        return {}
    if (not spoken or not isinstance(cues, dict) or cues.keys() - {"delivery", "client"} or
            ("delivery" in cues and cues["delivery"] != "animated") or
            ("client" in cues and cues["client"] not in ("has_glide", "needs_glide"))):
        raise ValueError("Проверь данные голосовой реплики.")
    return cues


def client_request(text):
    clean = re.sub(r"[«»“”\"'?!.,:—-]", " ", text.casefold())
    clean = " ".join(clean.split())
    instruction, _, word = clean.rpartition(" ")
    if word not in ("client", "клиент"):
        return False
    russian = (r"(?:как (?:правильно )?(?:произносить|произнести|произносится|сказать)|"
               r"(?:можешь |давай )?(?:проверь|проверить|потренируем|потренировать|отработаем|потренируемся произносить)"
               r"(?: (?:мое |моё )?произношение| как я (?:говорю|произношу))?)(?: (?:слов[оа]|по английски))?")
    english = (r"(?:how (?:do (?:i|you)|should i) (?:pronounce|say)|(?:can (?:we|you) |let s )?"
               r"(?:check|practice|practise)(?: (?:my |the )?pronunciation(?: of)?)?)(?: the word)?")
    return bool(re.fullmatch(russian, instruction) or re.fullmatch(english, instruction))


def client_invitation(russian):
    return ("Скажи в микрофон одно слово — client. Ударение на первом слоге. В нём «ай», как в слове «май», а второй слог короткий и безударный."
            if russian else "Say the word client on its own. Stress the first syllable. Its vowel glides like the vowel in my.")


def client_trial(wav):
    from coach_pronunciation import assess_client
    starter.read_wav(wav, max_seconds=93)
    result = assess_client(wav, "client")
    return {"pronunciationTrial": result or "unscored"}


def client_note(result, russian, *, exercise=False, playful=False):
    if result == "has_glide":
        return ("В первом слоге client слышно «ай». Сохрани этот звук и в предложении."
                if russian else "I heard the vowel glide in the first syllable of client. Keep that sound in a sentence.")
    if result == "needs_glide":
        lead = ("Client потерял своё «ай» по дороге. " if russian else "Your client misplaced an I. ") if playful else ""
        return lead + ("В первом слоге слова client слышится «и». Начни с открытого «а» и перейди к «й», как в «май». Ударение на «клай»."
                       if russian else "The first vowel in client sounded like ee. Start with an open ah and glide towards ee, like the vowel in my. Stress that first syllable.")
    if exercise:
        return ("По этой записи я не смог уверенно разобрать гласный в client. Для следующей попытки скажи фразу «Проверь произношение client»."
                if russian else "I couldn't reliably hear the vowel in client. To try another recording, say ‘check my pronunciation of client’.")
    return ""
