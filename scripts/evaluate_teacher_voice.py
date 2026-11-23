"""Reproduce acoustic measurements of the local English and Russian teacher voices."""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ielts_practice
import ru_ctc
import ru_letters
import ru_teacher_voice
import ru_word_acoustic
import russian_synthesis
import speaking_coach
import starter
import starter_tts


ENGLISH = [line for topic in speaking_coach.TOPICS.values() for line in topic[:5]] + [
    "Hello! Where are you from?", "How often do you get a chance to practise something new?",
    "Could you tell me more about your first day at work?", "What do you think will change in the next ten years?",
    "How would you describe the difference between those two places?",
]

RUSSIAN = [
    "Откуда ты?", "Привет! Откуда ты?", "Как тебя зовут?", "Чем ты обычно занимаешься в выходные?",
    "Попробуй привести пример.", "Почему ты выбрал именно это место?", "Что тебе особенно нравится в твоём городе?",
    "Давай вернёмся к вопросу.", "Расскажи о своей поездке.", "Вспомни случай, когда тебе помог друг.",
    "Теперь ответь на английском.", "Ты можешь привести конкретный пример?", "Сколько времени ты там провёл?",
    "Ты готов?", "Что в этом самое важное?", "Как изменилась твоя жизнь?", "Можешь рассказать немного подробнее?",
    "Назови одно преимущество и один недостаток.", "Когда ты впервые туда поехал?", "Чем полезен такой опыт?",
    "Как ты проводишь свободное время?", "Какие изменения ты заметил?", "Теперь задай мне свой вопрос.",
    "Почему это важно для людей?",
]


def count_joins(connected):
    model, index = starter_tts._load("bdl", connected=connected)
    continuous, transitions = 0, 0
    for text in ENGLISH:
        sequence = starter_tts._bridge_missing_pairs(starter.phones(text), index)
        units = np.asarray(starter_tts._select(sequence, model, index))
        left, right = units[:-1], units[1:]
        continuous += np.count_nonzero((model["utt"][left] == model["utt"][right]) &
                                       (model["pos"][left] + 1 == model["pos"][right]))
        transitions += len(left)
    print(f"English, {len(ENGLISH)} questions: {continuous}/{transitions} "
          f"continuous transitions; {(transitions - continuous) / len(ENGLISH):.2f} splices per question.")


def compare_pitch_at_splices(texts):
    model, index = starter_tts._load("bdl", connected=True)
    original = {key: value for key, value in model.items() if key != "join_pitch"}
    for label, selector in (("spectral selection", original), ("spectral and pitch selection", model)):
        jumps = []
        for text in texts:
            sequence = starter_tts._bridge_missing_pairs(starter.phones(text), index)
            units = np.asarray(starter_tts._select(sequence, selector, index))
            left, right = units[:-1], units[1:]
            splice = (model["utt"][left] != model["utt"][right]) | (model["pos"][left] + 1 != model["pos"][right])
            before = model["join_pitch"][left[splice], 1]
            after = model["join_pitch"][right[splice], 0]
            voiced = (before > 0) & (after > 0)
            jumps.extend(np.abs(before[voiced] - after[voiced]))
        print(f"{label}, {len(texts)} prompts, {len(jumps)} measurable voiced splices: "
              f"mean {np.mean(jumps):.2f} semitones, 90th percentile {np.percentile(jumps, 90):.2f}.")


def transcribe(renderer, weights):
    errors, characters, synth_errors, synth_characters = 0, 0, 0, 0
    for text in RUSSIAN:
        sound = renderer(text, "neutral").astype("f") / 32768
        observed, _ = ru_word_acoustic.observations(sound)
        frames = ru_letters.log_probabilities(observed[::2], weights)
        truth = ru_letters.normalize_text(text).replace(" ", "")
        predicted = ru_letters.greedy(frames).replace(" ", "")
        distance = ru_ctc.edit_distance(predicted, truth)
        errors += distance
        characters += len(truth)
        if not any(clip in text.lower() for clip in ru_teacher_voice._CLIPS):
            synth_errors += distance
            synth_characters += len(truth)
    print(f"Russian, {len(RUSSIAN)} lines: {errors}/{characters} character edits ({100 * errors / characters:.1f}%).")
    print(f"Excluding lines with complete recordings: {synth_errors}/{synth_characters} "
          f"({100 * synth_errors / synth_characters:.1f}%).")


if __name__ == "__main__":
    for connected in (False, True):
        count_joins(connected)
    compare_pitch_at_splices(ENGLISH)
    compare_pitch_at_splices([q for card in ielts_practice.CARDS.values() for q in card[2]]
                            + [card[0] for card in ielts_practice.CARDS.values()]
                            + [items[0] for items in speaking_coach.TOPICS.values()])
    weights = ru_letters.load(ru_letters.MODEL.with_name("ru_letters_expert.npz"))
    for renderer in (russian_synthesis.render, ru_teacher_voice.render):
        transcribe(renderer, weights)
