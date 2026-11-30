import unittest

from conversation import _memory
from story_mixup import aside


class StoryMixupTests(unittest.TestCase):
    def test_two_identities_drive_the_aside_without_reassigning_the_mistake(self):
        memory = _memory(None)
        answer = "My flatmate mistook my felt pincushion for a muffin at the fair."
        first = aside(answer, "en", memory)
        again = aside(answer, "en", memory)
        self.assertIn("Your felt pincushion passing for a muffin", first)
        self.assertIn("dessert", first)
        self.assertFalse(first.endswith("?"))
        self.assertNotEqual(first, again)
        guide = aside("Прохожие приняли моего брата за экскурсовода.", "ru", memory)
        self.assertIn("твоего брата за экскурсовода", guide)
        self.assertIn("группа", guide)

    def test_only_a_positive_reveal_makes_a_guess_into_a_mixup(self):
        answer = "At first I thought it was a microphone, but it turned out to be a pepper mill."
        line = aside(answer, "en", _memory(None))
        self.assertIn("A pepper mill passing for a microphone", line)
        self.assertIn("sound check", line)
        line = aside("Я подумала, что это кекс, а оказалось, это магнит.", "ru", _memory(None))
        self.assertIn("кекс", line)
        self.assertIn("магнит", line)
        self.assertIn("меню", line)

    def test_declines_unresolved_negative_hypothetical_or_serious_readings(self):
        for lang, sample in [
            ("en", "I thought it was a microphone."),
            ("en", "Nobody mistook it for a brownie."),
            ("en", "I almost mistook a sponge for a muffin."),
            ("en", "My friend mistook the medicine for a chocolate."),
            ("en", "I mistook his enthusiasm for consent."),
            ("ru", "Если бы приняли меня за экскурсовода, я бы покраснел."),
            ("ru", "Сестра не приняла свечку за кекс."),
            ("ru", "Вчера мы приняли его за певца."),
        ]:
            with self.subTest(sample=sample):
                self.assertIsNone(aside(sample, lang, _memory(None)))

    def test_unfamiliar_physical_identities_can_share_a_disguise(self):
        line = aside("Visitors mistook a ceramic umbrella for a telescope.", "en", _memory(None))
        self.assertIn("A ceramic umbrella passing for a telescope", line)
        self.assertFalse(line.endswith("?"))

    def test_passive_voice_keeps_who_was_mistaken_for_whom(self):
        line = aside("I was mistaken for the barista at the conference.", "en", _memory(None))
        self.assertIn("You passing for the barista", line)
        self.assertIn("bills", line)
        line = aside("На вокзале меня все приняли за экскурсовода.", "ru", _memory(None))
        self.assertIn("тебя за экскурсовода", line)

    def test_named_prop_supplies_the_job_and_nickname_the_punchline(self):
        line = aside("В офисе мы прозвали наш старый чайник «Адмирал пара».", "ru", _memory(None))
        for detail in ("Чайник", "Адмирал пара", "отдал честь", "кипятить воду"):
            self.assertIn(detail, line)
        line = aside("Our swivel chair rattles. We dubbed it 'Flight 807'.", "en", _memory(None))
        for detail in ("chair", "Flight 807", "air traffic control", "seat"):
            self.assertIn(detail, line)
        self.assertFalse(line.endswith("?"))

    def test_naming_does_not_improvise_about_people_or_unresolved_pronouns(self):
        for lang, answer in [
            ("en", "We called it 'Flight 807'."),
            ("en", "The desk stood between a chair and a printer. We called it 'Flight 807'."),
            ("en", "We named our boat 'Violet' in honour of my grandmother."),
            ("en", "My colleagues nicknamed Mark 'The Admiral'."),
            ("ru", "Мы назвали собаку в честь моей бабушки."),
            ("ru", "Мы прозвали нашу соседку «Королева»."),
        ]:
            with self.subTest(answer=answer):
                self.assertIsNone(aside(answer, lang, _memory(None)))

    def test_reported_misunderstanding_binds_an_actual_sound_or_dish_to_its_other_identity(self):
        for sample, expected in [
            ("I packed broth in a travel mug. My cousin asked which shop sold leek cappuccinos.", ("Leek cappuccinos", "broth", "spoon")),
            ("We rehearse flute scales in the hall. A visitor thought it was the oven timer.", ("flute scales", "timer", "oven")),
            ("My trumpet sounded as if an alarm clock had gone off.", ("trumpet", "alarm clock", "snooze")),
            ("I was practising the same three chords. Our lodger asked if the doorbell was stuck.", ("three chords", "doorbell", "door")),
        ]:
            with self.subTest(sample=sample):
                answer = aside(sample, "en", _memory(None))
                for detail in expected:
                    self.assertIn(detail, answer)
        self.assertIsNone(aside("I bought piano notes. My cousin asked whether the timer was broken.", "en", _memory(None)))
        self.assertIsNone(aside("I had stew in a mug and asked the cashier for a vanilla latte.", "en", _memory(None)))
        self.assertIsNone(aside("Я в кафе доедал суп и спросил, во сколько открывается музей.", "ru", _memory(None)))

    def test_the_pet_must_hold_the_role_or_actually_make_the_gesture(self):
        report = "We clipped a badge on our rabbit because she waits at the front desk."
        response = aside(report, "en", _memory(None))
        for detail in ("rabbit", "badge", "front desk", "ID"):
            self.assertIn(detail, response)
        response = aside("The guard saluted her. The cat replied by licking the stamp.", "en", _memory(None))
        for detail in ("cat", "stamp", "seal"):
            self.assertIn(detail, response)
        self.assertIsNone(aside("Our rabbit saw my badge in a bag by the front door.", "en", _memory(None)))
        self.assertIsNone(aside("The guard saluted the cat. I replied by licking the stamp.", "en", _memory(None)))

    def test_open_vocabulary_roles_literal_readings_and_misattribution(self):
        cases = [
            ("The crew welcomed our cardboard walrus as the guest of honour.", ("cardboard walrus", "guest of honour", "signature")),
            ("I carved an alabaster otter. The judges assumed it was by my uncle.", ("alabaster otter", "Made by you", "your uncle")),
            ('The leaflet said “draw the curtains”. I took it literally and drew the curtains with a purple crayon.', ("draw the curtains", "purple crayon", "footnote")),
            ('На листке было написано «подчеркни главное». Я понял буквально и достал фломастер.', ("подчеркни главное", "фломастер", "сноска")),
        ]
        for sentence, evidence in cases:
            with self.subTest(sentence=sentence):
                reply = aside(sentence, "ru" if "листке" in sentence else "en", _memory(None))
                for word in evidence:
                    self.assertIn(word, reply)
        self.assertIsNone(aside("They welcomed my aunt as the guest of honour.", "en", _memory(None)))
        self.assertIsNone(aside('The note read “take a break”. I went home with my sister.', "en", _memory(None)))
