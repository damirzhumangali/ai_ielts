import unittest

from narrative_payoff import respond


class NarrativePayoffTests(unittest.TestCase):
    def test_completed_actions_and_available_options_have_different_replies(self):
        for story, language, details in (
            ('Подруга открыла шлагбаум, и мы смогли перевезти клавесин.', 'ru',
             ('перевезти клавесин', 'вам', 'удалось')),
            ('Освободили розетку, так что инженеру удалось оцифровать чертёж.', 'ru',
             ('оцифровать чертёж', 'инженеру')),
            ('We restored the aerial, so my brother could transcribe the signal.', 'en',
             ('your brother', 'a way to transcribe the signal')),
            ('A bench came free, and the pupils managed to bind their journals.', 'en',
             ('the pupils', 'bind their journals', 'paid off')),
        ):
            with self.subTest(story=story):
                line = respond(story, language)
                for detail in details:
                    self.assertIn(detail, line)
                self.assertNotIn('?', line)

    def test_a_purpose_is_not_reported_as_success(self):
        for story, language, details in (
            ('Лида взяла тележку, чтобы доставить рулон.', 'ru', ('ради чего', 'доставить рулон')),
            ('Я ушёл пораньше, чтобы дети выспались.', 'ru', ('замысел', 'чтобы дети выспались')),
            ('Мы закрыли окно, чтобы не разбудить собаку.', 'ru', ('было важно', 'не разбудить собаку')),
            ('I unlocked the gate so my aunt could reach the pier.', 'en', ('aim', 'your aunt', 'reach the pier')),
        ):
            with self.subTest(story=story):
                line = respond(story, language)
                for detail in details:
                    self.assertIn(detail, line)

    def test_preserves_recipient_and_time_limit(self):
        cases = (
            ('Механик помог соседке переплести альбом.', 'ru', ('соседке', 'переплести альбом')),
            ('An archivist helped us decipher the menu.', 'en', ('you', 'decipher the menu')),
            ('The note enabled two apprentices to identify the stamp.', 'en', ('two apprentices', 'identify the stamp')),
            ('Мы перепечатали накладную, и я успел зарегистрировать багаж до полудня.', 'ru',
             ('до полудня', 'зарегистрировать багаж')),
            ('The circuit held, and the kiln fired before sunrise.', 'en', ('before sunrise',)),
        )
        for story, language, details in cases:
            with self.subTest(story=story):
                line = respond(story, language)
                for detail in details:
                    self.assertIn(detail, line)

    def test_an_explicit_result_accepts_unlisted_actions_and_objects(self):
        self.assertIn('стажёр забрал ведомость', respond('Мне вернули пропуск, поэтому стажёр забрал ведомость.', 'ru'))
        self.assertIn('mail the contract', respond('They hired an interpreter, so the editor mailed the contract.', 'en'))

    def test_avoid_hypothetical_negated_or_unrelated_claims(self):
        for language, story in (
            ('en', 'If the circuit held, our teacher could engrave the medals.'),
            ('en', 'I could use a new pen.'),
            ('en', 'The motor almost started, and my friend nearly managed to open the gates.'),
            ('en', 'I could have attended the workshop.'),
            ('en', 'She never helped him identify the bird.'),
            ('en', 'My aunt said that the trainees were able to bind the books.'),
            ('ru', 'Мне не удалось разобрать конверты.'),
            ('ru', 'Мы почти успели отправить бандероль.'),
            ('ru', 'Я надеюсь, что успею собрать часы до рассвета.'),
            ('ru', 'Я разложила инструменты и запчасти.'),
        ):
            with self.subTest(story=story):
                self.assertIsNone(respond(story, language))
