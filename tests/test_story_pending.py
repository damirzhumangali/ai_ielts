import unittest

from humor_wording import _relation_reply


class PendingStoryTests(unittest.TestCase):
    def test_open_reply_uses_the_stated_subject_and_sender(self):
        almaty = _relation_reply('Я отправил заявку в театр. Пока жду решения от комиссии.', 'ru')
        english = _relation_reply('I applied on Monday. I’m still waiting for confirmation from my college.', 'en')
        self.assertIn('решения от комиссии', almaty)
        self.assertIn('confirmation from your college', english)
        self.assertNotIn('Monday', english)
        self.assertNotIn('Monday', _relation_reply('I wrote on Monday. I still haven’t heard back.', 'en'))

    def test_date_has_to_be_specifically_attached_to_the_reply(self):
        russian = _relation_reply('Во вторник я отправил заявку. Ещё жду ответа. Ответ обещали в пятницу.', 'ru')
        english = _relation_reply('We are waiting for the results. The results are due by Tuesday.', 'en')
        self.assertIn('в пятницу', russian)
        self.assertNotIn('вторник', russian)
        self.assertIn('by Tuesday', english)

    def test_wait_was_someone_elses_hypothetical_or_past(self):
        for language, story in [
                ('ru', 'Мой брат всё ещё ждёт решения.'),
                ('ru', 'Подруга написала: «Я всё ещё жду ответа».'),
                ('ru', 'Вчера я всё ещё ждал ответа, а сегодня получил приглашение.'),
                ('en', 'My sister is still waiting for a decision.'),
                ('en', '"I am still waiting for a decision," said my tutor.'),
                ('en', 'I was still waiting for a decision when I got the phone call.'),
                ('en', 'I might still be waiting for a reply if my teacher had not rung.')]:
            with self.subTest(story=story):
                self.assertIsNone(_relation_reply(story, language))

    def test_resolution_wins_even_without_an_eventually_connector(self):
        for language, story in [
                ('ru', 'Я всё ещё жду решения. Только что они прислали письмо.'),
                ('en', 'I am still waiting for a decision. The letter just arrived.'),
                ('en', 'I am waiting for the results. The phone rang and it was them.')]:
            with self.subTest(story=story):
                self.assertIsNone(_relation_reply(story, language))

    def test_an_unrealised_goal_is_not_a_stated_ending(self):
        self.assertIsNone(_relation_reply('Я написал врачу, чтобы обсудить результаты.', 'ru'))
        self.assertIsNone(_relation_reply('I called the lab in order to compare our notes.', 'en'))

    def test_explicit_alternative_with_an_unstated_criterion(self):
        english = _relation_reply('I had reserved a bike, but I chose a canoe.', 'en')
        self.assertIn('a canoe', english)
        self.assertIsNone(_relation_reply('I had reserved a bike, but I chose a canoe because the road was closed.', 'en'))
        self.assertIsNone(_relation_reply('I like collecting stamps because it reminds me of my dad.', 'en'))
