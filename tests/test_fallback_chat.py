import unittest

import server
from humor_wording import _parts, _outcome, _recording, _change_over_time


class FallbackChatTests(unittest.TestCase):
    def test_different_nouns_do_not_make_a_new_question(self):
        previous = _parts('А как бы ты передал по-английски «синий самокат»?')
        current = _parts('А как бы ты передал по-английски «поездку к морю»?')
        self.assertTrue(set(previous).intersection(current))
        self.assertFalse(set(previous).intersection(_parts('Трудно было починить самокат?')))

    def test_arrival_and_pending_choice_have_different_followups(self):
        first, second = self.chat('en', ('I took the wrong exit. A guide gave me directions and I made it on time.',
                                         "My cousin lent me a camera. I haven't decided whether to buy a lens yet."))
        self.assertIn('directions', first)
        self.assertIn('arriv', first)
        self.assertIn('buy a lens', second)
        self.assertNotIn('guide', second)

    def test_no_second_life_if_nobody_actually_repurposed_it(self):
        self.assertIsNone(_outcome('I nearly threw out the tray but never turned it into a shelf. It is in storage.', 'en'))

    def test_actual_recording_is_distinguished_from_a_hypothetical_one(self):
        self.assertIn('the sprinklers', _recording(
            'I taped a toast. All you could hear was the sprinklers in the recording.', 'en'))
        self.assertIsNone(_recording('If you could only see a curtain in the photo, that would be boring.', 'en'))

    def test_period_and_actual_observation_stay_together(self):
        line = _change_over_time('Я развернул свёрток. Через два дня она сменила цвет.', 'ru')
        self.assertIn('два дня', line)
        self.assertIn('сменила цвет', line)

    def chat(self, language, stories):
        page = server.start_coach(language, coach_style='edgy')
        history, lines = [], []
        for story in stories:
            page = server.coach_turn(story, page['memory'], page['coachState'], language,
                                     coach_style='edgy', history=history)
            history.extend(({'role': 'user', 'text': story}, {'role': 'assistant', 'text': page['text']}))
            self.assertNotIn('humorGeneration', page, 'This regression concerns the everyday narrative fallback.')
            self.assertEqual(page['text'], page['voiceText'])
            self.assertNotRegex(page['text'], r'(?i)чем вс[её] закончилось|как ты на это отреагировал|'
                                               r'how did it turn out in the end|what went through your mind')
            lines.append(page['text'])
        return lines

    def test_completed_stories_repeated_after_intervening_turns(self):
        cases = (
            ('ru', 'Я отправил чертёж. В итоге мастер починил мой гобой.', 'гобой',
             'Вечером сестра выбрала жёлтый метроном.', 'метроном',
             'На следующий день я нарисовала рысь на обложке.', 'рысь'),
            ('en', 'The engraver closed the shop. In the end my aunt repaired the telescope.', 'telescope',
             'Later I sketched a kestrel on the last page.', 'kestrel',
             'At lunch my cousin bought a wooden flute.', 'flute'),
        )
        for lang, a, anchor_a, b, anchor_b, c, anchor_c in cases:
            with self.subTest(language=lang):
                lines = self.chat(lang, (a, b, a, c, a))
                for line, anchor in zip(lines[:4], (anchor_a, anchor_b, anchor_a, anchor_c)):
                    self.assertIn(anchor, line.lower())
                self.assertEqual(len({lines[i] for i in (0, 2, 4)}), 3,
                                 'An intervening story must not reset which follow-ups Sam already used.')

    def test_a_reason_already_supplied_is_not_requested_again(self):
        for lang, story, anchor, repeated_question in (
                ('ru', 'Я выбрала крайнее кресло, потому что оттуда лучше видно сцену.', 'сцену',
                 r'(?i)почему (?:ты )?выбрала|почему выбор пал'),
                ('en', 'I chose a bamboo whistle because the metal one was too heavy.', 'heavy',
                 r'(?i)why did you choose|what tipped the choice')):
            with self.subTest(language=lang):
                line, = self.chat(lang, (story,))
                self.assertIn(anchor, line.lower())
                # Acknowledging *why* in a sentence is fine. Do not ask the
                # learner to explain that motivation for a second time.
                for sentence in line.split('. '):
                    if sentence.endswith('?'):
                        self.assertNotRegex(sentence, repeated_question)
