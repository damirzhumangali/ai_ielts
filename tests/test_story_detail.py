import unittest

import story_detail
from conversation import _memory


class StoryDetailTests(unittest.TestCase):
    def test_recent_action_keeps_an_unseen_object_and_viewpoint(self):
        self.assertIn('твою перчатку', story_detail.respond(
            'Мы свернули с дороги. Брат нашёл мою перчатку под скамейкой.', [], 'ru', _memory(None)))
        self.assertIn('her microscope', story_detail.respond(
            'I started early. My aunt repaired her microscope.', [], 'en', _memory(None)))
        line = story_detail.respond('В итоге я выбрала старую мандолину.', [], 'ru', _memory(None))
        self.assertIn('на старую мандолину', line)

    def test_does_not_assert_a_negated_planned_or_ambiguous_action(self):
        for lang, sentence in (('ru', 'Я так и не нашёл фонарь.'), ('ru', 'Дочь хотела нарисовать маяк.'),
                               ('en', 'We never bought a new telescope.'), ('en', 'My cousin repaired it.')):
            with self.subTest(sentence=sentence):
                self.assertIsNone(story_detail.respond(sentence, [], lang, None))

    def test_speech_uses_the_speakers_words(self):
        line = story_detail.respond('Соседка тихо сказала: «Я всё помню».', [], 'ru', None)
        self.assertIn('«Я всё помню»', line)
        self.assertIsNone(story_detail.respond('Соседка не сказала: «Я всё помню».', [], 'ru', None))

    def test_location_is_grammatically_licensed(self):
        self.assertIn('положить в ящик', story_detail.respond('Я положила письма в ящик.', [], 'ru', None))
        self.assertIn('over the bench', story_detail.respond('I hung the lamp over the bench.', [], 'en', None))

    def test_accusative_adjective_is_kept_with_its_noun(self):
        line = story_detail.respond('На столе я нашёл кедровую шишку.', [], 'ru', None)
        self.assertIn('кедровую шишку', line)
        self.assertIsNone(story_detail._place('Теперь в зале рисую картину', True))

    def test_a_method_that_worked_gets_a_comment_not_another_repair_question(self):
        for lang, sentence, detail in (
                ('ru', 'Сосед смазал петли маслом, и рама снова открывается.', 'смазать петли маслом'),
                ('en', 'My aunt tightened the terminals, and the radio worked again.', 'tighten the terminals')):
            memory = _memory(None)
            first = story_detail.respond(sentence, [], lang, memory)
            second = story_detail.respond(sentence, [], lang, memory)
            self.assertIn(detail, first)
            self.assertIn(detail, second)
            self.assertNotIn('?', first)
            self.assertNotEqual(first, second)
        self.assertIsNone(story_detail.respond(
            'Я прочистил клапан, но насос так и не заработал.', [], 'ru', None))

    def test_finds_with_an_explicit_owner_and_extras_in_a_handoff(self):
        for lang, sentence, mentions in (
            ('ru', 'На станции нашёл потерянный пропуск. Через час владелица забрала пропуск.',
             ('пропуск', 'владелице')),
            ('en', 'We found a missing locket. Its owner reclaimed the locket.', ('owner', 'locket')),
            ('ru', 'Коллега передала мне билет вместе с программкой.', ('билет', 'программкой')),
            ('en', 'The usher handed us the badges along with a handwritten note.', ('badges', 'handwritten note')),
        ):
            with self.subTest(sentence=sentence):
                line = story_detail.respond(sentence, [], lang, None)
                for detail in mentions:
                    self.assertIn(detail, line)
        self.assertIsNone(story_detail.respond('Сегодня хозяин забрал прибыль.', [], 'ru', None))

    def test_keepsake_refers_to_the_thing_that_was_received(self):
        line = story_detail.respond(
            'Подруга оставила мне звезду. Теперь звезда висит над столом.', [], 'ru', None)
        self.assertIn('звезда над столом', line)
        self.assertIsNone(story_detail._situational(
            'Подруга оставила мне звезду. Теперь рюкзак лежит на кресле.', True, None))

    def test_optional_focus_is_a_complete_short_mention(self):
        self.assertEqual(story_detail.focus('Тётя отреставрировала моё кресло.', 'ru'), 'твоё кресло')
        self.assertEqual(story_detail.focus('I stood under the old arch.', 'en'), 'under the old arch')
        self.assertIsNone(story_detail.focus('Он взял это.', 'ru'))
        self.assertIsNone(story_detail.focus('Мы увидели, как на пристани громко гудел паровоз.', 'ru'))
        self.assertIsNone(story_detail.respond('Она выбрала пальто, потому что синий был её любимым цветом.',
                                              [], 'ru', None))


if __name__ == '__main__':
    unittest.main()
