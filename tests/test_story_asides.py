import unittest

import server


class StoryAsideTests(unittest.TestCase):
    def chat(self, language, *answers):
        turn = server.start_coach(language, coach_style='edgy')
        turns = []
        for answer in answers:
            turn = server.coach_turn(answer, turn['memory'], turn['coachState'], turn['language'],
                                     coach_style=turn['coachStyle'])
            turns.append(turn)
        return turns

    def test_corrected_duration_is_available_under_the_activity_verb(self):
        story, corrected, recalled = self.chat(
            "en", "I spent six weeks painting the school fence.",
            "Sorry, I meant six days, not six weeks.", "How long did I paint the fence?")
        self.assertIn("six days", corrected["text"].lower())
        self.assertEqual(recalled["text"], "Six days.")
        self.assertEqual(recalled["coachState"], corrected["coachState"])

    def test_gallery_uses_print_credit_location_and_hands_the_floor_back(self):
        _, picture, ticket, recall = self.chat(
            'ru', 'Я фотографирую птиц по дороге на работу.',
            'Приятель распечатал этот снимок, и теперь он висит у меня на кухне.',
            'Пускаю только за печенье.', 'Кто распечатал снимок?')
        self.assertEqual(picture['tone'], 'playful')
        self.assertIn('Приятель распечатал', picture['text'])
        self.assertIn('на кухне', picture['text'])
        self.assertIn('чай', picture['text'])
        self.assertEqual(picture['humorGeneration']['move'], 'admission')
        self.assertLessEqual(picture['text'].count('?'), 1)
        self.assertIn('печенье', ticket['text'])
        self.assertIn('съедобный билет', ticket['text'])
        self.assertEqual(ticket['humorGeneration']['move'], 'price')
        self.assertEqual(recall['text'], 'Приятель.')

    def test_different_owner_and_neighbouring_mention(self):
        _, hung = self.chat('en', 'My cousin framed a drawing of our town.', 'It now hangs in her hallway.')
        self.assertIn('Your cousin', hung['text'])
        self.assertRegex(hung['text'], r'(?:gallery|exhibitions?) in her hallway')
        self.assertNotIn('kettle', hung['text'])
        for utterance in ('I might hang that photo in my kitchen.',
                          'My sister hung her coat in the hallway beside a photo.',
                          'My friend printed a picture, but the clock hangs in our kitchen.'):
            with self.subTest(utterance=utterance):
                self.assertNotIn('gallery', self.chat('en', utterance)[0]['text'])

    def test_role_of_object_supports_more_than_the_example(self):
        clay = self.chat('en', 'My first clay cup came out lopsided, so my flatmate uses it for paintbrushes.')[0]
        self.assertEqual(clay['tone'], 'playful')
        self.assertIn('a cup of paintbrushes', clay['text'])
        for lang, text, expected in (
            ('en', 'I used an old suitcase as a coffee table.', ('old suitcase', 'coffee table')),
            ('ru', 'Я приспособил старый чайник под лейку.', ('старый чайник', 'под лейку')),
            ('en', 'Now my classmates keep asking me to draw their cats.', ('draw their cats', 'your classmates')),
        ):
            result = self.chat(lang, text)[0]
            self.assertEqual(result['tone'], 'playful')
            self.assertTrue(all(item in result['text'] for item in expected))

    def test_open_vocabulary_role_and_a_reply_to_the_joke(self):
        turn = self.chat('en', 'I used a colander as a lampshade.')[0]
        self.assertIn('colander', turn['text'])
        self.assertIn('lampshade', turn['text'])
        self.assertEqual(turn['tone'], 'playful')
        _, response = self.chat('ru', 'Я повесил фотографию на кухне.',
                                'Для друзей вход бесплатный, но чай придётся заварить самому.')
        self.assertIn('чайник', response['text'])
        self.assertEqual(response['humorGeneration']['move'], 'promotion')
        self.assertFalse(response['text'].endswith('?'))

    def test_outcome_can_reverse_a_plan_and_end_a_wait(self):
        surprise = self.chat('en', 'I planned to photograph puffins, but I ended up painting a fence.')[0]
        self.assertIn('painting a fence', surprise['text'])
        self.assertIn('photograph puffins', surprise['text'])
        last = self.chat('ru', 'Я ждал на улице, пока сосед не открыл дверь.')[0]
        self.assertIn('сосед открыл дверь', last['text'].lower())
        still = self.chat('ru', 'Я рисовал за столом, пока сосед не видел.')[0]
        self.assertNotIn('а потом сосед видел', still['text'].lower())

    def test_calm_tone_and_sensitive_occasion(self):
        _, calm = self.chat('ru', 'Давай без шуток.', 'Моя сестра распечатала этот снимок, и теперь он висит у меня на кухне.')
        self.assertNotIn('билет', calm['text'])
        serious = self.chat('en', 'My mother died. I hung her portrait in my kitchen.')[0]
        self.assertNotEqual(serious['tone'], 'playful')

    def test_unusual_location_can_carry_over_but_not_across_topics(self):
        first, second = self.chat('ru', 'Я искал пульт. Брат нашёл его в сапоге.',
                                  'Потом брат устроил там домик для игрушечного слона.')
        self.assertIn('Пульт в сапоге', first['text'])
        self.assertIn('домик для игрушечного слона в сапоге', second['text'].lower())
        unrelated = self.chat('ru', 'Брат купил сапоги.', 'Сестра устроила там домик для игрушечного слона.')[-1]
        self.assertNotIn('домик для игрушечного слона в сапоге', unrelated['text'].lower())

    def test_sincere_or_teaching_request_keeps_the_correct_tone(self):
        for lang, statement, evidence in [
                ('en', 'I was afraid I would be late for the bus to the hospital.', 'hospital'),
                ('ru', 'Мне стыдно за то собеседование. Я боюсь идти снова.', 'вместе'),
                ('en', 'Could you explain the difference between lend and borrow?', 'give it back')]:
            turn = self.chat(lang, statement)[0]
            self.assertNotEqual('playful', turn['tone'])
            self.assertIn(evidence, turn['text'])
