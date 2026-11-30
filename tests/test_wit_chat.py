import unittest

import server
import humor_grounding
import wit_entitlement
import wit_misreading
import wit_revaluation
from humor_wording import echoes


def send(page, text):
    return server.coach_turn(text, page['memory'], page['coachState'], page['language'],
                             coach_style=page['coachStyle'])


class StoryWordingTests(unittest.TestCase):
    def test_return_trip_in_chat_is_spoken_and_repeated_with_a_new_inference(self):
        story = 'Вернул бабушке три пустые банки, а домой понёс четыре полные и пирожки.'
        first = send(server.start_coach('ru', coach_style='edgy'), story)
        repeated = send(first, story)
        self.assertEqual((first['humorGeneration']['sent'], first['humorGeneration']['received']), (3, 4))
        self.assertEqual(first['humorGeneration']['domain'], 'exchange_bonus')
        for detail in ('бабушки', 'три пустые', 'четыре полные', 'пирожки'):
            self.assertIn(detail, first['voiceText'].lower())
        self.assertEqual(repeated['humorGeneration']['domain'], 'exchange_next')
        self.assertIn('пять', repeated['voiceText'].lower())
        self.assertFalse(echoes(first['text'], story))

    def test_echo_check_allows_a_short_name_and_detects_a_change_of_pronoun(self):
        self.assertTrue(echoes('You spent the entire morning outside your flat. How did that feel?',
                               'I spent the entire morning outside my flat.'))
        self.assertTrue(echoes('«Ты собирал монеты под своим окном». И как прошло?',
                               'Я собирал монеты под своим окном после обеда.'))
        self.assertFalse(echoes('Would the stage manager take the amplifier on tour?',
                                'The stage manager answered. Then the amplifier broke.'))

    def test_ordinary_activity_and_negation_do_not_become_an_accidental_profession(self):
        self.assertIsNone(wit_misreading.infer('We went to a committee meeting',
                                              'We spent most of it debating the budget', 'en'))
        self.assertIsNone(wit_misreading.infer('Я пошла на репетицию', 'Весь вечер мы не спорили', 'ru'))

    def test_consequence_depends_on_both_the_action_and_the_setting(self):
        a = wit_misreading.infer('We came to a concert', 'Instead we spent all evening fixing the lights', 'en')
        b = wit_misreading.infer('We came to a class', 'Instead we spent all evening fixing the lights', 'en')
        self.assertNotEqual(a.concept, b.concept)
        self.assertIn('mechanic', a.concept)
        self.assertIn('mechanic', b.concept)
        self.assertNotEqual(a.anchor, b.anchor)

    def test_two_languages_take_short_evidence_into_an_original_spoken_turn(self):
        for lang, text, job in (
                ('ru', 'Мы записались на кулинарный мастер-класс. Весь урок искали пропавший ключ от кухни.', 'детектива'),
                ('en', 'Our team went to a concert. Instead we spent the whole evening fixing the amplifier.', 'mechanic')):
            with self.subTest(lang=lang):
                reply = send(server.start_coach(lang, coach_style='edgy'), text)
                self.assertEqual(reply['humorGeneration']['grounding'], 'projected_activity')
                self.assertIn(job, reply['text'])
                self.assertFalse(echoes(reply['text'], text))
                self.assertEqual(reply['tone'], 'playful')

    def test_accidental_pupil_gets_two_different_imagined_consequences(self):
        text = 'A raccoon wandered into our classroom. Someone put it on the register.'
        first = send(server.start_coach('en', coach_style='edgy'), text)
        second = send(first, text)
        self.assertIn('raccoon', first['text'])
        self.assertIn('diploma', first['text'])
        self.assertIn('homework', second['text'])
        self.assertEqual(second['humorGeneration']['domain'], 'obligation')

    def test_an_ordinary_human_ticket_or_volunteer_request_is_insufficient(self):
        self.assertIsNone(wit_entitlement.infer('I brought a balloon for my son',
                                               'The bus driver said he needed his own ticket', 'en'))
        self.assertIsNone(wit_entitlement.infer('We volunteered to repair the roof',
                                               'The foreman asked us to bring a ladder', 'en'))

    def test_missing_information_becomes_a_feature_only_when_buyers_reward_it(self):
        start = 'At the auction one sketch had lost its title.'
        self.assertIsNone(wit_revaluation.infer(start, 'Someone helped us replace the label', 'en'))
        idea = wit_revaluation.infer(start, 'That one got the highest bid', 'en')
        self.assertIn('charge extra', idea.concept)

    def test_setup_trigger_and_outcome_remain_in_order(self):
        story = 'I unpacked a kite. It caught on the fence. Then my friend answered the door.'
        pairs = humor_grounding.linked_pairs(story)
        self.assertTrue(any('kite' in a and 'fence' in a and 'door' in b for a, b, _, _ in pairs))
        for a, b, _, _ in pairs:
            self.assertLess(story.index(a), story.index(b))
        self.assertFalse(humor_grounding.linked_pairs('Just the one turn.'))

    def test_outcome_projection_depends_on_the_action_actually_happening(self):
        for lang, setup, action, denied, actor in (
            ('en', 'I promised to keep the puppet design a secret.',
             'My editor printed the design on the invitations.',
             'My editor never printed the design on the invitations.', 'your editor'),
            ('ru', 'Я решил спрятать запасной ключ от гостей.',
             'Сам хозяин нарисовал к нему указатели на стене.',
             'Сам хозяин не нарисовал к нему указатели на стене.', 'хозяин'),
        ):
            with self.subTest(language=lang):
                reply = send(server.start_coach(lang, coach_style='edgy'), setup + ' ' + action)
                trace = reply['humorGeneration']
                self.assertEqual(trace['grounding'], 'reframed_outcome')
                self.assertEqual(trace['domain'], 'outcome_leak')
                self.assertEqual(trace['anchor'], actor)
                self.assertIn(actor, reply['text'])
                reply = send(server.start_coach(lang, coach_style='edgy'), setup + ' ' + denied)
                self.assertNotIn('humorGeneration', reply)
