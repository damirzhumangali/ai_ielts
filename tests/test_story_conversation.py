import json
import unittest

import ielts_practice
import humor_wording
import server
import story_reply


class StoryConversationTests(unittest.TestCase):
    def send(self, page, text):
        return server.coach_turn(text, page['memory'], page['coachState'], page['language'], coach_style=page['coachStyle'])

    def test_causal_followup_uses_the_reason_and_preserves_the_learner_perspective(self):
        for language, story, expected in [
                ('en', 'I get to work by ferry because the bridge is closed for repairs.',
                 ('bridge closed', 'by ferry')),
                ('ru', 'Я добираюсь на работу на пароме, потому что мост закрыли на ремонт.',
                 ('мост закрыли на ремонт', 'дорога на пароме')),
                ('en', 'I wrapped the compass in my raincoat because the case had a crack in the lid.',
                 ('case had a crack', 'wrap the compass in your raincoat')),
                ('ru', 'Я взял запасные очки, потому что старые очки сломались.',
                 ('старые очки сломались', 'взял запасные очки')),
                ('ru', 'Я пропустил репетицию, потому что последний автобус не приехал.',
                 ('автобус не приехал', 'пропущенное'))]:
            with self.subTest(story=story):
                page = server.start_coach(language, coach_style='edgy')
                reply = server.coach_turn(story, page['memory'], page['coachState'], language,
                                          coach_style='edgy', auto_language=True)
                for part in expected:
                    self.assertIn(part, reply['text'].lower())
                self.assertEqual(reply['voiceText'], reply['text'])
                self.assertEqual(reply['coachState']['practice']['samples'], [story])

    def test_unasserted_causal_links_do_not_license_a_factual_followup(self):
        for language, story in [
                ('en', 'I called the bank to request a receipt.'),
                ('en', 'I packed my watch, not because the clock had stopped.'),
                ('ru', 'Я ушёл не потому что выключили свет.'),
                ('en', 'I would take the bus because the road is closed.'),
                ('ru', 'Я бы взял карандаш, потому что ручка высохла.'),
                ('ru', 'Сосед сказал: «Я купил шторы, потому что по утрам светло».'),
                ('en', 'I missed class because my brother said the road was closed.'),
                ('ru', 'Я взял перчатки, чтобы не замёрзли руки.')]:
            with self.subTest(story=story):
                self.assertIsNone(humor_wording._cause_followup(story, language))

    def test_outcome_survives_reload_and_answers_a_factual_question(self):
        page = server.start_coach('ru', coach_style='edgy')
        page = self.send(page, 'Я нарисовал маяк на берегу.')
        final = 'Потом сосед распечатал этот рисунок, и теперь он висит у меня в прихожей.'
        page = self.send(page, final)
        self.assertIn('сосед', page['text'].lower())
        self.assertIn('прихожей', page['text'])
        self.assertNotRegex(page['text'], 'чем (?:всё |все )?закончилось')
        saved = json.loads(json.dumps(page, ensure_ascii=False))
        for question, evidence in [('Кто распечатал рисунок?', 'сосед'), ('Где он сейчас висит?', 'прихожей')]:
            reply = self.send(saved, question)
            self.assertIn(evidence, reply['text'].lower())
            self.assertEqual(reply['coachState'], saved['coachState'])
            self.assertTrue(reply['aside'])
        changed = self.send(saved, 'Давай поговорим о музыке.')
        self.assertEqual(ielts_practice.recent_story(changed['coachState']['practice']), [])

    def test_never_counts_russian_scaffolding_as_english_but_keeps_story(self):
        page = server.start_coach('en', coach_style='edgy')
        for statement in ['Вчера я собрал фонарь.', 'Потом мой брат покрасил фонарь.', 'Теперь он стоит на столе.']:
            page = self.send(page, statement)
            self.assertEqual(page['coachState']['practice']['samples'], [])
        self.assertEqual(len(ielts_practice.recent_story(page['coachState']['practice'])), 3)
        self.assertTrue(ielts_practice.validate_state(page['coachState']))
        page['coachState']['practice']['dialogue']['earlier'] = ['too many'] * 6
        self.assertFalse(ielts_practice.validate_state(page['coachState']))

    def test_does_not_cut_multiword_connectors_or_mistake_intensity_for_result(self):
        self.assertEqual(story_reply._segments('I practised so hard because I wanted to qualify.'),
                         [('', 'I practised so hard'), ('because', 'I wanted to qualify')])
        self.assertEqual(story_reply._segments('Сосед забрал стул, и теперь он стоит у двери.'),
                         [('', 'Сосед забрал стул'), ('и теперь', 'он стоит у двери')])
        self.assertFalse(story_reply._place('it stays dry in the rain'))

    def test_new_subject_and_old_save_do_not_revive_old_candidates(self):
        page = server.start_coach('en', coach_style='edgy')
        page = self.send(page, 'I built a box for my grandmother.')
        dialogue = page['coachState']['practice']['dialogue']
        dialogue.pop('earlier', None)
        self.assertTrue(ielts_practice.validate_state(page['coachState']))
        self.assertEqual(ielts_practice.recent_story(page['coachState']['practice']), [dialogue['answer']])
        page = self.send(page, 'Next topic.')
        self.assertEqual(ielts_practice.recent_story(page['coachState']['practice']), [])
