import unittest
from unittest.mock import patch

import humor_grounding
import humor_planner
import humor_contradiction
import server
from conversation import _memory


class GeneratedHumorTests(unittest.TestCase):
    def send(self, page, text):
        return server.coach_turn(text, page['memory'], page['coachState'], page['language'],
                                 coach_style=page['coachStyle'])

    def test_model_generated_repeated_anecdote_keeps_the_roles_and_varies(self):
        text = 'I wrapped the vase in five layers of paper. My kid only wanted the paper.'
        page = server.start_coach('en', coach_style='edgy')
        first = self.send(page, text)
        repeat = self.send(first, text)
        for turn in (first, repeat):
            evidence = turn['humorGeneration']
            self.assertEqual(evidence['grounding'], 'learned')
            self.assertIn(evidence['setup'], text)
            self.assertIn(evidence['payoff'], text)
            self.assertIn('the paper', turn['text'])
            self.assertIn('the vase', turn['text'])
        self.assertNotEqual(first['text'], repeat['text'])

    def test_nonhumorous_and_tone_optout_do_not_get_a_generated_joke(self):
        page = server.start_coach('en', coach_style='edgy')
        normal = 'I went to the lake with my friends. We had a picnic and shared some fruit.'
        # A model abstention in a two-event story should bypass the old joke bank.
        with patch.object(humor_grounding, 'select', return_value=None):
            follow = self.send(page, normal)
            self.assertEqual(follow['tone'], 'neutral')
            self.assertNotIn('humorGeneration', follow)
        calm = self.send(page, 'No jokes today.')
        no_joke = self.send(calm, 'I hung a photo in the kitchen.')
        self.assertNotIn('humorGeneration', no_joke)

    def test_sincere_turn_and_speaker_correction_take_precedence(self):
        for lang, text in [('en', 'I framed a picture for a funeral and hung it in our kitchen.'),
                           ('ru', 'У меня умер брат. Я повесил его портрет на кухне.')]:
            self.assertIsNone(humor_planner.generate(text, [], lang, _memory(None)))
        page = server.start_coach('ru', coach_style='edgy')
        page = self.send(page, 'Я нарисовал карту.')
        page = self.send(page, 'Нет, карту нарисовала сестра, а я распечатал.')
        self.assertNotIn('humorGeneration', page)

    def test_shared_prerequisite_is_distinct_from_any_other_tool(self):
        start = 'I installed a recovery tool to retrieve my backup archive'
        end = 'It required the archive to initialise the program'
        move, roles = humor_contradiction.infer(start, end, False)
        self.assertEqual(move, 'loop')
        self.assertIn('archive', roles['prerequisite'])
        self.assertIsNone(humor_contradiction.infer(start, 'It required the password to initialise the program', False))
        self.assertIsNone(humor_contradiction.infer(start, 'I did not need the archive to initialise the program', False))

    def test_a_single_method_can_undermine_the_goal_in_the_chat(self):
        response = self.send(server.start_coach('en', coach_style='edgy'),
                             'Our club celebrated going paperless by printing invitations for every member.')
        self.assertEqual(response['humorGeneration']['move'], 'promotion')
        self.assertIn('the printer', response['text'])
        self.assertIn('paperless', response['text'])
