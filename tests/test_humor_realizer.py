import tempfile
import unittest
from pathlib import Path

import numpy as np

from conversation import _memory
import humor_realizer as h


class HumorRealizerTests(unittest.TestCase):
    def test_new_phrases_survive_synthesis_and_repeated_turns_vary(self):
        for language, move, roles in [
                ('ru', 'promotion', {'worker': 'абажур из лозы', 'job': 'дирижёрская подставка'}),
                ('en', 'credit', {'extra': 'the midnight lecture', 'star': 'a whistling thimble'}),
                ('en', 'review', {'promise': 'a midnight duet', 'delivery': 'the cat’s tap solo'})]:
            memory = _memory(None)
            results = [h.render(language, move, roles, memory) for _ in range(5)]
            self.assertGreater(len(set(results)), 2)
            self.assertTrue(all(all(value in line for value in roles.values()) for line in results))
            self.assertTrue(all('@' not in s and '#' not in s and '{' not in s for s in results))

    def test_invalid_roles_do_not_get_a_ready_made_reply(self):
        for roles in ({}, {'star': 'lamp'}, {'star': 'lamp', 'extra': 'lamp'},
                      {'star': '?', 'extra': 'the vase'}):
            self.assertIsNone(h.render('en', 'credit', roles, None))
        self.assertIsNone(h.render('ru', 'unknown', {}, None))

    def test_riffs_compose_new_noun_pairs_without_quoting_the_story(self):
        for lang, anchor, inferred in [
                ('en', 'your rain gauge', 'a harbour pilot'),
                ('ru', 'твой дождемер', 'портовый лоцман')]:
            roles = {'anchor': anchor, 'twist': inferred}
            memory = _memory(None)
            lines = [h.render(lang, 'riff', roles, memory) for _ in range(4)]
            self.assertGreater(len(set(lines)), 2)
            for line in lines:
                self.assertIn(anchor, line)
                self.assertIn(inferred, line)
                self.assertLess(len(line.split()), 25)
                self.assertNotRegex(line, '[“”«»]')
            self.assertIsNone(h.render(lang, 'riff', dict(roles, anchor=' '.join([anchor] * 4)), None))

    def test_consequence_preserves_an_unseen_action(self):
        for lang, anchor, action in [
                ('en', 'the rolling pin', 'tune the drum kit'),
                ('ru', 'скалка', 'настроить ударную установку')]:
            line = h.render(lang, 'consequence', {'anchor': anchor, 'twist': action}, None)
            self.assertIn(anchor, line)
            self.assertIn(action, line)
            self.assertRegex(line, '[.!?]$')

    def test_projected_rights_are_sayable_with_a_plural_subject(self):
        for domain in ('privilege', 'obligation'):
            line = h.render('en', 'consequence', {'domain': domain, 'anchor': 'those glasses',
                                                   'twist': 'vote'}, None)
            self.assertIn('those glasses', line)
            self.assertIn('vote', line)
            self.assertNotIn('does those glasses', line.lower())

    def test_the_same_roles_stay_in_order_in_different_comic_moves(self):
        for language, move, roles in [
                ('ru', 'loop', {'goal': 'записаться в читатели', 'prerequisite': 'номер читательского билета'}),
                ('en', 'backfire', {'rule': 'keeping the lobby silent', 'violation': 'ringing the alarm'}),
                ('en', 'honour', {'winner': 'a wobbling scarecrow', 'award': 'best choreography'})]:
            memory = _memory(None)
            first, second = roles.values()
            for _ in range(3):
                rendered = h.render(language, move, roles, memory)
                self.assertLess(rendered.index(first), rendered.index(second))

    def test_training_is_reproducible_and_contains_no_two_argument_reply(self):
        with tempfile.TemporaryDirectory() as tmp:
            trained = Path(tmp) / 'model.npz'
            h.fit(h.DATA, trained)
            with np.load(trained) as actual, np.load(h.MODEL) as bundled:
                for name in actual.files:
                    np.testing.assert_array_equal(actual[name], bundled[name])
                self.assertGreater(len(actual['form_keys']), 10)
        for line in h.DATA.read_text(encoding='utf-8').splitlines():
            if line and not line.startswith('#'):
                sample = line.split('\t')[-1]
                self.assertEqual(sample.count('@a') + sample.count('@b'), 1)
