import unittest

from humor_realizer import render
from wit_consequence import infer


class ImaginedConsequenceTests(unittest.TestCase):
    def test_break_even_uses_units_and_rounds_up_in_either_story_order(self):
        for language, setup, payoff, count in [
                ('en', 'It took two hours to configure.', 'The new shortcut saves seven minutes.', 18),
                ('ru', 'Я хотел сэкономить три минуты.', 'На установку ушло два часа.', 40),
                ('ru', 'Установка заняла сто двадцать минут.', 'Экономим четыре минуты.', 30),
                ('en', 'It took forty-five minutes to configure.', 'It saves three minutes.', 15)]:
            result = infer(setup, payoff, language)
            self.assertEqual(result.domain, 'break_even')
            self.assertIn(str(count), result.concept)
            line = render(language, 'consequence', {'domain': result.domain, 'anchor': result.anchor,
                                                     'twist': result.concept}, None)
            self.assertIn(str(count), line)

    def test_break_even_requires_a_real_cost_in_the_same_units(self):
        for s, p in [
            ('The shortcut saves three minutes.', 'It cost six dollars.'),
            ('The shortcut saves three hours.', 'It took six minutes.'),
            ('The shortcut did not save three minutes.', 'It took six hours.'),
            ('The shortcut saves three minutes.', 'It took about sixty minutes.'),
            ('The shortcut saves three minutes.', 'It took 40–50 minutes.'),
        ]:
            self.assertIsNone(infer(s, p, 'en'))

    def test_an_opposite_effect_projects_equipment_onto_the_grounded_choice(self):
        result = infer('I bought a sleep patch to get some sleep.', 'It woke the whole building.', 'en')
        self.assertEqual((result.domain, result.anchor), ('noise', 'a sleep patch'))
        self.assertIsNone(infer('I bought a sleep patch to get some sleep.', 'It never woke the dog.', 'en'))
        self.assertIsNone(infer('I walked through a town.', 'A siren woke me.', 'en'))

    def test_circular_requirement_must_be_the_recovery_target(self):
        self.assertIsNotNone(infer('We installed a tool to recover the lost ledger.',
                                   'It required the ledger to run.', 'en'))
        self.assertIsNone(infer('We installed a tool to recover the ledger from a disk.',
                                'It required the disk to run.', 'en'))

    def test_instrument_records_the_wrong_performer(self):
        result = infer('My fitness tracker logged two miles.', 'I was sitting down knitting a scarf.', 'en')
        self.assertEqual(result.domain, 'registration')
        self.assertIn('wrist', result.concept)
        self.assertIsNone(infer('My fitness tracker logged two miles.',
                                'After my walk I sat knitting a scarf.', 'en'))
        self.assertIsNone(infer('I ordered a blue scarf.', 'I was sitting down knitting it.', 'en'))

    def test_indirect_means_must_be_connected_to_the_promised_feature(self):
        result = infer('The agent promised free Wi-Fi.', 'It only worked on tiptoe near the elevator.', 'en')
        self.assertEqual((result.domain, result.anchor), ('fineprint', 'free wi-fi'))
        self.assertIsNone(infer('The agent promised a clear view.', 'We bought a mirror as a present.', 'en'))

    def test_distinguishes_the_rule_enforcer_from_a_separate_noise_source(self):
        bird = infer('I taught my cockatiel to ask for silence.', 'It shrieks the instruction in my ear.', 'en')
        self.assertEqual((bird.domain, bird.anchor), ('enforcer', 'your cockatiel'))
        human = infer('We tested the silent dishwasher.', 'The neighbours complained about my boots.', 'en')
        self.assertEqual(human.domain, 'counterexample')
        self.assertIn('shoes', human.concept)

    def test_scale_moves_generalize_to_new_people_and_objects(self):
        for lang, setup, outcome, n in [
                ('en', 'Four botanists came to help.', 'Between us we opened one drawer.', 8),
                ('ru', 'Я позвал троих ювелиров.', 'Вместе мы сумели открыть одну банку.', 6)]:
            idea = infer(setup, outcome, lang)
            self.assertEqual(idea.domain, 'crew')
            self.assertIn(str(n), idea.concept)
            self.assertIn(idea.anchor.split()[-1], outcome.lower())
        self.assertIsNone(infer('Four friends offered to help.', 'We moved a piano.', 'en'))
        self.assertIsNone(infer('Four towels lay in the sun.', 'I opened one drawer.', 'en'))
        self.assertIsNone(infer('Four botanists boarded a tram.', 'I opened one drawer.', 'en'))

    def test_cost_projection_uses_duration_and_the_actual_activity(self):
        ie = infer('We practised for nine hours.', 'The race lasted two minutes.', 'en')
        self.assertEqual(ie.domain, 'outlast')
        self.assertIn('269', ie.concept)
        self.assertIn('laps', ie.concept)
        self.assertIsNone(infer('We practised for nine minutes.', 'The race lasted twenty minutes.', 'en'))

    def test_swapping_storage_requires_two_possible_containers(self):
        yes = infer('I bought a basket to store my pouches.', 'The pouches were too wide.', 'en')
        self.assertEqual(yes.domain, 'nesting')
        self.assertIn('basket', yes.concept)
        self.assertIsNone(infer('I bought a basket to store my apricots.', 'The apricots were too wide.', 'en'))

    def test_hindsight_requires_missed_timing(self):
        idea = infer('The invitation made it to our flat.', 'By the time it arrived the race was already over.', 'en')
        self.assertEqual(idea.domain, 'hindsight')
        self.assertIn('yesterday', idea.concept)
        self.assertIsNone(infer('The invitation made it to our flat.', 'We got to the race in time.', 'en'))
