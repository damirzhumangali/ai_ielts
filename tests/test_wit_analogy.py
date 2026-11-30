import unittest

from wit_analogy import infer


class WitAnalogyTests(unittest.TestCase):
    def test_overheard_learning_vocabulary_does_not_make_the_previous_actor_a_teacher(self):
        setup = 'A guide showed us the landing and we arrived before the first dance.'
        self.assertIsNone(infer(setup, "I haven't decided whether to teach a class.", 'en'))
        self.assertIsNone(infer(setup, 'I took a lesson a month later.', 'en'))

    def test_reassigns_identity_to_an_unseen_performer(self):
        result = infer("We emptied our picnic hamper for the trip.",
                       "A marmot moved in and slept there before we finished packing.", "en")
        self.assertEqual((result.domain, result.anchor), ("tenant", "the marmot"))
        self.assertIn("rent", result.concept)

    def test_russian_food_taster(self):
        result = infer("Поставили на стол рулет для соседей.",
                       "Шиншилла попробовала каждый кусочек первой.", "ru")
        self.assertEqual((result.domain, result.anchor), ("critic", "шиншилла"))
        self.assertIn("дегустатор", result.concept)

    def test_carries_whole_compound(self):
        result = infer("We got the blankets ready for the children.",
                       "Our guinea pig settled on every blanket in turn.", "en")
        self.assertEqual(result.anchor, "your guinea pig")

    def test_pronoun_recovers_real_participant(self):
        result = infer("Я пустил собаку во двор на минутку.",
                       "Она не пускала почтальона без печенья.", "ru")
        self.assertEqual((result.domain, result.anchor), ("gatekeeper", "собака"))

    def test_denied_event_and_ordinary_event_abstain(self):
        self.assertIsNone(infer("We brought blankets for the visitors.",
                                "The bird never moved in.", "en"))
        self.assertIsNone(infer("Мама встретила гостей.",
                                "Гости предложили помочь с мытьём посуды.", "ru"))
        self.assertIsNone(infer("We got the route map ready for the visitors.",
                                "The ranger helped us find the footbridge.", "en"))

    def test_instrument_can_report_before_the_contradictory_action(self):
        result = infer("My exercise tracker recorded a long run before breakfast.",
                       "I was sitting in a parked van, icing a tray of cinnamon rolls.", "en")
        self.assertEqual((result.domain, result.anchor), ("witness", "the tracker"))

    def test_substitute_is_the_person_mistaken_for_someone_else(self):
        result = infer("Я понёс праздничный венок в зал, где потеряли ведущего.",
                       "Гости приняли садовника с венком за нового распорядителя.", "ru")
        self.assertEqual((result.domain, result.anchor), ("understudy", "садовник"))

    def test_ordinary_instruction_and_performance_do_not_trigger_roast(self):
        self.assertIsNone(infer("The couple asked me to put the vase on a shelf.",
                                "I lifted the vase and put it on the bookcase.", "en"))
        self.assertIsNone(infer("Организаторы пригласили хор спеть гимн.",
                                "Коллектив спел обе части, как и задумано.", "ru"))

    def test_serious_context_abstains(self):
        self.assertIsNone(infer("At breakfast we suffered a bereavement.",
                                "Our puppy already ate every muffin.", "en"))
