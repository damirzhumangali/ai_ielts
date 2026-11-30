import unittest

from wit_exchange import event_pairs, infer, projected_count


class ExchangeTests(unittest.TestCase):
    def read(self, text, language):
        for setup, payoff in event_pairs(text):
            idea = infer(setup, payoff, language)
            if idea:
                return idea
        return None

    def test_counts_state_and_pastries_in_the_spoken_screenshot(self):
        idea = self.read('Вернул бабушке три пустые банки, а домой понёс четыре полные и пирожки.', 'ru')
        self.assertEqual((idea.sent, idea.received, idea.filled, idea.item), (3, 4, True, 'банки'))
        self.assertEqual((idea.host, idea.concept, idea.domain), ('у бабушки', 'пирожки', 'exchange_bonus'))
        self.assertEqual(idea.anchor, 'три пустые туда, четыре полные обратно')
        self.assertEqual(projected_count(idea, 'ru'), 'пять')

    def test_another_person_inventory_and_number(self):
        cases = [
            ('en', 'I dropped off two empty baskets at my aunt’s. I came back with five full ones and some plums.',
             2, 5, 'the plums', 'at your aunt’s'),
            ('ru', 'Отнёс другу две фляги. Вернулся с четырьмя флягами и пачкой сухарей.',
             2, 4, 'пачка сухарей', 'у друга'),
            ('ru', 'Туда — две пустые коробки, обратно — пять полных коробок.',
             2, 5, 'грузовое такси', ''),
            ('en', 'I gave a neighbour three empty crates. I came home with four full ones and apples.',
             3, 4, 'the apples', ''),
        ]
        for language, text, sent, received, bonus, host in cases:
            with self.subTest(text=text):
                idea = self.read(text, language)
                self.assertIsNotNone(idea)
                self.assertEqual((idea.sent, idea.received, idea.host), (sent, received, host))
                if bonus:
                    self.assertEqual(idea.concept, bonus)

    def test_filled_load_is_a_gain_even_with_unchanged_count(self):
        story = 'I returned two empty tins to my mother. I came home with two full tins.'
        idea = self.read(story, 'en')
        self.assertTrue(idea.filled)
        self.assertEqual(idea.domain, 'exchange_load')
        self.assertIsNone(projected_count(idea, 'en'))

    def test_one_object_can_return_with_new_contents_without_growing_in_number(self):
        ru = self.read('Вернул брату пустую бутылку, а ушёл с бутылкой морса и пакетом сухарей.', 'ru')
        self.assertEqual((ru.sent, ru.received, ru.concept), (1, 1, 'пакет сухарей'))
        self.assertIn('с бутылкой морса', ru.anchor)
        en = self.read('I was taking an empty pot back to my sister and went home with a pot of honey and oranges.', 'en')
        self.assertEqual((en.sent, en.received, en.concept), (1, 1, 'the oranges'))
        self.assertIn('a pot of honey', en.anchor)

    def test_a_clear_previous_request_can_supply_an_elided_noun(self):
        text = 'Соседка попросила вернуть ей коробки. Отнёс две пустые, ушёл от неё с пятью полными да ещё с кексами.'
        idea = self.read(text, 'ru')
        self.assertEqual((idea.sent, idea.received, idea.item), (2, 5, 'коробки'))
        # There is no evidence which of these two things was carried home.
        ambiguous = text.replace('ей коробки', 'ей коробки или мешки')
        self.assertIsNone(self.read(ambiguous, 'ru'))

    def test_agent_of_the_return_can_be_a_donor_and_it_can_co_refer(self):
        start = 'I was bringing a lunchbox back to my cousin.'
        got = self.read(start + ' He sent me home with five lunchboxes and some napkins.', 'en')
        self.assertEqual((got.sent, got.received, got.concept), (1, 5, 'the napkins'))
        same = self.read(start + ' He sent me home with it and some napkins.', 'en')
        self.assertEqual((same.sent, same.received), (1, 1))
        self.assertIsNone(self.read(start + ' He went home with five lunchboxes and some napkins.', 'en'))
        self.assertIsNone(self.read('Принёс один пустой бокал. Вернулся с бокалом друга.', 'ru'))

    def test_unrelated_equal_negative_and_paid_transfers(self):
        for lang, story in [
            ('ru', 'Вернул бабушке три банки. Домой понёс три банки.'),
            ('ru', 'Вернул соседу три банки. Домой понёс четыре газеты и пирожки.'),
            ('ru', 'Вернул соседке три банки. Купил четыре полные и пряники.'),
            ('ru', 'Отвёз брату пять полных фляг. Домой взял шесть пустых.'),
            ('ru', 'Вернул три пустые банки. Домой я так и не понёс четыре полные.'),
            ('ru', 'Мама вернула три пустые банки. Я принёс домой пять полных.'),
            ('ru', 'Вернул три пустые банки. Домой сестра понесла пять полных.'),
            ('en', 'I took two empty boxes to my uncle. My neighbour came back with three full ones.'),
            ('en', 'I returned two empty boxes. I paid for three full boxes and strawberries.'),
            ('en', 'I gave my aunt about twenty stamps. I got back twenty-five stamps.'),
            ('en', 'I returned five baskets. I came back with two baskets and fruit.'),
            ('en', 'I took two crates home. I came back with three crates.'),
        ]:
            with self.subTest(story=story):
                self.assertIsNone(self.read(story, lang))
