import unittest

from conversation import _memory
from story_scale import aside


class StoryScaleTests(unittest.TestCase):
    def test_contrasts_measured_actions_across_units_and_ellipsis(self):
        for lang, turn, terms in (
            ('en', 'I waited for the tram for 35 minutes, but I walked back in 4 minutes.', ['35 minutes', '4 minutes', 'trainers']),
            ('ru', 'Мы ждали поезд тридцать минут. До дома дошли пешком за четыре.', ['тридцать минут', 'четыре', 'кроссовок']),
            ('en', 'We spent two hours polishing the brass. The recital lasted only seven minutes.', ['polishing the brass', 'recital', 'two hours', 'seven minutes']),
            ('ru', 'Мы тридцать минут готовили сцену, зато номер занял три минуты.', ['готовили сцену', 'номер', 'тридцать минут', 'три минуты']),
            ('en', 'I put up the backdrop in six minutes, but choosing the colour took two hours.', ['backdrop', 'colour', 'two hours', 'six minutes']),
            ('en', 'It took nine attempts before the little kite stayed up.', ['nine attempts', 'kite stayed up', 'blooper']),
            ('ru', 'Мы сделали восемь дублей. Наконец хор попал в последнюю ноту.', ['восемь дублей', 'хор попал']),
        ):
            with self.subTest(text=turn):
                line = aside(turn, lang, _memory(None))
                for term in terms:
                    self.assertIn(term, line)
        for turn in ('I waited for twenty minutes instead of five minutes.', 'I left two hours ago and arrived five minutes later.',
                     'I practised for six minutes, but the show took five minutes.', 'I planted trees for an hour. We read for three minutes.',
                     'The forecast said it could take two hours, but it took ten minutes.', 'I tried fourteen attempts before I gave up.',
                     'The test takes 50 minutes to 5 minutes depending on the size.'):
            with self.subTest(text=turn):
                self.assertIsNone(aside(turn, 'en', _memory(None)))

    def test_job_and_actual_effort_stay_together(self):
        for language, answer, anchors in (
            ('en', 'It took six people to hang one crooked picture.', ['six people', 'hang one crooked picture']),
            ('en', 'We spent five hours sewing on a single button.', ['five hours', 'sewing on a single button']),
            ('en', 'I needed seven tries just to light one candle.', ['seven tries', 'light one candle']),
            ('ru', 'Мне понадобилось семь попыток, чтобы зажечь одну свечу.', ['семь попыток', 'зажечь одну свечу']),
            ('ru', 'Нам понадобилось три человека, чтобы повесить одну картину.', ['три человека', 'повесить одну картину']),
            ('ru', 'Я потратила три часа, чтобы пришить одну синюю пуговицу.', ['три часа', 'пришить одну синюю пуговицу']),
        ):
            with self.subTest(answer=answer):
                memory = _memory(None)
                first = aside(answer, language, memory)
                for anchor in anchors:
                    self.assertIn(anchor, first.lower())
                self.assertNotEqual(first, aside(answer, language, memory))
                self.assertNotIn('?', first)

    def test_carried_object_is_the_height_comparison(self):
        for lang, text, phrase in (
            ('en', 'Yesterday I lugged my cello, which was almost as tall as me.', 'your cello'),
            ('ru', 'Я несла лестницу почти с меня ростом.', 'лестницу'),
        ):
            self.assertIn(phrase, aside(text, lang, _memory(None)).lower())

    def test_declines_separate_numbers_nonfacts_and_serious_consequences(self):
        for lang, text in (
            ('en', 'I needed five hours of sleep. I put up one picture.'),
            ('en', 'It took two people to hang one picture.'),
            ('en', 'We spent three days fixing one engine.'),
            ('en', 'It took twelve attempts to fix one bulb in the emergency room.'),
            ('en', 'I thought it would take six people to hang one picture.'),
            ('en', 'It took six people to hang one picture?'),
            ('en', 'My uncle said, “It took six people to hang one picture.”'),
            ('en', 'It took six people to hang one picture. One was hurt.'),
            ('en', 'I dragged a ladder that was taller than my friend.'),
            ('en', 'I carried a little boy as tall as me.'),
            ('ru', 'Я не потратил три часа, чтобы повесить одну картину.'),
            ('ru', 'Я потратил пять часов, чтобы расписать одну стену.'),
            ('ru', 'Я нёс коробку, а мой друг выше меня.'),
        ):
            with self.subTest(text=text):
                self.assertIsNone(aside(text, lang, _memory(None)))

    def test_figurative_unit_needs_an_intangible_and_matching_instrument(self):
        for text, lang, anchors in (
            ('Я взял мерный стакан. Потом считал миллилитры лета.', 'ru', ['пол-литра', 'лета']),
            ('My scales said three grams of joy.', 'en', ['kilo', 'joy']),
            ('I used a measuring jug. Dad called it a litre of sunshine.', 'en', ['pint', 'sunshine']),
        ):
            with self.subTest(text=text):
                line = aside(text, lang, _memory(None))
                for term in anchors:
                    self.assertIn(term, line)
        for text in ('My jug holds two litres of spring water.', 'The chef weighed two grams of spring onions.',
                     'It was a litre of sunshine.', 'My scales said we had three litres of joy.'):
            with self.subTest(text=text):
                self.assertIsNone(aside(text, 'en', _memory(None)))

    def test_transport_grounds_the_fare_in_the_actual_carrier(self):
        for text, lang, anchors in (
            ('The handle broke off my backpack, so I pulled it on a skateboard.', 'en', ['backpack', 'skateboard', 'kickflips']),
            ('Я везла коробку в садовой тачке.', 'ru', ['коробка', 'тачке', 'морковками']),
            ('We wheeled our box in a stroller.', 'en', ['box', 'stroller', 'pacifiers']),
            ('У рюкзака оторвалась ручка, и я вёз его на санках.', 'ru', ['рюкзак', 'санкам', 'снежинками']),
        ):
            with self.subTest(text=text):
                line = aside(text, lang, _memory(None))
                for term in anchors:
                    self.assertIn(term, line)
        for text in ('My case is in the hall and my son is on the sled.',
                     'I held a box. Then I pulled it on a sled.',
                     'The wheels broke on the suitcase and the box, so I put it on a sled.',
                     'My box lost a wheel. The toddler was tired so I pushed it in the stroller.'):
            with self.subTest(text=text):
                self.assertIsNone(aside(text, 'en', _memory(None)))
