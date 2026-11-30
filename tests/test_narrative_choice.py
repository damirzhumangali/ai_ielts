import unittest

from narrative_choice import respond
from humor_wording import echoes


class NarrativeChoiceTests(unittest.TestCase):
    def test_unresolved_alternatives_stay_open(self):
        for lang, text, details in (
            ('ru', 'Моя сестра пока не решила, оставить ли рассаду дома или отвезти на дачу.', ('рассаду', 'на дачу')),
            ('ru', 'Я выбираю между шерстью и льном.', ('шерстью', 'льном')),
            ('en', "I'm torn between stained glass and pottery.", ('stained glass', 'pottery')),
            ('en', "My neighbour hasn't decided whether to rent a van or borrow a trailer.", ('rent a van', 'a trailer')),
            ('en', "We can't decide whether we should share our plot or keep it.", ('your plot', 'keep it')),
        ):
            with self.subTest(story=text):
                answer = respond(text, lang)
                self.assertTrue(answer.endswith('?'))
                for detail in details:
                    self.assertIn(detail, answer)

    def test_open_question_word_and_single_possible_action(self):
        for lang, story, detail in (
            ('ru', 'Решаем, кому передать ключи.', 'кому передать ключи'),
            ('ru', 'Я пока не решил, стоит ли брать отпуск.', 'брать отпуск'),
            ('ru', 'Я ещё не знаю, когда сеять траву.', 'когда сеять траву'),
            ('en', "I'm still deciding where to hang my etching.", 'your etching'),
            ('en', "I haven't decided whether to join the choir yet.", 'join the choir'),
            ('en', "I'm debating whether to buy a loom or not.", 'buy a loom'),
        ):
            with self.subTest(story=story):
                self.assertIn(detail, respond(story, lang))

    def test_long_alternatives_leave_space_for_the_learner(self):
        for lang, story, details in (
            ('ru', 'Думаю, отремонтировать старый мольберт в мастерской у дяди или заказать новый мольберт перед началом занятий.',
             ('старый мольберт', 'новый мольберт')),
            ('en', "I'm deciding whether to book a cabin near the river for the holidays or to borrow a tent from my aunt for the weekend.",
             ('a cabin', 'a tent')),
            ('ru', 'Мы выбираем между вечерней секцией для всей семьи и шахматным клубом по вечерам в библиотеке.',
             ('секцией', 'клубом')),
            ('en', "I'm torn between calligraphy workshops at my old college and theatre classes in the town hall.",
             ('workshops', 'classes')),
        ):
            with self.subTest(story=story):
                answer = respond(story, lang)
                self.assertTrue(any(detail in answer for detail in details))
                self.assertFalse(echoes(answer, story), answer)

    def test_two_grounded_observations(self):
        for lang, story, anchors in (
            ('en', 'I expected to find a windmill, but we found a waterwheel instead.', ('a windmill', 'a waterwheel')),
            ('ru', 'Я рассчитывала на тихую гавань. На деле там была людная пристань.', ('тихую гавань', 'людная пристань')),
            ('en', 'The veranda was dry, but the kitchen was wet.', ('veranda', 'kitchen')),
            ('ru', 'В холле было шумно, а на сцене тихо.', ('холле', 'сцене')),
            ('ru', 'На карте тропа была прямой. На деле пришлось петлять между ёлками.', ('тропа', 'петлять')),
            ('en', 'I planned to travel by kayak, but we ended up sailing.', ('kayak', 'sailing')),
        ):
            with self.subTest(story=story):
                actual = respond(story, lang)
                self.assertFalse(actual.endswith('?'))
                for anchor in anchors:
                    self.assertIn(anchor, actual)

    def test_resolved_reported_unrelated_or_already_explained(self):
        for lang, text in (
            ('en', 'I was choosing between dance and fencing. I took up fencing.'),
            ('ru', 'Я не решила, куда поехать. Вчера выбрала Омск.'),
            ('en', "My gran said I'm not sure whether to visit."),
            ('ru', 'Он спросил: «Выбираешь между пальто и курткой?»'),
            ('en', "I haven't decided whether to go because it depends on the weather."),
            ('ru', 'Мне понравился рассказ, а друзья гуляли в парке.'),
            ('en', 'My sister works at the library, but my cousin studies history.'),
        ):
            with self.subTest(story=text):
                self.assertIsNone(respond(text, lang))
