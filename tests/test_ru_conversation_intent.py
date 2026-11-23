import unittest

from ru_conversation_intent import answer


class RussianConversationIntentTests(unittest.TestCase):
    def test_offers_bind_actions_objects_and_the_person_addressed(self):
        for line, words in (
            ("Хотите, чтобы я купил это для вас?", ("покупки", "что это за вещь")),
            ("Вы хотите, чтоб я принесла вам тёплый шарф.", ("приносить тёплый шарф",)),
            ("Сэм, хочешь, я помогу тебе с произношением.", ("с произношением", "с чего")),
            ("А хочешь я расскажу тебе историю про лес!", ("расскажи историю про лес",)),
            ("Хотите, я прочитаю письмо?", ("прочитайте письмо",)),
        ):
            with self.subTest(line=line):
                text = answer(line).casefold()
                for word in words:
                    self.assertIn(word, text)
        first = answer("Хочешь, я куплю тебе чай?")
        self.assertNotEqual(answer("Хочешь, я куплю тебе чай.", previous=first), first)

    def test_attendance_is_grounded_in_place_and_time(self):
        for line, detail in (
            ("А ты будешь на родительском собрании.", "на родительском собрании"),
            ("Будете ли вы присутствовать на лекции?", "на лекции"),
            ("Ты завтра будешь на встрече.", "завтра на встрече"),
            ("В пятницу придёшь ко мне?", "в пятницу к тебе"),
            ("Приедете к нам вечером?", "к вам вечером"),
            ("Ты будешь на моей свадьбе.", "на твоей свадьбе"),
        ):
            with self.subTest(line=line):
                text = answer(line).casefold()
                self.assertIn(detail, text)
                self.assertIn("в чате", text)

    def test_unlisted_offer_predicate_requires_an_addressed_offer(self):
        for line, detail in (("Хочешь, я тебе зарисую маршрут.", "зарисую маршрут"),
                             ("Хотите, чтобы я переставила книжные полки?", "переставила книжные полки")):
            reply = answer(line)
            self.assertIn(detail, reply)
            self.assertIn("в чате", reply)
        self.assertIsNone(answer("Хочешь, я зарисую маршрут для мамы?"))
        self.assertIsNone(answer("Хочешь, я зарисую маршрут?"))
        self.assertIsNone(answer("Не понимаю, хочешь ли ты, чтобы я зарисовала маршрут."))

    def test_other_intents_remain_with_their_normal_handlers(self):
        for line in (
            "Я люблю встречи.", "Я буду на собрании.", "Дима хочет, чтобы я купил ему хлеб.",
            "Расскажи, как спросить: хочешь, я куплю это для тебя?",
            "Вы хотите научиться говорить по-английски?", "Хочешь, чтобы он привёз книги?",
            "Ты хочешь, чтобы я купила кофе для мамы?", "Хочешь, чтобы я купил ей кофе?",
            "Ты придёшь к выводу, что это верно.", "Будешь на связи?", "Ты будешь в чате?",
            "Ты будешь на встрече выступать?", "Скажи, ты будешь переводить на русский?",
            "Я спросила, ты будешь на собрании?", "Я расскажу тебе историю.",
        ):
            with self.subTest(line=line):
                self.assertIsNone(answer(line))


if __name__ == "__main__":
    unittest.main()
