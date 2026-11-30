import unittest

from story_recall import answer


class RecallTests(unittest.TestCase):
    def test_time_belongs_to_one_event_and_day_is_separate_from_place(self):
        story = ["On Tuesday I fixed a radio at the depot.", "My sister fixed the radio on Friday."]
        self.assertEqual(answer("When did I fix the radio?", story, "en"), "On Tuesday.")
        self.assertEqual(answer("Where did I fix the radio?", story, "en"), "At the depot.")
        self.assertEqual(answer("When did my sister fix the radio?", story, "en"), "On Friday.")
        self.assertIn("couldn't tell", answer("What time did I fix the radio?", story, "en"))
        self.assertIsNone(answer("When should I use the future tense?", story, "en"))

    def test_short_temporal_repair_replaces_only_the_disputed_detail(self):
        story = ["Мы купили чемодан в среду.", "Я отвёз посылку на вокзал в субботу.", "Точнее, в пятницу."]
        self.assertEqual(answer("А когда я отвёз посылку?", story, "ru"), "В пятницу.")
        self.assertEqual(answer("Куда я отвёз посылку?", story, "ru"), "На вокзал.")
        self.assertEqual(answer("Когда мы купили чемодан?", story, "ru"), "В среду.")
        self.assertNotEqual(answer("Кто отвёз посылку в субботу?", story, "ru"), "Ты.")
        story += ["Сосед построил сарай в среду.", "Нет, не в пятницу, а в четверг."]
        self.assertEqual(answer("Когда я отвёз посылку?", story, "ru"), "В четверг.")
        self.assertEqual(answer("Когда сосед построил сарай?", story, "ru"), "В среду.")

    def test_deictic_question_does_not_take_a_time_from_an_unrelated_earlier_event(self):
        story = ["I stayed in York for two days.", "My friend waited for a bus."]
        self.assertIn("couldn't tell", answer("How long did that take?", story, "en"))
        self.assertEqual(answer("How long did I stay in York?", story, "en"), "For two days.")
        self.assertIsNone(answer("When I stayed in York, I met the mayor.", story, "en"))

    def test_duration_and_time_of_day(self):
        self.assertEqual(answer("How long did I wait for the ferry?",
                                ["I waited for the ferry for half an hour.", "Actually, for forty minutes."], "en"),
                         "For forty minutes.")
        self.assertEqual(answer("Во сколько началось занятие?", ["Занятие началось в семь часов вечера."], "ru"),
                         "В семь часов вечера.")

    def test_two_durations_belong_to_their_respective_events(self):
        story = ["Съёмки шли три дня, а монтаж фильма занял восемь часов."]
        self.assertEqual(answer("Сколько времени занял монтаж фильма?", story, "ru"), "Восемь часов.")
        english = ["We washed the car for two hours, and the repairs took nine days."]
        self.assertEqual(answer("How long did we wash the car?", english, "en"), "For two hours.")
        ambiguous = ["Мы работали два часа или три часа."]
        self.assertIn("О каком эпизоде", answer("Как долго мы работали?", ambiguous, "ru"))

    def test_relocation_has_distinct_source_and_destination_after_a_correction(self):
        story = ["Я переехал из Перми в Уфу ради учёбы.", "Нет, я переехал не в Уфу, а в Читу."]
        self.assertEqual(answer("В какой город я переехал?", story, "ru"), "В Читу.")
        self.assertEqual(answer("Из какого города я переехал?", story, "ru"), "Из Перми.")
        english = ["I moved from Cork to Bath for work.", "Actually, I moved from York, not from Cork."]
        self.assertEqual(answer("Where did I move from?", english, "en"), "From York.")
        self.assertEqual(answer("Which city did I move to?", english, "en"), "To Bath.")

    def test_elliptical_where_needs_a_single_recent_place(self):
        self.assertEqual(answer("And where was that again?", ["We studied together in Dunedin."], "en"), "In Dunedin.")
        self.assertIn("Which place", answer("Where was that?", ["I studied in Cork while I lived in Bandon."], "en"))
        self.assertIn("couldn't tell", answer("Where was that?", ["We lived in Bern.", "We ate breakfast."], "en"))
    def test_distinguishes_creator_and_printer_and_retains_location(self):
        story = ["Я сделал снимок, а приятель распечатал его.", "Теперь он висит на кухне."]
        self.assertEqual(answer("Кто распечатал снимок?", story, "ru"), "Приятель.")
        self.assertEqual(answer("Где он висит теперь?", story, "ru"), "На кухне.")
        self.assertIn("приятель", answer("Who printed the photo?", story, "en"))

    def test_answer_a_why_question_only_when_reason_relates_to_the_right_actor(self):
        story = ["We moved the clock because the hallway was too narrow.",
                 "My mother moved the cartons because the roof was leaking."]
        self.assertEqual(answer("Why did we move it?", story, "en"), "Because the hallway was too narrow.")
        self.assertNotIn("hallway", answer("Why did my mother move the cartons?", story, "en"))
        self.assertIsNone(answer("Should we move to Argentina?", story, "en"))
        self.assertIsNone(answer("Who wrote King Lear?", story, "en"))

    def test_corrected_fact_supersedes_previous_actor(self):
        for language, story, question, expected in (
            ("en", ["My cousin printed the label.", "Actually, my aunt did."], "Who printed the label?", "Your aunt."),
            ("ru", ["Мой брат распечатал фото.", "Нет, распечатала моя сестра."], "Кто распечатал фото?", "Твоя сестра."),
        ):
            with self.subTest(language=language):
                self.assertEqual(answer(question, story, language), expected)

    def test_two_actors_and_unstated_actor_are_not_guessed(self):
        multiple = ["My dad painted a sign.", "My aunt painted the sign."]
        self.assertIn("Which moment", answer("Who painted the sign?", multiple, "en"))
        self.assertIn("couldn't tell", answer("Who printed the photo?", ["The photo was printed."], "en"))
        self.assertEqual(answer("Who printed the photo?", ["The photo was printed by my uncle."], "en"), "Your uncle.")
        self.assertIn("couldn't tell", answer("Who printed the photo?", ["My mother and my aunt came in. She printed a photo."], "en"))

    def test_result_adjective_does_not_hide_the_object_or_resolve_an_ambiguous_one(self):
        single = ["My father built a stool.", "My sister painted it pale green."]
        self.assertEqual(answer("Who painted the green stool?", single, "en"), "Your sister.")
        compound = ["My aunt made a box and a bowl. My cousin painted it blue."]
        self.assertIn("couldn't tell", answer("Who painted the box?", compound, "en"))
