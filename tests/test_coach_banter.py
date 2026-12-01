import json
import unittest

import coach_style
import ielts_support
import server
from conversation import _memory


class BanterTests(unittest.TestCase):
    def turn(self, page, text, style="edgy"):
        return server.coach_turn(text, page["memory"], page["coachState"], page["language"], coach_style=style)

    def assert_aside(self, original, response, tones):
        self.assertTrue(response["aside"])
        self.assertEqual(response["coachState"], original["coachState"])
        beats = response["voiceBeats"]
        self.assertEqual([part["tone"] for part in beats], tones)
        self.assertEqual(" ".join(part["text"] for part in beats), response["text"])
        self.assertEqual(" ".join(part["voiceText"] for part in beats), response["voiceText"])
        self.assertTrue(all(part["voiceText"].strip() for part in beats))

    def test_single_jab_is_not_a_story_detail(self):
        lesson = server.start_coach("ru", coach_style="edgy")
        reply = self.turn(lesson, "лох")
        self.assert_aside(lesson, reply, ["playful"])
        self.assertNotIn("как так вышло", reply["text"].lower())
        self.assertIsNone(coach_style.banter("Меня назвали лохом.", _memory(None), "ru", "edgy"))

    def test_noisy_russian_jab_never_becomes_a_home_answer(self):
        page = self.turn(server.start_coach("ru"), "Я вырос в Веллингтоне.")
        words = "ти билят джокер знаешь откуда у тебя шрам на лице это я тебе роб ибал"
        replies = []
        for _ in range(3):
            response = self.turn(json.loads(json.dumps(page)), words)
            self.assertEqual(response["tone"], "playful")
            self.assertIn("шрам", response["voiceText"].casefold())
            self.assertNotIn("район", response["text"])
            self.assertEqual(response["coachState"], page["coachState"])
            replies.append(response["text"])
            page = response
        self.assertEqual(len(set(replies)), 3)
        self.assertIn("How did you get that scar?", page["voiceBeats"][-1]["voiceText"])
        again = self.turn(page, "Ну давай ещё!")
        self.assertEqual(again["tone"], "playful")
        self.assertEqual(again["coachState"], page["coachState"])
        review = self.turn(again, "Разбор ответа")
        self.assertIn("Веллингтоне", review["text"])
        self.assertNotIn("джокер", review["text"].lower())

    def test_requested_sopranos_reading_keeps_the_interview_and_marks_the_scene(self):
        for language, request in (("ru", "Сэм, сыграй сцену из «Сопрано»."),
                                  ("ru", "Прочитай цитату из «Клана Сопрано»."),
                                  ("en", "Could you perform the scene from The Sopranos?")):
            with self.subTest(request=request):
                page = server.start_coach(language, coach_style="edgy")
                scene = self.turn(page, request)
                self.assertTrue(scene["aside"])
                self.assertEqual(scene["coachState"], page["coachState"])
                self.assertTrue(scene["text"].startswith("Реплика по мотивам «Сопрано»."))
                self.assertTrue(scene["voiceText"].startswith("«Слышь"))
                self.assertTrue(scene["text"].endswith(scene["voiceText"]))
                self.assertEqual([beat["tone"] for beat in scene["voiceBeats"]], ["angry"])
                self.assertEqual(scene["voiceBeats"][0]["voiceText"], scene["voiceText"])
                self.assertIn("пятьдесят тысяч кусочков", scene["voiceText"])
                answer = "I live in York because my family is there."
                practice = self.turn(scene, answer)
                self.assertFalse(practice.get("aside"))
                self.assertEqual(practice["coachState"]["practice"]["samples"], [answer])
                self.assertNotIn("пятьдесят тысяч", self.turn(page, request, style="standard")["text"])

    def test_film_mentions_and_requests_addressed_to_a_person_do_not_play_a_scene(self):
        page = server.start_coach("ru", coach_style="edgy")
        for text in ("Мне нравится сцена из «Сопрано».", "Он сказал: «Сыграй сцену из Сопрано».",
                     "Не играй сцену из Сопрано.", "Сыграй сцену из Сопрано моему соседу."):
            with self.subTest(text=text):
                self.assertNotIn("пятьдесят тысяч", self.turn(page, text)["text"])

    def test_error_explained_after_joke_and_before_retry(self):
        page = server.start_coach("en", coach_style="edgy")
        response = self.turn(page, "Hey Sam, you sounds like a rusty robot!")
        text = response["text"]
        self.assertEqual(response["coachState"], page["coachState"])
        self.assertEqual(response["tone"], "playful")
        self.assertLess(text.index("blinking"), text.index("you sound like"))
        self.assertLess(text.index("no final s"), text.index("try that line again"))
        self.assertIn("no final s", response["voiceText"])
        correct = self.turn(response, "You sound like a rusty robot!")
        self.assertNotIn("no final s", correct["text"])
        past = self.turn(page, "Sam, you clown! Yesterday I goed to work.")
        self.assertLess(past["text"].index("red nose"), past["text"].index("went"))
        self.assertIn("irregular past", past["voiceText"])
        self.assertNotIn("irregular past", self.turn(page, "Sam, you clown! Yesterday I went to work.")["text"])

    def test_scar_exercise_checks_the_next_attempt_then_resumes_the_same_interview(self):
        for language, prompt in (("ru", "Откуда ты?"), ("en", "Where are you from?")):
            original = server.start_coach(language, coach_style="edgy")
            joke = self.turn(original, "Ну ты Джокер, откуда у тебя этот шрам?")
            for attempt, correction in (("How did you get that scar?", None),
                                        ("How did you got that scar?", "did you get"),
                                        ("How you got that scar?", "How did you get")):
                with self.subTest(language=language, attempt=attempt):
                    reply = self.turn(joke, attempt)
                    self.assert_aside(original, reply, ["playful", "encouraging"])
                    if correction:
                        self.assertIn(correction, reply["voiceBeats"][-1]["voiceText"])
                        self.assertRegex(reply["text"], "ещё раз|again")
                        reply = self.turn(reply, "How did you get that scar?")
                        self.assert_aside(original, reply, ["playful", "encouraging"])
                    self.assertRegex(reply["text"], "правильно|question right")
                    self.assertTrue(reply["text"].endswith(prompt), reply["text"])
                    self.assertNotIn("banter", reply["memory"])
                    self.assertIsNone(coach_style.banter(attempt, original["memory"], language, "edgy"))

    def test_only_a_repeated_personal_insult_gets_a_firm_delivery(self):
        page = server.start_coach("ru", coach_style="edgy")
        first = self.turn(page, "Да ты идиот!")
        repeated = self.turn(first, "Ну ты и дурак!")
        self.assertEqual(first["tone"], "playful")
        self.assertEqual(repeated["tone"], "angry")
        self.assertEqual(repeated["coachState"], page["coachState"])
        self.assertNotRegex(repeated["text"], "идиот|дурак")
        self.assertEqual(self.turn(first, "Ну ты и дурак!", style="standard")["tone"], "neutral")
        self.assertEqual(self.turn(first, "Ты Джокер!")["tone"], "playful")

    def test_russian_retorts_follow_the_heckle_and_rotate_in_the_saved_lesson(self):
        lesson = server.start_coach("ru", coach_style="edgy")
        exchanges = (
            (("Заткнись! Вот тебе мой совет.", "Слушай, умник, твои советы"),
             ("Вот мой совет, заткнись!", "Не лезь с советами"),
             ("Заткнись! Вот тебе мой совет.", "Слышь, умник, какого хрена"),
             ("Вот мой совет, заткнись!", "Мне твой совет нужен, как собаке пятая нога.")),
            (("Ты долбоёб!", "Ты думать пробовал?"),
             ("Да ты тупой!", "Помолчи, и все решат"),
             ("Ты долбоёб!", "Откуда вы такие берётесь, ёпт?"),
             ("Да ты тупой!", "Ты вообще понимаешь, что несёшь?")),
            (("Заткнись и не мешай работать!", "Не мешай работать."),
             ("Заткнись и не мешай работать!", "Не мешай работать, блин.")),
            (("Заткнись!", "Откуда вы такие берётесь?"),
             ("Закрой свой рот!", "Я человек терпеливый"),
             ("Заткнись!", "Опять ты?"),
             ("Закрой свой рот!", "Опять ты со своими тупыми вопросами")),
            (("Заткнись, оперативник!", "Хватит нести хрень, оперативнику и так тошно."),
             ("Заткнись, оперативник!", "Ты бы лучше молчал красиво, чем орал тупо.")),
        )
        for exchange in exchanges:
            page = lesson
            for text, opening in exchange:
                with self.subTest(text=text, opening=opening):
                    page = self.turn(json.loads(json.dumps(page)), text)
                    self.assert_aside(lesson, page, ["angry"])
                    self.assertTrue(page["text"].startswith(opening), page["text"])
                    self.assertEqual(page["text"], page["voiceText"])

    def test_advice_and_quoted_heckles_do_not_trigger_an_angry_retort(self):
        lesson = server.start_coach("ru", coach_style="edgy")
        for text in ("Дай совет, как лучше ответить на IELTS.",
                     "Мой коллега сказал: «Заткнись и не мешай работать!»"):
            with self.subTest(text=text):
                self.assertNotEqual(self.turn(lesson, text)["tone"], "angry")
        self.assertEqual(self.turn(lesson, "Заткнись! Вот тебе мой совет.", style="standard")["tone"], "neutral")

    def test_two_friendly_jabs_stay_playful_and_only_hostility_changes_the_voice(self):
        original = server.start_coach("en", coach_style="edgy")
        first = self.turn(original, "Sam, you sound like a squeaky dishwasher.")
        self.assert_aside(original, first, ["playful"])
        second = self.turn(first, "By the time you answered, I had time to grow a beard.")
        self.assert_aside(original, second, ["playful"])
        restored = json.loads(json.dumps(second))
        sharp = self.turn(restored, "Shut the hell up!")
        self.assert_aside(original, sharp, ["angry"])
        self.assertNotIn("shut the hell up", sharp["voiceText"].casefold())
        again = self.turn(sharp, "Shut the hell up!")
        self.assert_aside(original, again, ["angry"])
        self.assertNotEqual(again["text"], sharp["text"])
        peace = self.turn(again, "My bad, I went too far.")
        self.assert_aside(original, peace, ["encouraging"])
        self.assertNotIn("banter", peace["memory"])
        practice = self.turn(peace, "I grew up in Bristol and rode my bike to school.")
        self.assertFalse(practice.get("aside"))
        self.assertEqual(len(practice["coachState"]["practice"]["samples"]), 1)

    def test_teacher_helps_with_a_sincere_request_after_being_teased(self):
        for language, line, complaint in (
                ("ru", "Ты идиот!", "Я не услышал конец вопроса. Можно немного медленнее?"),
                ("en", "You idiot!", "I didn't catch the ending. Could you speak a little slower?")):
            page = self.turn(server.start_coach(language, coach_style="edgy"), line)
            response = self.turn(page, complaint)
            self.assertNotIn(response["tone"], ("angry", "playful"))
            self.assertEqual(response["playbackRate"], .8)
            self.assertEqual(response["coachState"]["practice"]["samples"], [])
            self.assertNotIn("banter", response["memory"])

        for language, words in (("ru", "Голос тихий, я потерял начало. Повторишь вопрос?"),
                                ("en", "There was noise outside. Could you repeat the question, please?")):
            lesson = server.start_coach(language, coach_style="edgy")
            scene = self.turn(lesson, "Сэм, ты клоун.")
            again = self.turn(scene, words)
            self.assertEqual(again["text"], "Откуда ты?" if language == "ru" else "Where are you from?")
            self.assertEqual(again["coachState"]["practice"]["samples"], [])

    def test_negative_words_in_a_quote_or_a_narrative_are_not_a_personal_attack(self):
        for text in ('My brother told the driver to shut up.', 'My colleagues called me an idiot.',
                     'В фильме герой сказал другому: «Ты бесполезен».', 'Are you saying that I am stupid?',
                     "My friends say you are stupid, but I think you're fine.",
                     "You are a good teacher even when your computer is useless.",
                     'He told you to shut up when you were kids.', "I'm sorry my brother was in hospital."):
            with self.subTest(text=text):
                page = self.turn(server.start_coach("en", coach_style="edgy"), "You idiot!")
                response = self.turn(page, text)
                self.assertFalse(response.get("aside"))
                self.assertNotEqual(response["tone"], "angry")

    def test_ironic_award_and_a_real_award_question_have_different_intents(self):
        original = server.start_coach("ru", coach_style="edgy")
        tease = self.turn(original, "Тебе медаль за самый сонный монолог в рамочку вставить?")
        self.assert_aside(original, tease, ["playful"])
        self.assertIn("медаль", tease["text"].casefold())
        for ordinary in ("Как ты получил свою медаль в школе?", "Что означает слово медаль?"):
            self.assertIsNone(coach_style.banter(ordinary, _memory(None), "ru", "edgy"))

    def test_criticising_sams_decision_does_not_attack_the_learner(self):
        for language, text in (("ru", "Почему ты так глупо поступил?"), ("ru", "Это что за глупость?")):
            page = server.start_coach(language, coach_style="edgy")
            result = self.turn(page, text)
            self.assert_aside(page, result, ["encouraging"])
            self.assertNotIn("Откуда ты", result["text"])

    def test_exam_answer_can_get_the_same_joke_then_feedback_sequence(self):
        page = server.start_coach("en", coach_style="edgy")
        answer = "I waited forty minutes for the bus. I am agree with my sister that we should cycle."
        response = self.turn(page, answer)
        self.assertEqual(response["coachState"]["practice"]["samples"], [answer])
        self.assertEqual(response["tone"], "playful")
        self.assertLess(response["text"].index("timetable"), response["text"].index("I agree"))
        self.assertTrue(response["text"].endswith("Agree is already a verb."))
        self.assertEqual(response["humorGeneration"]["move"], "price")
        self.assertEqual([part["tone"] for part in response["voiceBeats"]], ["playful", "encouraging"])

    def test_genuine_answer_quote_negation_and_dictionary_help_are_not_jabs(self):
        for text in ('I watched the Joker with my family.', 'My classmates called me a clown.',
                     'We were quoting the film. “You are such a clown!”', 'I grew up next to a circus.',
                     "You're not an idiot.", 'You clown around on stage.', 'My father had a scar.',
                     'How do you say «ты клоун» in English?', 'I need to earn more money to pay rent.',
                     'Я хочу стать богатым.', 'Меня дразнили клоуном в школе.'):
            with self.subTest(text=text):
                self.assertIsNone(coach_style.banter(text, _memory(None), "en", "edgy", delivery_hint="animated"))
        page = server.start_coach("ru")
        result = self.turn(page, "Ты клоун!", style="standard")
        self.assertEqual(result["tone"], "neutral")
        self.assertNotIn("цирк", result["text"])
        self.assertEqual(result["coachState"], page["coachState"])

    def test_clip_business_pitch_continues_through_sale_and_price_in_a_saved_chat(self):
        for language, opener, offer, item, office, price, amount in (
                ("ru", "Слушай, а как стать богатым?", "Продам диван!", "диван", "офис", "За 500 тенге.", "500 тенге"),
                ("en", "How could I become a millionaire?", "I'll sell the sofa.", "sofa", "headquarters", "For fifty dollars.", "fifty dollars")):
            with self.subTest(language=language):
                page = server.start_coach(language, coach_style="edgy")
                setup = self.turn(page, opener)
                self.assert_aside(page, setup, ["neutral", "playful", "angry"])
                self.assertIn(item, setup["voiceBeats"][1]["voiceText"].casefold())
                sale = self.turn(setup, offer)
                self.assert_aside(page, sale, ["playful"])
                self.assertIn(office, sale["voiceText"].casefold())
                self.assertIn(item, sale["voiceText"].casefold())
                saved = json.loads(json.dumps(sale))
                priced = self.turn(saved, price)
                self.assert_aside(page, priced, ["playful"])
                self.assertIn(amount, priced["text"])
                self.assertEqual(saved["memory"]["banter"], {"scene": "wealth", "image": item, "beat": 2})
                self.assertEqual(priced["memory"]["banter"]["image"], item)
                self.assertRegex(priced["voiceText"], "по-английски|sales pitch")
                pitch = "It's a comfortable sofa with enough space for my whole family and it folds into a bed."
                practice = self.turn(priced, pitch)
                self.assertFalse(practice.get("aside"))
                self.assertNotIn("banter", practice["memory"])
                self.assertIn("sofa", practice["text"].casefold())
                self.assertEqual(practice["coachState"]["practice"]["samples"], [pitch])

    def test_unscripted_product_names_are_recalled_at_the_quoted_price(self):
        for language, opener, products, price, amount in (
                ("ru", "Как стать богатым?", ("домашнюю выпечку", "керамическими кружками", "льняные полотенца"),
                 "За 500 тенге.", "500 тенге"),
                ("en", "How do I get rich?", ("handmade bracelets", "wool scarves", "homemade biscuits"),
                 "For fifty dollars.", "fifty dollars")):
            page = server.start_coach(language, coach_style="edgy")
            shop = self.turn(page, opener)
            for product in products:
                with self.subTest(product=product):
                    self.assertIsNone(coach_style.banter(product, _memory(None), language, "edgy"))
                    offer = self.turn(shop, product)
                    self.assert_aside(page, offer, ["playful"])
                    self.assertIn(product, offer["voiceText"])
                    priced = self.turn(json.loads(json.dumps(offer)), price)
                    self.assert_aside(page, priced, ["playful"])
                    self.assertIn(product, priced["voiceText"])
                    self.assertIn(amount, priced["voiceText"])

    def test_shop_does_not_reinterpret_interview_answers_controls_or_prices_as_merchandise(self):
        for language, opener, personal, steering, price in (
                ("ru", "Как стать богатым?", ("из Алматы", "с друзьями", "родной город", "не знаю", "следующий вопрос"),
                 "Что дальше?", "За 500 тенге."),
                ("en", "How do I get rich?", ("at school", "my family", "reading books", "read books", "I don't know", "next question"),
                 "What's next?", "For fifty dollars.")):
            page = server.start_coach(language, coach_style="edgy")
            shop = self.turn(page, opener)
            for text in personal:
                with self.subTest(text=text):
                    self.assertNotIn("banter", self.turn(shop, text)["memory"])
            for text in (steering, price):
                with self.subTest(text=text):
                    response = self.turn(shop, text)
                    self.assert_aside(page, response, ["playful"])
                    self.assertEqual(response["memory"]["banter"]["image"], "")

    def test_serious_request_ends_the_joke_and_the_english_answer_is_scored(self):
        page = server.start_coach("ru", coach_style="edgy")
        scene = self.turn(page, "Как стать богатым?")
        serious = self.turn(scene, "Без шуток")
        self.assert_aside(page, serious, ["encouraging"])
        self.assertIn("saving up for", serious["text"])
        self.assertNotIn("banter", serious["memory"])
        answer = "I'm saving up for a trip to London because I love the theatre."
        practice = self.turn(serious, answer)
        self.assertFalse(practice.get("aside"))
        self.assertEqual(practice["coachState"]["practice"]["samples"], [answer])

    def test_answer_to_the_pending_home_question_can_end_an_aside_directly(self):
        for language, opener, answer, city in (
                ("ru", "Как стать богатым?", "Я вырос в Алматы.", "Алматы"),
                ("en", "How can I get rich?", "I live in Bristol because my family lives there.", "Bristol")):
            with self.subTest(language=language):
                page = server.start_coach(language, coach_style="edgy")
                scene = self.turn(page, opener)
                self.assertTrue(scene["aside"])
                practice = self.turn(scene, answer)
                self.assertFalse(practice.get("aside"))
                self.assertNotIn("banter", practice["memory"])
                self.assertIn(city, practice["text"])
                self.assertEqual(practice["coachState"]["practice"]["samples"], [answer])

    def test_invalid_saved_scene_does_not_enter_the_dialogue(self):
        page = server.start_coach("en", coach_style="edgy")
        valid = {"scene": "wealth", "beat": 2, "image": "sofa"}
        for scene in (None, [], {}, {**valid, "scene": "missing"}, {**valid, "beat": True}, {**valid, "beat": 4},
                      {**valid, "image": "x" * 71}, {**valid, "image": "line\nbreak"}, {**valid, "unexpected": 1}):
            with self.subTest(scene=scene), self.assertRaises(ValueError):
                self.turn({**page, "memory": {**page["memory"], "banter": scene}}, "How much?")

    def test_tone_by_itself_does_not_trigger_banter_or_a_pronunciation_verdict(self):
        wording = "Sam, you're such a clown!"
        calm = coach_style.banter(wording, _memory(None), "en", "edgy")
        lively = coach_style.banter(wording, _memory(None), "en", "edgy", delivery_hint="animated")
        self.assertNotEqual(calm[0], lively[0])
        self.assertIsNone(coach_style.banter("I work with a client.", _memory(None), "en", "edgy", delivery_hint="animated"))
        for text in ('She said “I am agree” and we laughed.', "I am agree, sorry, I mean I agree.",
                     "I meet a client in the afternoon.", "The number of people is growing."):
            self.assertEqual(ielts_support.grammar_note(text, "en"), "")

    def test_object_comparison_uses_the_learners_image_and_generalises_to_new_nouns(self):
        for language, tease, image in (("en", "Sam, you sound like a broken toaster!", "broken toaster"),
                                       ("en", "You joke like an out-of-tune kazoo!", "out-of-tune kazoo"),
                                       ("ru", "Сэм, ты шутишь как старый чайник!", "старый чайник")):
            page = server.start_coach(language, coach_style="edgy")
            first = self.turn(page, tease)
            second = self.turn(first, tease)
            for reply in (first, second):
                self.assertIn(image, reply["text"])
                self.assertEqual(reply["tone"], "playful")
                self.assertEqual(reply["coachState"], page["coachState"])
            self.assertNotEqual(first["text"], second["text"])
            self.assertEqual(self.turn(first, "Давай ещё" if language == "ru" else "Keep going")["tone"], "playful")
        for words in ("You sound like my father.", "You sound like an old teacher.", "You sound like a broken heart.",
                      "You sound like a broken toaster when I tell you about my father's illness.",
                      "Ты говоришь как мой отец.", "Ты говоришь как старый доктор.", "My cousin owns a broken toaster."):
            self.assertIsNone(coach_style.banter(words, _memory(None), "en", "edgy"))


if __name__ == "__main__":
    unittest.main()
