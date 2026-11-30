import unittest
from unittest.mock import patch

import server
import story_reader_route


class StoryReaderRouteTests(unittest.TestCase):
    def start(self, language):
        return server.start_coach(language, coach_style="edgy")

    def turn(self, text, previous):
        return server.coach_turn(text, previous["memory"], previous["coachState"], previous["language"],
                                 coach_style="edgy", auto_language=True, web_selection="browser")

    def test_reader_answer_reaches_the_coach_in_both_languages(self):
        cases = [
            ("en", "My violin case fell down the stairs and the bridge snapped inside it.",
             "What broke inside my violin case?", "the bridge", "The bridge."),
            ("ru", "Я складывал марки в альбом. Между страницами лежала открытка.",
             "Что лежало между страницами альбома?", "открытка", "Открытка."),
        ]
        for language, account, question, quote, line in cases:
            left = account.index(quote)
            prediction = dict(text=line, answerable=True, score=1., threshold=0.,
                              turn=0, start=left, end=left + len(quote), quote=quote)
            for together in (True, False):
                with self.subTest(language=language, together=together), patch(
                        "story_reader.predict", return_value=prediction) as model:
                    start = self.start(language)
                    if together:
                        reply = self.turn(f"{account} {question}", start)
                    else:
                        first = self.turn(account, start)
                        reply = self.turn(question, first)
                        self.assertEqual(reply["coachState"], first["coachState"])
                    model.assert_called_once_with(question, [account])
                    self.assertEqual(reply["text"], line)
                    self.assertTrue(reply["aside"])
                    self.assertEqual(reply["storyReader"]["quote"], quote)
                    self.assertNotIn("text", reply["storyReader"])
                    self.assertEqual(reply["coachState"]["practice"]["samples"], [account])

    def test_direct_fact_uses_existing_grounding_without_reader_credit(self):
        with patch("story_reader.predict") as model:
            previous = self.turn("My friend planted roses in our yard.", self.start("en"))
            reply = self.turn("Who planted the roses?", previous)
            self.assertEqual(reply["text"], "Your friend.")
            self.assertNotIn("storyReader", reply)
            model.assert_not_called()

    def test_prepositional_and_elliptical_followups_with_or_without_question_mark(self):
        cases = [
            ("В пятницу меня подвезли на самокате.", "На чём я приехала в пятницу"),
            ("Мы созвонились и решили встретиться в четверг.", "На какой день в итоге договорились"),
        ]
        for account, question in cases:
            previous = self.turn(account, self.start("ru"))
            for suffix in ("", "?"):
                with self.subTest(question=question, suffix=suffix), patch("story_reader.predict", return_value={
                    "text": "Прошло через модель.", "answerable": True, "score": 1., "threshold": 0.,
                }) as model:
                    response = self.turn(question + suffix, previous)
                    model.assert_called_once_with(question + suffix, [account])
                    self.assertIn("storyReader", response)

    def test_reader_can_answer_when_the_event_rules_lack_the_detail(self):
        account = "The photo was printed. Eva was the person who did it."
        question = "Who printed the photo?"
        start = account.index("Eva")
        with patch("story_reader.predict", return_value={
            "text": "Eva.", "answerable": True, "score": 1., "threshold": 0.,
            "turn": 0, "start": start, "end": start + 3, "quote": "Eva",
        }) as model:
            previous = self.turn(account, self.start("en"))
            reply = self.turn(question, previous)
            model.assert_called_once_with(question, [account])
            self.assertEqual(reply["text"], "Eva.")
            self.assertEqual(reply["storyReader"]["quote"], "Eva")

    def test_missing_weights_and_learned_abstention_have_distinct_attribution(self):
        account = "The photo was printed."
        question = "Who printed the photo?"
        with patch("story_reader.predict", return_value={
            "text": "I couldn't find that detail in your story.", "answerable": False,
            "score": -2., "threshold": 0.,
        }) as model:
            previous = self.turn(account, self.start("en"))
            reply = self.turn(question, previous)
            model.assert_called_once_with(question, [account])
            self.assertFalse(reply["storyReader"]["answerable"])
            self.assertNotIn("quote", reply["storyReader"])
            self.assertIn("your story", reply["text"])
        with patch("story_reader.predict", return_value=None):
            reply = self.turn(question, previous)
            self.assertNotIn("storyReader", reply)
            self.assertIn("couldn't tell", reply["text"])

    def test_an_abstention_names_the_missing_fact_in_the_questions_language(self):
        with patch("story_reader.predict", return_value={
            "text": "Нет деталей.", "answerable": False, "score": -2., "threshold": 0.,
        }):
            previous = self.turn("Я принёс на репетицию старый метроном.", self.start("ru"))
            reply = self.turn("Какого цвета был метроном?", previous)
            self.assertIn("цвет", reply["text"])
            self.assertFalse(reply["storyReader"]["answerable"])
            self.assertTrue(reply["aside"])

    def test_instructions_world_facts_and_reported_questions_stay_out_of_reader(self):
        history = ["I recounted the story about a broken compass during my IELTS lesson."]
        for question in ("How do I pronounce compass?", "Who invented the compass?",
                         "Who wrote King Lear?", "What did I say about my compass?",
                         "What do you think of it?", "Я спросила: «Где мой компас?»"):
            with self.subTest(question=question):
                self.assertFalse(story_reader_route.relates(question, history, "en"))
        with patch("story_reader.predict") as model:
            previous = self.turn(history[0], self.start("en"))
            for question in ("What did I say about the compass?", "Who wrote King Lear?",
                             "What is the difference between borrow and lend?"):
                with self.subTest(question=question):
                    reply = self.turn(question, previous)
                    self.assertNotIn("storyReader", reply)
            self.assertIn("webLookup", self.turn("Look up the compass.", previous))
            model.assert_not_called()


if __name__ == "__main__":
    unittest.main()
