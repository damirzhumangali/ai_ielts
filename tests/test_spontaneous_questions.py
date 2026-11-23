"""Text-level acceptance probes, kept out of training and speech templates."""
import unittest

import conversation


class SpontaneousQuestions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        memory = None
        for text in ("My name is Nina.", "I live in Leeds.", "I'm from Oslo.",
                     "I enjoy painting.", "I work as a designer.", "My rabbit is called Fern."):
            memory = conversation.turn(text, memory)["memory"]
        cls.memory = memory

    def test_paraphrases_without_question_marks(self):
        cases = (
            ("I'm curious what you do in your spare time", "interests"),
            ("Got any tips for picking up new words", "sentence"),
            ("Any advice for feeling more confident speaking English", "out loud"),
            ("Remind me which town I live in", "Leeds"),
            ("Do you happen to remember where I grew up", "Oslo"),
            ("I was wondering what my first name was", "Nina"),
            ("Which hobby did I mention earlier", "painting"),
            ("Could you remind me what I do for work", "designer"),
            ("Any chance you remember what I called my rabbit", "Fern"),
            ("Do you know what the word commute means", "travel regularly"),
            ("I was wondering what the capital of Canada is", "Ottawa"),
            ("What's another way of saying affordable", "priced low"),
            ("Hey Sam, what's twelve times three", "36"),
            ("Would you mind telling me what people call you", "Sam"),
        )
        for question, expected in cases:
            with self.subTest(question=question):
                reply = conversation.turn(question, self.memory)
                self.assertTrue(reply["understood"])
                self.assertIn(expected.casefold(), reply["text"].casefold())

    def test_preserves_person_and_topic(self):
        for question in ("Any idea what city my neighbour lives in", "What's my sister's hobby?",
                         "Can you tell me how much my house costs?", "Do you know where my old boss grew up?"):
            with self.subTest(question=question):
                self.assertFalse(conversation.turn(question, self.memory)["understood"])
        first = conversation.turn("I live in Brighton.")
        partner = conversation.turn("And how about you?", first["memory"])
        self.assertIn("computer", partner["text"])
        self.assertIn("Brighton", conversation.turn("What about me?", partner["memory"])["text"])

    def test_glossary_and_learning_goal_followups(self):
        reply = conversation.turn("Any tips for building my vocabulary?")
        definition = conversation.turn("An umbrella", reply["memory"])
        self.assertIn("canopy", definition["text"])
        self.assertEqual(definition["source"], "knowledge")
        self.assertIn("umbrella", conversation.turn("Do you know what an umbrella is?")["text"].lower())
        goal = conversation.turn("I study English because I want to travel.")
        self.assertEqual(goal["memory"]["awaiting"], "travel_destination")
        self.assertNotIn("work", goal["memory"]["facts"])
        self.assertIn("Sam", conversation.turn("May I ask your name?", self.memory)["text"])

    def test_can_start_a_topic_and_answer_in_an_original_sentence(self):
        first = conversation.turn("Could we chat about music?")
        self.assertIn("listen to", first["text"])
        reply = conversation.turn("Mostly jazz on the bus home.", first["memory"])
        self.assertEqual(reply["memory"]["awaiting"], "discuss_reason")
        recall = conversation.turn("Remind me what I said about music", reply["memory"])
        self.assertIn("Mostly jazz on the bus home", recall["text"])
        self.assertNotIn("jazz", conversation.turn("What did I say about books?", reply["memory"])["text"])

    def test_dictated_short_answer_preserves_its_role(self):
        prompt = conversation.turn("Remind me which city I live in")
        answer = conversation.turn("san francisco", prompt["memory"])
        self.assertEqual(answer["memory"]["facts"]["home"], "San Francisco")
        self.assertNotIn("home", conversation.turn("Not sure", prompt["memory"])["memory"]["facts"])
        self.assertIn("The Hague", conversation.turn("The Hague", prompt["memory"])["text"])
