import unittest
import json
from itertools import combinations

import dialog


class IntroFeedbackTests(unittest.TestCase):
    def test_phrases_are_distinct_across_training_and_evaluation(self):
        corpus = json.loads(dialog.DATA.read_text(encoding="utf-8"))
        for first, second in combinations(("train", "validation", "dev", "test"), 2):
            with self.subTest(first=first, second=second):
                left = {dialog._normalized(text) for text, _ in dialog._rows(corpus[first])}
                right = {dialog._normalized(text) for text, _ in dialog._rows(corpus[second])}
                self.assertFalse(left & right)

    def test_recognizes_information_given_in_answer_to_another_question(self):
        for state, phrase, concept, cue in [
            ("city", "My name is Alex.", "имя", "from"),
            ("name", "I’m from Madrid.", "откуда", "name"),
            ("question", "I live in Bergen.", "откуда", "?"),
        ]:
            with self.subTest(phrase=phrase, state=state):
                reply = dialog.turn(state, phrase)
                self.assertEqual((reply["action"], reply["state"]), ("wrong_step", state))
                self.assertIn(concept, reply["understood"])
                self.assertIn(cue, reply["hint"])
                self.assertEqual(reply["text"], dialog.QUESTIONS[state])

    def test_clarifies_uncertain_answers_without_claiming_to_understand_them(self):
        for phrase in ["My friend lives in Rome.", "She was raised in Vienna.",
                       "I don’t live in Oslo.", "I was raised in a musical household.",
                       "I come from a big family.", "My family is from Sicily.",
                       "I come from a tradition of woodworking.",
                       "I grew up raising cattle.", "I live with my cousins.",
                       "I come from the finance department.", "I was born in a clinic.",
                       "Was I born in Dundee?", "Where does your sister live?",
                       "I’m sleepy.", "Hi."]:
            with self.subTest(phrase=phrase):
                reply = dialog.turn("city", phrase)
                self.assertEqual((reply["action"], reply["state"]), ("clarify", "city"))
                self.assertNotIn("understood", reply)

    def test_combines_only_two_affirmative_personal_details(self):
        examples = [
            ("My name is Rosa and I live in Lyon.", "question"),
            ("I was born in Dakar. My name is Jin.", "question"),
            ("My name is Ada and my brother grew up in Cork.", "city"),
            ("I'm called Yana, but I'm not from Italy.", "city"),
            ("I'm called Mila and I come from a family of actors.", "city"),
        ]
        for phrase, following in examples:
            with self.subTest(phrase=phrase):
                reply = dialog.turn("name", phrase)
                self.assertEqual((reply["action"], reply["state"]), ("advance", following))
                self.assertIn(reply["text"], dialog.spoken_lines("intro"))

    def test_short_answers_interruptions_and_successful_retries(self):
        for state, phrase, action, following in [
            ("name", "Imani", "advance", "city"),
            ("city", "Cape Town", "advance", "question"),
            ("city", "I grew up in a town with my family.", "advance", "question"),
            ("city", "I'm from a quiet village.", "advance", "question"),
            ("city", "I grew up riding bikes near Hull.", "advance", "question"),
            ("city", "I live with friends in Rabat.", "advance", "question"),
            ("city", "I was born in a clinic in Turku.", "advance", "question"),
            ("city", "I from Madrid.", "repair", "city"),
            ("name", "Could you repeat that?", "repeat", "name"),
            ("city", "I'm from Rabat, and you?", "advance", "question"),
            ("question", "I'm from Riga. And you?", "answer", "done"),
            ("question", "Where are you from?", "answer", "done"),
            ("question", "And yourself?", "answer", "done"),
            ("city", "Goodbye!", "done", "done"),
        ]:
            with self.subTest(phrase=phrase):
                reply = dialog.turn(state, phrase)
                self.assertEqual((reply["action"], reply["state"]), (action, following))
                self.assertIn(reply["text"], dialog.spoken_lines("intro"))
