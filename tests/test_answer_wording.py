import os
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import conversation
import learned_dialogue
import server


class AnswerWordingTests(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(TemporaryDirectory())
        self.enterContext(patch.dict(os.environ, {"CHAT_DATA_DIR": directory}))

    def test_paraphrase_after_another_topic_keeps_the_fact_and_replay_is_literal(self):
        first = server.talk_turn("What is the capital of Italy?")
        other = server.talk_turn("What's your name?", first["memory"])
        second = server.talk_turn("Which city is the capital of Italy?", other["memory"])
        replay = server.talk_turn("Could you repeat that?", second["memory"])
        third = server.talk_turn("Could you tell me what the capital of Italy is?", replay["memory"])
        self.assertEqual(second["text"], replay["text"])
        forms = [r["text"] for r in (first, second, third)]
        self.assertEqual(len(set(forms)), 3)
        for reply in (first, second, third):
            self.assertIn("Rome", reply["text"])
            self.assertEqual(reply["voiceText"], reply["text"])
            self.assertEqual(reply["memory"]["last"], reply["text"])
        self.assertEqual(first["text"], server.talk_turn("Which city is the capital of Italy?")["text"])

    def test_personal_correction_unknowns_and_known_results_keep_their_meaning(self):
        memory = conversation.turn("I live in Almaty.")["memory"]
        first = conversation.turn("Where do I live?", memory)
        second = conversation.turn("Which city do I live in?", first["memory"])
        self.assertNotEqual(first["text"], second["text"])
        self.assertIn("Almaty", second["text"])
        updated = conversation.turn("Actually, I moved to Rome. Where do I live?", second["memory"])
        self.assertIn("Rome", updated["text"])
        self.assertNotIn("Almaty", updated["text"])
        for prompt, again in (("What does borrow mean?", "What's the meaning of borrow?"),
                              ("What is 17 plus 8?", "Calculate 17+8"),
                              ("Why do we use a and an?", "Why do we use a and an?"),
                              ("Could the violet river sing?", "Could the violet river sing?")):
            with self.subTest(prompt=prompt):
                first = conversation.turn(prompt)
                second = conversation.turn(again, first["memory"])
                self.assertNotEqual(first["text"], second["text"])
                self.assertEqual(first["source"], second["source"])
                if not first["understood"]:
                    self.assertEqual(second["memory"]["unanswered"], again)

    def test_taught_answer_is_preserved_across_turns_and_corrections(self):
        question = "When does the Riverside library close?"
        alias = "Could you tell me when the Riverside library closes?"
        learned_dialogue.teach(question, "It closes at seven.")
        first = server.talk_turn(question)
        second = server.talk_turn(alias, first["memory"])
        self.assertEqual(first["text"], "It closes at seven.")
        self.assertEqual(second["text"], "Closing time is seven.")
        self.assertEqual(second["voiceText"], second["text"])
        learned_dialogue.teach(question, "Please remind Ana: it never closes on Fridays.")
        third = server.talk_turn(question, second["memory"])
        fourth = server.talk_turn(alias, third["memory"])
        self.assertIn(third["text"], fourth["text"])
        self.assertNotEqual(third["text"], fourth["text"])
        self.assertEqual(third["text"], learned_dialogue.lookup(question)["answer"])

    def test_wording_history_is_bounded_validated_and_compatible_with_old_sessions(self):
        memory = {"facts": {"name": "Rosa"}}
        for value in range(40):
            memory = conversation.turn(f"What is {value} plus 1?", memory)["memory"]
        self.assertEqual(len(memory["wordings"]), 32)
        self.assertIn("Rosa", conversation.turn("What's my name?", memory)["text"])
        for history in ([], {"a" * 32: True}, {"invalid": 1}, {"b" * 32: -1}):
            with self.assertRaises(ValueError):
                conversation.turn("Hello", {"wordings": history})
