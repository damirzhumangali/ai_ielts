import json
import os
from contextlib import closing
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import learned_dialogue as memory


class LearnedDialogueTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "chat data #1"
        env = patch.dict(os.environ, CHAT_DATA_DIR=str(self.path))
        env.start()
        self.addCleanup(env.stop)

    def test_read_and_invalid_input_do_not_create_any_files(self):
        self.assertIsNone(memory.lookup("What's the library called?"))
        self.assertEqual(memory.recent_questions(), [])
        for q, a in (("?!", "ok"), ("How are you?", ""), ("What?", "yes\nno"), ("a" * 401, "ok")):
            with self.subTest(q=q), self.assertRaises(ValueError):
                memory.teach(q, a)
        self.assertFalse(self.path.exists())

    def test_explicit_correction_survives_another_process(self):
        q = "When does the Riverside library close?"
        alternative = "Could you tell me when the Riverside library closes?"
        self.assertFalse(memory.teach(q, "At six.")["updated"])
        self.assertEqual(memory.lookup(alternative), {"question": q, "answer": "At six.", "match": "paraphrase"})
        self.assertTrue(memory.teach(alternative, "At seven.")["updated"])
        self.assertEqual(memory.recent_questions(), [alternative])
        program = "import json,sys,learned_dialogue; print(json.dumps(learned_dialogue.lookup(sys.argv[1])))"
        result = subprocess.run([sys.executable, "-c", program, q], cwd=Path(memory.__file__).parent,
                                capture_output=True, text=True, check=True)
        self.assertEqual(json.loads(result.stdout)["answer"], "At seven.")
        self.assertEqual(memory.lookup(alternative.upper().replace("?", "!"))["match"], "exact")

    def test_names_roles_negation_and_numbers_do_not_collide(self):
        groups = (
            ("Can Sam help Sue?", ["Can Sue help Sam?", "Can't Sam help Sue?", "Can Sam help Sara?"]),
            ("What time does the library open?", ["What time does the library close?", "When does the library open?",
                                                  "What time does the library open on Sundays?"]),
            ("What's the capital of Estonia?", ["What's the capital of Latvia?", "What is the population of Estonia?"]),
            ("Is 9 greater than 8?", ["Is 8 greater than 9?", "Is 9 less than 8?"]),
            ("What does can't mean?", ["What does can mean?"]),
            ("Where are you from?", ["Where do you live?", "Where is your sister from?"]),
            ("What is 3 + 2?", ["What is 3 - 2?", "What is 3 × 2?"]),
        )
        for question, others in groups:
            memory.teach(question, "Sample answer.")
            for other in others:
                with self.subTest(other=other):
                    self.assertIsNone(memory.lookup(other))

    def test_teaches_previously_unknown_topics_with_local_synonymous_frames(self):
        examples = (
            ("What's your favourite colour?", "Which color do you like best?"),
            ("What does kindred spirit mean?", "Could you tell me the meaning of kindred spirit?"),
            ("How do I get to Market Square?", "Can you tell me how to get to Market Square?"),
            ("Where's the bakery?", "Could you tell me where the bakery is?"),
        )
        for question, alternative in examples:
            memory.teach(question, question)
            self.assertEqual(memory.lookup(alternative)["answer"], question)
        self.assertEqual(memory.recent_questions(2), [examples[-1][0], examples[-2][0]])

    def test_concurrent_teaching_preserves_other_examples(self):
        questions = [f"Who is on shift {i}?" for i in range(16)]
        with ThreadPoolExecutor(max_workers=5) as workers:
            list(workers.map(lambda q: memory.teach(q, q), questions))
        self.assertEqual(set(memory.recent_questions()), set(questions))
        for question in questions:
            self.assertEqual(memory.lookup(question)["answer"], question)

    def test_preexisting_question_supports_new_spoken_wrappers_before_and_after_save(self):
        self.path.mkdir()
        original = "I was wondering where the Riverside library is?"
        with closing(sqlite3.connect(self.path / "examples.sqlite3")) as db, db:
            db.execute("""CREATE TABLE examples (revision INTEGER PRIMARY KEY AUTOINCREMENT,
                       signature TEXT NOT NULL UNIQUE, question TEXT NOT NULL, answer TEXT NOT NULL)""")
            db.execute("INSERT INTO examples(signature,question,answer) VALUES (?,?,?)",
                       (memory._signature(memory._exact(original)), original, "By the bridge."))
        direct = "Where is the Riverside library?"
        self.assertEqual(memory.lookup(direct)["answer"], "By the bridge.")
        self.assertTrue(memory.teach("Could you remind me where the Riverside library is?", "Near the park.")["updated"])
        self.assertEqual(memory.lookup(original)["answer"], "Near the park.")
        self.assertIsNone(memory.lookup("Where is the Eastside library?"))


if __name__ == "__main__":
    unittest.main()
