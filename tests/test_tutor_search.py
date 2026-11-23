"""Grammar lookup should cite the reviewed rule or explicitly abstain."""
import json
import unittest

import tutor_search


class TutorSearchTests(unittest.TestCase):
    def test_bilingual_questions_and_correction_links(self):
        cases = {
            "Когда нужен an?": "a-an",
            "Почему в My name is Alex нужно is?": "introduce-name",
            "Что значит go или went?": "past-go",
            "Did she went to school?": "past-go",
            "Как спросить, где он живёт?": "do-does",
            "Можно ли 'can to dance'?": "can-verb",
            "Когда писать works?": "present-third-person",
            "Why do we say an instead of a?": "a-an",
            "Нужна ли s в she likes coffee?": "present-third-person",
            "Is it 'on Wednesday' or 'in Wednesday'?": "time-prepositions",
            "Когда говорим I’m from?": "from-live",
        }
        cards = {c["id"]:c for c in json.loads(tutor_search.CARDS.read_text(encoding="utf-8"))}
        for query, expected in cases.items():
            with self.subTest(query=query):
                reply = tutor_search.lookup(query)
                self.assertTrue(reply["found"])
                self.assertEqual(reply["source"], {"id":expected, "title":cards[expected]["title"]})
                self.assertEqual(reply["answer"], cards[expected]["rule"])
                self.assertEqual(reply["examples"], cards[expected]["examples"])

    def test_abstains_on_unknown_or_ambiguous_questions(self):
        for query in ("", "Кварки и нейтроны", "what is grammar", "are", "глагол",
                      "Почему нужен определённый артикль the?",
                      "What is the weather on Wednesday?", "Should I say at or in the airport?",
                      "Do I say I've been or I was?", "Что такое Present Perfect?"):
            with self.subTest(query=query):
                reply = tutor_search.lookup(query)
                self.assertFalse(reply["found"])
                self.assertIsNone(reply["source"])
                self.assertEqual(reply["examples"], [])
                self.assertEqual(reply["contrast"], "")


if __name__ == "__main__":
    unittest.main()
