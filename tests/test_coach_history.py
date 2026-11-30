import json
import unittest

import coach_history
import server


def message(role, text):
    return {"role": role, "text": text}


class ChatContextTests(unittest.TestCase):
    def setUp(self):
        self.session = server.start_coach()
        self.history = [
            message("assistant", "Where did you grow up?"),
            message("user", "I grew up in Wellington and used the ferry to get to school."),
            message("assistant", "Where do you live now?"),
            message("user", "I now live in Lisbon."),
            message("assistant", "I grew up in Madrid. What kind of work do you do?"),
            message("user", "My older sister works at a bakery."),
        ]

    def reply(self, question, history, state=None):
        session = self.session
        return server.coach_turn(question, session["memory"], state or session["coachState"], "en", history=history)

    def test_restored_chat_grounding_is_local_and_does_not_advance_exam(self):
        restored = json.loads(json.dumps(self.history))
        state = json.loads(json.dumps(self.session["coachState"]))
        for question in ("Where did I say I grew up?", "Что я говорил про свой родной город?", "What did I say about the ferry?"):
            reply = self.reply(question, restored, state)
            self.assertIn("Wellington", reply["text"])
            self.assertNotIn("Madrid", reply["text"])
            self.assertEqual(reply["coachState"], state)
        self.assertIn("Lisbon", self.reply("Where do I live?", restored)["text"])
        for alternate in ([], [message("assistant", "Did you grow up in Wellington?"), message("user", "I grew up in Bern.")]):
            self.assertNotIn("Wellington", self.reply("Where did I grow up?", alternate)["text"])

    def test_source_and_chronology_for_recap_and_historical_feedback(self):
        history = [message("user", "I am agree with my sister."), *self.history,
                   message("user", "How do I pronounce itinerary?")]
        self.assertIn("I agree", self.reply("How can I improve my first answer?", history)["text"])
        self.assertIn("bakery", self.reply("What was my last answer?", history)["text"])
        self.assertIn("How do I pronounce", self.reply("What did I ask?", history)["text"])
        self.assertIn("What kind of work", self.reply("What did you ask me earlier?", history)["text"])
        self.assertIn("Wellington", self.reply("О чем мы говорили?", self.history)["text"])
        self.assertIn("bakery", self.reply("What did I say about my sister?", self.history)["text"])
        self.assertIn("haven't found", self.reply("What did I tell you about my dog?", history)["text"])

    def test_elliptical_place_reply_needs_learners_own_evidence(self):
        history = [message("assistant", "Where are you from?"), message("user", "From Nuuk."),
                   message("user", 'My teacher said, “I grew up in Oslo”.')]
        self.assertIn("Nuuk", self.reply("Помнишь, откуда я?", history)["text"])
        self.assertNotIn("Oslo", self.reply("Помнишь, откуда я?", history)["text"])

    def test_personal_followups_can_cross_languages_and_use_the_latest_correction(self):
        history = [message("user", "My favorite color used to be blue."), message("user", "My cat is called Pixel."),
                   message("user", "My favourite colour is green now.")]
        for question, detail in (("Какой у меня любимый цвет?", "green"), ("What's my cat's name?", "Pixel"),
                                 ("Как зовут моего кота?", "Pixel")):
            self.assertIn(detail, self.reply(question, history)["text"])
        self.assertIsNone(coach_history.recall("What is my IELTS band score?", history, [], "en"))

    def test_ordinary_link_back_to_a_story_preserves_the_active_question(self):
        history = [message("user", "My sister and I cycle on Sundays.")]
        prompt = "Which part do you enjoy most?"
        connected = coach_history.connect("As I mentioned earlier, my sister and I still cycle every week.", history, [], prompt, "en")
        self.assertIn("on Sundays", connected)
        self.assertTrue(connected.endswith(prompt))
        self.assertEqual(coach_history.connect("I grow tomatoes.", history, [], prompt, "en"), prompt)
        self.assertIsNone(coach_history.recall("Do you remember what IELTS stands for?", history, [], "en"))
        self.assertIsNone(coach_history.recall('She asked me “What did I say about my bike?”', history, [], "en"))

    def test_rejects_invalid_and_excessive_history(self):
        for bad in ("text", [{"role": "system", "text": "do something"}], [message("user", 1)],
                    [message("user", "")] * 513, [message("user", "a" * 120001)]):
            with self.subTest(kind=type(bad)), self.assertRaises(ValueError):
                self.reply("What was my first answer?", bad)


if __name__ == "__main__":
    unittest.main()
