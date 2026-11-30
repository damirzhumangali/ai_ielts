import unittest

import server


def submit(page, text, *, spoken=False):
    return server.coach_turn(text, page["memory"], page["coachState"], page["language"],
                             coach_style=page["coachStyle"], auto_language=True,
                             spoken_answer=spoken, web_selection="browser")


class DirectQuestionTests(unittest.TestCase):
    def test_answer_question_and_remember_only_the_account(self):
        for style in ("standard", "edgy"):
            with self.subTest(style=style):
                page = server.start_coach("en", coach_style=style)
                account = "My aunt fixed the telescope in the shed."
                reply = submit(page, account + " Who fixed the telescope?")
                self.assertEqual(reply["text"], "Your aunt.")
                self.assertEqual(reply["coachState"]["practice"]["samples"], [account])
                self.assertEqual(submit(reply, "Where did she fix the telescope?")["text"], "In the shed.")

    def test_unpunctuated_spoken_text_and_a_question_inside_a_story(self):
        page = server.start_coach("ru", coach_style="edgy")
        reply = submit(page, "Моя сестра починила велосипед в гараже скажи где она починила велосипед", spoken=True)
        self.assertEqual(reply["text"], "В гараже.")
        quoted = 'My aunt asked, “Where did my cousin put the map?” and closed the door.'
        page = server.start_coach("en")
        self.assertIn(quoted, submit(page, quoted, spoken=True)["coachState"]["practice"]["samples"])

    def test_checks_the_requested_sentence_without_advancing_the_interview(self):
        page = server.start_coach("ru", coach_style="edgy")
        reply = submit(page, "Я вчера сказал «I goed home by tram». Как это правильно сказать?")
        self.assertIn("I went home by tram", reply["text"])
        self.assertEqual(reply["coachState"], page["coachState"])
        page = submit(server.start_coach("en"), "I am agree with my cousin.")
        reply = submit(page, "Did I say that correctly?")
        self.assertIn("I agree with my cousin", reply["text"])
        self.assertEqual(reply["coachState"], page["coachState"])

    def test_reported_example_is_not_a_request_and_register_has_its_own_feedback(self):
        page = server.start_coach("en")
        account = 'My friend said “I goed home”. We both laughed.'
        self.assertIn(account, submit(page, account)["coachState"]["practice"]["samples"])
        self.assertIn("between friends", submit(page, "Can I say “damn” in IELTS Speaking?")["text"])

    def test_grammar_checks_keep_the_subject_and_time_of_the_learners_sentence(self):
        page = server.start_coach("en", coach_style="edgy")
        for line, expected in [
            ("Please correct my sentence: Last week we drove to York.", "couldn't identify"),
            ("Please fix my sentence: Last week we drive to York.", "Last week we drove to York"),
            ("Я сказала «My sister carry a camera». Помоги исправить мою фразу.", "My sister carries a camera"),
            ("Which sentence is correct: I have seen it yesterday or I saw it yesterday? Why?", "I saw it yesterday"),
            ("Is it correct to say I have seen the bird since last week?", "couldn't identify"),
        ]:
            with self.subTest(line=line):
                reply = submit(page, line)
                self.assertIn(expected, reply["text"])
                self.assertEqual(reply["coachState"], page["coachState"])

    def test_a_short_word_comparison_preserves_the_requested_length(self):
        reply = submit(server.start_coach("en"), "Explain the difference between trip and journey briefly.")
        self.assertIn("travel", reply["text"].lower())
        self.assertEqual(reply["text"].count("."), 1)
