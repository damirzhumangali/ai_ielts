import unittest

import dialog
from lessons import LESSONS, STATES, STEP_ALIAS
import starter
import starter_tts
import travel_lessons


class EverydayLessonTests(unittest.TestCase):
    def test_shopping_prices_and_learner_decisions(self):
        for request, price, choice, outcome in (
            ("How much does this hat cost?", "five dollars", "I'll take the hat.", "купил"),
            ("Excuse me, how much is that bag?", "ten dollars", "Not today, thanks.", "отказался"),
        ):
            with self.subTest(request=request):
                stage = dialog.turn(dialog.start("shop")["state"], request)
                self.assertIn(price, stage["text"])
                repeat = dialog.turn(stage["state"], "Could you repeat that?")
                self.assertEqual((repeat["state"], repeat["text"]), (stage["state"], stage["text"]))
                end = dialog.turn(repeat["state"], choice)
                self.assertEqual((end["state"], end["action"]), ("shop_done", "done"))
                self.assertIn(outcome, end["hint"])
        for phrase in ("I have a bag.", "How much is the hat and the bag?", "How much does this bag?"):
            self.assertEqual(dialog.turn("shop_price", phrase)["action"], "clarify")

    def test_directions_distinguish_the_turn_and_landmark(self):
        for target, stage, correct, wrong, wrong_landmark in (
            ("How can I get to the train station?", "directions_check", "Left at the bank.", "Turn right.", "Left at the station."),
            ("Could you tell me where the bank is?", "directions_check_bank", "Right at the station.", "Turn left.", "Right at the bank."),
        ):
            with self.subTest(target=target):
                first = dialog.turn(dialog.start("directions")["state"], target)
                self.assertEqual(first["state"], stage)
                for error in (wrong, wrong_landmark):
                    heard = dialog.turn(stage, error, attempts=1)
                    self.assertEqual((heard["action"], heard["state"]), ("wrong_step", stage))
                    self.assertIn(correct.split()[0].lower(), heard["hint"].lower())
                heard_text = starter.recognize(starter.synthesize(wrong), starter.listening_lines(stage))["text"]
                self.assertEqual(dialog.turn(stage, heard_text)["action"], "wrong_step")
                done = dialog.turn(stage, correct)
                self.assertEqual((done["action"], done["state"]), ("done", "directions_done"))
        self.assertEqual(dialog.turn("directions_check", "I left the bank.")["action"], "clarify")

    def test_check_in_with_or_without_a_reservation(self):
        for greeting, next_step, name, duration, spoken in (
            ("I have a booking.", "hotel_name", "It's under Maya Patel.", "I'll stay for two nights.", "Two nights."),
            ("Do you have a room?", "hotel_name_walkin", "I'm Élodie.", "For one night.", "One night."),
        ):
            with self.subTest(greeting=greeting):
                first = dialog.turn(dialog.start("hotel")["state"], greeting)
                self.assertEqual(first["state"], next_step)
                second = dialog.turn(next_step, name)
                self.assertEqual(second["state"], "hotel_nights")
                end = dialog.turn(second["state"], duration)
                self.assertEqual(end["state"], "hotel_done")
                self.assertIn(spoken, end["text"])
        self.assertEqual(dialog.turn("hotel_name", "I'm tired.")["action"], "clarify")
        self.assertEqual(dialog.turn("hotel_nights", "I worked two nights.")["action"], "clarify")

    def test_repairs_keep_step_and_do_not_end_lesson(self):
        for state, mistake in (("shop_price", "How much this hat?"), ("shop_buy", "I will takes it."),
                               ("directions_ask", "Where the station?"), ("hotel_name", "My name Alex."),
                               ("hotel_checkin", "I have reservation."), ("hotel_nights", "Two night, please.")):
            with self.subTest(state=state):
                reply = dialog.turn(state, mistake)
                self.assertEqual((reply["action"], reply["state"]), ("repair", state))
                self.assertTrue(reply["grammarQuestion"])
        for course in travel_lessons.COURSES:
            for step in LESSONS[course]["steps"]:
                self.assertEqual(dialog.turn(step["state"], "Goodbye!")["action"], "exit")

    def test_lesson_metadata_samples_and_recording_flow_in_every_branch(self):
        for state in travel_lessons.QUESTIONS:
            course = state.split("_")[0]
            meta = LESSONS[course]
            shown = next(s for s in meta["steps"] if s["state"] == STEP_ALIAS.get(state, state))
            shown = {**shown, **meta.get("stepVariants", {}).get(state, {})}
            self.assertIn(state, STATES)
            self.assertIn(shown["example"], starter.candidate_lines(state))
            for speaker in ("slt", "bdl"):
                with self.subTest(state=state, speaker=speaker):
                    prompt = starter_tts.synthesize(travel_lessons.QUESTIONS[state], speaker)
                    echo = starter.recognize(prompt, starter.listening_lines(state))
                    self.assertFalse(echo["text"])
                    for line in starter.candidate_lines(state):
                        heard = starter.recognize(starter_tts.synthesize(line, speaker),
                                                  starter.listening_lines(state))
                        self.assertEqual(heard["text"], line)
                        self.assertNotEqual(dialog.turn(state, heard["text"])["action"], "clarify")

    def test_transfer_review_words_stay_in_review_and_old_acoustic_pool_is_stable(self):
        self.assertNotIn("review_friend_city", STATES)
        for state in ("name", "cafe_milk", "cafe_place"):
            self.assertEqual(starter.acoustic_vocabulary(starter.listening_lines(state)), starter.ORIGINAL_LINES)
        for phrase in starter.candidate_lines("review_friend_city"):
            for course in LESSONS:
                self.assertNotIn(phrase, starter.lesson_lines(course))
            for speaker in ("slt", "bdl"):
                heard = starter.recognize(starter_tts.synthesize(phrase, speaker),
                                          starter.listening_lines("review_friend_city"))
                self.assertEqual(heard["text"], phrase)
