import unittest

import coach_anecdote
from conversation import _memory


class AnecdoteTests(unittest.TestCase):
    def reply(self, answer, language="en", previous="", question="", calm=False):
        generate = coach_anecdote.calm_followup if calm else coach_anecdote.followup
        return generate(answer, _memory(None), language, previous_answer=previous, previous_question=question)

    def test_reason_need_not_be_asked_twice(self):
        answer = "I work nights in the bakery so that I can take my daughter to school."
        reply, tone = self.reply(answer)
        self.assertEqual(tone, "playful")
        self.assertIn("bakery", reply)
        self.assertIn("daughter", reply)
        self.assertFalse(reply.endswith("?"))

    def test_negative_subclause_does_not_invert_positive_preference(self):
        answer = "I collect postcards because the drawings remind me of places I have never visited."
        reply, tone = self.reply(answer)
        self.assertEqual(tone, "playful")
        self.assertIn("postcards", reply.lower())
        self.assertNotIn("prefer instead", reply)
        self.assertIn("never visited", reply)

    def test_scoped_correction_fixes_actor_and_recovers_grounded_object(self):
        first = "My cousin sent me a handmade one from Riga."
        answer = "Actually my aunt sent it."
        for calm in (False, True):
            line, tone = self.reply(answer, previous=first, calm=calm)
            self.assertEqual(tone, "encouraging")
            self.assertIn("Your aunt sent a handmade one from Riga", line)
            self.assertNotIn("cousin sent", line)
            self.assertNotIn("?", line)
        unrelated, _ = self.reply("Actually my aunt bought it.", previous=first)
        self.assertNotIn("from Riga", unrelated)

    def test_correcting_an_elliptical_agent_uses_the_previous_verb(self):
        line, _ = self.reply("Actually I did not name it. My brother did.",
                             previous="We named the smallest boat Tintin because the old name had faded.")
        self.assertIn("your brother who named the smallest boat Tintin", line)
        self.assertNotIn("?", line)

    def test_ordinary_new_statement_is_not_attached_to_previous_answer(self):
        line, _ = self.reply("I collect shells.", previous="We moved to Leeds.", question="Where did you live before?")
        self.assertNotIn("Leeds", line)
        self.assertIn("shells", line.lower())

    def test_walk_and_work_have_distinct_facts(self):
        line, _ = self.reply("По выходным я хожу за грибами с бабушкой.", "ru")
        self.assertIn("грибами", line)
        self.assertIn("бабушкой", line)
        self.assertNotRegex(line, "поезд|приедем")
        art, _ = self.reply("I paint clouds on old mirrors after work.")
        self.assertIn("mirrors", art)
        self.assertNotIn("working day", art)

    def test_simple_correction_is_sufficient_in_both_registers(self):
        for calm in (False, True):
            line, tone = self.reply("Не на автобусе, а на трамвае.", "ru", previous="Я добираюсь в центр.", calm=calm)
            self.assertIn("на трамвае", line)
            self.assertEqual(tone, "encouraging")
            self.assertNotIn("?", line)

    def test_late_actor_revision_preserves_next_event(self):
        previous = "I thought the professor brought the microphone."
        statement = "I hesitated. It was my cousin, actually. She carried it all the way."
        for calm in (False, True):
            line, _ = self.reply(statement, previous=previous, calm=calm)
            self.assertIn("your cousin", line)
            self.assertIn("She carried it", line)
            self.assertNotIn("professor", line)

    def test_resolves_a_single_object_across_turn_and_sentence_boundaries(self):
        part = "I found an old compass."
        after = "It still points north."
        together, _ = self.reply(part + " " + after)
        later, _ = self.reply(after, previous=part)
        for line in (together, later):
            self.assertIn("compass still points north", line)
        unclear, _ = self.reply(after, previous="I found an old compass and a camera.")
        self.assertNotRegex(unclear, r"(compass|camera) still points")

    def test_measured_event_is_not_a_daily_routine(self):
        line, _ = self.reply("It lasted ten minutes.", previous="We put on a puppet show.")
        self.assertIn("puppet show", line)
        self.assertIn("ten minutes", line)
        self.assertNotIn("your day", line)

    def test_pursuit_precedes_venue_even_when_venue_introduces_sentence(self):
        en, _ = self.reply("At the library we play chess between classes.")
        self.assertNotRegex(en, r"book|reading list|bookshelf")
        ru, _ = self.reply("На кухне мы с подругой учимся играть на флейте.", "ru")
        self.assertNotRegex(ru, r"рецепт|правил|запасные")

    def test_modern_domains_russian_action_duration_grammar_and_joke_safety(self):
        tech, tone = self.reply("I write Python scripts after dinner.")
        self.assertEqual(tone, "playful")
        self.assertIn("bug", tech.lower())

        pet, tone = self.reply("У нас живёт кот и будит меня в шесть.", "ru")
        self.assertEqual(tone, "playful")
        self.assertIn("хвостат", pet.lower())

        ru_act, tone = self.reply("Я вырезаю деревянные ложки.", "ru")
        self.assertEqual(tone, "playful")
        self.assertIn("деревянные ложки", ru_act)

        dur, _ = self.reply("Оно заняло полчаса.", "ru")
        self.assertNotIn("эти полчаса", dur)

        edgy_joke, e_tone = self.reply("скажи 300", "ru")
        self.assertEqual(e_tone, "playful")
        self.assertIn("отсоси у тракториста", edgy_joke.lower())

        calm_joke, c_tone = self.reply("скажи 300", "ru", calm=True)
        self.assertEqual(c_tone, "encouraging")
        self.assertNotIn("отсоси", calm_joke.lower())
