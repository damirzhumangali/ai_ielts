import unittest
from unittest.mock import Mock

import conversation


class FreeEnglishConversation(unittest.TestCase):
    def test_statements_questions_and_corrections_can_arrive_in_any_order(self):
        first = conversation.turn("Hi, my name is Amina and I live in Karaganda.")
        memory = first["memory"]
        self.assertEqual(memory["facts"], {"name":"Amina", "home":"Karaganda"})
        second = conversation.turn("Actually, I moved to Bristol. What is my name?", memory)
        self.assertIn("Amina", second["text"])
        self.assertEqual(second["memory"]["facts"]["home"], "Bristol")
        self.assertEqual(memory["facts"]["home"], "Karaganda")
        third = conversation.turn("Which city do I live in?", second["memory"])
        self.assertIn("Bristol", third["text"])
        self.assertNotIn("Bristol", conversation.turn("Where am I from?", third["memory"])["text"])

    def test_follow_up_queries_can_extract_a_reason_and_part_of_an_event(self):
        interest = conversation.turn("I enjoy hiking.")
        explanation = conversation.turn("Because it helps me relax.", interest["memory"])
        self.assertIn("helps me relax", conversation.turn("Why do I like hiking?", explanation["memory"])["text"])
        event = conversation.turn("Yesterday I went to the beach with my sister.")
        self.assertIn("your sister", conversation.turn("Who did I go with?", event["memory"])["text"])
        self.assertIn("the beach", conversation.turn("Where did I go?", event["memory"])["text"])

    def test_known_fact_arithmetic_grammar_and_unknown_question(self):
        for query, expected in (("Could you tell me what the capital of Italy is?", "Rome"),
                                ("What does borrow mean?", "give it back"),
                                ("What is 17 plus 8?", "25"),
                                ("Calculate seven times eight", "56"), ("7/0", "undefined")):
            with self.subTest(query=query):
                result = conversation.turn(query)
                self.assertTrue(result["understood"])
                self.assertIn(expected, result["text"])
        grammar = conversation.turn("Why do we use a and an?")
        self.assertEqual(grammar["source"], "grammar")
        self.assertIn("звук", grammar["hint"])
        for question in ("How many galaxies contain life?", "Where do penguins live?",
                         "What is my cat's name?", "What is the weather in Almaty?"):
            self.assertFalse(conversation.turn(question)["understood"], question)

    def test_no_cross_chat_leaks_or_accidental_new_user_facts(self):
        a = conversation.turn("My name is Rosa and I work for Bluebird.")
        self.assertIn("Bluebird", conversation.turn("Where do I work?", a["memory"])["text"])
        for question in ("Where do I work?", "What is my name?"):
            self.assertNotIn("Bluebird", conversation.turn(question)["text"])
            self.assertNotIn("Rosa", conversation.turn(question)["text"])
        self.assertNotIn("name", conversation.turn("My friend's name is Laura.")["memory"]["facts"])
        self.assertNotIn("home", conversation.turn("I don't live in Paris.")["memory"]["facts"])
        self.assertEqual(conversation.turn("I don't like chess.", conversation.turn("I like chess.")["memory"])
                         ["memory"]["facts"], {"dislike":"chess"})

    def test_taught_answer_precedes_builtin_and_preserves_interlocutor(self):
        teacher = Mock(return_value="On Saturdays it closes at six.")
        result = conversation.turn("When does the Riverside library close?", lookup=teacher)
        teacher.assert_called_once()
        self.assertEqual(result["source"], "learned")
        self.assertEqual(result["text"], teacher.return_value)
        self.assertFalse(result["memory"]["facts"])

    def test_arbitrary_named_things_and_preferences_survive_rephrasing(self):
        memory = None
        for sentence in ("I have a hamster named Quillan.", "My bicycle is called Ember.",
                         "My favourite magazine is Moon Gazette.", "I prefer green tea to coffee.",
                         "I don't like raisins."):
            response = conversation.turn(sentence, memory)
            self.assertTrue(response["understood"], sentence)
            memory = response["memory"]
        for query, expected in (("What is my hamster's name?", "Quillan"),
                                ("What did I name my bicycle?", "Ember"),
                                ("Which magazine do I like best?", "Moon Gazette"),
                                ("Which do I prefer, coffee or green tea?", "green tea"),
                                ("Do I enjoy raisins?", "No.")):
            with self.subTest(query=query):
                self.assertIn(expected, conversation.turn(query, memory)["text"])
        update = conversation.turn("Actually, my hamster's name is Misha. What's the name of my hamster?", memory)
        self.assertIn("Misha", update["text"])
        self.assertNotIn("Quillan", update["text"])
        self.assertNotIn("Quillan", conversation.turn("What is your hamster's name?", memory)["text"])
        alternative = conversation.turn("I prefer coffee to green tea.", memory)
        self.assertEqual(conversation.turn("Do I prefer green tea or coffee?", alternative["memory"])["text"],
                         "You prefer coffee.")

    def test_only_unanswered_questions_can_be_taught_by_a_followup(self):
        question = "Which tree grows next to the old mill?"
        unknown = conversation.turn(question)
        self.assertEqual(unknown["memory"]["unanswered"], question)
        self.assertIn("Запомни ответ:", unknown["hint"])
        for statement in ("Hello!", "The robot spun in a circle."):
            self.assertEqual(conversation.turn(statement, unknown["memory"])["memory"]["unanswered"], "")
        self.assertEqual(conversation.turn(question, unknown["memory"], lookup=lambda _: "An oak.")["memory"]["unanswered"], "")

    def test_learning_goal_pet_and_weekend_followups_accept_short_answers(self):
        goal = conversation.turn("I am learning English because I want to travel.")
        self.assertEqual(goal["text"], "Where would you like to travel?")
        destination = conversation.turn("South Korea", goal["memory"])
        self.assertIn("South Korea", conversation.turn("Where do I want to travel?", destination["memory"])["text"])
        self.assertIn("I want to travel", conversation.turn("Why am I learning English?", destination["memory"])["text"])
        pet = conversation.turn("My rabbit is called Juniper.")
        self.assertEqual(pet["text"], "How old is Juniper?")
        age = conversation.turn("Eight months.", pet["memory"])
        self.assertEqual(conversation.turn("How old is my rabbit?", age["memory"])["text"], "Juniper is eight months old.")
        weekend = conversation.turn("I'm planning to hike this weekend.")
        companion = conversation.turn("With my sister.", weekend["memory"])
        self.assertIn("your sister", conversation.turn("Who is joining me this weekend?", companion["memory"])["text"])

    def test_named_facts_are_bounded_and_evict_oldest(self):
        memory = None
        for i in range(30):
            memory = conversation.turn(f"My favorite topic{i} is jazz.", memory)["memory"]
        self.assertEqual(len(memory["attributes"]), 24)
        self.assertNotIn("favorite topic0", memory["attributes"])
        self.assertIn("favorite topic29", memory["attributes"])

    def test_reciprocal_and_brief_answers_work_without_a_script(self):
        start = conversation.turn("What's my name?")
        self.assertIn("haven't told", start["text"])
        name = conversation.turn("Zarina", start["memory"])
        self.assertEqual(name["memory"]["facts"]["name"], "Zarina")
        partner = conversation.turn("And you?", name["memory"])
        self.assertIn("Sam", partner["text"])
        self.assertEqual(partner["memory"]["facts"]["name"], "Zarina")

    def test_memory_and_inputs_are_bounded(self):
        for memory in ([], {"topic":[]}, {"facts":{"bio":"anything"}}, {"topic":"junk"},
                       {"facts":{"name":"a" * 121}}, {"awaiting":5}, {"last":"x\ny"}):
            with self.assertRaises(ValueError):
                conversation.turn("Hello", memory)
        for text in ("  ", False, "t"*401):
            with self.assertRaises(ValueError):
                conversation.turn(text)
        self.assertIsInstance(conversation.speech_examples({}), list)
