import unittest

import lexical_reasoning
from answer_realizer import realize


class LexicalReasoningTest(unittest.TestCase):
    def test_identifies_words_from_clues_without_merging_actions_and_objects(self):
        for question, word in (
                ("What do you call someone who designs buildings?", "architect"),
                ("Is there a word for a person who fixes locks?", "locksmith"),
                ("What word describes someone who studies living organisms?", "biologist"),
                ("What is the English term for an instrument that measures atmospheric pressure?", "barometer")):
            with self.subTest(question=question):
                fact, = lexical_reasoning.answer(question)
                self.assertEqual((fact.relation,fact.subject), ("definition",word))
                self.assertTrue(fact.object)

    def test_tool_purpose_comes_from_the_matched_senses_own_definition(self):
        for question, use in (("What would you use a compass for?", "finding directions"),
                              ("What does a barometer do?", "measure atmospheric pressure"),
                              ("What is the purpose of a thermometer?", "measuring temperature")):
            with self.subTest(question=question):
                fact, = lexical_reasoning.answer(question)
                self.assertIn(use,fact.object)

    def test_vague_clues_personal_references_and_wrong_categories_stay_unanswered(self):
        for question in ("What do people call someone who works?", "What do you call something you use in a house?",
                         "What do you call an animal that repairs shoes?", "What is the name for the person who repaired my door?",
                         "What is the function of my watch?", "What do you call someone who makes chairs on Mars?"):
            with self.subTest(question=question):
                self.assertIsNone(lexical_reasoning.answer(question))

    def test_taxonomy_traverses_multiple_edges_and_inflects_irregular_lemmas(self):
        for question in ("Are mice mammals?", "Would you classify a mouse as a mammal?",
                         "Could you tell me whether mice are mammals?"):
            with self.subTest(question=question):
                fact, = lexical_reasoning.answer(question)
                self.assertEqual((fact.relation, fact.subject, fact.object, fact.polarity),
                                 ("is_a", "a mouse", "a mammal", True))
        self.assertTrue(lexical_reasoning.is_kind("terrier", "animal"))
        self.assertFalse(lexical_reasoning.is_kind("dolphin", "fish"))

    def test_common_class_and_examples_use_senses_with_informative_names(self):
        for terms, parent in (("peaches and plums", "edible fruits"),
                              ("wolves and dogs", "canids"),
                              ("trumpets and trombones", "brass instruments")):
            with self.subTest(terms=terms):
                fact, = lexical_reasoning.answer(f"What do {terms} have in common?")
                self.assertEqual(fact.object,parent)
        fact, = lexical_reasoning.answer("Could you give me two examples of furniture?")
        self.assertEqual(fact.relation,"examples")
        self.assertEqual(fact.subject,"furniture")
        self.assertIn(" and ",fact.object)
        self.assertTrue(fact.object_plural)

    def test_parts_adjectives_and_short_definitions(self):
        fact, = lexical_reasoning.answer("Does a bicycle have wheels?")
        self.assertEqual((fact.relation,fact.object,fact.polarity), ("has_part","a wheel",True))
        fact, = lexical_reasoning.answer("Is a wheel part of a bicycle?")
        self.assertEqual((fact.relation,fact.subject), ("part_of","a wheel"))
        fact, = lexical_reasoning.answer("How else can I say fast?")
        self.assertEqual(fact.relation,"similar")
        self.assertIn(fact.object,("swift","rapid","quick","speedy"))
        fact, = lexical_reasoning.answer("What is the opposite of cold?")
        self.assertEqual(fact.object,"hot")
        fact, = lexical_reasoning.answer("What's a telescope?")
        self.assertIn("distant",fact.object)
        self.assertIn("telescope",realize(fact).lower())

    def test_no_false_denials_or_unrelated_personal_answers(self):
        for question in ("Are sparrows planets?", "Is your uncle a pilot?", "Name two varieties of frobniz.",
                         "What type of plant is a dog?", "Can whales breathe on land?", "What time do I start work?"):
            with self.subTest(question=question):
                self.assertIsNone(lexical_reasoning.answer(question))
        fact, = lexical_reasoning.answer("Are dolphins fish or mammals?")
        self.assertEqual(fact.object,"a mammal")
        self.assertIsNone(fact.polarity)
