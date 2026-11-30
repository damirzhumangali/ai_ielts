import unittest

from story_relation import classify


class StoryRelationTests(unittest.TestCase):
    def test_goals_and_completed_consequences(self):
        self.assertEqual(classify("I moved the stool", "she could see the stage", "so"), "goal")
        self.assertEqual(classify("I missed the coach", "I couldn't get home", "so"), "result")
        self.assertEqual(classify("Я передвинул шкаф", "освободить угол", "чтобы"), "goal")
        self.assertEqual(classify("Я передвинул шкаф", "появилось место для лампы", "поэтому"), "result")

    def test_links_can_be_in_the_clause_or_supplied_separately(self):
        left = "I shut the gate"
        self.assertEqual(classify(left, "because the goats ran over"), "cause")
        self.assertEqual(classify(left, "the goats ran over", "because"), "cause")

    def test_new_use_and_subsequent_action_are_distinct(self):
        self.assertEqual(classify("Our class built a lantern", "My neighbour hung it by the stairs"), "sequence")
        self.assertEqual(classify("Нам подарили шкатулку", "В ней хранятся старые медали"), "result")
        self.assertEqual(classify("We lifted the frame", "I meant the canvas, sorry"), "correction")

    def test_unsupported_links_remain_unclassified(self):
        pairs = [
            ("Мы ходим в секцию", "Мой сосед учит венгерский", ""),
            ("I found the tour map", "Would you use it again?", ""),
            ("I'd prefer an aisle seat", "Would it suit my brother?", ""),
            ("I would buy a louder alarm", "I could wake on time", "so"),
            ("I drove", "the town hall", "to"),
        ]
        for pair in pairs:
            with self.subTest(pair=pair):
                self.assertEqual(classify(*pair), "")
