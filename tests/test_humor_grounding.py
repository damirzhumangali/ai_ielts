import unittest
from unittest.mock import patch

import humor_grounding as grounding


class HumorGroundingTests(unittest.TestCase):
    def test_shared_setting_does_not_link_an_unrelated_actor_to_a_later_decision(self):
        earlier = ('I went to my niece’s exhibition. '
                   'A guard showed me a staircase and I reached the entrance in time.')
        text = ('After the exhibition my niece lent me her easel. '
                "I haven't decided whether to study painting yet.")
        pairs = [(a, b) for a, b, _, _ in grounding.story_pairs(text, [earlier])]
        self.assertTrue(any('exhibition' in a and 'exhibition' in b for a, b in pairs))
        self.assertFalse(any('guard' in a and 'study' in b for a, b in pairs))

    def test_finds_evidence_spans_across_irrelevant_sentence(self):
        text = ("I ordered a special holder to keep my headphones tidy. "
                "My train was on time that morning. The only thing tangled was the holder itself.")
        cue = grounding.select(text)
        self.assertEqual(cue.kind, "reversal")
        self.assertEqual(cue.setup, "I ordered a special holder to keep my headphones tidy")
        self.assertEqual(cue.payoff, "The only thing tangled was the holder itself")
        self.assertGreater(cue.confidence, 0.8)

    def test_explicit_continuation_and_new_subject(self):
        first = "Я не хотел потерять любимую книгу."
        later = "В итоге я потерял именно её."
        cue = grounding.select(later, [first])
        self.assertEqual(cue.setup, first[:-1])
        self.assertEqual(cue.payoff, later[:-1])
        self.assertIsNone(grounding.select("Сосед занимается фигурным катанием.", [first]))

    def test_neutral_and_delicate_events(self):
        for text in ("We walked past the boatyard. I went home and had lunch.",
                     "I dressed up for the funeral. My relatives were there.",
                     "Я зашёл в больницу, но смена врача уже закончилась.",
                     "Just a sentence."):
            with self.subTest(text=text):
                self.assertIsNone(grounding.select(text))

    def test_missing_model_abstains(self):
        with patch.object(grounding, "_load", return_value=None):
            self.assertIsNone(grounding.select("I made a glove for the snow. It had no fingers."))

    def test_purpose_can_cancel_the_method_inside_one_utterance(self):
        for text, right in (
            ("I wrote a lengthy email to ask my colleagues to stop sending lengthy emails.",
             "to ask my colleagues to stop sending lengthy emails"),
            ("Чтобы отменить напоминания мне пришлось создать новое напоминание.",
             "мне пришлось создать новое напоминание"),
        ):
            cue = grounding.select(text)
            self.assertEqual(cue.kind, "reversal")
            self.assertEqual(cue.payoff, right)
            self.assertIn(cue.setup, text)
        self.assertIsNone(grounding.select("I bought a ticket to get a seat in the front row."))

    def test_continuation_can_share_an_inflected_story_noun(self):
        previous = "Я сделал картонный макет для городского конкурса."
        current = "Всю выставку посетители фотографировали только коробку от моего макета."
        cue = grounding.select(current, [previous])
        self.assertEqual((cue.setup, cue.payoff), (previous[:-1], current[:-1]))


if __name__ == "__main__":
    unittest.main()
