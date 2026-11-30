import unittest

from coach_event_reply import compose
from conversation import _memory


class EventReplyTests(unittest.TestCase):
    def test_separate_a_contest_duration_from_a_schedule(self):
        reply = compose("My uncle defeated me in six minutes.", "", "en", _memory(None))
        self.assertIn("Six minutes", reply)
        self.assertIn("your uncle", reply)
        self.assertNotIn("your day", reply)

    def test_workaround_requires_evidence_of_the_previous_mishap(self):
        update = "Теперь я кладу её в коробку и закрываю крышкой."
        self.assertEqual(compose(update, "Я люблю гулять по вечерам.", "ru", _memory(None)), "")
        self.assertIn("коробку", compose(update, "Бутылка протекла в сумке.", "ru", _memory(None)))

    def test_a_space_constraint_is_only_inferred_from_the_stated_reason(self):
        self.assertTrue(compose("We meet in the park because my room is too small.", "", "en", _memory(None)))
        self.assertFalse(compose("My room is too small. I work at home because I like it.", "", "en", _memory(None)))
