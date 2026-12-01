import unittest

import conversation
import english_rephrase


class ComposedConversation(unittest.TestCase):
    def turn_after(self, *lines):
        memory = None
        for text in lines:
            reply = conversation.turn(text, memory)
            memory = reply['memory']
        return reply

    def test_new_names_two_links_and_relocation_in_one_message(self):
        reply = self.turn_after('The badge is in the satchel. The satchel is in the loft. Is the badge inside the loft?')
        self.assertEqual(reply['basis'], 'chat')
        self.assertTrue(reply['text'].startswith('Yes,'))
        after = conversation.turn('The satchel is now in the lobby.', reply['memory'])
        result = conversation.turn('Is the badge in the loft?', after['memory'])
        self.assertFalse(result['understood'])
        result = conversation.turn('Is the badge inside the lobby?', after['memory'])
        self.assertTrue(result['text'].startswith('Yes,'))

    def test_negation_does_not_imply_a_new_location(self):
        reply = self.turn_after('The stamp is in the drawer.', 'The stamp is not in the drawer.', 'Is the stamp in the drawer?')
        self.assertTrue(reply['text'].startswith('No,'))
        missing = conversation.turn('Is the stamp inside the oven?', reply['memory'])
        self.assertFalse(missing['understood'])
        self.assertFalse(conversation.turn('Where is the stamp?')['understood'])

    def test_strict_order_does_not_mix_dimensions(self):
        evidence = ('Ana is heavier than Dev.', 'Dev is taller than Orla.')
        self.assertNotEqual(self.turn_after(*evidence, 'Who is taller, Ana or Orla?').get('basis'), 'chat')
        self.assertTrue(self.turn_after(*evidence, 'Is Dev heavier than Ana?')['text'].startswith('No,'))

    def test_chat_membership_can_use_public_dictionary_facts(self):
        reply = self.turn_after('Miro is a terrier.', 'Is Miro a mammal?')
        self.assertTrue(reply['text'].startswith('Yes,'))
        self.assertEqual(reply['basis'], 'chat')
        self.assertNotEqual(conversation.turn('Is Miro a mammal?').get('basis'), 'chat')

    def test_followup_changes_entity_and_then_asks_a_new_attribute(self):
        reply = self.turn_after('What is the capital of Denmark?', 'Could you repeat that?', 'What about Norway?')
        self.assertIn('Oslo',reply['text'])
        again = conversation.turn('What currency do they use there?', reply['memory'])
        self.assertIn('krone',again['text'].lower())
        self.assertFalse(conversation.turn('What currency do they use there?')['understood'])

    def test_new_language_exercises_preserve_subject_object_tense_and_negation(self):
        self.assertEqual(english_rephrase.variants('Turn "Jules baked a tart" into a question.'), ('Did Jules bake a tart?',))
        self.assertIn('Would you close the window, please?', english_rephrase.variants('Make this more polite: close the window.'))
        self.assertIn('The train did not stop.', english_rephrase.variants('Make this negative: The train stopped.'))
        self.assertIsNone(english_rephrase.variants('Make this negative: The train never stopped.'))

    def test_session_rows_are_validated_and_old_clients_are_accepted(self):
        self.assertEqual(conversation._memory({'facts':{}})['relations'], [])
        for invalid in ([['located_in','I','Paris']], [['owns_secret','M', 'N']], [['is_a',1,2]], [[]]*33):
            with self.assertRaises(ValueError):
                conversation._memory({'relations':invalid})
        multiline = conversation._reply(conversation._memory(None), "Вот код:\n\n```python\nx = 1\n```")
        self.assertEqual(
            conversation._memory(multiline["memory"], allow_multiline=True)["last"],
            "Вот код:\n\n```python\nx = 1\n```",
        )
        self.assertEqual(conversation._memory({"last": "Line 1\n\tLine 2"}, allow_multiline=True)["last"], "Line 1\n\tLine 2")
        with self.assertRaises(ValueError):
            conversation._memory({"last": "Line 1\nLine 2"})
        with self.assertRaises(ValueError):
            conversation._memory({"last": "bad\x00byte"}, allow_multiline=True)

    def test_grounded_action_changes_voice_and_keeps_tense(self):
        result = self.turn_after('Inez repaired the golden compass.', 'Who repaired the golden compass?')
        self.assertEqual(result['basis'], 'chat')
        self.assertIn('Inez', result['text'])
        other = conversation.turn('What did Inez repair?', result['memory'])
        self.assertIn('golden compass', other['text'])
        self.assertNotEqual(result['text'], other['text'])
        self.assertFalse(conversation.turn('What does Inez repair?', result['memory'])['understood'])

    def test_joins_a_personal_name_to_home_and_keeps_speaker_perspective(self):
        result = self.turn_after('My cousin is named Lio.', 'He lives in Quito.', 'Where does my cousin live?')
        self.assertEqual(result['basis'], 'chat')
        self.assertIn('Quito', result['text'])
        self.assertNotEqual(conversation.turn('Where does your cousin live?', result['memory']).get('basis'), 'chat')

    def test_creates_a_request_from_the_action_and_its_roles(self):
        self.assertIn('Could I borrow a blue pencil, please?',
                      english_rephrase.variants('How could I politely ask to borrow a blue pencil?'))
        self.assertIn('Could you please lower the blinds?',
                      english_rephrase.variants('How do I ask my friend to lower the blinds?'))
        self.assertIn('How do I get to the old pier?',
                      english_rephrase.variants('How do I ask for directions to the old pier?'))


if __name__ == '__main__':
    unittest.main()
