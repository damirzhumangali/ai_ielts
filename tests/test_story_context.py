import unittest

from story_context import resolve


class StoryContextTests(unittest.TestCase):
    def test_arrival_idiom_has_no_manufactured_object(self):
        for ending in ('before the doors closed', 'just in time', 'back to the station', 'to the second round', ''):
            with self.subTest(ending=ending):
                text = ('We made it ' + ending).strip() + '.'
                story = resolve(text, ['A volunteer pointed out a tunnel.'], 'en')
                self.assertEqual(story.text, text)
                self.assertFalse(story.unresolved)
                self.assertEqual(story.events[-1].object, '')
        for method in ('from oak', 'by hand', 'to scale'):
            material = resolve(f'I made it {method}.', ['My uncle admired a stool.'], 'en')
            self.assertEqual(material.events[-1].object, 'the stool')

    def test_recovers_actor_and_object_after_an_intervening_turn(self):
        prior = ["My aunt polished a copper bell.", "I stayed outside."]
        story = resolve("She hung it by the door.", prior, "en")
        self.assertEqual(story.text, "My aunt hung the copper bell by the door.")
        event, = story.events
        self.assertEqual((event.actor, event.action, event.object), ("My aunt", "hung", "the copper bell"))

    def test_distinguishes_one_ambiguous_role_from_a_clear_one(self):
        prior = ["My aunt carried a lantern. My sister stayed home."]
        story = resolve("She brought it back.", prior, "en")
        self.assertEqual(story.text, "She brought the lantern back.")
        self.assertEqual(set(story.ambiguous), {"my aunt", "my sister"})

    def test_containers_and_conjoined_objects_can_also_be_referents(self):
        for prior, options in [("I packed a mask in a box.", {"the mask", "the box"}),
                               ("I put a map and a book inside a bag.", {"the map", "the book", "the bag"})]:
            with self.subTest(prior=prior):
                story = resolve("It was heavy.", [prior], "en")
                self.assertEqual(story.text, "It was heavy.")
                self.assertEqual(set(story.ambiguous), options)

    def test_tracks_who_made_and_displayed_an_object(self):
        story = resolve("Теперь она висит в прихожей.",
                        ["Я купил старую лейку.", "Моя сестра покрасила её."], "ru")
        self.assertEqual(story.text, "Теперь старая лейка висит в прихожей.")
        self.assertEqual(story.previous[-1].actor, "Моя сестра")
        self.assertEqual(story.previous[-1].object, "старую лейку")
        self.assertEqual(story.events[0].actor, "старая лейка")

    def test_a_person_and_a_thing_of_the_same_gender_keep_their_roles(self):
        story = resolve("Она повесила её в коридоре.", ["Моя сестра нарисовала картину."], "ru")
        self.assertEqual(story.text, "Моя сестра повесила картину в коридоре.")

    def test_joint_subject_and_recipient_do_not_change_who_acted(self):
        joint = resolve("My sister and I made a pencil case.", [], "en")
        self.assertEqual(joint.events[0].actor, "My sister and I")
        received = resolve("She opened it.", ["My uncle showed my sister a tin of paint."], "en")
        self.assertEqual(received.text, "My sister opened the tin of paint.")

    def test_material_and_finished_object_can_both_remain_in_play(self):
        prior = ["My neighbour sewed a canvas bag for me.",
                 "She used fabric from her old tent, so the bag stays dry in the rain."]
        story = resolve("I use it every week.", prior, "en")
        self.assertEqual(story.text, "I use it every week.")
        self.assertEqual(set(story.ambiguous), {"fabric", "the canvas bag"})
        self.assertTrue(story.unresolved)

    def test_then_we_keeps_the_joint_action_after_a_first_person_action(self):
        result = resolve("I showed it to the teacher, then we hung it in the hall.",
                         ["My uncle painted a poster."], "en")
        self.assertEqual([e.actor.lower() for e in result.events], ["i", "we"])
        self.assertEqual([e.object for e in result.events], ["the poster", "the poster"])

    def test_subject_cleft_preserves_the_focused_actor_and_only_links_real_pronoun(self):
        words = "Actually it was his understudy who wore it in the end."
        result = resolve(words, ["My sister sewed a velvet jacket in the rehearsal room."], "en")
        self.assertEqual(result.text, words.replace("wore it", "wore the velvet jacket"))
        self.assertFalse(result.ambiguous)
        self.assertEqual((result.events[0].actor, result.events[0].action), ("his understudy", "wore"))

    def test_object_cleft_leaves_the_learner_as_the_actor(self):
        result = resolve("It was the new uniform that I wore.", [], "en")
        event, = result.events
        self.assertEqual((event.actor, event.action, event.object), ("I", "wore", "the new uniform"))

    def test_russian_denial_and_positive_correction_separate_actor_and_object(self):
        result = resolve("Не я её нашёл, это дворник принёс сетку со стадиона.", ["Я доставил пилу."], "ru")
        event, = result.events
        self.assertEqual((event.actor, event.action, event.object), ("дворник", "принёс", "сетку"))
        self.assertFalse(result.resolved)

    def test_established_pronoun_distinguishes_a_new_participant_from_a_possessor(self):
        prior = ["My friend and I organise readings. She designs the bookmarks.",
                 "A musician found a print on the pavement."]
        story = resolve("He recognised my friend's signature.", prior, "en")
        self.assertEqual(story.text, "The musician recognised my friend's signature.")
        self.assertEqual(story.events[0].actor, "The musician")
        # The second participant can also be identified without a repeated
        # possessive noun prompting the change.
        self.assertEqual(resolve("He called us later.", prior, "en").events[0].actor, "The musician")

    def test_object_alone_cannot_identify_a_pronominal_actor(self):
        for text in ["She thanked my neighbour.", "He picked up my brother's paintbrush."]:
            with self.subTest(text=text):
                story = resolve(text, [], "en")
                self.assertEqual(story.text, text)
                self.assertTrue(story.unresolved)

    def test_oblique_plural_in_latest_turn_blocks_a_stale_plural_inference(self):
        for wording in ("Потом мы шли по старым указателям.", "На жёлтых щитах у входа.",
                        "Теперь я пользуюсь новыми словарями."):
            with self.subTest(wording=wording):
                answer = "Они помогли нам вечером."
                story = resolve(answer, ["Я купила тетради.", wording], "ru")
                self.assertEqual(story.text, answer)
                self.assertTrue(story.unresolved)
        recent = resolve("Они промокли вечером.", ["Я купила тетради."], "ru")
        self.assertEqual(recent.events[0].actor, "Тетради")

    def test_unattested_hypotheses_and_weather_are_not_bound_to_objects(self):
        story = resolve("It was important to be on time.", ["I packed a trumpet."], "en")
        self.assertFalse(story.resolved)
        story = resolve("It arrived yesterday.", ["If I bought a telescope, I'd call you."], "en")
        self.assertEqual(story.text, "It arrived yesterday.")


if __name__ == "__main__":
    unittest.main()
