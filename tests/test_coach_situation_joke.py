import unittest

from conversation import _memory
from coach_situation_joke import reaction, turn


class SituationJokeTests(unittest.TestCase):
    def render(self, answer, previous="", language="en"):
        return turn(answer, previous, language, _memory(None))

    def test_events_keep_the_direct_object(self):
        for text, word in [
            ("Yesterday I misplaced my spare car keys at the pool.", "keys"),
            ("My sister accidentally spilled her tea on the map.", "tea"),
            ("A week ago I bought a new guitar with my bonus.", "guitar"),
            ("I dropped my umbrella next to my keys.", "umbrella"),
            ("He dropped a coffee mug by the window.", "cup"),
            ("We bought a phone case.", "phone case"),
        ]:
            with self.subTest(text=text):
                joke, question = self.render(text)
                self.assertIn(word, joke)
                self.assertIn(word, question)
        self.assertIsNone(self.render("I lost the smell of cinnamon when I put down my phone."))

    def test_sport_is_former_not_current(self):
        joke, question = self.render("I used to watch boxing at the pub, but I don't watch it anymore.")
        self.assertIn("ringside", joke)
        self.assertIn("watching", question)
        for text in ("I used to go to concerts, but now I prefer hockey.",
                     "She quit work to take a job at a tennis club.",
                     "I used to play tennis, but I don't watch football anymore."):
            self.assertIsNone(self.render(text))
        joke, question = self.render("Прошлой весной я бросила бадминтон.", language="ru")
        self.assertIn("волан", joke)
        self.assertIn("бадминтон", question)

    def test_animal_and_specific_action_can_continue_from_last_turn(self):
        joke, question = self.render("She wakes me up at six on the dot.", "I have a rabbit.")
        self.assertIn("rabbit", joke)
        self.assertIn("weekends", question)
        self.assertIsNone(self.render("She wakes me up at six on the dot.", "My sister works there."))
        joke, _ = self.render("У меня живёт попугай.", language="ru")
        self.assertIn("попугай", joke)
        self.assertIsNone(self.render("I loved the painting my neighbour made of a rabbit."))
        self.assertIsNone(self.render("I love my dog park."))
        feeding, _ = self.render("In spring I feed the sparrows at the station.")
        self.assertIn("sparrow", feeding)
        self.assertIn("café", feeding)
        unrelated, _ = self.render("I love my dog, but my brother wakes me up at dawn.")
        self.assertNotIn("alarm", unrelated)

    def test_different_constructive_incidents_do_not_share_lines(self):
        memory = _memory(None)
        first = reaction("I love old cats.", "", "en", memory)
        again = reaction("I love old cats.", "", "en", memory)
        self.assertIn("cat", first.lower())
        self.assertIn("cat", again.lower())
        self.assertNotEqual(first, again)
        name_joke, _ = self.render("We nicknamed our robot Pickles.")
        self.assertIn("Pickles", name_joke)
        self.assertIsNone(self.render("We named our boat after Emily."))
        name_joke, _ = self.render("My son named the boat Golden Goose.")
        self.assertIn("Golden Goose", name_joke)
        comparison, question = self.render("I prefer taking a tram to riding my bicycle on icy days.")
        self.assertIn("tram", comparison)
        self.assertIn("bike", question)

    def test_actions_govern_the_response_instead_of_the_venue(self):
        table = [
            ("We read comics at the café.", "espresso", "reading"),
            ("We play cards in that café.", "cards", "cards"),
            ("At the library I often play chess.", "checkmate", "attack"),
            ("We sometimes meet at the library to play dominoes.", "dominoes", "move"),
            ("Я читаю книги в кафе.", "коф", "прерваться"),
            ("Я хожу в библиотеку, чтобы играть в шахматы.", "мат", "атаковать"),
            ("I knit scarves for the neighbours.", "wool", "pattern"),
            ("I practise French on Mondays. I draw portraits on Sundays.", "portraits", "subject"),
            ("I bake croissants.", "croissants", "needs anything"),
            ("My friends and I order soup.", "critic", "choosing"),
            ("I play the accordion.", "accordion", "run-through"),
            ("Мы фотографируем мосты после работы.", "мосты", "кнопку"),
            ("I take photos of sunsets on the coast.", "sunsets", "shot"),
        ]
        for text, content, choice in table:
            with self.subTest(text=text):
                lang = "ru" if any("а" <= x <= "я" for x in text.lower()) else "en"
                joke, question = self.render(text, language=lang)
                self.assertIn(content, joke.lower())
                self.assertIn(choice, question.lower())

    def test_limited_evidence_does_not_invent_an_activity_or_participant(self):
        for text in ("I went to a busy library at nine.", "I like seeing my brother play chess.",
                     "I read the menu at a restaurant.", "I make a plan to buy food.",
                     "I play a video about the piano.", "I never cook.",
                     "I lost my dog yesterday and bought a new phone."):
            with self.subTest(text=text):
                self.assertIsNone(self.render(text))
        joke, _ = self.render("My sister works at a library and I play chess.")
        self.assertNotIn("library", joke)
        joke, _ = self.render("I play chess with colleagues who work in a bookshop.")
        self.assertNotIn("bookshop", joke)

    def test_guard_keeps_uncertain_and_distressing_details_out(self):
        for text in ["I've never owned a dog.", "My dog was bitten last week.", "I lost my cat.",
                     "Я потеряла наушники, когда папа был в больнице.", "I didn't quit tennis.",
                     "If I bought a new phone, I'd keep it in a case.", "I enjoyed the concert.",
                     "Watching fights in the street gets ugly."]:
            with self.subTest(text=text):
                self.assertEqual("", reaction(text, "", "en", _memory(None)))


if __name__ == "__main__":
    unittest.main()
