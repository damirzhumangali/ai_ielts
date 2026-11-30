import json
import unittest

from web_explainer import MODEL, _join, _rewrite, _tokens, explain, train


class WebExplainerTests(unittest.TestCase):
    def test_reproducible_training_and_heldout_examples(self):
        model, rows = train()
        self.assertEqual(json.loads(json.dumps(model)), json.loads(MODEL.read_text()))
        for row in rows:
            if row["split"] == "test":
                with self.subTest(language=row["language"], family=row["family"]):
                    self.assertEqual(_rewrite(row["source"], row["language"], model),
                                     _join(_tokens(row["target"])))

    def test_new_english_topic_preserves_measurement(self):
        source = "A flow meter is a device used to measure 0.25 litres per minute."
        self.assertEqual(explain("Flow meter", "", source, "en"),
                         "People use a flow meter to measure 0.25 litres per minute.")

    def test_negative_is_preserved_or_model_abstains(self):
        self.assertEqual(explain("Rotor", "", "The rotor is a machine that does not require fuel.", "en"),
                         "The rotor is a machine. It does not require fuel.")
        for simpler in (False, True):
            self.assertIsNone(explain("Arenite", "a metal", "Arenite is not a metal.", "en",
                                      simpler=simpler))

    def test_new_russian_topic_preserves_location(self):
        source = "Нереи́да (старое имя) — холодное морское течение в бухте Тихой."
        self.assertEqual(explain("Нереида", "", source, "ru"),
                         "В бухте Тихой проходит холодное морское течение под названием «Нереида».")

    def test_description_only_does_not_attach_unrelated_detail(self):
        result = explain("Greenglass", "an island in a lake",
                         "The rock was found inland. It does not require sunlight.", "en")
        self.assertIn("island", result)
        self.assertNotIn("sunlight", result)

    def test_abstains_on_wrong_language_and_missing_evidence(self):
        self.assertIsNone(explain("Test", "старая крепость", "", "en"))
        self.assertIsNone(explain("Test", "", "", "ru"))

    def test_english_description_articles_and_agreement(self):
        examples = [
            ("Solstice", "Twice-annual astronomical event when the Sun is farthest from above the Earth's equator",
             "A solstice is an event.", "A solstice is a twice-annual astronomical event"),
            ("Lamp", "Electronic device for lighting a room", "A lamp is a tool.", "A lamp is an electronic device"),
            ("Mist", "Water in the air", "Mist is a natural phenomenon.", "Mist is water in the air."),
            ("Drift", "Small bodies of ice", "Drift is a phenomenon.", "refers to small bodies of ice."),
            ("Square", "Two artists from Leeds", "", "refers to two artists from Leeds."),
            ("Pulse", "American artist from Japan", "", "refers to an American artist"),
            ("Topaz", "Quartzite beyond the ridge", "", "describes Topaz as “Quartzite beyond the ridge”."),
        ]
        for title, description, extract, expected in examples:
            with self.subTest(description=description):
                wording = explain(title, description, extract, "en", simpler=True)
                self.assertIn(expected, wording)
                self.assertNotIn(":", wording)


if __name__ == "__main__":
    unittest.main()
