import unittest

from coach_web_evidence import explain, parse


class EvidenceTests(unittest.TestCase):
    def test_questions_identify_kind_and_keep_the_named_subject(self):
        for text, result in (
            ("Как работает heat pump?", ("mechanism", "heat pump")),
            ("How do digital clocks work?", ("mechanism", "digital clocks")),
            ("Объясни, зачем нужен спектроскоп?", ("purpose", "спектроскоп")),
            ("What is an anemometer used for?", ("purpose", "an anemometer")),
            ("How does my answer work?", None), ("Как работает это?", None),
            ("My brother asked how does a piano work.", None),
        ):
            with self.subTest(text=text):
                self.assertEqual(parse(text), result)

    def test_extracts_method_or_purpose_only_from_matching_subject(self):
        article = ("A valve is a mechanical device. It works by opening only when pressure exceeds 4 bar. "
                   "A pump is used to move liquid between containers.")
        method = explain("mechanism", "Valve", article, "en")
        self.assertIn("only when pressure exceeds 4 bar", method)
        self.assertNotIn("pump", method)
        self.assertIsNone(explain("purpose", "Valve", article, "en"))
        self.assertIsNone(explain("mechanism", "Valve", "A valve has a separate regulator. It works by moving air.", "en"))
        self.assertIsNone(explain("mechanism", "Valve", "A valve is often used by mechanics.", "en"))

    def test_rephrased_function_keeps_scope_and_negation(self):
        article = "A photometer is a scientific instrument used to measure light, but not sound."
        line = explain("purpose", "Photometer", article, "en")
        self.assertIn("use a photometer to", line.lower())
        self.assertTrue(line.endswith("measure light, but not sound."))
        conditional = "Only when calibration is complete, a meter is used to check the signal."
        self.assertEqual(explain("purpose", "Meter", conditional, "en"), conditional)
        self.assertIsNone(explain("purpose", "Meter", "A meter is a hypothetical device used to detect ghosts.", "en"))

    def test_russian_principle_requires_genitive_of_correct_title(self):
        article = ("Принцип действия солнечного датчика основан на отражении света. "
                   "Принцип действия воздушного клапана основан на разности давлений: "
                   "устройство пропускает газ только при открытой заслонке.")
        line = explain("mechanism", "Воздушный клапан", article, "ru")
        self.assertIn("только при открытой заслонке", line)
        self.assertIn("на разности давлений", line)
        self.assertNotIn("свет", line)
        self.assertIsNone(explain("mechanism", "Солнечная батарея", article, "ru"))
        caveat = "В отличие от датчика, только зимой, принцип работы клапана основан на перепаде температур."
        self.assertEqual(explain("mechanism", "Клапан", caveat, "ru"), caveat)

    def test_causal_detail_must_match_the_preceding_devices_function(self):
        head = "Стабилизатор — устройство для поддержания нужного напряжения. "
        relevant = "Поддержание напряжения обеспечивается изменением сопротивления."
        self.assertEqual(explain("mechanism", "Стабилизатор", head + relevant, "ru"), relevant)
        unrelated = "Охлаждение жидкости обеспечивается вращением вентилятора."
        self.assertIsNone(explain("mechanism", "Стабилизатор", head + unrelated, "ru"))
        self.assertIsNone(explain("mechanism", "Стабилизатор", head, "ru"))

    def test_purpose_can_include_a_measurement_principle(self):
        lead = ("Указатель — прибор для определения уровня по положению поплавка в баке. "
                "Датчик посылает сигнал раз в минуту.")
        line = explain("mechanism", "Указатель", lead, "ru")
        self.assertIn("уровня", line)
        self.assertIn("положению поплавка в баке", line)
        self.assertNotIn("сигнал", line)
        purpose = explain("purpose", "Указатель", lead, "ru")
        self.assertIn("для определения уровня", purpose)


if __name__ == "__main__":
    unittest.main()
