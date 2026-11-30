import json
import unittest
from unittest.mock import patch
from urllib.error import URLError
from urllib.parse import parse_qs, urlsplit

import coach_web
import server


FORMAT_PAGE = """
<main><p>Time allowed: 11–14 minutes</p><p>Number of parts: 3</p>
<p>Fluency and coherence</p><p>Lexical resource</p>
<p>Grammatical range and accuracy</p><p>Pronunciation</p>
<p>You have one minute to prepare your talk.</p>
<p>Use the notes to keep talking for 2 minutes.</p>
<p>Part 2 lasts 3–4 minutes, including the preparation time.</p></main>
"""


def turn(previous, text, selection="browser", **fields):
    return server.coach_turn(text, previous["memory"], previous["coachState"], previous["language"],
                             auto_language=True, web_selection=selection, **fields)


def article(title, entity):
    return json.dumps({"query": {"pages": [{"pageid": 381, "title": title,
                                            "pageprops": {"wikibase_item": entity}}]}})


def claim(entity, rank, *, ended=False):
    return {"rank": rank, "qualifiers": {"P582": [{}]} if ended else {},
            "mainsnak": {"snaktype": "value", "datavalue": {"value": {"id": entity}}}}


class WebLessonTests(unittest.TestCase):
    def setUp(self):
        self.start = server.start_coach("en")
        reader = patch.object(coach_web, "_read", side_effect=AssertionError("Unexpected external request"))
        self.read = reader.start()
        self.addCleanup(reader.stop)

    def test_browser_plan_only_contains_topic_and_search_options(self):
        start = turn(self.start, "My older sister collects marbles.")
        for text, host, term in (
            ("Поищи, какая столица Казахстана?", "ru.wikipedia.org", "Казахстана"),
            ("Look up who wrote Frankenstein.", "en.wikipedia.org", "Frankenstein"),
            ("Что такое ледник?", "ru.wikipedia.org", "ледник"),
            ("What is a volcano?", "en.wikipedia.org", "a volcano"),
            ("Who wrote Frankenstein?", "en.wikipedia.org", "Frankenstein"),
            ("Какая столица Казахстана?", "ru.wikipedia.org", "Казахстана"),
            ("Which country is Petra in?", "en.wikipedia.org", "Petra"),
            ("Что такое photosynthesis?", "en.wikipedia.org", "photosynthesis"),
            ("What is Гольфстрим?", "ru.wikipedia.org", "Гольфстрим"),
            ("Сэм, можешь объяснить своими словами, что такое ледник?", "ru.wikipedia.org", "ледник"),
            ("Could you explain in plain English what a glacier is?", "en.wikipedia.org", "a glacier"),
        ):
            with self.subTest(text=text):
                reply = turn(start, text, history=[{"role": "user", "text": "My sister is called Jane."}])
                self.assertEqual(set(reply), {"webLookup"})
                url = urlsplit(reply["webLookup"])
                self.assertEqual((url.scheme, url.netloc, url.path), ("https", host, "/w/api.php"))
                options = parse_qs(url.query)
                self.assertEqual(options["srsearch"], [term])
                self.assertEqual(options["srlimit"], ["1"])
                self.assertNotRegex(url.query.lower(), "sister|marbles|jane")
        self.read.assert_not_called()

    def test_refuses_invalid_browser_selection(self):
        for bad in (True, False, 0, -2, 2**34, 1.7, {}, [], "381", "a page"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                turn(self.start, "Look up who wrote Frankenstein.", bad)
        self.read.assert_not_called()

    def test_followup_refers_to_article_and_reads_it_in_the_language_of_the_question(self):
        prior = {"subject": "Термометр", "kind": "definition", "language": "ru"}
        followup = coach_web.question("What is it used for?", prior, automatic=True)
        self.assertEqual((followup.kind, followup.subject, followup.source_language, followup.language),
                         ("purpose", "Термометр", "ru", "en"))
        self.read.side_effect = [
            json.dumps({"query": {"pages": [{"title": "Термометр", "langlinks": [{"title": "Thermometer"}]}]}}),
            json.dumps({"query": {"search": [{"pageid": 302}]}}),
            json.dumps({"query": {"pages": [{"title": "Thermometer", "extract": "A thermometer is used to measure temperature."}]}}),
        ]
        text, sources = coach_web.answer(followup, 207)
        self.assertIn("temperature", text)
        self.assertEqual(sources[0]["url"], "https://en.wikipedia.org/wiki/Thermometer")

    def test_verified_wikidata_fact_uses_only_current_preferred_property_and_cites_it(self):
        # A title alone does not establish a capital. The candidates include an
        # ended capital, a lower rank and a deprecated statement for this country.
        property_data = {"claims": {"P36": [claim("Q40588", "normal", ended=True), claim("Q1", "deprecated"),
                                            claim("Q2", "normal"), claim("Q1520", "preferred")]}}

        def capital_source(url):
            parts = urlsplit(url)
            args = parse_qs(parts.query)
            if parts.hostname == "ru.wikipedia.org":
                self.assertEqual(args["pageids"], ["381"])
                return article("Казахстан", "Q232")
            self.assertEqual(parts.hostname, "www.wikidata.org")
            if args["action"] == ["wbgetclaims"]:
                self.assertEqual((args["property"], args["entity"]), (["P36"], ["Q232"]))
                return json.dumps(property_data)
            self.assertEqual((args["action"], args["ids"]), (["wbgetentities"], ["Q1520"]))
            return json.dumps({"entities": {"Q1520": {"labels": {"ru": {"value": "Астана"}}}}})

        self.read.side_effect = capital_source
        page = turn(self.start, "Найди, какая столица Казахстана?", 381)
        self.assertIn("Астана", page["text"])
        self.assertEqual(page["voiceText"], page["text"])
        self.assertEqual([urlsplit(s["url"]).hostname for s in page["sources"]], ["ru.wikipedia.org", "www.wikidata.org"])
        self.assertEqual(page["coachState"], self.start["coachState"])
        self.assertEqual(page["memory"]["webTopic"]["subject"], "Казахстана")
        short = turn(page, "А можно проще?", 381)
        self.assertIn("Астана", short["text"])
        self.assertLess(len(short["text"]), len(page["text"]))
        self.assertEqual(short["coachState"], page["coachState"])

    def test_different_subject_and_ambiguous_results_do_not_become_facts(self):
        prompt = "Look up who wrote Frankenstein."
        self.read.side_effect = [article("The Last Man", "Q111")]
        wrong = turn(self.start, prompt, 381)
        self.assertNotIn("wrote", wrong["text"])
        self.assertEqual(self.read.call_count, 1)
        self.read.reset_mock()
        self.read.side_effect = [json.dumps({"query": {"pages": [
            {"pageid": 381, "title": "Frankenstein", "pageprops": {"disambiguation": ""}}]}})]
        ambiguous = turn(self.start, prompt, 381)
        self.assertNotIn("wrote", ambiguous["text"])
        self.assertEqual(ambiguous["sources"], [])
        self.assertEqual(self.read.call_count, 1)

    def test_miss_and_network_failure_never_supply_a_fact_or_a_citation(self):
        question = "Look up who wrote Frankenstein."
        self.read.side_effect = [json.dumps({"query": {"search": []}}), URLError("offline")]
        no_match = turn(self.start, question, "server")
        offline = turn(self.start, question, "server")
        self.assertNotEqual(offline["text"], no_match["text"])
        for reply in (no_match, offline):
            self.assertTrue(reply["text"])
            self.assertEqual(reply["sources"], [])
            self.assertNotIn("wrote", reply["text"])
            self.assertNotIn("webTopic", reply["memory"])
            self.assertEqual(reply["coachState"], self.start["coachState"])

    def test_official_page_answers_in_both_languages_with_simpler_followup(self):
        self.read.side_effect = None
        self.read.return_value = FORMAT_PAGE
        answers = [
            ("Сколько длится IELTS Speaking?", r"11.*14"),
            ("How long is IELTS Speaking Part 2?", r"3.*4"),
            ("How many minutes to prepare for IELTS Speaking Part 2?", r"(?i)(?:one|1) minute"),
            ("Какие критерии оценивания IELTS Speaking?", r"(?i)грамматик"),
        ]
        for text, fact in answers:
            with self.subTest(text=text):
                answer = turn(self.start, text)
                self.assertRegex(answer["text"], fact)
                self.assertEqual([source["url"] for source in answer["sources"]], [coach_web.IELTS])
                self.assertEqual(answer["coachState"], self.start["coachState"])
        simpler = turn(answer, "Объясни попроще")
        self.assertRegex(simpler["text"], r"(?i)произношени")
        self.assertNotEqual(simpler["text"], answer["text"])
        english_followup = turn(simpler, "Can you explain it more simply?")
        self.assertEqual(english_followup["language"], "en")
        self.assertIn("pronunciation", english_followup["voiceText"].lower())
        self.assertEqual(english_followup["coachState"], self.start["coachState"])
        resume = turn(english_followup, "I grew up in a small fishing village.")
        self.assertNotIn("webTopic", resume["memory"])
        self.assertEqual(resume["coachState"]["practice"]["samples"], ["I grew up in a small fishing village."])
        for call in self.read.call_args_list:
            self.assertEqual(call.args, (coach_web.IELTS,))

    def test_distinguishes_time_spent_speaking_from_whole_part_two(self):
        self.read.side_effect = None
        self.read.return_value = FORMAT_PAGE
        reply = turn(self.start, "How long do I speak in IELTS Part 2?")
        self.assertRegex(reply["text"], r"(?i)\b(two|2) minutes?")
        self.assertNotRegex(reply["text"], "3[–-]4")

    def test_duration_depends_on_readable_page_content(self):
        self.read.side_effect = None
        self.read.return_value = "<p>Number of parts: 2</p><p>Time allowed: 17–19 minutes</p>"
        question = "How long is IELTS Speaking?"
        changed = turn(self.start, question)
        self.assertRegex(changed["text"], r"17.*19")
        self.assertNotIn("14", changed["text"])
        self.read.return_value = "<script>Time allowed: 17–19 minutes</script><p>Number of parts: 2</p>"
        missing = turn(self.start, question)
        self.assertNotRegex(missing["text"], r"\d")
        self.assertEqual([source["url"] for source in missing["sources"]], [coach_web.IELTS])

    def test_other_exam_facts_do_not_get_the_duration_of_speaking(self):
        self.read.side_effect = None
        self.read.return_value = FORMAT_PAGE
        for text in ("How long is IELTS Writing?", "Сколько стоит IELTS?",
                     "How many questions are there in IELTS Speaking?", "How long should I prepare for IELTS?"):
            with self.subTest(text=text):
                reply = turn(self.start, text)
                self.assertNotRegex(reply.get("text", ""), r"(?i)11.*14|one minute|одну минуту")

    def test_exam_does_not_consult_public_sources_for_personal_stories_and_recall(self):
        for words in ("I grew up near a glacier, and my sister still lives there.",
                      "Вчера я положил телефон в холодильник и искал его полчаса.",
                      "What is my favourite colour?", "How did I describe my childhood?", "What is my IELTS band score?",
                      "How long was my IELTS Speaking answer about my grandma?",
                      "Какая была длительность моего ответа в IELTS Speaking?"):
            with self.subTest(words=words):
                reply = turn(self.start, words, history=[{"role": "user", "text": "My favourite colour is green."}])
                self.assertIn("text", reply)
                self.assertNotEqual(reply["source"], "web")
        self.read.assert_not_called()


if __name__ == "__main__":
    unittest.main()
