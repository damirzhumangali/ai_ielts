import unittest
from unittest.mock import patch

import english_spoken_readback as reader


class ConnectedSpeechTests(unittest.TestCase):
    def with_excerpt(self, excerpt):
        draft = {"text": "A tentative full answer.", "confirm": True, "firstPass": False, "excerpt": excerpt}
        options = [(excerpt, -2.0), ("and " + excerpt, -3.0)]
        with patch.object(reader, "models", return_value=({}, {})), \
                patch.object(reader.letters, "log_probabilities", return_value=[]), \
                patch.object(reader.phones, "lexicon"), patch.object(reader.phones, "decode", return_value=options):
            return reader.review(draft, [], [], [])

    def test_supported_place_and_duration_can_prompt_a_followup(self):
        result = self.with_excerpt("boston for three years")
        self.assertTrue(result["partialExcerpt"])
        self.assertFalse(result["firstPass"])

    def test_no_followup_over_an_unfinished_clause(self):
        for dangling in ("i love the way you", "little money i", "we should hire"):
            result = self.with_excerpt(dangling)
            self.assertNotIn("partialExcerpt", result)
            self.assertTrue(result["confirm"])
            self.assertFalse(result["firstPass"])
