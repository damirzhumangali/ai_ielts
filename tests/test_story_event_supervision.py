import unittest

import torch

from scripts.train_story_reader import examples, loss, texts
from story_event_data import ROLES, _attach
from story_reader import WordPieces
from story_reader_net import SpanReader


class EventSupervisionTests(unittest.TestCase):
    def fixture(self):
        story = dict(id="en-test", turns=["Nora packed the coat. Eva wore the coat."], qa=[])
        annotations = dict(events=[
            dict(turn=0, anchor="packed", roles={"actor": "Nora", "object": "the coat"}),
            dict(turn=0, anchor="wore", roles={"actor": "Eva", "object": "the coat"}, stage="actual")],
            qa=[dict(q="What did Eva wear?", event=1, role="object", answer="the coat"),
                dict(q="Why did she wear it?", event=None, role="reason", answer=None)])
        return story, annotations

    def test_event_anchors_disambiguate_repeated_spans_and_backpropagate(self):
        story, annotation = self.fixture()
        _attach(story, annotation)
        vocab = WordPieces.train(texts([story]))
        known, missing = examples([story], vocab)
        exact, = [origin for gold, origin in zip(known.target, known.reading.origins) if gold]
        self.assertEqual(exact[1], story["turns"][0].rindex("the coat"))
        self.assertEqual(known.role, ROLES.index("object"))
        self.assertEqual(known.anchors.sum(), 1)
        self.assertEqual(missing.role, ROLES.index("reason"))
        self.assertFalse(missing.target.any())
        model = SpanReader(len(vocab.ids) + 2)
        loss(model, [known, missing]).backward()
        for layer in (model.ask_role, model.roles, model.event_word, model.stages):
            self.assertGreater(torch.linalg.vector_norm(layer.weight.grad), 0.)

    def test_untraceable_role_and_wrong_event_answer_raise(self):
        story, annotation = self.fixture()
        annotation["qa"][0]["answer"] = "the hat"
        with self.assertRaisesRegex(ValueError, "role span"):
            _attach(story, annotation)
        story, annotation = self.fixture()
        annotation["events"][0]["roles"]["actor"] = "No"
        with self.assertRaisesRegex(ValueError, "token-aligned"):
            _attach(story, annotation)
