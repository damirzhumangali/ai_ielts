import socket
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import english_extended_speech as decoder


class DecoderTransportTests(unittest.TestCase):
    def setUp(self):
        self.client, self.peer = socket.socketpair()
        self.addCleanup(self.client.close)
        self.addCleanup(self.peer.close)
        self.client.setblocking(False)
        self.process = SimpleNamespace(stdin=self.client, stdout=self.client)

    def test_deadline_includes_blocked_write(self):
        self.client.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 4096)
        with patch.object(decoder, "_TIMEOUT", .08), self.assertRaises(TimeoutError):
            decoder._exchange(self.process, bytes(1008 * 70 * 4))

    def test_deadline_includes_unfinished_json_line(self):
        self.peer.sendall(b'{"text":')
        with patch.object(decoder, "_TIMEOUT", .08), self.assertRaises(TimeoutError):
            decoder._exchange(self.process, b"request")

    def test_invalid_worker_responses_are_transport_errors(self):
        self.peer.sendall(b'{}\n')
        with self.assertRaises(ConnectionError):
            decoder._exchange(self.process, b"request")


class AcousticWordRevisionTests(unittest.TestCase):
    def test_word_replacement_cannot_confirm_an_answer(self):
        draft = {"text": "my brother came", "firstPass": False, "confirm": True,
                 "acousticWordRevision": {"anchor": "my brother came", "text": "my brother called"}}
        result = decoder.finish_word_choice(draft, 120)
        self.assertEqual(result["text"], "my brother called")
        self.assertTrue(result["confirm"])
        self.assertFalse(result["firstPass"])
        self.assertNotIn("acousticWordRevision", result)

    def test_revision_is_bound_to_its_original_draft(self):
        draft = {"text": "I went home", "firstPass": False,
                 "acousticWordRevision": {"anchor": "I went there", "text": "I went twice"}}
        self.assertEqual(decoder.finish_word_choice(draft, 120),
                         {"text": "I went home", "firstPass": False})
