import io
import unittest
import wave

import numpy as np

import ru_question_language
import ru_word_acoustic as acoustic


class RussianConnectedWordsTests(unittest.TestCase):
    def test_silence_has_no_acoustic_proposal(self):
        with io.BytesIO() as output:
            with wave.open(output, "wb") as wav:
                wav.setparams((1, 2, 16000, 0, "NONE", ""))
                wav.writeframes(bytes(16000))
            self.assertFalse(acoustic.recognize(output.getvalue())["text"])

    def test_viterbi_preserves_slot_words_and_negation(self):
        for line in ("Как мне стать инженером?", "Я не хочу играть в шахматы."):
            words = ru_question_language._strip_punctuation(line)
            labels = [0]
            for word in words:
                labels.extend(acoustic.phones(word))
                labels.append(0)
            ids = np.repeat(labels, 5)
            frames = np.full((len(ids), len(acoustic.LABELS)), -7., dtype="f")
            frames[np.arange(len(ids)), ids] = -.05
            result = acoustic.recognize_from_scores(frames)
            self.assertEqual(result["text"], line)
            self.assertTrue(result["firstPass"])

    def test_trained_weights_use_only_project_runtime(self):
        obs = np.zeros((20, 70), dtype="f")
        scores = acoustic.emissions(obs, acoustic._model())
        self.assertEqual(scores.shape, (20, len(acoustic.LABELS)))
        np.testing.assert_allclose(np.exp(scores).sum(axis=1), 1., atol=2e-5)


if __name__ == "__main__":
    unittest.main()
