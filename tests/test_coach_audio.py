import unittest
from unittest.mock import Mock, patch

import numpy as np

import coach_audio as mic


def voice(seconds):
    t = np.arange(int(seconds * mic.RATE)) / mic.RATE
    return (.05 * np.sin(2 * np.pi * 210 * t) + .03 * np.sin(2 * np.pi * 510 * t)).astype('f')


class InterviewAudioTests(unittest.TestCase):
    def test_language_preview_identifies_only_speech_and_cannot_submit_a_turn(self):
        import server

        handler = Mock(path="/api/coach/listen/language")
        handler._body.return_value = mic.wave_bytes(np.concatenate((np.zeros(8000), voice(1), np.zeros(8000))))
        with patch.object(server.local_whisper, "preview_language", return_value="en") as preview:
            server.TutorHandler._dispatch(handler, True)
            handler._json.assert_called_once_with({"language": "en"})
            handler._body.return_value = mic.wave_bytes(np.zeros(32000))
            server.TutorHandler._dispatch(handler, True)
            handler._json.assert_called_with({"language": None})
            self.assertEqual(preview.call_count, 1)

    def test_language_hint_goes_only_to_the_decoder_for_that_recording(self):
        import server

        handler = Mock(path="/api/coach/listen?language=ru&bilingual=yes&languageHint=en")
        handler._body.return_value = mic.wave_bytes(voice(1))
        with patch.object(server.local_whisper, "recognize") as decode, patch.object(mic, "listen") as listen:
            server.TutorHandler._dispatch(handler, True)
            listen.call_args.kwargs["recognizer"](b"full take", "ru", bilingual=True)
            decode.assert_called_once_with(b"full take", "ru", bilingual=True, language_hint="en")

    def test_bilingual_microphone_with_a_goal_reaches_the_recognizer(self):
        import server

        handler = Mock(path="/api/coach/listen?language=en&bilingual=yes&phase=interview&check=no"
                            "&topic=work&move=reason&goal_type=career&goal_move=plan")
        wav = mic.wave_bytes(voice(1))
        handler._body.return_value = wav
        with patch.object(mic, "listen", return_value={"text": "Tomorrow morning."}) as listen:
            server.TutorHandler._dispatch(handler, True)
        listen.assert_called_once_with(wav, "en", {"topic": "work", "move": "reason", "goal_type": "career",
                                                    "goal_move": "plan", "phase": "interview"},
                                       checking=False, bilingual=True, recognizer=server.local_whisper.recognize)
        handler._json.assert_called_once_with({"text": "Tomorrow morning."})

    def test_two_full_english_readings_can_verify_an_uncertain_answer(self):
        draft = {"source": "english-word-lattice", "heardLanguage": "en", "text": "I couldn't finish before dinner.",
                 "confirm": True, "firstPass": False, "confidence": .57}
        other = {**draft, "source": "extendedEnglish", "text": "I could not finish before dinner.",
                 "confidence": .03, "uncertainWords": [2]}
        state = {"phase": "interview", "move": "reason", "topic": "work"}
        for seconds in (3, 5):
            with self.subTest(seconds=seconds), patch.object(mic, "_continuous_answer",
                    side_effect=[None, other] if seconds == 3 else [other]), \
                    patch.object(mic, "_english", return_value=draft) as short:
                heard = mic.listen(mic.wave_bytes(voice(seconds)), "en", state)
                self.assertEqual(heard["text"], draft["text"])
                self.assertTrue(heard["firstPass"])
                self.assertEqual(short.call_count, 1)
        for changed in ({"text": "I could finish before dinner."}, {"uncertainWords": [1, 2, 3]},
                        {"partialExcerpt": True}, {"heardLanguage": "ru"}, {"source": "english-conversational-readback"}):
            self.assertFalse(mic._reconcile_english(draft, {**other, **changed})["firstPass"])
        self.assertFalse(mic._reconcile_english({**draft, "confidence": .23}, other)["firstPass"])

    def test_uncertain_second_decoder_can_keep_a_better_editable_draft(self):
        draft = {"source": "english-statement", "heardLanguage": "en", "text": "My sister makes pottery.",
                 "confirm": True, "firstPass": False, "confidence": .46}
        other = {**draft, "source": "extendedEnglish", "text": "My is a pot.", "confidence": .01}
        self.assertEqual(mic._reconcile_english(draft, other), draft)
        self.assertEqual(mic._reconcile_english(draft, {**other, "partialExcerpt": True})["text"], other["text"])

    def test_tempo_recheck_requires_both_complete_accepted_readings(self):
        draft = {"source": "english-statement", "text": "We both play guitar.",
                 "firstPass": True, "confidence": .75, "confirm": False}
        sound = voice(2)
        with patch.object(mic.starter, "prepare_mic", return_value=sound), \
                patch.object(mic, "_english", side_effect=[draft, draft]) as read:
            self.assertTrue(mic._tempo_verified(sound, (), draft["text"], draft["text"]))
            self.assertEqual(read.call_count, 2)
        for failed in ({"confirm": True}, {"partialExcerpt": True}, {"source": "personal"},
                       {"text": "We play guitar."}):
            with patch.object(mic.starter, "prepare_mic", return_value=sound), \
                    patch.object(mic, "_english", return_value={**draft, **failed}) as read:
                self.assertFalse(mic._tempo_verified(sound, (), draft["text"], draft["text"]))
                self.assertEqual(read.call_count, 1)
        with patch.object(mic, "_english") as read:
            self.assertFalse(mic._tempo_verified(sound, (), "I stayed four days.", "I stayed more days."))
            self.assertFalse(mic._tempo_verified(sound, (), "We both play guitar.", "She walks to school."))
            read.assert_not_called()

    def test_resuming_the_chat_starts_only_one_dictionary_warmup(self):
        with patch.object(mic, "_short_warmup_started", False), patch.object(mic.threading, "Thread") as thread:
            mic.warmup_short_answers()
            mic.warmup_short_answers()
            thread.assert_called_once()
            self.assertIs(thread.call_args.kwargs["target"], mic._load_short_answer_languages)
            thread.return_value.start.assert_called_once_with()

    def test_counts_inner_pause_without_counting_leading_and_trailing_silence(self):
        sound = np.concatenate([np.zeros(16000), voice(1.2), np.zeros(19200), voice(.6), np.zeros(32000)])
        info = mic.timing(sound, mic.activity(sound))
        self.assertEqual(info['durationSeconds'], 6.)
        self.assertAlmostEqual(info['spanSeconds'], 3., delta=.05)
        self.assertAlmostEqual(info['speakingSeconds'], 1.8, delta=.05)
        self.assertEqual(info['longPauses'], 1)
        self.assertAlmostEqual(info['longestPauseSeconds'], 1.2, delta=.05)

    def test_short_reply_survives_a_long_quiet_recording_but_a_click_does_not(self):
        sound = np.zeros(120 * mic.RATE, dtype='f')
        sound[mic.RATE] = .99
        self.assertFalse(mic.activity(sound))
        sound[55000:62840] = voice(.49)
        self.assertTrue(mic.activity(sound))

    def test_quiet_and_excessive_audio(self):
        self.assertEqual(mic.long_turn(mic.wave_bytes(np.zeros(mic.RATE))), {
            'durationSeconds': 1., 'spanSeconds': 0., 'speakingSeconds': 0., 'longPauses': 0,
            'longestPauseSeconds': 0., 'speechDetected': False, 'transcript': '', 'transcriptComplete': False})
        with self.assertRaises(ValueError):
            mic.long_turn(mic.wave_bytes(np.zeros((mic.LONG_SECONDS + 1) * mic.RATE)))

    def test_incomplete_long_transcription_never_looks_like_a_full_answer(self):
        sound = np.concatenate([voice(1), np.zeros(20000), voice(.75)])
        good = {'text': 'My home is nearby.', 'confidence': .95, 'heardLanguage': 'en'}
        with patch.object(mic, '_one', side_effect=[good, {'text': '', 'confidence': 0.}]):
            result = mic.long_turn(mic.wave_bytes(sound))
        self.assertTrue(result['speechDetected'])
        self.assertFalse(result['transcriptComplete'])
        self.assertEqual(result['transcript'], '')

    def test_confident_second_language_and_tentative_readback(self):
        with patch.object(mic, '_english', return_value={'text': '', 'confidence': 0.}), \
             patch.object(mic.russian_voice, 'recognize') as hear:
            hear.return_value = {'text': 'Что это значит?', 'confidence': .96}
            self.assertEqual(mic._one(b'', 'en', (), False, True)['heardLanguage'], 'ru')
            hear.return_value = {'text': 'Что это значит?', 'confidence': .83}
            self.assertTrue(mic._one(b'', 'en', (), False, True)['confirm'])

    def test_spoken_language_precedes_the_language_of_the_last_teacher_turn(self):
        with patch.object(mic.coach_language_id, 'language', return_value='ru'), \
             patch.object(mic.russian_voice, 'recognize', return_value={'text': '', 'confidence': 0.}), \
             patch.object(mic, '_english') as english:
            result = mic._one(b'', 'en', (), False, True, np.zeros(mic.RATE))
            self.assertEqual(result['text'], '')
            english.assert_not_called()

    def test_language_identifier_abstains_on_silence(self):
        self.assertIsNone(mic.coach_language_id.language(np.zeros(mic.RATE, dtype='f')))

    def test_english_retry_after_russian_turn_uses_recognized_language(self):
        sound = np.zeros(2 * mic.RATE, dtype="f")
        short = {"text": "", "confidence": 0., "heardLanguage": "en"}
        full = {"text": "I helped my aunt.", "firstPass": True, "heardLanguage": "en"}
        with patch.object(mic, "_continuous_answer", side_effect=[None, full]) as decode, \
             patch.object(mic, "_one", return_value=short):
            result = mic._listen(b"", sound, "ru", {"phase": "interview"}, False, True)
        self.assertEqual(result["text"], full["text"])
        self.assertEqual(decode.call_args.args[1], "en")

    def test_sustained_english_uses_a_single_tentative_reading(self):
        sound = np.zeros(8 * mic.RATE, dtype="f")
        draft = {"text": "We visited the coast.", "confirm": True, "firstPass": False, "confidence": .32}
        with patch.object(mic.starter, "prepare_mic", return_value=sound), \
                patch.object(mic.coach_language_id, "developed_probability", return_value=.1), \
                patch.object(mic.english_spelling, "observations", return_value=np.zeros((400,70))), \
                patch.object(mic.english_extended_speech, "recognize", return_value=draft) as review:
            result = mic._continuous_answer(sound, "en", True)
            self.assertEqual(result, {**draft, "heardLanguage": "en"})
            self.assertEqual(review.call_args.args[0].shape, (400,70))
        with patch.object(mic.starter, "prepare_mic", return_value=sound), \
                patch.object(mic.coach_language_id, "developed_probability", return_value=.98):
            self.assertIsNone(mic._continuous_answer(sound, "en", True))

    def test_long_turn_keeps_audible_clauses_and_checks_overlap(self):
        from english_passage import combine, windows
        rate = mic.RATE
        signal = np.ones(23*rate, dtype="f")
        parts = list(windows(signal, [(0,7*rate), (8*rate,15*rate), (16*rate,len(signal))]))
        self.assertEqual([(s,e) for s,e,_ in parts], [(0, int(7.5*rate)), (int(7.5*rate), int(15.5*rate)), (int(15.5*rate), 23*rate)])
        first = {"text":"i walked through the park","firstPass":True,"confidence":.9}
        last = {**first,"text":"the park was closed"}
        result = combine([(first,False), (last,True)])
        self.assertTrue(result["firstPass"])
        self.assertEqual(result["text"], "i walked through the park was closed")
        uncertain = combine([(first,False), ({"text":"", "confirm":True},True)])
        self.assertFalse(uncertain["firstPass"])
        self.assertTrue(uncertain["partialExcerpt"])
        self.assertTrue(uncertain["detailOnly"])
        self.assertFalse(combine([(first,False), (last,False)])["text"] == result["text"])

    def test_a_confident_start_cannot_confirm_an_uncertain_end_of_a_story(self):
        from english_passage import combine
        start = {"text": "we paid before we left town", "firstPass": True, "confidence": .87}
        ending = {"text": "they gave us the keys", "confirm": True, "confidence": .62}
        joined = combine([(start, False), (ending, False)])
        self.assertFalse(joined["firstPass"])
        self.assertTrue(joined["confirm"])
        self.assertLessEqual(joined["confidence"], .62)
        self.assertEqual(combine([(start, False)])["confidence"], .87)

    def test_overlapping_audio_only_collapses_the_same_spoken_occurrence(self):
        from english_passage import combine
        left = {"text": "I met my cousin", "firstPass": True, "confidence": .96,
                "_wordSpans": [(0, 5), (6, 14), (15, 21), (22, 42)]}
        same = {"text": "cousin after lunch", "firstPass": True, "confidence": .95,
                "_wordSpans": [(23, 41), (43, 57), (58, 75)]}
        joined = combine([(left, False), (same, True)])
        self.assertTrue(joined["firstPass"])
        self.assertEqual(joined["text"], "I met my cousin after lunch")
        later = {**same, "text": "my cousin drove home",
                 "_wordSpans": [(50, 55), (56, 70), (71, 84), (85, 101)]}
        uncertain = combine([(left, False), (later, True)])
        self.assertFalse(uncertain["firstPass"])
        self.assertIn("my cousin … my cousin", uncertain["draft"])

    def test_uncertain_window_retains_both_sides_in_the_editable_draft(self):
        from english_passage import combine
        first = {"text": "my aunt took a taxi", "firstPass": True, "confidence": .93}
        last = {"text": "the last bus had gone", "firstPass": True, "confidence": .95}
        joined = combine([(first, False), ({"text": "", "confirm": True}, False), (last, False)])
        self.assertEqual(joined["draft"], "my aunt took a taxi … the last bus had gone")
        self.assertFalse(joined["firstPass"])
        self.assertTrue(joined["detailOnly"])
        with patch.object(mic, "_continuous_answer", return_value=joined):
            wav = mic.wave_bytes(np.concatenate((np.zeros(mic.RATE), voice(2), np.zeros(mic.RATE))))
            timing = mic.long_turn(wav)
        self.assertEqual(timing["draft"], joined["draft"])
        self.assertEqual(timing["transcript"], "")
        self.assertFalse(timing["transcriptComplete"])

    def test_repeated_phrase_after_missing_window_survives_in_the_draft(self):
        from english_passage import combine
        first = {"text": "she said take your time", "firstPass": True, "confidence": .94}
        last = {"text": "take your time again", "firstPass": True, "confidence": .95}
        result = combine([(first, False), ({}, True), (last, True)])
        self.assertEqual(result["draft"], "she said take your time … take your time again")
        self.assertFalse(result["firstPass"])
        self.assertTrue(result["confirm"])

    def test_failed_worker_window_keeps_the_words_before_and_after_it(self):
        sound = voice(24)
        first = {"text": "my aunt took a taxi", "firstPass": True, "confidence": .95}
        last = {"text": "the last bus had gone", "firstPass": True, "confidence": .94}
        windows = [(i * 8 * mic.RATE, (i + 1) * 8 * mic.RATE, False) for i in range(3)]
        with patch.object(mic.starter, "prepare_mic", return_value=sound), \
             patch.object(mic.english_passage, "windows", return_value=windows), \
             patch.object(mic.english_spelling, "observations", return_value=np.zeros((400, 70))), \
             patch.object(mic.english_extended_speech, "recognize",
                          side_effect=[first, TimeoutError(), last]) as decode:
            result = mic._continuous_answer(sound, "en", False)
        self.assertEqual(decode.call_count, 3)
        self.assertEqual(result["draft"], "my aunt took a taxi … the last bus had gone")
        self.assertFalse(result["firstPass"])
        self.assertTrue(result["confirm"])

    def test_unavailable_worker_uses_the_numpy_reader_for_the_whole_short_take(self):
        import english_conversational_ctc
        sound = voice(7)
        expected = {"text": "we arrived on Friday", "confidence": .4, "confirm": True}
        with patch.object(mic.starter, "prepare_mic", return_value=sound), \
             patch.object(mic.english_spelling, "observations", return_value=np.zeros((350, 70))), \
             patch.object(mic.english_extended_speech, "recognize", side_effect=FileNotFoundError()), \
             patch.object(english_conversational_ctc, "review", return_value=expected) as legacy:
            result = mic._continuous_answer(sound, "en", False)
        self.assertEqual(result["text"], expected["text"])
        self.assertTrue(result["confirm"])
        self.assertIs(legacy.call_args.args[0], sound)

    def test_verified_fallback_uses_the_spoken_ielts_answer_limit(self):
        wav = mic.wave_bytes(voice(20))
        words = "We met again after work and took our children to the park. " * 10
        verified = {"text": words.strip(), "firstPass": True, "confidence": .96}
        state = {"topic": "home", "move": "reason", "phase": "discussion"}
        with patch.object(mic, "_continuous_answer", return_value=None), \
             patch.object(mic, "_passage", return_value=verified):
            self.assertEqual(mic.listen(wav, "en", state), verified)
            self.assertFalse(mic.listen(wav, "en", None)["text"])

    def test_only_quiet_pauses_are_shortened_for_the_decoder(self):
        from english_passage import speech_with_pauses
        sound = np.concatenate([voice(1), np.zeros(4*mic.RATE), voice(.8)])
        spans = [(0,mic.RATE), (5*mic.RATE,len(sound))]
        clipped = speech_with_pauses(sound,spans)
        np.testing.assert_array_equal(clipped[:mic.RATE], sound[:mic.RATE])
        np.testing.assert_array_equal(clipped[-int(.8*mic.RATE):], sound[5*mic.RATE:])
        self.assertEqual(len(clipped),round(2.3*mic.RATE))
        sound[3*mic.RATE:4*mic.RATE] = voice(1)*.02
        self.assertIs(speech_with_pauses(sound,spans),sound)

    def test_thinking_pause_joins_only_independently_verified_clauses(self):
        sound = np.concatenate((voice(1.7), np.zeros(16800), voice(1.8)))
        wav = mic.wave_bytes(sound)
        unsure = {'text': 'I like a thing.', 'confirm': True, 'confidence': .55, 'heardLanguage': 'en'}
        first = {'text': 'I like cycling.', 'firstPass': True, 'confidence': .91, 'heardLanguage': 'en'}
        last = {**first, 'text': 'It helps me relax.'}
        with patch.object(mic, '_one', side_effect=[unsure, first, last]):
            result = mic.listen(wav, 'en', None)
            self.assertTrue(result['firstPass'])
            self.assertEqual(result['text'], 'I like cycling. It helps me relax.')
        with patch.object(mic, '_one', side_effect=[unsure, first, {**last, 'confirm': True}]):
            self.assertEqual(mic.listen(wav, 'en', None), unsure)

    def test_live_interview_rechecks_both_sides_of_a_pause_after_a_tentative_whole_reading(self):
        wav = mic.wave_bytes(np.concatenate((voice(2.4), np.zeros(mic.RATE), voice(2.3))))
        state = {"topic": "home", "move": "reason", "phase": "interview"}
        first = {"text": "We went upstairs.", "firstPass": True, "heardLanguage": "en", "confidence": .95}
        last = {**first, "text": "We found the door locked."}
        draft = {"text": "We went upstairs and found a door locked.", "confirm": True, "confidence": .5,
                 "heardLanguage": "en", "firstPass": False}
        cases = (
            (draft, last, True),
            (draft, {**last, "text": "", "firstPass": False}, False),
            (draft, {**last, "confirm": True}, False),
            (draft, {**last, "heardLanguage": "ru"}, False),
            (draft, {**last, "partialExcerpt": True}, False),
            (draft, {**last, "text": "What is your name"}, False),
            ({**draft, "text": "We went upstairs and the door was never locked."}, last, False),
            ({**draft, "text": "We went upstairs on Monday and found a door locked."}, last, False),
        )
        for whole, second, accepted in cases:
            with self.subTest(whole=whole["text"], second=second), \
                 patch.object(mic, "_continuous_answer", side_effect=[whole, None, None]), \
                 patch.object(mic, "_one", side_effect=[first, second]) as hear, \
                 patch.object(mic, "_grounded_detail", side_effect=lambda result, *_: result):
                reply = mic.listen(wav, "en", state, bilingual=True)
                self.assertTrue(all(call.args[4] for call in hear.call_args_list))
                self.assertEqual(reply["firstPass"], accepted)
                if accepted:
                    self.assertEqual(reply["text"], first["text"] + " " + second["text"])
                else:
                    self.assertEqual(reply, whole)
