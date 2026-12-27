"""Speech-wording checks: context-aware readings of tokens whose spoken form
depends on the sentence.

Uses a mocked model, never a real LLM or audio. Run with ``make speech-test``
or directly through uv.
"""

import os
import sys
import unittest
import unittest.mock
from unittest.mock import Mock

ROOT = os.path.dirname(os.path.dirname(__file__))
sys.path.insert(0, ROOT)

from tests.helpers import _patch_answer


class SpeechContextTests(unittest.TestCase):
    """Tokens whose reading depends on meaning are worded by the model, but only
    those tokens change, and never so that a number says a different value."""

    class _FakeLLM:
        def __init__(self, reply=None, error=None):
            self.additional_kwargs = {"num_predict": 256}
            self.reply, self.error, self.prompts, self.copies = reply, error, [], []

        def model_copy(self, update):
            copy = SpeechContextTests._FakeLLM(self.reply, self.error)
            copy.additional_kwargs = update["additional_kwargs"]
            copy.prompts = self.prompts
            self.copies.append(copy)
            return copy

        def chat(self, messages):
            self.prompts.append(messages[0].content)
            if self.error:
                raise self.error
            resp = Mock()
            resp.message = Mock()
            resp.message.content = self.reply
            return resp

    def test_flagged_tokens_take_the_model_reading(self):
        from jarvisrag.speech import _resolve_spoken_tokens

        llm = self._FakeLLM('{"1|2": "two", "2|ct.": "carat", "3|1903": "nineteen oh three"}')
        out = _resolve_spoken_tokens("A 2 ct. stone bought in 1903 for $1,903 at 5% off.", llm)
        self.assertEqual(out, "A two carat stone bought in nineteen oh three for $1,903 at 5% off.")
        # Money and percentages have one reading and are left to the fixed rules.
        self.assertNotIn("|$1,903]]", llm.prompts[0])
        self.assertNotIn("|5%]]", llm.prompts[0])

    def test_a_sentence_ending_word_keeps_its_full_stop(self):
        from jarvisrag.speech import _resolve_spoken_tokens

        llm = self._FakeLLM('{"1|trim.": "trim", "2|API": "A P I", "3|U.S.": "U S", "4|Army.": "Army"}')
        out = _resolve_spoken_tokens("It is the base trim. Use the API. Ask Dr. Smith in the U.S. Army.", llm)
        # A word said as itself ended its sentence; an expanded abbreviation or an
        # initialism mid-line did not.
        self.assertEqual(out, "It is the base trim. Use the A P I. Ask Doctor Smith in the U S Army.")

    def test_reading_under_another_marker_is_not_applied(self):
        from jarvisrag.speech import _resolve_spoken_tokens

        # The reply miscounts: "carat" is keyed to the number's marker.
        llm = self._FakeLLM('{"1|ct.": "carat", "2|1903": "nineteen oh three"}')
        self.assertEqual(_resolve_spoken_tokens("A 2 ct. stone.", llm), "A 2 ct. stone.")

    def test_a_citation_in_square_brackets_is_handled_like_one_in_parentheses(self):
        from jarvisrag.answer.display import _extract_source_references, _strip_citations_for_display
        from jarvisrag.speech import _spoken_response_text

        for answer in (
            "The rate is 1 percent of pay under FERS [Handbook_Chapter_50.pdf, page 45].",
            "The rate is 1 percent of pay under FERS [5 CFR 842.403; Handbook_Chapter_50.pdf, page 45].",
            "The rate is 1 percent of pay under FERS (Handbook_Chapter_50.pdf, page 45).",
        ):
            self.assertEqual(_strip_citations_for_display(answer), "The rate is 1 percent of pay under FERS.")
            self.assertEqual(_spoken_response_text(answer), "The rate is 1 percent of pay under FERS.")
            self.assertEqual(_extract_source_references(answer), ["Handbook_Chapter_50.pdf (page 45)"])
        # Brackets that name no file or page stay, and a file name may hold a
        # balanced bracket.
        tag = "It applies (irc) [MCP · example.org (IRC — cited) · live authoritative source · search]."
        self.assertEqual(_strip_citations_for_display(tag), tag)
        self.assertEqual(_extract_source_references("See report [final].pdf."), ["[final].pdf"])

    def test_a_citation_whose_file_name_holds_parentheses_is_removed_whole(self):
        from jarvisrag.answer.display import _strip_citations_for_display
        from jarvisrag.speech import _spoken_response_text

        answer = ("The limit rose from $5,050 in 2024 (Guide (2024 tax year, published 2025-01).pdf, page 37) "
                  "to $5,200 in 2025 (Guide (2025 tax year, published 2026-01).pdf, page 36).")
        expected = "The limit rose from $5,050 in 2024 to $5,200 in 2025."
        self.assertEqual(_strip_citations_for_display(answer), expected)
        self.assertEqual(_spoken_response_text(answer), expected)
        self.assertEqual(_strip_citations_for_display("Pay is $40 an hour (Resume (1).pdf, page 2)."),
                         "Pay is $40 an hour.")

    def test_a_source_name_with_spaces_or_quotes_is_replaced_whole(self):
        from jarvisrag.answer.display import _format_response_for_display
        from jarvisrag.speech import _spoken_response_text

        labels = ["Pay your bill _ Acme Bank.pdf, page 2", "Tax_Bill_2025.pdf", "Notes Final.docx"]
        names = ["Pay your bill _ Acme Bank.pdf", "Tax_Bill_2025.pdf", "Notes Final.docx"]
        for answer, expected in {
            # Ordinary words in a spaced name are part of the name, not prose.
            "The balance appears in Pay your bill _ Acme Bank.pdf, page 2 for May.":
                "The balance appears in the document for May.",
            # A quoted name goes with its quotes, and the article before it stays single.
            'The "Tax_Bill_2025.pdf" lists a total.': "The document lists a total.",
            'Both \u201cNotes Final.docx\u201d and Tax_Bill_2025.pdf agree.': "Both the documents agree.",
            # "that" is a conjunction here, not an article to fold.
            "It shows that Tax_Bill_2025.pdf, page 1 lists it.": "It shows that the document lists it.",
        }.items():
            printed = _format_response_for_display(answer, None, names)
            self.assertEqual(printed.split("\n\nReferences:")[0], expected, answer)
            self.assertNotIn('"', printed.split("References:")[1], answer)
            self.assertEqual(_spoken_response_text(answer, labels), expected, answer)

    def test_the_calculated_by_jarvis_tag_is_neither_spoken_nor_printed(self):
        from jarvisrag.answer.display import _format_response_for_display
        from jarvisrag.speech import _spoken_response_text

        answer = (
            "The increase from 2024 to 2025 is approximately 7.25 percent (Calculated by Jarvis), "
            "based on Tax_Bill_2025.pdf. The share is 32.65% [calculated by Jarvis]."
        )
        expected = "The increase from 2024 to 2025 is approximately 7.25 percent, based on the document. The share is 32.65%."
        self.assertEqual(_spoken_response_text(answer, ["Tax_Bill_2025.pdf"]), expected)
        printed = _format_response_for_display(answer, None, ["Tax_Bill_2025.pdf"])
        self.assertEqual(printed.split("\n\nReferences:")[0], expected)
        self.assertNotIn("Calculated by Jarvis", printed)

        # The model may copy the whole evidence label, description included.
        answer = (
            "It rose approximately 10.05 percent from 2024 to 2025 (Calculated by Jarvis: percentage increase "
            "from 2024 to 2025) and approximately 8.27 percent from 2025 to 2026 (Calculated by Jarvis; change "
            "from 2025 to 2026)."
        )
        expected = "It rose approximately 10.05 percent from 2024 to 2025 and approximately 8.27 percent from 2025 to 2026."
        self.assertEqual(_spoken_response_text(answer, []), expected)
        printed = _format_response_for_display(answer, None, [])
        self.assertNotIn("Calculated by Jarvis", printed)
        self.assertIn("10.05 percent", printed)
        self.assertIn("8.27 percent", printed)

    def test_a_source_page_is_listed_once_in_the_references(self):
        from jarvisrag.answer.display import _ensure_reference_lines

        # The prose writes "(page 2)", an evidence label ", page 2": one source page.
        self.assertEqual(
            _ensure_reference_lines(["Bill.pdf (page 2)"], ["Bill.pdf, page 2", "Bill.pdf", "Notes Final.docx, page 1"]),
            ["Bill.pdf (page 2)", "Notes Final.docx (page 1)"],
        )
        # Another page of the same file is still listed.
        self.assertEqual(
            _ensure_reference_lines(["Bill.pdf (page 2)"], ["Bill.pdf, page 3"]),
            ["Bill.pdf (page 2)", "Bill.pdf (page 3)"],
        )
        from jarvisrag.speech import _spoken_response_text

        answer = (
            "* No deduction is allowed for a home used as a residence [Section 12(a)].\n"
            "* An exception applies when it is used regularly [Section 12(c)(1)]:\n"
            " * As the principal place of business [Section 12(c)(1)(A)]\n"
            "The rule says [the owner] may deduct it, per 5 CFR 842.403."
        )
        self.assertEqual(_spoken_response_text(answer), (
            "No deduction is allowed for a home used as a residence.\n"
            "An exception applies when it is used regularly:\n"
            "As the principal place of business\n"
            "The rule says [the owner] may deduct it, per 5 CFR 842.403."
        ))

    def test_mcp_source_tags_are_not_spoken_and_typesetter_quotes_become_plain(self):
        from jarvisrag.speech import _spoken_response_text

        answer = (
            "A home office must be used ``regularly and exclusively'' for business "
            "[MCP · example.org (Statutes — cited) · live authoritative source · search-tool]. "
            "The cap is ''5,000'' under section 401(k)'' (MCP · example.org). "
            "It applies (MCP · example.org (Statutes — cited))."
        )
        self.assertEqual(
            _spoken_response_text(answer),
            'A home office must be used "regularly and exclusively" for business. '
            'The cap is "5,000" under section 401(k)". It applies.',
        )

    def test_a_double_mark_after_a_number_is_read_as_inches(self):
        from jarvisrag.speech import _spoken_response_text

        cases = {
            "It comes with 20'' tires.": "It comes with 20 inch tires.",
            "It has 20\u2019\u2019 Induction Wheels.": "It has 20 inch Induction Wheels.",
            "It has 20 \u2019\u2019 wheels and 19\u2032\u2032 rims.": "It has 20 inch wheels and 19 inch rims.",
            "He said \u2018\u2018call me\u2019\u2019 and \u201cdon\u2019t\u201d.": 'He said "call me" and \u201cdon\u2019t\u201d.',
            'It comes with 20" wheels.': "It comes with 20 inch wheels.",
            "It comes with 20 '' tires.": "It comes with 20 inch tires.",
            "The screen is 15\u2033.": "The screen is 15 inches.",
            "The wheels are 21''.": "The wheels are 21 inches.",
            'The door is 6\'8" tall.': "The door is 6 feet 8 inches tall.",
            "The lot is 40\u2032 wide.": "The lot is 40 feet wide.",
            # A mark that closes a quotation opened earlier stays a quotation mark.
            'The memo says "pay 20" today.': 'The memo says "pay 20" today.',
            # Years and decades keep their apostrophes.
            "Music of the '90s and 2026's budget.": "Music of the '90s and 2026's budget.",
        }
        for written, spoken in cases.items():
            self.assertEqual(_spoken_response_text(written), spoken, written)

    def test_message_ids_cited_from_source_labels_are_not_spoken(self):
        from jarvisrag.speech import _spoken_response_text

        labels = ["7c41d0e9b2fa4e6d8a13c5f0.emlx", "e5a2b9c07d3f61a84b2e9d17.emlx"]
        spoken = _spoken_response_text(
            "The insurer sent a renewal notice (7c41d0e9b2fa4e6d8a13c5f0, e5a2b9c07d3f61a84b2e9d17) in (2026).", labels
        )
        self.assertEqual(spoken, "The insurer sent a renewal notice in (2026).")

    def test_readings_survive_a_malformed_reply(self):
        from jarvisrag.speech import _resolve_spoken_tokens

        # A missing comma breaks the JSON; the well-formed pairs are still used.
        llm = self._FakeLLM('{"1|1903": "nineteen oh three" "2|and": "and", "3|1911": "nineteen eleven"}')
        self.assertEqual(
            _resolve_spoken_tokens("Won in 1903 and 1911.", llm), "Won in nineteen oh three and nineteen eleven."
        )

    def test_date_written_without_a_space_keeps_its_reading(self):
        from jarvisrag.speech import _reading_keeps_numbers

        self.assertTrue(_reading_keeps_numbers("29,2003,as", "twenty ninth, two thousand three, as"))
        self.assertTrue(_reading_keeps_numbers("1,500", "fifteen hundred"))
        self.assertFalse(_reading_keeps_numbers("29,2003", "twenty nine thousand three"))

    def test_reading_in_another_script_is_rejected(self):
        from jarvisrag.speech import _resolve_spoken_tokens

        llm = self._FakeLLM('{"1|Ph.D.": "pi \u0627\u0686 dee"}')
        self.assertEqual(_resolve_spoken_tokens("She has a Ph.D. now.", llm), "She has a Ph.D. now.")

    def test_roman_numerals_are_left_to_the_model(self):
        from jarvisrag.speech import _resolve_spoken_tokens

        llm = self._FakeLLM('{"1|II": "two", "2|VIII": "the eighth"}')
        self.assertEqual(_resolve_spoken_tokens("World War II; Henry VIII.", llm), "World War two; Henry the eighth.")
        # Without the model, the fixed rule keeps every numeral's value as a plain
        # number rather than guessing from a word list which ones are names.
        self.assertEqual(_resolve_spoken_tokens("Henry VIII ruled.", None), "Henry eight ruled.")
        self.assertEqual(_resolve_spoken_tokens("After World War II, Rocky IV.", None), "After World War two, Rocky four.")
        # Any well-formed I/V/X numeral, not a fixed handful.
        self.assertEqual(_resolve_spoken_tokens("Louis XIV and Pius IX.", None), "Louis fourteen and Pius nine.")
        # Letters and abbreviations that only look like numerals are left alone.
        for text in ("Malcolm X spoke.", "Washington DC grew.", "Vitamin C helps.", "Henry XVX ruled."):
            self.assertEqual(_resolve_spoken_tokens(text, None), text)

    def test_reading_that_changes_a_number_is_rejected(self):
        from jarvisrag.speech import _resolve_spoken_tokens

        llm = self._FakeLLM('{"1|370": "thirty seven"}')
        self.assertEqual(_resolve_spoken_tokens("Flight 370 departs.", llm), "Flight 370 departs.")

    def test_fixed_rules_run_first_and_stand_when_the_model_fails(self):
        from jarvisrag.speech import _resolve_spoken_tokens

        for llm in (self._FakeLLM("not json"), self._FakeLLM(error=RuntimeError("down")), None):
            self.assertEqual(_resolve_spoken_tokens("Dr. Smith filed in 1903.", llm), "Doctor Smith filed in 1903.")

    def test_without_the_model_a_number_is_not_guessed_to_be_money(self):
        # Whether a bare number is money is a question of meaning, decided by the
        # context step; a word such as "tax" in the sentence does not make it so.
        from jarvisrag.speech import _normalize_spoken_semantics

        spoken = _normalize_spoken_semantics("The tax table has 1,250 rows.")
        self.assertNotIn("dollars", spoken)
        self.assertIn("rows", spoken)

    def test_shared_model_settings_are_never_changed(self):
        from jarvisrag.speech import _resolve_spoken_tokens

        llm = self._FakeLLM('{"1|1903": "nineteen oh three"}')
        _resolve_spoken_tokens("Built in 1903.", llm)
        self.assertEqual(llm.additional_kwargs, {"num_predict": 256})
        self.assertGreater(llm.copies[0].additional_kwargs["num_predict"], 0)

    def test_answer_is_worded_on_the_speech_thread_only_when_spoken(self):
        import jarvisrag.answer.pipeline as ans

        tts = Mock()
        with _patch_answer("_resolve_spoken_tokens", return_value="worded") as resolve:
            ans._speak_answer(tts, object(), "Built in 1903.")
            resolve.assert_not_called()
            deferred = tts.speak.call_args.args[0]
            self.assertEqual(deferred(), "worded")
            ans._speak_answer(ans.SilentSpeaker(), object(), "Built in 1903.")
        resolve.assert_called_once()


class ChatterboxPlaybackTests(unittest.TestCase):
    """Chatterbox starts speaking with the first chunk, joins whatever arrives
    meanwhile, and never replays an answer that was partly heard."""

    def _speaker(self, script):
        """A speaker whose worker replies with ``script``: a list of rounds,
        each the events that arrive before the next playback finishes."""
        import queue
        import threading
        from jarvisrag.speech import chatterbox

        speaker = chatterbox.ChatterboxSpeaker.__new__(chatterbox.ChatterboxSpeaker)
        speaker._lock, speaker._request_id, speaker._closed = threading.Lock(), 0, False
        speaker._events, speaker.played = queue.Queue(), []
        rounds = iter(script)

        def deliver():
            for event in next(rounds, []):
                speaker._events.put(event)

        speaker._send = lambda payload: deliver()
        speaker._play = lambda path: (speaker.played.append(path), deliver()) and True
        speaker._discard = lambda path: None
        speaker._worker_alive = lambda: True
        speaker._worker_failure_detail = lambda: "stopped"
        return speaker

    @staticmethod
    def _chunk(n):
        return {"id": 1, "event": "chunk", "path": f"c{n}.wav"}

    def _render(self, speaker):
        from jarvisrag.speech import chatterbox
        with unittest.mock.patch.object(chatterbox, "_concatenate_wavs", lambda paths: "+".join(paths)), \
                unittest.mock.patch.object(chatterbox, "_notice", lambda message: None):
            return speaker._render_utterance("A long answer in several chunks.")

    def test_first_chunk_plays_before_the_rest_are_ready_and_the_rest_play_joined(self):
        done = {"id": 1, "event": "done"}
        speaker = self._speaker([[self._chunk(1)], [self._chunk(2), self._chunk(3), done]])
        self.assertTrue(self._render(speaker))
        self.assertEqual(speaker.played, ["c1.wav", "c2.wav+c3.wav"])

    def test_a_one_chunk_answer_plays_once(self):
        speaker = self._speaker([[self._chunk(1), {"id": 1, "event": "done"}]])
        self.assertTrue(self._render(speaker))
        self.assertEqual(speaker.played, ["c1.wav"])

    def test_a_failure_after_words_were_heard_is_not_replayed(self):
        error = {"id": 1, "event": "error", "message": "boom"}
        speaker = self._speaker([[self._chunk(1)], [error]])
        self.assertTrue(self._render(speaker))  # True: no fallback voice repeats the answer
        self.assertEqual(speaker.played, ["c1.wav"])

    def test_a_failure_before_any_audio_still_falls_back(self):
        speaker = self._speaker([[{"id": 1, "event": "error", "message": "boom"}]])
        with self.assertRaises(RuntimeError):
            self._render(speaker)

    def test_nothing_is_worded_or_spoken_after_the_session_closes(self):
        import threading
        from jarvisrag.speech import chatterbox

        closed = chatterbox.ChatterboxSpeaker.__new__(chatterbox.ChatterboxSpeaker)
        closed._closed, closed._ready = True, threading.Event()
        closed._ready.set()
        closed._fallback, closed._fallback_factory = None, unittest.mock.Mock()
        wording = unittest.mock.Mock(return_value="An answer queued before exit.")
        closed._speak_async(wording)
        closed._render("An answer already worded.")
        wording.assert_not_called()
        closed._fallback_factory.assert_not_called()  # no Kokoro after exit

        # Closing mid-answer stops the worker; that must not read as a failure
        # that restarts it.
        speaker = self._speaker([[self._chunk(1), self._chunk(2)]])
        def play_then_close(path):
            speaker.played.append(path)
            speaker._closed = True
            speaker._events.put(None)  # the worker has shut down
            return True
        speaker._play = play_then_close
        speaker._worker_alive = lambda: False
        speaker._restart_worker = unittest.mock.Mock()
        self.assertTrue(self._render(speaker))
        speaker._restart_worker.assert_not_called()

    def test_playback_waits_until_the_audio_in_hand_outlasts_the_rest_of_the_synthesis(self):
        def chunk(n, seconds, chars, remaining, elapsed):
            return dict(self._chunk(n), seconds=seconds, chars=chars, remaining_chars=remaining, elapsed=elapsed)

        done = {"id": 1, "event": "done"}
        speaker = self._speaker([
            # 3 s of audio, but the other 450 chars need ~18 s at this speed: hold.
            [chunk(1, 3.0, 50, 450, 2.0)],
            # 13 s in hand against ~9 s still to synthesize: play both now.
            [chunk(2, 10.0, 150, 300, 6.0)],
            [chunk(3, 9.0, 150, 150, 10.0), chunk(4, 9.0, 150, 0, 14.0), done],
        ])
        # Each wait for the worker delivers its next chunk, as if just synthesized.
        speaker._next_event = lambda timeout: (speaker._events.empty() and speaker._send(None), speaker._events.get(timeout=5))[1]
        self.assertTrue(self._render(speaker))
        self.assertEqual(speaker.played, ["c1.wav+c2.wav", "c3.wav+c4.wav"])


if __name__ == "__main__":
    unittest.main()
