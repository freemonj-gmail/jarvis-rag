"""Focused tests for interactive Ctrl-C request cancellation."""

import io
import os
import sys
from contextlib import redirect_stdout
from unittest.mock import patch

ROOT = os.path.dirname(os.path.dirname(__file__))
sys.path.insert(0, ROOT)

import Jarvis
from jarvisrag.iotools import Spinner


class RecordingTTS:
    def __init__(self) -> None:
        self.goodbye_calls = 0
        self.cleanup_calls = 0

    def say_goodbye(self) -> None:
        self.goodbye_calls += 1

    def cleanup(self) -> None:
        self.cleanup_calls += 1


class RuntimeStub:
    def __init__(self) -> None:
        self.tts = RecordingTTS()


def run_tests() -> None:
    runtime = RuntimeStub()
    queries = iter(("cancel this", "continue", "exit"))
    prior_turns: list[dict[str, object]] = []
    prompts: list[str] = []

    def next_query(prompt: str) -> str:
        prompts.append(prompt)
        return next(queries)

    def fake_handle_query(
        query: str,
        _runtime: object,
        prior_turn: dict[str, object],
    ) -> dict[str, object]:
        del _runtime
        prior_turns.append(dict(prior_turn))
        if query == "cancel this":
            raise KeyboardInterrupt
        return {"user_query": query, "response_text": "completed"}

    output = io.StringIO()
    with (
        patch.object(Jarvis, "build", return_value=runtime),
        patch.object(Jarvis, "read_user_query", side_effect=next_query),
        patch.object(Jarvis, "handle_query", side_effect=fake_handle_query),
        redirect_stdout(output),
    ):
        assert Jarvis.main([]) == 0

    rendered = output.getvalue()
    assert "Current request cancelled" in rendered
    assert prior_turns == [{}, {}], "a cancelled turn must not replace conversation state"
    assert prompts == ["\n\nYou: "] * 3
    assert runtime.tts.goodbye_calls == 1
    assert runtime.tts.cleanup_calls == 1

    input_runtime = RuntimeStub()
    input_events = iter((KeyboardInterrupt(), "exit"))
    input_prompts: list[str] = []

    def fake_read(prompt: str) -> str:
        input_prompts.append(prompt)
        event = next(input_events)
        if isinstance(event, BaseException):
            raise event
        return event

    input_output = io.StringIO()
    with (
        patch.object(Jarvis, "build", return_value=input_runtime),
        patch.object(Jarvis, "read_user_query", side_effect=fake_read),
        redirect_stdout(input_output),
    ):
        assert Jarvis.main([]) == 0

    assert "Input cancelled" in input_output.getvalue()
    assert input_prompts == ["\n\nYou: "] * 2
    assert input_runtime.tts.cleanup_calls == 1

    blank_runtime = RuntimeStub()
    blank_inputs = iter(("", "   ", "\n\t\n", "real question", "exit"))
    blank_prompts: list[str] = []
    handled: list[str] = []

    def read_blank(prompt: str) -> str:
        blank_prompts.append(prompt)
        return next(blank_inputs)

    def record_query(
        query: str,
        _runtime: object,
        _prior_turn: dict[str, object],
    ) -> dict[str, object]:
        handled.append(query)
        return {"user_query": query}

    with (
        patch.object(Jarvis, "build", return_value=blank_runtime),
        patch.object(Jarvis, "read_user_query", side_effect=read_blank),
        patch.object(Jarvis, "handle_query", side_effect=record_query),
        redirect_stdout(io.StringIO()),
    ):
        assert Jarvis.main([]) == 0

    assert handled == ["real question"], "blank input must re-prompt, not be answered"
    assert blank_prompts == ["\n\nYou: "] * 5

    spinner_output = io.StringIO()
    try:
        with Spinner("Synthesizing", stream=spinner_output):
            raise KeyboardInterrupt
    except KeyboardInterrupt:
        pass
    else:
        raise AssertionError("Spinner swallowed KeyboardInterrupt")
    spinner_text = spinner_output.getvalue()
    assert "Cancelled after" in spinner_text
    assert "✓" not in spinner_text

    print("Ctrl-C cancellation tests passed")


def run_input_tests() -> None:
    import tempfile

    from jarvisrag.iotools import read_user_query

    def read(*typed: str) -> tuple[str, str]:
        out = io.StringIO()
        with patch("builtins.input", side_effect=list(typed)), redirect_stdout(out):
            return read_user_query("You: "), out.getvalue()

    # Terminal.app's bracketed-paste end marker lands before the typed ">>>";
    # left in, the block never closed and the markers joined the question.
    text, _ = read("<<<", "\x1b[200~## About the role", "Build products.", "\x1b[201~>>>")
    assert text == "## About the role\nBuild products.", text

    text, shown = read("<<<", ">>>")
    assert text == "" and "Nothing was captured" in shown, shown

    with tempfile.NamedTemporaryFile("w", suffix=" notes.md", delete=False) as handle:
        handle.write("A long job description.\n")
    try:
        dragged = handle.name.replace(" ", "\\ ") + " "  # as Terminal.app drops a file
        text, shown = read(dragged)
        assert text == "A long job description." and "as your question" in shown, (text, shown)
        text, _ = read(f"'{handle.name}' How well do I fit?")
        assert text == "A long job description.\n\nHow well do I fit?", text
    finally:
        os.unlink(handle.name)

    # A question that merely starts with "/" is not a file.
    text, _ = read("/etc is it a folder?")
    assert text == "/etc is it a folder?", text

    print("Input reading tests passed")


if __name__ == "__main__":
    run_tests()
    run_input_tests()