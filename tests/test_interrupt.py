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


def _at_terminal(*sends: bytes, prompt: str = "You: ") -> tuple[str, str, bool]:
    """Run read_user_query in a child on a pseudo-terminal, send ``sends`` one by
    one (each after the child is waiting), and return (result, terminal output,
    terminal settings restored). The result is "EOF-exit" style text, or
    "<KeyboardInterrupt>"."""
    import json
    import pty
    import select
    import tempfile
    import termios
    import time

    from jarvisrag.iotools import read_user_query

    result_file = tempfile.NamedTemporaryFile(suffix=".json", delete=False).name
    # The kernel sets PENDIN itself when a program returns the terminal to line
    # mode; it is not a setting the reader changed.
    pending_flag = getattr(termios, "PENDIN", 0)

    def settings() -> list:
        attrs = termios.tcgetattr(0)
        attrs[3] &= ~pending_flag
        return attrs

    pid, fd = pty.fork()
    if pid == 0:  # child: stdin/stdout are the terminal
        before = settings()
        try:
            value = read_user_query(prompt)
        except KeyboardInterrupt:
            value = "<KeyboardInterrupt>"
        with open(result_file, "w", encoding="utf-8") as handle:
            json.dump({"value": value, "restored": settings() == before}, handle)
        os._exit(0)

    output = b""

    def drain(seconds: float) -> None:
        nonlocal output
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            # select before read: the child may be waiting for input, not writing.
            ready, _, _ = select.select([fd], [], [], 0.05)
            if ready:
                try:
                    chunk = os.read(fd, 65536)
                except OSError:
                    return
                if not chunk:  # the child closed the terminal
                    return
                output += chunk

    try:
        drain(1.0)
        for data in sends:
            for start in range(0, len(data), 512):
                os.write(fd, data[start:start + 512])
                drain(0.02)
            drain(0.3)
        # A child still waiting for input would otherwise hang the suite.
        deadline = time.monotonic() + 10
        while os.waitpid(pid, os.WNOHANG) == (0, 0):
            if time.monotonic() > deadline:
                os.kill(pid, 9)
                os.waitpid(pid, 0)
                raise AssertionError(f"reader still waiting after {sends!r}: {output[-200:]!r}")
            drain(0.05)
        drain(0.1)
        with open(result_file, encoding="utf-8") as handle:
            got = json.load(handle)
    finally:
        os.close(fd)
        os.unlink(result_file)
    return got["value"], output.decode("utf-8", "replace"), got["restored"]


def run_terminal_input_tests() -> None:
    """The prompt at a real terminal: a paste is sent only by a typed Enter."""
    START, END = b"\x1b[200~", b"\x1b[201~"

    # Pasted line breaks (as the terminal sends them: carriage returns) stay inside
    # the message; the question typed after the paste joins it; Enter sends it.
    value, shown, restored = _at_terminal(START + b"First line.\r\rThird line.\x0b\xe2\x80\x8b" + END,
                                          b" What does it say?", b"\r")
    assert value == "First line.\n\nThird line. What does it say?", repr(value)
    assert restored and "\x1b[?2004h" in shown and shown.rstrip().endswith("\x1b[?2004l"), (restored, shown[-40:])

    # The paste alone is not sent: nothing returns until Enter.
    value, _, _ = _at_terminal(START + b"Summarize this:\r\rA note." + END + b"\r")
    assert value == "Summarize this:\n\nA note.", repr(value)

    # One line far past the 1,024-byte limit of line-by-line terminal input.
    long_line = ("word " * 1200).strip()
    value, _, _ = _at_terminal(long_line.encode(), b"\r")
    assert value == long_line, len(value)

    # A terminal without bracketed paste sends a paste as one burst: still one message.
    value, _, _ = _at_terminal(b"Line one\rLine two\r")
    assert value == "Line one\nLine two", repr(value)

    # The terminal's own editing keys, and cursor keys ignored.
    value, _, _ = _at_terminal(b"abcd\x7f\x7fx\x1b[D", b"\r")
    assert value == "abx", repr(value)
    value, _, _ = _at_terminal(b"junk words\x15ok fine \x17good", b"\r")
    assert value == "ok good", repr(value)

    # Ctrl-D on an empty prompt quits; Ctrl-C mid-paste cancels and restores the terminal.
    value, _, restored = _at_terminal(b"\x04")
    assert value == "exit" and restored, value
    value, _, restored = _at_terminal(START + b"half a paste\r", b"\x03")
    assert value == "<KeyboardInterrupt>" and restored, value

    # A block: a typed ">>>" right after a paste closes it.
    value, _, _ = _at_terminal(b"<<<\r", START + b"Para one.\r\rPara two." + END, b">>>\r")
    assert value == "Para one.\n\nPara two.", repr(value)

    print("Terminal input tests passed")


if __name__ == "__main__":
    run_tests()
    run_input_tests()
    if os.name == "posix":
        run_terminal_input_tests()