"""Low-level I/O and process-control utilities for Jarvis.

Holds the native-output suppression context managers (used to silence PDFBox/
Java warnings and phonemizer/Kokoro chatter), the SIGALRM-based ``time_limit``
guard, and the logging filter that drops PDFBox noise from captured stderr.
Foundation module: depends only on the standard library.
"""
import logging
import math
import os
import re
import signal
import sys
import threading
import time
from contextlib import contextmanager
from typing import Optional


class JavaWarningFilter(logging.Filter):
    """Filter out Java/PDFBox warnings from stderr captured by libraries"""
    def filter(self, record):
        if record.getMessage():
            msg = record.getMessage()
            if any(x in msg for x in [
                "org.apache.pdfbox",
                "No Unicode mapping",
                "Cannot read JBIG2",
                "toUnicode",
                "Got stderr: Apr",
                "Got stderr: Feb",
                "Got stderr: Jan",
                "Got stderr: Mar",
                "Got stderr: May",
                "Got stderr: Jun",
                "Got stderr: Jul",
                "Got stderr: Aug",
                "Got stderr: Sep",
                "Got stderr: Oct",
                "Got stderr: Nov",
                "Got stderr: Dec",
            ]):
                return False
        return True


java_filter = JavaWarningFilter()
for handler in logging.root.handlers:
    handler.addFilter(java_filter)


@contextmanager
def suppress_external_output():
    """Suppress stdout AND stderr written by C/Java/native libraries (e.g.
    PDFBox warnings during PDF processing, phonemizer/Kokoro chatter during
    TTS synthesis). Python loggers configured to use sys.stderr are also
    silenced for the duration of the block."""
    import sys
    import os
    stderr_backup = sys.stderr
    stdout_backup = sys.stdout
    try:
        devnull = open(os.devnull, 'w')
        sys.stderr = devnull
        sys.stdout = devnull
        yield
    finally:
        sys.stderr = stderr_backup
        sys.stdout = stdout_backup
        devnull.close()


@contextmanager
def suppress_external_stderr():
    """Suppress Python-level stderr chatter (phonemizer 'words count mismatch'
    warnings, Kokoro INFO lines) WITHOUT touching sys.stdout.

    Used on the background TTS worker thread. The full suppress_external_output
    replaces the process-global sys.stdout, so when synthesis overlapped with the
    main REPL thread's input("You: ") the prompt was written to /dev/null and
    appeared to vanish until the next turn. Leaving sys.stdout untouched keeps the
    interactive prompt visible while still silencing the (stderr-only) TTS noise.
    """
    import sys
    stderr_backup = sys.stderr
    devnull = open(os.devnull, 'w')
    try:
        sys.stderr = devnull
        yield
    finally:
        sys.stderr = stderr_backup
        devnull.close()


# Backwards-compatible alias for existing callers that imported the
# original PDF-specific name.
suppress_java_warnings = suppress_external_output


@contextmanager
def time_limit(seconds: Optional[float], operation: str = "operation"):
    if not seconds or seconds <= 0 or not hasattr(signal, "SIGALRM"):
        yield
        return

    timeout_seconds = max(1, int(math.ceil(seconds)))

    def _handle_timeout(signum, frame):
        raise TimeoutError(f"Timed out after {timeout_seconds}s during {operation}")

    previous_handler = signal.getsignal(signal.SIGALRM)
    signal.signal(signal.SIGALRM, _handle_timeout)
    signal.alarm(timeout_seconds)
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous_handler)


class Spinner:
    """Single-line, in-place progress indicator for long synchronous calls.

    While active it animates one terminal line (rewritten with ``\\r``) showing a
    spinner frame, the current phase label, and the elapsed time, instead of
    emitting a fresh ``print`` for every phase/attempt. A daemon thread keeps it
    ticking while the calling thread blocks in a synchronous LLM request. Because
    generation is uncapped (no known total), elapsed time + motion is the honest
    signal -- there is no meaningful percentage to show.

    On exit it leaves a **persistent** one-line summary showing the total
    duration and a per-phase breakdown (aggregated by label, in first-seen
    order), so the timing stays on screen after the answer prints::

        ✓ 2m05s total  ·  Synthesizing 78s  ·  Reviewing 32s  ·  Refining 15s

    Degrades gracefully: only animates on an interactive TTY. When stdout is
    redirected (pipes, tests, non-interactive runs) it prints one plain line per
    distinct phase, then the same summary. Never raises into the caller.

    Usage::

        with Spinner("Synthesizing answer") as spin:
            answer = llm.chat(...)
            spin.update("Reviewing answer")
            ok = review(...)
    """

    _FRAMES = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"

    def __init__(self, label: str, stream=None, interval: float = 0.1):
        self._stream = stream if stream is not None else sys.stdout
        self._label = label
        self._interval = interval
        self._start = time.monotonic()
        self._phase_start = self._start
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._last_plain: Optional[str] = None
        # Per-phase durations aggregated by label, preserving first-seen order.
        self._phase_order: list[str] = [label]
        self._phase_totals: dict[str, float] = {label: 0.0}
        try:
            self._tty = bool(self._stream.isatty())
        except Exception:
            self._tty = False

    @staticmethod
    def _format_duration(seconds: float, force_minutes: bool = False) -> str:
        seconds = max(0.0, seconds)
        if force_minutes or seconds >= 60:
            minutes, secs = divmod(int(round(seconds)), 60)
            return f"{minutes}m{secs:02d}s"
        if seconds < 10:
            return f"{seconds:.1f}s"
        return f"{seconds:.0f}s"

    def _write(self, text: str) -> None:
        try:
            self._stream.write(text)
            self._stream.flush()
        except Exception:
            pass

    def _emit_plain(self) -> None:
        if self._label != self._last_plain:
            self._last_plain = self._label
            self._write(f"[jarvis] {self._label}...\n")

    def _close_phase(self) -> None:
        now = time.monotonic()
        self._phase_totals[self._label] = (
            self._phase_totals.get(self._label, 0.0) + (now - self._phase_start)
        )
        self._phase_start = now

    def _run(self) -> None:
        i = 0
        while not self._stop.is_set():
            frame = self._FRAMES[i % len(self._FRAMES)]
            elapsed = time.monotonic() - self._start
            self._write(
                f"\r\033[K{frame} {self._label}... {self._format_duration(elapsed)}"
            )
            i += 1
            self._stop.wait(self._interval)

    def _summary_line(self) -> str:
        total = time.monotonic() - self._start
        # When the total crosses a minute, render every step in the same m/s
        # format so the breakdown stays visually consistent with the total.
        force_minutes = total >= 60
        parts = [
            f"{label} {self._format_duration(self._phase_totals.get(label, 0.0), force_minutes)}"
            for label in self._phase_order
        ]
        if len(parts) == 1:
            # Single phase: total == that phase, so don't repeat it.
            return f"✓ {self._phase_order[0]} {self._format_duration(total, force_minutes)}"
        breakdown = "  ·  ".join(parts)
        return f"✓ {self._format_duration(total, force_minutes)} total  ·  {breakdown}"

    def update(self, label: str) -> None:
        """Switch the phase label shown on the live line, banking the elapsed
        time against the phase that just ended (or emit a new plain line when not
        attached to a TTY)."""
        if label == self._label:
            return
        self._close_phase()
        self._label = label
        if label not in self._phase_totals:
            self._phase_totals[label] = 0.0
            self._phase_order.append(label)
        if not self._tty:
            self._emit_plain()

    def __enter__(self) -> "Spinner":
        if self._tty:
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()
        else:
            self._emit_plain()
        return self

    def __exit__(self, exc_type, _exc, _tb) -> bool:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=0.5)
        self._close_phase()
        # Replace the transient animated line with a persistent result so the
        # duration stays on screen after completion or cancellation.
        if self._tty:
            self._write("\r\033[K")
        if exc_type is not None and issubclass(exc_type, KeyboardInterrupt):
            elapsed = time.monotonic() - self._start
            self._write(f"Cancelled after {self._format_duration(elapsed)}\n")
        else:
            self._write(self._summary_line() + "\n")
        return False


def _is_port_open(host: str, port: str, timeout: float = 2.0) -> bool:
    import socket as _socket
    try:
        with _socket.create_connection((host, int(port)), timeout=timeout):
            return True
    except Exception:
        return False


def _drain_buffered_lines(max_lines: int = 2000) -> list[str]:
    """Return lines already buffered on stdin, without blocking.

    A pasted block reaches the terminal as one burst, so the remainder is
    readable immediately; a typed line leaves nothing behind. ``select`` with a
    zero timeout distinguishes the two without ever waiting on the user.

    Returns [] on any platform or stream that cannot be polled, and for
    non-TTY stdin, so piped and scripted input keeps its exact prior behavior.
    """
    try:
        if not sys.stdin.isatty():
            return []
    except Exception:
        return []

    try:
        import select
    except Exception:
        return []

    extra: list[str] = []
    while len(extra) < max_lines:
        try:
            ready, _, _ = select.select([sys.stdin], [], [], 0)
        except Exception:
            break
        if not ready:
            break
        try:
            line = sys.stdin.readline()
        except Exception:
            break
        if not line:
            break
        extra.append(_without_paste_markers(line.rstrip("\n")))
    return extra


# Terminals that support "bracketed paste" wrap pasted text in these markers when
# a program has switched the mode on; macOS Terminal.app then sends them to Jarvis
# as ordinary characters. Left in, the end marker sits in front of the user's
# ">>>" so the block never closes, and both end up in the question.
_PASTE_MARKERS = ("\x1b[200~", "\x1b[201~")
_PASTE_START, _PASTE_END = _PASTE_MARKERS
_BRACKETED_PASTE_ON, _BRACKETED_PASTE_OFF = "\x1b[?2004h", "\x1b[?2004l"
# macOS hands a program at most this many bytes of one terminal line (MAX_CANON)
# in the terminal's line-by-line mode; the rest of the line, its Enter included,
# is discarded. The key-by-key reader below is not subject to it.
_TERMINAL_LINE_LIMIT = 1024
_ESCAPE_SEQUENCE_RE = re.compile(r"\x1b(?:\[[0-9;?]*[ -/]*[@-~]|O.|.)?", re.DOTALL)


def _without_paste_markers(line: str) -> str:
    for marker in _PASTE_MARKERS:
        line = line.replace(marker, "")
    return line


def _interactive_terminal() -> bool:
    """Whether the prompt can be read key by key: stdin and stdout are a terminal
    and the platform has termios (not Windows)."""
    try:
        import termios  # noqa: F401
        return sys.stdin.isatty() and sys.stdout.isatty()
    except Exception:
        return False


def _char_width(char: str) -> int:
    import unicodedata

    if unicodedata.combining(char):
        return 0
    return 2 if unicodedata.east_asian_width(char) in ("W", "F") else 1


def _is_control_or_format(char: str) -> bool:
    """Control characters (C0, DEL, C1) and invisible formatting characters such
    as zero-width spaces and byte-order marks: never shown, never kept."""
    import unicodedata

    return unicodedata.category(char) in ("Cc", "Cf")


def _read_terminal_message(prompt: str) -> str:
    """One message typed or pasted at a terminal prompt, ending at a typed Enter.

    The terminal's line-by-line mode treats every line break in a paste as Enter,
    and drops a single line past ~1,024 bytes. Here keys are read one at a time
    with "bracketed paste" switched on, so a paste arrives wrapped in markers: its
    line breaks become part of the message and only an Enter the user types sends
    it. A terminal without bracketed paste sends a paste as a burst; an Enter with
    more input already waiting behind it is then read as a line break too.

    Editing matches the terminal's own: backspace, Ctrl-U (clear) and Ctrl-W
    (delete a word); other escape sequences such as cursor keys are ignored.
    Ctrl-D on an empty message raises EOFError; Ctrl-C raises KeyboardInterrupt.
    The terminal's settings are restored however the read ends."""
    import codecs
    import select
    import termios

    fd = sys.stdin.fileno()
    out = sys.stdout
    saved = termios.tcgetattr(fd)
    mode = termios.tcgetattr(fd)
    # Keep ISIG so Ctrl-C still interrupts; the reader echoes what it accepts.
    mode[3] &= ~(termios.ICANON | termios.ECHO)
    mode[6][termios.VMIN] = 1
    mode[6][termios.VTIME] = 0
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    chars: list[str] = []
    pending = ""
    in_paste = False

    def erase(count: int = 1) -> None:
        for _ in range(min(count, len(chars))):
            gone = chars.pop()
            if gone == "\n":
                # A line break cannot be erased in place; show the line being edited.
                out.write("\n" + "".join(chars).rsplit("\n", 1)[-1])
            else:
                width = _char_width(gone)
                out.write("\b" * width + " " * width + "\b" * width)

    def add(text: str) -> None:
        chars.extend(text)
        out.write(text)

    out.write(prompt + _BRACKETED_PASTE_ON)
    out.flush()
    termios.tcsetattr(fd, termios.TCSANOW, mode)
    try:
        while True:
            chunk = os.read(fd, 4096)
            if not chunk:
                raise EOFError
            text = pending + decoder.decode(chunk)
            pending = ""
            i = 0
            while i < len(text):
                char = text[i]
                if char == "\x1b":
                    rest = text[i:]
                    if rest.startswith(_PASTE_START) or rest.startswith(_PASTE_END):
                        in_paste = rest.startswith(_PASTE_START)
                        i += len(_PASTE_START)
                        continue
                    if len(rest) < len(_PASTE_START) and (_PASTE_START.startswith(rest) or _PASTE_END.startswith(rest)):
                        pending = rest  # a marker split across reads
                        break
                    sequence = _ESCAPE_SEQUENCE_RE.match(rest)
                    i += len(sequence.group(0)) if sequence else 1
                    continue
                if char in "\r\n":
                    i += 2 if text[i:i + 2] == "\r\n" else 1
                    waiting = i < len(text) or bool(select.select([fd], [], [], 0)[0])
                    if in_paste or waiting:
                        add("\n")
                        continue
                    out.write("\n")
                    out.flush()
                    return "".join(chars)
                i += 1
                if char in ("\x7f", "\b"):
                    erase()
                elif char == "\x15":
                    erase(len(chars))
                elif char == "\x17":
                    while chars and chars[-1] in " \t":
                        erase()
                    while chars and chars[-1] not in " \t\n":
                        erase()
                elif char == "\x04":
                    if not chars:
                        raise EOFError
                elif char == "\t" or not _is_control_or_format(char):
                    add(char)
            out.flush()
    except KeyboardInterrupt:
        # Drop the rest of an interrupted paste so it does not become the next question.
        termios.tcflush(fd, termios.TCIFLUSH)
        raise
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, saved)
        out.write(_BRACKETED_PASTE_OFF)
        out.flush()


def _query_from_file(line: str) -> Optional[str]:
    """The text of the file a line names, followed by any question after it.

    A path typed or dragged onto the prompt (Terminal.app pastes it with spaces
    escaped; it may also be quoted) must start with "/" or "~", so an ordinary
    question is never read as a file. Returns None when the line does not name a
    readable file.
    """
    import shlex

    stripped = line.strip()
    if not stripped.lstrip("'\"").startswith(("/", "~")):
        return None
    try:
        words = shlex.split(stripped)
    except ValueError:
        return None
    path = os.path.expanduser(words[0]) if words else ""
    if not os.path.isfile(path):
        return None
    try:
        with open(path, encoding="utf-8", errors="replace") as handle:
            text = handle.read()
    except OSError as error:
        print(f"[jarvis] Could not read {path}: {error}")
        return None
    question = " ".join(words[1:]).strip()
    print(f"[jarvis] Read {len(text):,} characters from {os.path.basename(path)}"
          + (" with your question." if question else " as your question."))
    return f"{text.strip()}\n\n{question}" if question else text.strip()


def read_user_query(
    prompt: str = "You: ",
    *,
    open_marker: str = "<<<",
    close_marker: str = ">>>",
) -> str:
    """Read a query from stdin, supporting large multi-line / multi-paragraph input.

    At a terminal (``_read_terminal_message``): paste anything, any length and any
    number of lines, straight at the prompt; it is sent as one question only when
    the user presses Enter. Line breaks, carriage returns, tabs and other control
    characters in the paste never end the question and never stay in it (the
    pipeline joins a message into one line).

    Elsewhere (pipes, tests, scripted input, or a platform without termios) the
    built-in ``input()`` reads one line at a time, as before:
    - Bare paste: a multi-line paste arrives as ONE burst, so the lines after the
      first are already waiting when ``input()`` returns; they are drained and
      joined into a single query. Only when stdin is a terminal.
    - macOS passes at most ~1,024 bytes of a single line in this mode and drops
      the rest; Jarvis says so when ``<<<`` starts a block.

    Either way:
    - ``open_marker`` (``<<<``) on its own starts a block, ended by a line that is
      or ends with ``close_marker`` (``>>>``), or by Ctrl-D; the markers are removed.
    - A line naming a file (``/...`` or ``~/...``; dragging the file onto the
      prompt types it), optionally followed by a question, reads the whole file.
    - Bracketed-paste markers are removed, so a paste never hides the closing ``>>>``.
    - EOF (Ctrl-D) at the top-level prompt returns ``"exit"``.
    """
    terminal = _interactive_terminal()

    def read_message(text: str) -> str:
        if terminal:
            return _read_terminal_message(text)
        return _without_paste_markers(input(text))

    try:
        first_line = read_message(prompt)
    except EOFError:
        return "exit"

    if first_line.strip() != open_marker:
        if "\n" not in first_line:
            from_file = _query_from_file(first_line)
            if from_file is not None:
                return from_file
        pending = [] if terminal else _drain_buffered_lines()
        if pending:
            print(
                f"[jarvis] Captured a {len(pending) + 1}-line paste as ONE question "
                f"(use {open_marker} ... {close_marker} to do this explicitly)."
            )
            return "\n".join([first_line, *pending])
        return first_line

    print(
        f"[jarvis] Paste or type your text, then '{close_marker}' on its own line (or Ctrl-D)."
        + ("" if terminal else
           f" A single line longer than ~{_TERMINAL_LINE_LIMIT:,} characters is cut off by the terminal; "
           "for such text, save it to a file and enter the file's path instead.")
    )
    lines: list[str] = []
    closed = False
    while not closed:
        try:
            message = read_message("")
        except EOFError:
            break
        for line in message.split("\n"):
            # A typed ">>>" can follow a paste on the same line.
            if line.rstrip().endswith(close_marker):
                before = line.rstrip()[: -len(close_marker)]
                if before.strip():
                    lines.append(before)
                closed = True
                break
            lines.append(line)
    text = "\n".join(lines)
    if not text.strip():
        print(f"[jarvis] Nothing was captured between {open_marker} and {close_marker}.")
    return text
