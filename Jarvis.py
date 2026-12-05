"""Jarvis — interactive RAG assistant entry point.

This script is intentionally thin: all heavy startup work (model loading,
document extraction, index building, retriever/TTS construction) lives in
``jarvis_bootstrap.build_runtime``. Importing this module has no side effects
beyond configuring log verbosity — the runtime is built only when ``build`` or
``main`` is called.
"""

import os

os.environ.setdefault("GRPC_VERBOSITY", "ERROR")
os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import logging
import sys

if os.environ.get("JARVIS_DEBUG_HTTP", "0") != "1":
    logging.getLogger("httpx").setLevel(logging.WARNING)

from jarvisrag.answer.bootstrap import build_runtime, release_llm
from jarvisrag.answer.pipeline import handle_query
from jarvisrag.answer.runtime import QueryRuntime
from jarvisrag.iotools import read_user_query


def _resolve_input_dir(argv: list[str]) -> str:
    if len(argv) > 1:
        return argv[1]
    return r"./documents"


def build(argv: list[str] | None = None) -> QueryRuntime:
    """Build and return the fully-initialized `QueryRuntime`.

    `argv[1]`, when present, overrides the input document directory."""
    argv = list(sys.argv if argv is None else argv)
    print(f"Python version = {sys.version_info}")
    return build_runtime(_resolve_input_dir(argv))


def main(argv: list[str] | None = None) -> int:
    """Run the interactive question/answer REPL."""
    runtime = build(argv)
    print("\n\nAsk questions about your data! Type 'exit' to quit.")
    print("For long, multi-paragraph input, type '<<<', paste your text, "
          "then type '>>>' (or press Ctrl-D) to submit.")
    print("For very long text, save it to a file and enter (or drag in) the file's path, "
          "optionally followed by your question.")
    print("Press Ctrl-C to cancel the current request and return to the prompt.")

    last_turn: dict[str, object] = {}
    try:
        while True:
            try:
                user_query = read_user_query("\n\nYou: ")
            except KeyboardInterrupt:
                print("\n[Jarvis] Input cancelled. Ready for another question.")
                continue
            if not user_query.strip():
                continue
            if user_query.strip().lower() in ["exit", "quit"]:
                print("Goodbye!")
                runtime.tts.say_goodbye()
                runtime.tts.cleanup()
                break
            try:
                last_turn = handle_query(user_query, runtime, last_turn)
            except KeyboardInterrupt:
                print("\n[Jarvis] Current request cancelled. Ready for another question.")
    finally:
        release_llm(getattr(runtime, "llm", None))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
