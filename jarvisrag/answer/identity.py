"""Questions about Jarvis itself: its name, what it is and what it can do.

A question is recognised by meaning, not by wording: the model judges whether it
asks about the assistant, with the same routing step that chooses external
sources. The answer comes from the README's introduction and Highlights, read
once, so the self-description stays in step with the documentation.
"""

from __future__ import annotations

import os
import re
from functools import lru_cache
from typing import Any, Optional

from llama_index.core.llms import ChatMessage, MessageRole

from jarvisrag.config import PROJECT_ROOT, debug_print
from jarvisrag.mcp.registry import route_by_meaning

ASSISTANT_NAME = "Jarvis"
_SELF_COVERS = f"This assistant itself ({ASSISTANT_NAME}): its own name, what it is, what it can do and how it works."
_NOT_ABOUT_ME = "NOT_ABOUT_ME"
_FALLBACK_DESCRIPTION = f"{ASSISTANT_NAME} is a local document assistant that answers questions from your own files."

_SELF_ANSWER_PROMPT = (
    "You are {name}, an AI assistant. This is a description of you:\n\n"
    "{description}\n\n"
    "The user asked: {question}\n\n"
    "If the question asks about you, the assistant (your name, what you are, what you can do, how you "
    "work), answer it in the first person, warmly and briefly, in plain spoken language, using only the "
    "description. Asked only your name, say your name and offer to help. Asked what you are, say you are "
    "{name}, an AI assistant. Asked what you are or what you can do, give your main abilities in a few short "
    "sentences, without technical terms unless asked how you work, then offer to help. Claim nothing the "
    "description does not say.\n"
    "If the question is about the user or anything other than you, reply with exactly {not_me}.\n\n"
    "Answer:"
)


@lru_cache(maxsize=4)
def self_description(readme_path: Optional[str] = None) -> str:
    """The README's introduction and Highlights as plain text."""
    path = readme_path or os.path.join(PROJECT_ROOT, "README.md")
    try:
        with open(path, encoding="utf-8") as handle:
            text = handle.read()
    except OSError:
        return _FALLBACK_DESCRIPTION
    sections = re.split(r"(?m)^## ", text)
    kept = [sections[0]] + [s.split("\n", 1)[-1] for s in sections[1:] if s.lower().startswith("highlights")]
    lines: list[str] = []
    for line in "\n".join(kept).splitlines():
        line = line.strip()
        # Titles and commands are for readers of the page, not for an answer.
        if not line or line.startswith("#") or "`" in line:
            continue
        line = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", line).replace("**", "")
        if line.startswith("- ") or not lines:
            lines.append(line)
        else:
            lines[-1] += " " + line
    return "\n".join(lines) if lines else _FALLBACK_DESCRIPTION


def answer_about_self(question: str, llm_client: Any, description: Optional[str] = None) -> Optional[str]:
    """A first-person answer when ``question`` asks about the assistant itself;
    None when it does not, or when the model is unavailable."""
    if llm_client is None or not (question or "").strip():
        return None
    if route_by_meaning(question, [_SELF_COVERS], llm_client) != [0]:
        return None
    prompt = _SELF_ANSWER_PROMPT.format(
        name=ASSISTANT_NAME, description=description or self_description(),
        question=" ".join(question.split()), not_me=_NOT_ABOUT_ME,
    )
    try:
        reply = llm_client.chat([ChatMessage(role=MessageRole.USER, content=prompt)])
        answer = (reply.message.content or "").strip()
    except Exception as exc:  # noqa: BLE001 - the normal pipeline still answers
        debug_print(f"[debug] Self answer failed ({type(exc).__name__}); answering normally.")
        return None
    if not answer or _NOT_ABOUT_ME in answer:
        debug_print("[debug] Question routed to the assistant itself is not about it; answering normally.")
        return None
    debug_print("[debug] Answered a question about the assistant itself.")
    return answer
