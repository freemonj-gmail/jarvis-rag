"""Questions about Jarvis itself: its name, what it is, what it can do and how it works.

A question is recognised by meaning, not by wording: the model judges whether it
asks about the assistant, with the same routing step that chooses external
sources. The answer comes from the README's introduction and Highlights plus every
documentation guide the README's documentation table links to, so it follows the
documentation. That material is the same for every such question and comes before
the question in the prompt, so the model's prompt cache serves it after the first.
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
# The line between "about the assistant" and "for the assistant to look up" is
# structural: how it finds facts and what it uses are about it; the facts it
# finds are not. Naming the subjects it can look up here (tax law, mail) made
# questions on those subjects look like questions about the assistant.
_SELF_COVERS = (
    f"This assistant itself ({ASSISTANT_NAME}): its own name, what it is, what it can do, how it works, "
    "and how to install, set up, configure and use it. Questions about the assistant itself are about it: "
    "how it works, including how and where it looks things up, what it is built from or uses, and how to "
    "install, set up or use it. Questions that ask for the looked-up facts themselves (from the user's own "
    "documents, external sources or general knowledge) are not. A message may include text the user pasted; "
    "it is about the assistant when any part of it asks about the assistant."
)
_NOT_ABOUT_ME = "NOT_ABOUT_ME"
_NO_DETAIL = "I do not have that detail."
_FALLBACK_DESCRIPTION = f"{ASSISTANT_NAME} is a local document assistant that answers questions from your own files."
# A fixed safety bound on the documentation placed in one prompt (all guides are
# ~63,000 characters today); guides past it are left out, in table order.
_DOCUMENTATION_CHARS = 200_000
_GUIDE_ROW_RE = re.compile(r"^\|\s*\[([^\]]+)\]\(([^)\s]+\.md)\)\s*\|\s*(.+?)\s*\|\s*$", re.MULTILINE)

# The answer and its review open with the same text, so the model's prompt cache
# reads the documentation once for both.
_SELF_OPENING = (
    "You are {name}, an AI assistant. This is a description of you:\n\n"
    "{description}\n\n"
    "{documentation}"
)
# Delimited: a long pasted message read as running text blended into the
# instructions after it and was answered "I do not have that detail".
_SELF_MESSAGE = "{earlier}The user's message, including any text they pasted into it:\n<<<\n{question}\n>>>\n\n"
_SELF_ANSWER_TASK = (
    "If any part of the message asks about you, the assistant (your name, what you are, what you can do, "
    "how you work, how to set up or use you), answer exactly what it asks, in the first person, warmly and "
    "briefly, in plain spoken language, using only {sources}; a part about text the user included in the "
    "message is answered from that text. Asked only your name, say your name and "
    "offer to help. Asked what you are, say you are {name}, an AI assistant. Asked what you are or what you "
    "can do in general, give your main abilities in a few short sentences, without technical terms, then "
    "offer to help. Asked how you do something, or how the user can do something with you, explain that "
    "in a few short sentences, naming a command or setting only when the user needs it to do what they "
    "asked. Claim nothing {sources} does not say, and never infer what a setting, value or command does "
    "beyond what the text states; if {sources} does not give what was asked, say briefly that you do not "
    "have that detail.\n"
    "If no part of the message is about you (it is about the user, their documents or anything else), "
    "reply with exactly {not_me}.\n\n"
    "{feedback}"
    "Answer:"
)
# Text the user pastes can name a different version of something the assistant
# uses; a draft then claimed it as the assistant's own. Every claim about the
# assistant must come from the description or documentation, as every document
# answer must come from its evidence.
_SELF_REVIEW_TASK = (
    "A draft reply to that message:\n<<<\n{answer}\n>>>\n\n"
    "Check every statement the draft makes about you, the assistant: what you are, what you use or are "
    "built from, what you do, how you work, how to set up or use you. Each must be stated in {sources}. "
    "Text the user pasted is never information about you. Statements about the user's pasted text, and "
    "saying that a detail is not available, are not checked.\n"
    "Respond with exactly two lines:\n"
    "PASS or FAIL\n"
    "The first statement about you that {sources} does not support, or 'none'\n"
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


@lru_cache(maxsize=4)
def documentation_guides(readme_path: Optional[str] = None) -> tuple[tuple[str, str, str], ...]:
    """(title, path, what it covers) for each guide the README's documentation
    table links to and that exists."""
    path = readme_path or os.path.join(PROJECT_ROOT, "README.md")
    try:
        with open(path, encoding="utf-8") as handle:
            text = handle.read()
    except OSError:
        return ()
    base = os.path.dirname(os.path.abspath(path))
    guides = []
    for title, link, covers in _GUIDE_ROW_RE.findall(text):
        guide = os.path.normpath(os.path.join(base, link))
        if os.path.isfile(guide):
            guides.append((title.strip(), guide, covers.strip()))
    return tuple(guides)


def _guide_text(path: str) -> str:
    try:
        with open(path, encoding="utf-8") as handle:
            lines = handle.read().splitlines()
    except OSError:
        return ""
    # The way back to the README is navigation, not content.
    text = "\n".join(line for line in lines if "Back to the README" not in line)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


@lru_cache(maxsize=4)
def documentation(readme_path: Optional[str] = None) -> tuple[tuple[str, ...], str]:
    """The titles and text of every documentation guide, in the README table's
    order, within ``_DOCUMENTATION_CHARS``. Choosing guides per question left the
    model answering from the README summary when none was chosen, and it filled
    the gaps by inference ("I use a cloned voice with Chatterbox" for a model it
    does not load); with every guide the detail is there to read."""
    titles, parts, used = [], [], 0
    for title, path, _ in documentation_guides(readme_path):
        text = _guide_text(path)
        if not text:
            continue
        part = f"From your guide '{title}':\n{text}"
        if used + len(part) > _DOCUMENTATION_CHARS:
            debug_print(f"[debug] Self answers leave out the guide '{title}': the documentation limit is reached.")
            continue
        titles.append(title)
        parts.append(part)
        used += len(part) + 2
    return tuple(titles), "\n\n".join(parts)


def answer_about_self(
    question: str, llm_client: Any, description: Optional[str] = None, readme_path: Optional[str] = None
) -> Optional[str]:
    """A first-person answer when ``question`` asks about the assistant itself;
    None when it does not, or when the model is unavailable.

    A follow-up arrives merged with the questions it continues, one per line;
    those earlier lines are given as context and only the last one is answered."""
    if llm_client is None or not (question or "").strip():
        return None
    if route_by_meaning(question, [_SELF_COVERS], llm_client) != [0]:
        return None
    lines = [" ".join(line.split()) for line in question.splitlines() if line.strip()]
    earlier = "".join(f"- {line}\n" for line in lines[:-1])
    _, guides = documentation(readme_path)
    fields = dict(
        name=ASSISTANT_NAME, description=description or self_description(readme_path),
        documentation=f"Your documentation:\n\n{guides}\n\n" if guides else "",
        earlier=(f"Earlier in this conversation the user asked (context only, already answered; do not "
                 f"answer it again):\n{earlier}\n" if earlier else ""),
        sources="the description and the documentation" if guides else "the description",
        question=lines[-1], not_me=_NOT_ABOUT_ME,
    )
    opening = (_SELF_OPENING + _SELF_MESSAGE).format(**fields)
    feedback = ""
    for attempt in (1, 2):
        try:
            reply = llm_client.chat([ChatMessage(
                role=MessageRole.USER, content=opening + _SELF_ANSWER_TASK.format(**fields, feedback=feedback))])
            answer = (reply.message.content or "").strip()
        except Exception as exc:  # noqa: BLE001 - the normal pipeline still answers
            debug_print(f"[debug] Self answer failed ({type(exc).__name__}); answering normally.")
            return None
        if not answer or _NOT_ABOUT_ME in answer:
            debug_print("[debug] Question routed to the assistant itself is not about it; answering normally.")
            return None
        supported, unsupported = _review_self_answer(opening, answer, fields, llm_client)
        if supported:
            debug_print(f"[debug] Answered a question about the assistant itself (attempt {attempt}).")
            return answer
        debug_print(f"[debug] Self answer review failed: {unsupported[:160]}")
        feedback = (f"A previous draft stated this about you, which {fields['sources']} does not support: "
                    f"{unsupported}\nDo not repeat it.\n\n")
    return _NO_DETAIL


def _review_self_answer(opening: str, answer: str, fields: dict, llm_client: Any) -> tuple[bool, str]:
    """(True, "") when every claim the answer makes about the assistant is in its
    description or documentation; (False, the first unsupported claim) otherwise."""
    if os.environ.get("JARVIS_ENABLE_ANSWER_REVIEW", "1") != "1":
        return True, ""
    try:
        reply = llm_client.chat([ChatMessage(
            role=MessageRole.USER, content=opening + _SELF_REVIEW_TASK.format(answer=answer, sources=fields["sources"]))])
        lines = [line.strip() for line in (reply.message.content or "").strip().splitlines() if line.strip()]
    except Exception as exc:  # noqa: BLE001 - an unreviewed answer beats none
        debug_print(f"[debug] Self answer review unavailable ({type(exc).__name__}).")
        return True, ""
    if lines and lines[0].upper().startswith("FAIL"):
        return False, " ".join(lines[1:]) or "a statement about the assistant"
    return True, ""
