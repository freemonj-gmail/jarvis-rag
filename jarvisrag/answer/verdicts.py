"""Model verdicts on answers and turns, with deterministic fallbacks.

Whether an answer is a non-answer, supplies what the question asked, rests on
evidence about the question at all, and whether a new message continues the
previous exchange. Each is a one-word model verdict with a rule-based fallback.
"""

import re
import weakref
from datetime import date
from typing import Any

from llama_index.core.base.llms.types import ChatMessage, MessageRole

from jarvisrag.config import debug_print
from jarvisrag.iotools import Spinner
from jarvisrag.speech.citations import _strip_inline_citations
from jarvisrag.text.query import _looks_like_follow_up, _structural_follow_up


# A genuine "I have nothing" response is short. A long answer that merely opens
# with a hedge ("The evidence does not give the 2026 figure, but section ...
# sets the age-50 catch-up at ...") is a real, useful answer and must never be
# discarded for an evidence dump, so only short answers are judged.
_DISMISSIVE_MAX_CHARS = 240


def _is_non_answer(user_query: str, response_text: str, llm_client: Any) -> bool:
    """Whether a short answer gives the user nothing they asked for: a not-found
    reply in any wording, or a reply about something else. Judged by meaning
    (the completeness verdict, UNANSWERED) instead of refusal phrases. Measured
    on 44 short answers across unrelated subjects: phrases 23/44 (most
    paraphrased refusals missed; "the bar does not contain peanuts" taken for a
    refusal), the verdict 43/44 on each of 3 runs. Without a verdict the answer
    stands."""
    text = (response_text or "").strip()
    if not text:
        return True
    if len(" ".join(text.split())) > _DISMISSIVE_MAX_CHARS:
        return False
    return _answer_completeness(user_query, text, llm_client) == ANSWER_UNANSWERED


ANSWER_COMPLETE = "answered"


ANSWER_PARTIAL = "partial"


ANSWER_UNANSWERED = "unanswered"


_COMPLETENESS_PROMPT = (
    "You check whether an answer gives the user the information their question asks for.\n"
    "Judge ONLY whether the requested information is present in the answer, not whether it is correct.\n"
    "If the question contains earlier turns followed by a latest message, judge against the latest message.\n"
    "Reply with exactly one word:\n"
    "ANSWERED - the answer supplies every specific value, detail, or fact the question asks for.\n"
    "PARTIAL - the answer supplies some of what was asked, but says or implies that another requested part "
    "is missing, unavailable, not provided, unknown, or could not be found.\n"
    "UNANSWERED - the answer supplies none of what was asked: it reports the information as absent, or "
    "discusses something other than what was asked.\n\n"
    "Question: {question}\n\nAnswer: {answer}\n\nVerdict:"
)


def _question_for_judging(user_query: str) -> str:
    """A follow-up merged with earlier turns, shown with the earlier turns marked
    as context and the latest message marked as the one to judge. Given the turns
    as one block, the judge measured 9/18 on follow-ups (a correct answer to the
    latest message was called partial for not answering the earlier ones); with
    the turns marked, 18/18. A single question is passed through unchanged."""
    lines = [line.strip() for line in str(user_query or "").splitlines() if line.strip()]
    if len(lines) < 2:
        return str(user_query or "")
    return ("Earlier messages (context only): " + " | ".join(lines[:-1])
            + "\nLatest message (judge this): " + lines[-1])


def _answer_completeness(user_query: str, response_text: str, llm_client: Any) -> str:
    """Whether an answer actually supplies what the question asked for.

    A semantic verdict instead of phrase matching: an answer can report a detail
    as absent in endless wordings ("is not provided", "isn't listed", "there's no
    mention", "I wasn't able to locate"), and a marker list misses most of them
    (measured 0/7 on paraphrased non-answers, while the model judged 16/16 for
    the answered-vs-not decision). If the model is unavailable or replies
    off-format, the answer is treated as complete: no follow-up retrieval, the
    same as before the check existed. A turn asks about the same answer at
    several steps (review, demotion, cascade, topic check), so verdicts are
    remembered per model."""
    if not (response_text or "").strip():
        return ANSWER_UNANSWERED
    question = _question_for_judging(user_query)
    memo = _completeness_memo(llm_client)
    key = (question, response_text)
    if memo is not None and key in memo:
        return memo[key]
    prompt = _COMPLETENESS_PROMPT.format(question=question, answer=response_text)
    try:
        with Spinner("Checking the answer"):
            response = llm_client.chat([ChatMessage(role=MessageRole.USER, content=prompt)])
        verdict = " ".join((response.message.content or "").split()).upper()
    except Exception as exc:
        debug_print(f"[debug] Answer completeness check failed ({type(exc).__name__}); treating as answered.")
        verdict = ""
    # UNANSWERED contains ANSWERED, so test it first.
    for word, label in (("UNANSWERED", ANSWER_UNANSWERED), ("PARTIAL", ANSWER_PARTIAL), ("ANSWERED", ANSWER_COMPLETE)):
        if verdict.startswith(word):
            debug_print(f"[debug] Answer completeness: {label}.")
            if memo is not None:
                if len(memo) >= _COMPLETENESS_MEMO_SIZE:
                    memo.clear()
                memo[key] = label
            return label
    if verdict:
        debug_print(f"[debug] Unrecognized completeness verdict: {verdict[:60]}; treating as answered.")
    return ANSWER_COMPLETE


_COMPLETENESS_MEMO_SIZE = 256


# Keyed by client identity: the Ollama client is not hashable. An entry is
# dropped when its client is garbage-collected, so a new client that reuses the
# address never sees old verdicts.
_COMPLETENESS_MEMOS: dict[int, dict[tuple[str, str], str]] = {}


def _completeness_memo(llm_client: Any) -> dict[tuple[str, str], str] | None:
    """The verdict memo for one model client; None when the client cannot be
    weakly referenced (then nothing is remembered)."""
    key = id(llm_client)
    memo = _COMPLETENESS_MEMOS.get(key)
    if memo is None:
        try:
            weakref.finalize(llm_client, _COMPLETENESS_MEMOS.pop, key, None)
        except TypeError:
            return None
        memo = _COMPLETENESS_MEMOS[key] = {}
    return memo


_OBJECTION_PROMPT = (
    "You read a reviewer's objection to an answer that was checked against source evidence.\n"
    "UNSUPPORTED - the objection says the answer states something the evidence does not support: a fact, number, "
    "date, name, or claim that is absent from the evidence, contradicts it, misreads it, or comes from outside "
    "knowledge instead of the evidence.\n"
    "OTHER - the objection is only that the answer is incomplete, off-target, too generic, or leaves out "
    "information the evidence does contain.\n"
    "If the objection says both, reply UNSUPPORTED.\n"
    "Reply with exactly one word: UNSUPPORTED or OTHER.\n\n"
    "Objection: {reason}\n\nVerdict:"
)


def _objection_claims_unsupported(review_reason: str, llm_client: Any) -> bool:
    """Whether a reviewer's free-text objection says the answer states something
    the evidence does not support, judged by meaning. Words such as "not
    present" or "invent" miss most wordings ("not contained", "not explicitly
    stated", "relies on general knowledge"): measured on 56 objections (40 real
    from reviews, 16 from unrelated subjects), the words 33/56, the verdict 54/56
    on each of 3 runs. Without a verdict the objection is taken as OTHER."""
    if not (review_reason or "").strip() or llm_client is None:
        return False
    prompt = _OBJECTION_PROMPT.format(reason=" ".join(review_reason.split()))
    try:
        response = llm_client.chat([ChatMessage(role=MessageRole.USER, content=prompt)])
        verdict = " ".join((response.message.content or "").split()).upper()
    except Exception as exc:
        debug_print(f"[debug] Objection check failed ({type(exc).__name__}); treating it as OTHER.")
        return False
    if verdict.startswith("UNSUPPORTED"):
        return True
    if not verdict.startswith("OTHER"):
        debug_print(f"[debug] Unrecognized objection verdict: {verdict[:60]}; treating it as OTHER.")
    return False


_EVIDENCE_TOPIC_PROMPT = (
    "You decide whether excerpts retrieved from a user's documents are about what their question asks.\n"
    "RELATED - the excerpts are about the specific thing the question asks about (the same person, organization, "
    "item, account, rule, program, or event), so they are where its answer would be expected, even if this "
    "particular detail is missing.\n"
    "UNRELATED - the excerpts are about something else: they only share words or a broad field with the question, "
    "and its answer would not be expected in them.\n"
    "Reply with exactly one word: RELATED or UNRELATED.\n\n"
    "Question: {question}\n\nExcerpts:\n{excerpts}\n\nVerdict:"
)


_EVIDENCE_TOPIC_LINES = 12


_EVIDENCE_TOPIC_CHARS = 700


def _evidence_concerns_question(user_query: str, evidence_lines: list[str], llm_client: Any) -> bool:
    """Whether retrieved evidence is about what the question asks, judged by meaning.

    Retrieval admits a chunk on shared words, so "query-supported" evidence can
    be about something else entirely: "the first woman to win a Nobel Prize"
    pulled insurance-policy pages and a resume, then a tax-law section on prize
    income. Showing that as "relevant evidence" is wrong; the question belongs to
    general knowledge. Measured on 72 labelled pairs from three corpora (general
    knowledge, in-corpus, and in-corpus-but-missing-the-detail questions): 72/72
    on each of 3 runs, ~0.45 s per verdict. Keeps the evidence (the previous
    behavior) when the model is unavailable or replies off-format."""
    if not evidence_lines or llm_client is None:
        return bool(evidence_lines)
    excerpts = "\n".join(
        f"{i}. {' '.join(str(line).split())[:_EVIDENCE_TOPIC_CHARS]}"
        for i, line in enumerate(evidence_lines[:_EVIDENCE_TOPIC_LINES], 1)
    )
    prompt = _EVIDENCE_TOPIC_PROMPT.format(question=user_query.strip(), excerpts=excerpts)
    try:
        with Spinner("Checking the evidence"):
            response = llm_client.chat([ChatMessage(role=MessageRole.USER, content=prompt)])
        verdict = " ".join((response.message.content or "").split()).upper()
    except Exception as exc:
        debug_print(f"[debug] Evidence topic check failed ({type(exc).__name__}); keeping the evidence.")
        return True
    # UNRELATED contains RELATED, so test it first.
    if verdict.startswith("UNRELATED"):
        return False
    if not verdict.startswith("RELATED"):
        debug_print(f"[debug] Unrecognized evidence topic verdict: {verdict[:60]}; keeping the evidence.")
    return True


_FOLLOW_UP_PROMPT = (
    "You decide whether a user's new message continues the previous exchange or starts a new question.\n"
    "CONTINUES - the new message depends on the previous exchange to be understood: a word or phrase in it "
    "refers back to something named only in the previous question or answer, or it asks to repeat, refine, "
    "correct or extend that question, or it changes one detail of it and leaves the rest to the previous "
    "question (\"And for 2025?\", \"What about married couples?\").\n"
    "NEW - the new message can be understood on its own: it names everything it asks about, even when it is "
    "worded like the previous question or concerns a related subject; or it asks about a different subject.\n"
    "Reply with exactly one word: CONTINUES or NEW.\n\n"
    "Previous question: {previous_question}\n"
    "Previous answer: {previous_answer}\n\n"
    "New message: {new_message}\n\n"
    "Verdict:"
)


def _turn_continues_previous(user_query: str, last_turn: dict[str, object], llm_client: Any) -> bool:
    """Whether this message continues the previous exchange, judged by meaning.

    Pronoun and marker words cannot tell a back-reference from a reference
    inside the same message ("...the child tax credit, and how much is it?"),
    and they miss follow-ups that use none ("And for heads of household?").
    Measured on 52 labelled pairs across 8 subjects: the model 52/52, the
    wording rules 36/52, at ~0.07 s per verdict; and 14/14 on replies to a
    clarifying question, including a user who moved on to a new question.
    A complete question worded like the previous one ("the percentage increase
    of my property tax ..." after "... of my escrow shortage ...") is new: with
    "vary that question" in the definition it was judged a continuation, and
    the merged question drew the earlier subject's documents and figures. With
    the narrower wording, 61 pairs x 3 runs: 183/183.
    Structural cases are settled
    without the model; the wording rules are the fallback when the model is
    unavailable or replies off-format."""
    structural = _structural_follow_up(user_query, last_turn)
    if structural is not None:
        return structural
    if llm_client is None:
        return _looks_like_follow_up(user_query, last_turn)
    prompt = _FOLLOW_UP_PROMPT.format(
        previous_question=str(last_turn.get("effective_query") or last_turn.get("user_query") or "").strip(),
        previous_answer=str(last_turn.get("response_text") or "").strip(),
        new_message=user_query.strip(),
    )
    try:
        response = llm_client.chat([ChatMessage(role=MessageRole.USER, content=prompt)])
        verdict = " ".join((response.message.content or "").split()).upper()
    except Exception as exc:
        debug_print(f"[debug] Follow-up check failed ({type(exc).__name__}); using wording rules.")
        verdict = ""
    if verdict.startswith("CONTINUES"):
        return True
    if verdict.startswith("NEW"):
        return False
    if verdict:
        debug_print(f"[debug] Unrecognized follow-up verdict: {verdict[:60]}; using wording rules.")
    return _looks_like_follow_up(user_query, last_turn)


_CALCULATION_PROMPT = (
    "You decide whether a user's message asks for a calculation on numbers it gives, or asks for information "
    "that has to be found.\n"
    "CALCULATE - the message itself gives every number the calculation needs (or uses the previous result "
    "shown below), or it asks about a standard object such as a fair coin or die; the answer follows from "
    "arithmetic, percentages, statistics or probability on those numbers alone.\n"
    "LOOKUP - the answer needs an amount, value, record or fact the message does not give, which has to be "
    "found in the user's documents, emails or accounts, or in general knowledge. Years, dates, counts or names "
    "in the message that only say which thing to look up are not numbers to calculate with.\n"
    "Reply with exactly one word: CALCULATE or LOOKUP.\n\n"
    "Previous result: {previous}\n\n"
    "Message: {message}\n\n"
    "Verdict:"
)


def _message_calculates_given_numbers(user_query: str, last_turn: dict[str, object] | None, llm_client: Any) -> bool:
    """Whether a message the calculator can read asks it to compute with the
    numbers the message gives, judged by meaning. The calculator reads any
    message with numbers and an operation word, so "What is 10% of my 2024
    bonus?" or "the percentage increase of my water bill from 2023 to 2025"
    came back as arithmetic on the years; a list of document words ("report",
    "invoice", ...) caught 2 of 14 such questions on unrelated subjects. Runs
    only when the calculator would answer. Without a verdict the calculator
    answers, as it did before the check existed."""
    if llm_client is None:
        return True
    metadata = (last_turn or {}).get("calculation")
    previous = str((last_turn or {}).get("response_text") or "").strip() if isinstance(metadata, dict) else ""
    prompt = _CALCULATION_PROMPT.format(previous=previous or "none", message=" ".join(user_query.split()))
    try:
        response = llm_client.chat([ChatMessage(role=MessageRole.USER, content=prompt)])
        verdict = " ".join((response.message.content or "").split()).upper()
    except Exception as exc:
        debug_print(f"[debug] Calculation check failed ({type(exc).__name__}); using the calculator.")
        return True
    if verdict.startswith("LOOKUP"):
        return False
    if not verdict.startswith("CALCULATE"):
        debug_print(f"[debug] Unrecognized calculation verdict: {verdict[:60]}; using the calculator.")
    return True


_NEEDS_CALCULATION_PROMPT = (
    "You decide whether answering a user's question needs a calculation on figures that have to be looked up.\n"
    "CALCULATE - answering needs a new number made by combining two or more figures: a percentage or "
    "percentage change between them, an increase or decrease from one to another, a total of several, a "
    "difference, an average, a ratio or a share; and those figures are not all given in the question. Also "
    "the time between two dates or since a date (how long something took, how long ago it happened, how many "
    "days from one event to another).\n"
    "READ - the question asks for something read as it is stated: one value or amount, a date, a name, a fact, "
    "a rule, an explanation or a list, even if a document worked that value out itself.\n"
    "If the question contains earlier turns followed by a latest message, judge the latest message.\n"
    "Reply with exactly one word: CALCULATE or READ.\n\n"
    "Question: {question}\n\n"
    "Verdict:"
)


def _question_needs_calculation(user_query: str, llm_client: Any) -> bool:
    """Whether the question asks for a number worked out from figures it must
    look up ("the percentage increase of my property tax from 2024 to 2026"),
    judged by meaning on the question alone. Such a number appears in no
    document, so the answer can only state it once Jarvis has calculated it.
    Without a verdict nothing is calculated, as before the check existed."""
    if llm_client is None or not (user_query or "").strip():
        return False
    prompt = _NEEDS_CALCULATION_PROMPT.format(question=_question_for_judging(user_query))
    try:
        response = llm_client.chat([ChatMessage(role=MessageRole.USER, content=prompt)])
        verdict = " ".join((response.message.content or "").split()).upper()
    except Exception as exc:
        debug_print(f"[debug] Calculation need check failed ({type(exc).__name__}); calculating nothing.")
        return False
    if verdict.startswith("CALCULATE"):
        return True
    if not verdict.startswith("READ"):
        debug_print(f"[debug] Unrecognized calculation need verdict: {verdict[:60]}; calculating nothing.")
    return False


_ANSWER_PERIOD_PROMPT = (
    "Today is {today}. A user asked a question, and an answer was written from the sources listed with it.\n"
    "OUTDATED - the question asks for a rule, rate, price, limit or benefit amount that is revised over time, and "
    "the answer gives it as it stood at an earlier time than the one the question asks about (now, when the "
    "question names no time), so it may no longer apply.\n"
    "CURRENT - anything else: facts for the time the question asks about, facts that do not change, and records "
    "such as names, numbers, identifiers, events, orders, returns and terms fixed when something was bought, "
    "signed or done, however old their sources are.\n"
    "If the question contains earlier turns followed by a latest message, judge the latest message.\n"
    "Reply with exactly one word: OUTDATED or CURRENT.\n\n"
    "Question: {question}\n\n"
    "Sources:\n{sources}\n\n"
    "Answer: {answer}\n\n"
    "Verdict:"
)


_PERIOD_MAX_SOURCES = 8


_PERIOD_ANSWER_CHARS = 2000


def _answer_is_outdated(user_query: str, response_text: str, sources: list[str], llm_client: Any) -> bool:
    """Whether an answer gives rules or figures from an earlier time than the
    question asks about (a question naming no time asks about now), judged by
    meaning with today's date and the sources' own labels and dates. Without a
    verdict the answer is kept, as before the check existed."""
    if llm_client is None or not (response_text or "").strip():
        return False
    listed = "\n".join(f"- {' '.join(str(source).split())}" for source in (sources or [])[:_PERIOD_MAX_SOURCES])
    prompt = _ANSWER_PERIOD_PROMPT.format(
        today=date.today().strftime("%B %d, %Y"),
        question=_question_for_judging(user_query),
        sources=listed or "- (not listed)",
        answer=" ".join(response_text.split())[:_PERIOD_ANSWER_CHARS],
    )
    verdict = ""
    try:
        with Spinner("Checking the answer's period"):
            response = llm_client.chat([ChatMessage(role=MessageRole.USER, content=prompt)])
            verdict = " ".join((response.message.content or "").split()).upper()
    except Exception as exc:
        debug_print(f"[debug] Answer period check failed ({type(exc).__name__}); keeping the answer.")
        return False
    if verdict.startswith("OUTDATED"):
        return True
    if not verdict.startswith("CURRENT"):
        debug_print(f"[debug] Unrecognized answer period verdict: {verdict[:60]}; keeping the answer.")
    return False


_QUESTION_TIME_PROMPT = (
    "You decide which time a question asks about.\n"
    "CHANGE - it asks how something changed over time or compares two times: what changed, how it differs "
    "from before, an increase or decrease from one year to another.\n"
    "EARLIER - it asks about one specific time before now: a past year, date or period (\"in 2023\", \"last "
    "year\", \"before the change\"), or an earlier version or edition of something.\n"
    "NOW - it asks about the present, about the future, or names no time.\n"
    "If the question contains earlier turns followed by a latest message, judge the latest message.\n"
    "Reply with exactly one word: CHANGE, EARLIER or NOW.\n\n"
    "Question: {question}\n\n"
    "Verdict:"
)


QUESTION_NOW = "now"


QUESTION_EARLIER = "earlier"


QUESTION_CHANGE = "change"


def _question_time(user_query: str, llm_client: Any) -> str:
    """Which time a question asks about, judged by meaning: QUESTION_EARLIER
    ("What was the limit in 2023?"), QUESTION_CHANGE ("What changed from last
    year?") or QUESTION_NOW. Only an earlier-time or change question consults
    earlier editions of a document, so an ordinary question never pays for
    searching them. Without a verdict, QUESTION_NOW (earlier editions are not
    consulted, as before they were kept)."""
    if llm_client is None or not (user_query or "").strip():
        return QUESTION_NOW
    prompt = _QUESTION_TIME_PROMPT.format(question=_question_for_judging(user_query))
    try:
        response = llm_client.chat([ChatMessage(role=MessageRole.USER, content=prompt)])
        verdict = " ".join((response.message.content or "").split()).upper()
    except Exception as exc:
        debug_print(f"[debug] Question time check failed ({type(exc).__name__}); not consulting earlier editions.")
        return QUESTION_NOW
    for word, label in (("CHANGE", QUESTION_CHANGE), ("EARLIER", QUESTION_EARLIER), ("NOW", QUESTION_NOW)):
        if verdict.startswith(word):
            return label
    debug_print(f"[debug] Unrecognized question time verdict: {verdict[:60]}; not consulting earlier editions.")
    return QUESTION_NOW


_QUESTION_SUBJECT_PROMPT = (
    "Restate what this question asks about as a short phrase, leaving out every date, year and period and any "
    "comparison or change (for \"How did the standard mileage rate change from 2024 to 2025?\" reply \"the "
    "standard mileage rate\"). Reply with the phrase only.\n\n"
    "Question: {question}\n\n"
    "Phrase:"
)


_QUESTION_SUBJECT_MAX_CHARS = 120


def _question_subject(user_query: str, llm_client: Any) -> str:
    """What a question about a change over time asks about, without its dates or
    change wording ("the gross income limit for a qualifying relative"), so
    each named year can be searched on its own ("... in 2024"). In its own
    words a change question ranks a document's "what's new" and "tax law
    changes" pages above the page that states the figure. Empty when no phrase
    can be had, so the question is searched in its own words, as before."""
    if llm_client is None or not (user_query or "").strip():
        return ""
    prompt = _QUESTION_SUBJECT_PROMPT.format(question=_question_for_judging(user_query))
    try:
        response = llm_client.chat([ChatMessage(role=MessageRole.USER, content=prompt)])
        phrase = " ".join((response.message.content or "").split()).strip(" \"'.")
    except Exception as exc:
        debug_print(f"[debug] Question subject failed ({type(exc).__name__}); searching the question only.")
        return ""
    return phrase if 0 < len(phrase) <= _QUESTION_SUBJECT_MAX_CHARS else ""


_ANSWER_SENSE_PROMPT = (
    "A user asked a question. An answer was written from sources that were found because they share words with "
    "the question.\n"
    "SAME - the answer is about what the question asks, in the sense the question means it: the same subject, "
    "and the same program, plan, law, account or kind of thing that the question's words refer to.\n"
    "OTHER - the answer is about something else that only shares words with the question: a different program, "
    "plan, law or account, or another meaning of one of its words.\n"
    "Reply with exactly one word: SAME or OTHER.\n\n"
    "Question: {question}\n\n"
    "Answer: {answer}\n\n"
    "Verdict:"
)


def _answer_means_question(user_query: str, response_text: str, llm_client: Any) -> bool:
    """Whether an answer written from a fallback source is about what the
    question means, not something that only shares its words: a health plan's
    "dependents" for a question about tax dependents, a store's "exclusions"
    for a question about the gift tax exclusion. Completeness alone cannot
    tell: such an answer does supply "who" or "how much". Judged by meaning;
    measured 69/69 (24 real fallback answers and 45 invented pairs, 3 runs
    each, including the same answer judged SAME for a health-plan question and
    OTHER for a tax question). Without a verdict the answer is kept, as before
    the check existed."""
    if llm_client is None or not (response_text or "").strip():
        return True
    # Judge what the answer says, not its source labels: a run of opaque file
    # names (mail message ids) after a correct answer was enough for an OTHER
    # verdict, and stripping them changed no other measured verdict.
    prompt = _ANSWER_SENSE_PROMPT.format(
        question=_question_for_judging(user_query),
        answer=" ".join(_strip_inline_citations(response_text).split())[:_PERIOD_ANSWER_CHARS],
    )
    try:
        response = llm_client.chat([ChatMessage(role=MessageRole.USER, content=prompt)])
        verdict = " ".join((response.message.content or "").split()).upper()
    except Exception as exc:
        debug_print(f"[debug] Answer meaning check failed ({type(exc).__name__}); keeping the answer.")
        return True
    if verdict.startswith("OTHER"):
        return False
    if not verdict.startswith("SAME"):
        debug_print(f"[debug] Unrecognized answer meaning verdict: {verdict[:60]}; keeping the answer.")
    return True


_ANSWER_YEAR_PROMPT = (
    "Today is {today}. An answer was written from the passages below, and it gives rules or figures as they stood "
    "at an earlier time.\n"
    "Which year do those rules or figures apply to, as the passages state it? Reply with the four-digit year only, "
    "or NONE when the passages do not state it.\n\n"
    "Passages:\n{passages}\n\n"
    "Answer: {answer}\n\n"
    "Year:"
)


_YEAR_PASSAGE_CHARS = 6000


def _answer_period_year(response_text: str, passages: list[str], llm_client: Any) -> int | None:
    """The earlier year a dated answer's rules or figures apply to, read by the
    model from the passages it was written from. Kept only when that year is
    written in the passages or the answer, and is before this year, so a guess
    is never shown to the user as the year; otherwise None."""
    if llm_client is None or not (response_text or "").strip():
        return None
    text = "\n".join(" ".join(str(line).split()) for line in (passages or []))
    prompt = _ANSWER_YEAR_PROMPT.format(
        today=date.today().strftime("%B %d, %Y"),
        passages=text[:_YEAR_PASSAGE_CHARS] or "(none)",
        answer=" ".join(response_text.split())[:_PERIOD_ANSWER_CHARS],
    )
    try:
        response = llm_client.chat([ChatMessage(role=MessageRole.USER, content=prompt)])
        reply = " ".join((response.message.content or "").split())
    except Exception as exc:
        debug_print(f"[debug] Answer year check failed ({type(exc).__name__}); naming no year.")
        return None
    match = re.match(r"\s*((?:19|20)\d{2})\b", reply)
    if not match or int(match.group(1)) >= date.today().year:
        return None
    written = re.search(rf"\b{match.group(1)}\b", text[:_YEAR_PASSAGE_CHARS] + " " + response_text)
    return int(match.group(1)) if written else None


_FIGURES_FIT_PROMPT = (
    "A calculation is about to be made from figures copied out of documents. Each figure is shown in the document "
    "text around it, marked [[like this]].\n"
    "Read the words that name each marked figure.\n"
    "NO - a marked figure's own words name a different item or period than the calculation, or name a total that "
    "also covers something the calculation does not mention.\n"
    "YES - otherwise.\n"
    "Reply with exactly one word: YES or NO.\n\n"
    "Calculation: {what}\n\n"
    "Figures:\n{figures}\n\n"
    "Verdict:"
)


def _figures_fit_calculation(what: str, figures: list[tuple[str, list[str]]], llm_client: Any) -> bool:
    """Whether each figure is the amount a calculation needs, judged by meaning
    from the document text around it: comparing a tax with a total that also
    holds insurance, or one year's figure with another's, gives an exact but
    wrong result. ``figures`` pairs each figure with its surrounding text.
    Without a verdict the calculation is kept, as before the check existed."""
    if llm_client is None or not figures:
        return True
    listed = "\n".join(
        f"{i}. {figure}: " + " | ".join(f'"{context}"' for context in contexts)
        for i, (figure, contexts) in enumerate(figures, 1)
    )
    prompt = _FIGURES_FIT_PROMPT.format(what=" ".join(what.split()), figures=listed)
    try:
        response = llm_client.chat([ChatMessage(role=MessageRole.USER, content=prompt)])
        verdict = " ".join((response.message.content or "").split()).upper()
    except Exception as exc:
        debug_print(f"[debug] Figure check failed ({type(exc).__name__}); keeping the calculation.")
        return True
    if verdict.startswith("NO"):
        return False
    if not verdict.startswith("YES"):
        debug_print(f"[debug] Unrecognized figure check verdict: {verdict[:60]}; keeping the calculation.")
    return True
