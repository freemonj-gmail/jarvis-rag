"""Calculations over figures copied from the evidence.

A question such as "the percentage increase of my property tax from 2024 to
2026" asks for a number no document states. The model must not do that
arithmetic (asked once on the same evidence it gave 12.40 and then 12.41 for one
percentage), and the figure check rightly rejects a number the evidence never
gives. So the model only writes each calculation with figures copied from the
evidence; Jarvis checks that every figure is there, and the calculator computes
it exactly. Each result joins the evidence as a calculated line, which the
answer may then state. The time between two dates is calculated the same way:
the model copies the dates (or "today"), and Jarvis reads and measures them.
"""

import json
import re
from datetime import datetime
from decimal import ROUND_HALF_UP, Decimal
from typing import Any

from llama_index.core.base.llms.types import ChatMessage, MessageRole

from jarvisrag.common.dates import dates_in, is_today, long_date, parse_date, span_phrase
from jarvisrag.common.numbers import NUMBER_PATTERN, number_value
from jarvisrag.config import debug_print
from jarvisrag.iotools import Spinner
from jarvisrag.answer.generation import _llm_output_budget
from jarvisrag.answer.grounding import _concrete_values
from jarvisrag.answer.math import MathQueryRouter
from jarvisrag.answer.prompts import _calculation_task, _evidence_prompt
from jarvisrag.answer.verdicts import _figures_fit_calculation, _question_needs_calculation
from jarvisrag.retrieval import email_header
from jarvisrag.speech import CALCULATED_LABEL


# Room for a handful of one-line calculations; the task asks for nothing else.
_CALCULATION_MAX_TOKENS = 400


# Bounds the lines added to the evidence if the model lists more than any one
# question needs.
_MAX_CALCULATIONS = 8


_CALCULATION_OBJECT_RE = re.compile(r"\{[^{}]*\}")


# Each operation the model may name, with the fewest and most figures it takes
# (None = any number).
_OPERATION_FIGURES: dict[str, tuple[int, int | None]] = {
    "percentage_change": (2, 2),
    "change": (2, 2),
    "percentage_of": (2, 2),
    "difference": (2, 2),
    "quotient": (2, 2),
    "product": (2, 2),
    "sum": (2, None),
    "average": (2, None),
}


_FIGURE_RE = re.compile(r"-?" + NUMBER_PATTERN)


# Text kept around each place a figure appears: the words naming an amount
# usually come before it ("Total annual taxes and/or insurance: $9,870.00").
_CONTEXT_BEFORE = 160


_CONTEXT_AFTER = 40


# An email names its date before its subject ("Date: ... Subject: ..."), so a
# date is shown with more of the text after it than an amount is.
_DATE_CONTEXT_AFTER = 120


# The operation that measures time: its figures are dates, not amounts.
_DATE_SPAN = "days_between"


# Only the highest-ranked place a figure appears is shown: the same number can
# recur elsewhere under other words (a tax bill total that is also one line of
# an escrow projection), and several readings at once blur which words name it.
_MAX_CONTEXTS = 1


_ROUTER = MathQueryRouter()


def _figure(text: str) -> Decimal | None:
    """The one number written in ``text`` ("$4,100.25" -> 4100.25), else None."""
    found = _FIGURE_RE.findall(text)
    return number_value(found[0]) if len(found) == 1 else None


def _plain(value: Decimal) -> str:
    """``value`` without grouping or exponent ("4100.25", "1000")."""
    return format(value.normalize(), "f")


def _calculation_phrase(operation: str, values: list[Decimal]) -> str | None:
    """The calculator's wording of ``operation`` on ``values``; None for an
    unknown operation, the wrong number of figures, or a zero divisor. A
    percentage change and a change are named for what the figures do (4,312.80
    to 4,100.25 is a decrease), so the result is never a negative "increase"
    or a negative change."""
    if operation not in _OPERATION_FIGURES:
        return None
    fewest, most = _OPERATION_FIGURES[operation]
    if len(values) < fewest or (most is not None and len(values) > most):
        return None
    names = [_plain(value) for value in values]
    if operation in {"sum", "average"}:
        return f"{operation} of {', '.join(names[:-1])} and {names[-1]}"
    first, second = values
    if operation == "percentage_change":
        if first <= 0:
            return None
        direction = "decrease" if second < first else "increase"
        return f"percentage {direction} from {names[0]} to {names[1]}"
    if operation == "change":
        return f"{names[0]} minus {names[1]}" if second < first else f"{names[1]} minus {names[0]}"
    if operation in {"percentage_of", "quotient"} and second == 0:
        return None
    wording = {"percentage_of": "as a percentage of", "difference": "minus", "quotient": "divided by", "product": "times"}
    return f"{names[0]} {wording[operation]} {names[1]}"


def _rounded_note(text: str, value: Decimal) -> str:
    """The two-decimal form of a result written to more places, which is the
    form an answer states ("5.18 percent" for 5.183830254253)."""
    if value == value.quantize(Decimal("0.01")):
        return ""
    rounded = value.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    unit = " percent" if text.rstrip(".").endswith("percent") else ""
    return f" Rounded to two decimal places: {rounded}{unit}."


def _planned_calculations(reply: str) -> list[dict[str, Any]]:
    """The JSON objects in the model's reply, whether written one per line, in
    a list or inside a code fence."""
    planned: list[dict[str, Any]] = []
    for raw in _CALCULATION_OBJECT_RE.findall(reply or ""):
        try:
            item = json.loads(raw)
        except ValueError:
            continue
        if isinstance(item, dict):
            planned.append(item)
    return planned


def _figure_contexts(value: Decimal, evidence_lines: list[str]) -> list[str]:
    """The document text around each place the evidence states ``value``,
    labelled with its source, so the words that say what the figure is come
    from the documents themselves rather than from the model."""
    contexts: list[str] = []
    for line in evidence_lines:
        source, _, body = line.lstrip("- ").partition(": ")
        if not body:
            source, body = "", line
        for match in _FIGURE_RE.finditer(body):
            found = number_value(match.group(0))
            if found is None or abs(found) != abs(value):
                continue
            # The figure is marked: the surrounding text often holds other
            # numbers, each named by its own words.
            before = body[max(0, match.start() - _CONTEXT_BEFORE) : match.start()]
            after = body[match.end() : match.end() + _CONTEXT_AFTER]
            around = " ".join(f"{before}[[{match.group(0)}]]{after}".split())
            contexts.append(f"{source}: ...{around}..." if source else f"...{around}...")
            if len(contexts) >= _MAX_CONTEXTS:
                return contexts
    return contexts


def _date_contexts(when: datetime, has_time: bool, lines: list[str]) -> list[str]:
    """The text around the first place ``lines`` write the date ``when`` (in
    any form; to the minute when both state a time), labelled with its source."""
    for line in lines:
        source, _, body = line.lstrip("- ").partition(": ")
        if not body:
            source, body = "", line
        for match, found, found_has_time in dates_in(body):
            if found.date() != when.date():
                continue
            if has_time and found_has_time and (found.hour, found.minute) != (when.hour, when.minute):
                continue
            before = body[max(0, match.start() - _CONTEXT_BEFORE) : match.start()]
            after = body[match.end() : match.end() + _DATE_CONTEXT_AFTER]
            around = " ".join(f"{before}[[{match.group(0)}]]{after}".split())
            return [f"{source}: ...{around}..." if source else f"...{around}..."]
    return []


def _with_sent_dates(evidence_lines: list[str]) -> list[str]:
    """The evidence with each email excerpt that does not show its own sent
    date led by its subject and sent date, for the calculation step only: a
    time span needs when a message was sent, which a later part of a forwarded
    message does not say (its quoted date is the original's)."""
    noted: list[str] = []
    for line in evidence_lines:
        source, separator, body = line.lstrip("- ").partition(": ")
        subject, sent = email_header(source) if separator else ("", "")
        if not sent or sent in body:
            noted.append(line)
            continue
        note = f'(Email "{subject}", sent {sent})' if subject else f"(Email sent {sent})"
        noted.append(f"- {source}: {note} {body}")
    return noted


def _date_span_line(what: str, figures: list[str], evidence_lines: list[str], user_query: str,
                    llm_client: Any) -> str | None:
    """The calculated line for the time between two dates the evidence or the
    question writes, or from one of them to today (read from the system clock;
    the line names today's date, so an answer stating it is supported by the
    evidence); None when a date is not stated there or is not the date the
    calculation needs."""
    if len(figures) != 2:
        debug_print(f"[debug] Calculation skipped; a time span takes two dates: {figures}")
        return None
    now = datetime.now()
    readings: list[tuple[datetime, bool]] = []
    stated: list[tuple[str, list[str]]] = []
    for figure in figures:
        if is_today(figure):
            readings.append((now, True))
            stated.append((figure, ["[[today]], the current date"]))
            continue
        reading = parse_date(figure)
        if reading is None:
            debug_print(f"[debug] Calculation skipped; not a full date: {figure!r}.")
            return None
        contexts = _date_contexts(*reading, evidence_lines) or (
            ["given in the question"] if _date_contexts(*reading, [user_query]) else [])
        if not contexts:
            debug_print(f"[debug] Calculation skipped; the date is not in the evidence: {figure!r}.")
            return None
        readings.append(reading)
        stated.append((figure, contexts))
    if not _figures_fit_calculation(what, stated, llm_client):
        debug_print(f"[debug] Calculation skipped; the dates are not the ones it needs: {what}: {figures}")
        return None
    (start, start_has_time), (end, end_has_time) = readings
    names = [f"today ({long_date(now)})" if is_today(figure) else figure for figure in figures]
    return f"- {CALCULATED_LABEL}: {what}: {span_phrase(start, start_has_time, end, end_has_time)}, from {names[0]} to {names[1]}."


def _calculated_lines(reply: str, evidence_lines: list[str], user_query: str, llm_client: Any) -> list[str]:
    """Evidence lines for the calculations in the model's reply that use only
    figures the evidence or question states, whose surrounding text shows they
    are the amounts the calculation needs, and that the calculator computes."""
    allowed_values = _concrete_values("\n".join([*evidence_lines, user_query]))
    lines: list[str] = []
    for item in _planned_calculations(reply):
        what = str(item.get("what") or "").strip().rstrip(".").strip()
        operation = str(item.get("operation") or "").strip().lower()
        figures = item.get("figures")
        if not what or not isinstance(figures, list):
            continue
        figures = [str(figure).strip() for figure in figures]
        if operation == _DATE_SPAN:
            text = _date_span_line(what, figures, _with_sent_dates(evidence_lines), user_query, llm_client)
            if text and text not in lines:
                lines.append(text)
            if len(lines) >= _MAX_CALCULATIONS:
                break
            continue
        values = [_figure(figure) for figure in figures]
        if not values or any(value is None for value in values):
            debug_print(f"[debug] Calculation skipped; each figure must be one number: {figures}")
            continue
        unsupported = _concrete_values("\n".join([what, *figures])) - allowed_values
        if unsupported:
            debug_print(f"[debug] Calculation skipped; figures not in the evidence: {sorted(unsupported)}.")
            continue
        known = [value for value in values if value is not None]
        stated = [(figure, _figure_contexts(value, evidence_lines) or ["given in the question"])
                  for figure, value in zip(figures, known)]
        if not _figures_fit_calculation(what, stated, llm_client):
            debug_print(f"[debug] Calculation skipped; the figures are not the amounts it needs: {what}: {figures}")
            continue
        phrase = _calculation_phrase(operation, known)
        result = _ROUTER.solve(phrase) if phrase else None
        if result is None or result.value is None:
            debug_print(f"[debug] Calculation skipped; cannot compute {operation!r} of {figures}.")
            continue
        text = f"- {CALCULATED_LABEL}: {what}: {result.response_text}"
        if operation == "change":
            first, second = known
            direction = "a decrease" if second < first else ("no change" if second == first else "an increase")
            text = f"- {CALCULATED_LABEL}: {what}: {direction} from {_plain(first)} to {_plain(second)}; {result.response_text}"
        text += _rounded_note(result.response_text, result.value)
        if text not in lines:
            lines.append(text)
        if len(lines) >= _MAX_CALCULATIONS:
            break
    return lines


def _calculation_evidence(user_query: str, evidence_lines: list[str], llm_client: Any) -> list[str]:
    """Calculated lines to add to the evidence when the question asks for a
    number worked out from figures in it; [] otherwise. Every figure a
    calculation uses must appear in the evidence or the question."""
    if not evidence_lines or llm_client is None or not _question_needs_calculation(user_query, llm_client):
        return []
    prompt = _evidence_prompt(user_query, _with_sent_dates(evidence_lines), _calculation_task())
    reply = ""
    try:
        with Spinner("Calculating"), _llm_output_budget(llm_client, _CALCULATION_MAX_TOKENS):
            reply = (llm_client.chat([ChatMessage(role=MessageRole.USER, content=prompt)]).message.content or "").strip()
    except Exception as exc:
        debug_print(f"[debug] Calculation step failed ({type(exc).__name__}); answering without calculations.")
        return []
    lines = _calculated_lines(reply, evidence_lines, user_query, llm_client)
    debug_print(f"[debug] Calculations added to the evidence: {len(lines)}.")
    if not lines:
        debug_print(f"[debug] Calculation reply: {reply[:800]}")
    for line in lines:
        debug_print(f"[debug] {line}")
    return lines


# An amount written with cents ("1,250.40", "-85.10"), the form bills, invoices
# and statements print; whole numbers (limits, counts, years) are left alone.
_CENTS_AMOUNT_RE = re.compile(r"(?<![\w.,])-?\$?((?:\d{1,3}(?:,\d{3})+|\d+)\.\d{2})(?![\d])")


_EVIDENCE_PAGE_SUFFIX_RE = re.compile(r",\s*page\s*\d+\s*$", re.IGNORECASE)


_MAX_ARITHMETIC_NOTES = 2


def _cents_amounts(text: str) -> set[Decimal]:
    return {Decimal(raw.replace(",", "")) for raw in _CENTS_AMOUNT_RE.findall(text or "")}


def _document_arithmetic_note(answer: str, evidence_lines: list[str]) -> str:
    """A note showing how an amount the answer gives comes out of
    other amounts in the same document ("650.40 is 1,300.80 minus
    650.40"), when the answer does not already give both. A bill labels what
    is left to pay after a payment "Total Annual Amount Due", and the model
    answered with it as the year's charge however it was instructed; the
    document's own arithmetic shows the whole charge and what was paid beside
    it, for any bill, invoice or statement. Only amounts written with cents in
    one document count, so unrelated figures cannot combine. "" when none."""
    stated = {amount for amount in _cents_amounts(answer) if amount > 0}
    if not stated:
        return ""
    by_document: dict[str, set[Decimal]] = {}
    for line in evidence_lines:
        label, _, body = str(line).lstrip("- ").partition(": ")
        name = _EVIDENCE_PAGE_SUFFIX_RE.sub("", label).strip()
        if body and name and name != CALCULATED_LABEL:
            by_document.setdefault(name, set()).update(abs(a) for a in _cents_amounts(body))
    notes: list[str] = []
    for result in sorted(stated, reverse=True):
        for name, amounts in sorted(by_document.items()):
            if result not in amounts:
                continue
            for whole in sorted(amounts, reverse=True):
                part = whole - result
                if whole <= result or part <= 0 or part not in amounts or {whole, part} <= stated:
                    continue
                notes.append(f"in {name}, {result:,.2f} is {whole:,.2f} minus {part:,.2f}")
                break
            if len(notes) >= _MAX_ARITHMETIC_NOTES:
                break
        if len(notes) >= _MAX_ARITHMETIC_NOTES:
            break
    if not notes:
        return ""
    return "Note: " + "; ".join(notes) + "."
