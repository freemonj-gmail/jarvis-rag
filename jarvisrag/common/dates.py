"""Dates written in text, and the time around the question: one shared reading.

A question can name a time relative to when it is asked ("last year", "two years
ago", "last month"); the documents never say which year that is. The system clock
does, so the phrase is given its explicit date ("last year (2025)") before the
question is searched and answered, the way a person would read it on that day.

A document or email writes a date in many forms ("Fri, 18 Sep 2026 16:27:21
+0000", "September 18, 2026 at 12:26 PM EDT", "09/18/2026", "2026-09-18"). Each
is read into one calendar date, so the time between two of them, or from one of
them to today, is computed exactly by Jarvis rather than estimated by the model.
"""

import email.utils
import re
import warnings
from datetime import datetime, timedelta
from typing import Callable

from dateutil import parser as date_parser
from dateutil.relativedelta import relativedelta

_NUMBER_WORDS = {
    "a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
}
_COUNT = r"(?P<count>\d{1,3}|" + "|".join(_NUMBER_WORDS) + r")"
_UNIT = r"(?P<unit>day|week|month|year)s?\b"
# A phrase already given its date ("last year (2025)") is left as it is.
_UNDATED = r"(?:'s|\u2019s)?(?!\s*\()"
# So is one naming a period of something else ("the last week of December").
_UNRESOLVED = _UNDATED + r"(?!\s+of\b)"


def long_date(day: datetime) -> str:
    """``day`` as "December 28, 2026"."""
    return f"{day:%B} {day.day}, {day.year}"


def _shifted(now: datetime, unit: str, count: int) -> datetime:
    """``now`` moved back ``count`` units (calendar months and years)."""
    if unit == "year":
        return now - relativedelta(years=count)
    if unit == "month":
        return now - relativedelta(months=count)
    return now - timedelta(weeks=count) if unit == "week" else now - timedelta(days=count)


def _count(word: str) -> int:
    return int(word) if word.isdigit() else _NUMBER_WORDS[word.lower()]


def _since(match: re.Match, now: datetime) -> str:
    count = _count(match.group("count")) if match.groupdict().get("count") else 1
    return f"since {long_date(_shifted(now, match.group('unit').lower(), count))}"


def _ago(match: re.Match, now: datetime) -> str:
    unit = match.group("unit").lower()
    then = _shifted(now, unit, _count(match.group("count")))
    return {"year": str(then.year), "month": f"{then:%B} {then.year}"}.get(unit, long_date(then))


def _before_last(match: re.Match, now: datetime) -> str:
    unit = match.group("unit").lower()
    then = _shifted(now, unit, 2)
    return {"year": str(then.year), "month": f"{then:%B} {then.year}"}.get(unit, long_date(then))


def _calendar(match: re.Match, now: datetime) -> str:
    offset = {"this": 0, "current": 0, "last": -1, "previous": -1, "prior": -1, "next": 1, "coming": 1}[
        match.group("which").lower()]
    unit = match.group("unit").lower()
    if unit == "year":
        return str(now.year + offset)
    if unit == "month":
        month = now + relativedelta(months=offset)
        return f"{month:%B} {month.year}"
    monday = now - timedelta(days=now.weekday()) + timedelta(weeks=offset)
    sunday = monday + timedelta(days=6)
    return f"{long_date(monday)} to {long_date(sunday)}"


def _named_day(match: re.Match, now: datetime) -> str:
    offset = {"today": 0, "yesterday": -1, "tomorrow": 1}[match.group("day").lower()]
    return long_date(now + timedelta(days=offset))


def _day_before_yesterday(_match: re.Match, now: datetime) -> str:
    return long_date(now - timedelta(days=2))


# Longest phrases first: "in the past 3 months" is a span, "last month" a month.
# A counted span keeps "of" ("the last 2 years of returns"); an uncounted one
# with "of" names a part of something else ("the last year of the loan").
_RELATIVE_PHRASES: list[tuple[re.Pattern, Callable[[re.Match, datetime], str]]] = [
    (re.compile(r"\b(?:(?:in|over|during|within|for)\s+)?the\s+(?:last|past|previous)\s+" + _COUNT + r"\s+"
                + _UNIT + _UNDATED, re.IGNORECASE), _since),
    (re.compile(r"\b(?:(?:in|over|during|within|for)\s+)?the\s+(?:last|past|previous)\s+"
                + _UNIT + _UNRESOLVED, re.IGNORECASE), _since),
    (re.compile(r"\b(?:last|past|previous)\s+" + _COUNT + r"\s+" + _UNIT + _UNDATED, re.IGNORECASE), _since),
    (re.compile(r"\b" + _COUNT + r"\s+" + _UNIT + r"\s+ago\b(?!\s*\()", re.IGNORECASE), _ago),
    (re.compile(r"\bthe\s+(?P<unit>day|week|month|year)\s+before\s+last\b(?!\s*\()", re.IGNORECASE), _before_last),
    (re.compile(r"\bthe\s+day\s+before\s+yesterday\b(?!\s*\()", re.IGNORECASE), _day_before_yesterday),
    (re.compile(r"\b(?P<which>this|current|last|previous|prior|next|coming)\s+(?P<unit>week|month|year)\b"
                + _UNRESOLVED, re.IGNORECASE), _calendar),
    (re.compile(r"\b(?P<day>today|yesterday|tomorrow)\b" + _UNRESOLVED, re.IGNORECASE), _named_day),
]


def with_explicit_dates(text: str, now: datetime | None = None) -> str:
    """``text`` with each time named relative to now followed by its date:
    "last year" -> "last year (2025)", "two years ago" -> "two years ago (2024)",
    "in the past 3 months" -> "in the past 3 months (since September 27, 2026)".
    The phrase itself is kept, so the question reads as the user wrote it."""
    if not text:
        return text
    now = now or datetime.now()
    taken: list[tuple[int, int, str]] = []
    for pattern, resolve in _RELATIVE_PHRASES:
        for match in pattern.finditer(text):
            if any(start < match.end() and match.start() < end for start, end, _ in taken):
                continue
            taken.append((match.start(), match.end(), resolve(match, now)))
    for _start, end, resolved in sorted(taken, reverse=True):
        text = f"{text[:end]} ({resolved}){text[end:]}"
    return text


_MONTH = (r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|June?|July?|Aug(?:ust)?|"
          r"Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\.?")
_WEEKDAY = r"(?:(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun)[a-z]*\.?,?\s+)?"
_TIME = (r"(?:,?\s*(?:at\s+)?\d{1,2}:\d{2}(?::\d{2})?(?:\s*(?:[AaPp]\.[Mm]\.|[AaPp][Mm]\b))?"
         r"(?:\s*(?:[+-]\d{4}|(?-i:[A-Z]{2,4})\b))?)?")
# A date with its day, month and year, in the forms documents and emails write.
_DATE_RE = re.compile(
    r"\b(?:" + _WEEKDAY + r"\d{1,2}\s+" + _MONTH + r",?\s+\d{4}"
    r"|" + _WEEKDAY + _MONTH + r"\s+\d{1,2}(?:st|nd|rd|th)?,?\s+\d{4}"
    r"|\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2})?)?"
    r"|\d{1,2}/\d{1,2}/(?:\d{4}|\d{2})(?!\d))" + _TIME,
    re.IGNORECASE,
)

# Zone abbreviations written in US email and documents; dateutil knows only UTC.
_ZONES = {name: hours * 3600 for name, hours in {
    "UTC": 0, "GMT": 0, "UT": 0, "Z": 0, "EST": -5, "EDT": -4, "CST": -6, "CDT": -5,
    "MST": -7, "MDT": -6, "PST": -8, "PDT": -7, "AKST": -9, "AKDT": -8, "HST": -10}.items()}

_TODAY_WORDS = {"today", "now", "today's date", "the current date", "current date"}


def _local(moment: datetime) -> datetime:
    """``moment`` in local time without a zone, so dates from different zones
    and the clock compare on one calendar."""
    return moment.astimezone().replace(tzinfo=None) if moment.tzinfo else moment


def parse_date(text: str) -> tuple[datetime, bool] | None:
    """The date ``text`` writes, in local time, and whether it states a time of
    day; None unless it states a day, a month and a year."""
    text = " ".join((text or "").split()).strip(" .,;()[]\"'")
    if not text or not re.search(r"\d", text):
        return None
    try:
        parsed = email.utils.parsedate_to_datetime(text)
        if parsed is not None:
            return _local(parsed), True
    except (TypeError, ValueError, IndexError):
        pass
    readings = []
    # Read twice with different defaults: a part the text does not state takes
    # the default, so it differs between the two readings.
    for default in (datetime(2000, 1, 1, 0, 0), datetime(2001, 2, 2, 1, 1)):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                readings.append(date_parser.parse(text, default=default, fuzzy=True, tzinfos=_ZONES))
        except (ValueError, OverflowError, TypeError):
            return None
    first, second = readings
    if (first.year, first.month, first.day) != (second.year, second.month, second.day):
        return None
    has_time = (first.hour, first.minute) == (second.hour, second.minute)
    return _local(first), has_time


def is_today(text: str) -> bool:
    """Whether a calculation figure means the current date rather than a date
    written in the evidence."""
    return " ".join((text or "").lower().split()).strip(" .") in _TODAY_WORDS


def dates_in(text: str) -> list[tuple[re.Match, datetime, bool]]:
    """Each full date ``text`` writes, with its reading."""
    found = []
    for match in _DATE_RE.finditer(text or ""):
        reading = parse_date(match.group(0))
        if reading is not None:
            found.append((match, *reading))
    return found


def _plural(count: int, unit: str) -> str:
    return f"{count} {unit}{'' if count == 1 else 's'}"


def _parts(parts: list[tuple[int, str]]) -> str:
    named = [_plural(count, unit) for count, unit in parts if count]
    return " and ".join([", ".join(named[:-1]), named[-1]]) if len(named) > 1 else (named[0] if named else "")


def span_phrase(start: datetime, start_has_time: bool, end: datetime, end_has_time: bool) -> str:
    """The time from ``start`` to ``end`` in words: hours and minutes (minutes
    and seconds under an hour) when both state a time and are less than two
    days apart, else calendar days, with weeks or months and years beside a
    long span ("100 days (3 months and 9 days)"). A start after the end is said
    so ("2 days before")."""
    if end < start:
        return f"{span_phrase(end, end_has_time, start, start_has_time)} before"
    if start_has_time and end_has_time and end - start < timedelta(days=2):
        seconds = int((end - start).total_seconds())
        if seconds < 3600:
            return _parts([(seconds // 60, "minute"), (seconds % 60, "second")]) or "0 seconds"
        minutes = seconds // 60
        return _parts([(minutes // 60, "hour"), (minutes % 60, "minute")])
    days = (end.date() - start.date()).days
    phrase = _plural(days, "day")
    calendar = relativedelta(end.date(), start.date())
    if days >= 60:
        detail = _parts([(calendar.years, "year"), (calendar.months, "month"), (calendar.days, "day")])
    elif days >= 14:
        detail = _parts([(days // 7, "week"), (days % 7, "day")])
    else:
        detail = ""
    return f"{phrase} ({detail})" if detail and detail != phrase else phrase
