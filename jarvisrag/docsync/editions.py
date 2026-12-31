"""Earlier editions of downloaded documents that are replaced in place.

Publishers such as the IRS replace a yearly publication at the same URL, so a
refresh would otherwise lose last year's edition -- and with it any answer
about an earlier year or about what changed. When a refresh brings a NEWER
edition, the copy being replaced is kept beside its set in
``<corpus_dir>_editions``, named for when it was published, e.g.
``TSP_BK25_Distributions (published 2026-09).pdf``, or, for a document that
covers a tax year, ``IRS_Pub_17_Your_Federal_Income_Tax (2025 tax year,
published 2026-01).pdf``. One copy is kept per year (the tax year when there
is one, else the publication year: a same-year revision just replaces the
current file) and the newest ``EDITIONS_KEPT`` years are kept. The folder sits
beside the corpus, not inside it, so earlier editions never enter the set's
own index; Jarvis consults them as a separate fallback-only domain (see
answer/bootstrap.py).

The dates are read by the model from what the document prints -- its title,
cover, or a revision stamp on the back page -- and count only when written
there; when nothing printed gives a publication date, the file's own modified
(else created) date is used. A copy with no date at all is replaced without
being kept, never filed under a guessed date. Model and readers are imported
lazily, only when a document actually changes.
"""

from __future__ import annotations

import os
import re
import shutil
from dataclasses import dataclass
from typing import Any, Callable, Optional


EDITIONS_KEPT = 3


_EDITIONS_SUFFIX = "_editions"


_OPENING_CHARS = 4500


_CLOSING_CHARS = 1500


_MONTHS = ("january", "february", "march", "april", "may", "june", "july", "august",
           "september", "october", "november", "december")


_EDITION_NAME_RE = re.compile(
    r"^(?P<stem>.+) \((?=\d{4} tax year|published )(?:(?P<tax>\d{4}) tax year)?(?:, )?"
    r"(?:published (?P<pub>\d{4})(?:-\d{2})?)?\)(?P<ext>\.[^.]+)?$"
)


_EDITION_PROMPT = (
    "Here are the opening and closing text of a document that is republished from time to time. Answer two "
    "questions from what is printed in it.\n"
    "PUBLISHED - when this edition was published or revised, as printed: a publication, revision or edition "
    "date such as \"(9/2026)\", \"January 2026\", \"Rev. 12-2025\" or \"April, 1998\" (often on the back page). "
    "Give it as YYYY-MM, or YYYY when no month is printed, or NONE.\n"
    "TAX YEAR - the tax year or plan year this edition covers, when it names one (such as the year in "
    "\"2025 Publication 17\" or \"for use in preparing 2025 returns\"); NONE when it names no such year.\n"
    "Reply on one line exactly like: PUBLISHED: 2026-09; TAX YEAR: NONE\n\n"
    "Opening text:\n{opening}\n\n"
    "Closing text:\n{closing}\n\n"
    "Reply:"
)


@dataclass(frozen=True)
class Edition:
    """When a copy was published ("YYYY-MM" or "YYYY") and, for a document
    that covers one, its tax or plan year."""
    published: Optional[str] = None
    tax_year: Optional[int] = None

    @property
    def year(self) -> int:
        """The year one copy is kept per."""
        return self.tax_year if self.tax_year is not None else int(str(self.published)[:4])

    @property
    def label(self) -> str:
        parts = ([f"{self.tax_year} tax year"] if self.tax_year is not None else []) + (
            [f"published {self.published}"] if self.published else [])
        return ", ".join(parts)


def editions_dir(corpus_dir: str) -> str:
    """The folder beside a set's corpus that keeps its earlier editions."""
    return os.path.normpath(corpus_dir) + _EDITIONS_SUFFIX


def edition_name(doc_name: str, edition: Edition) -> str:
    stem, ext = os.path.splitext(doc_name)
    return f"{stem} ({edition.label}){ext}"


def _editions_of(folder: str, doc_name: str) -> dict[int, str]:
    """Year kept per -> file name, for the kept editions of one document."""
    stem, ext = os.path.splitext(doc_name)
    found: dict[int, str] = {}
    try:
        names = os.listdir(folder)
    except OSError:
        return found
    for name in names:
        match = _EDITION_NAME_RE.match(name)
        if match and match.group("stem") == stem and (match.group("ext") or "") == ext:
            found[int(match.group("tax") or match.group("pub"))] = name
    return found


def _file_date(meta: dict) -> Optional[str]:
    """A PDF's modified (else created) date as "YYYY-MM" (or "YYYY"), from
    "D:20130722..." or a written-out date such as "Tuesday, May 05, 1998"."""
    for key in ("modDate", "creationDate"):
        value = str(meta.get(key) or "")
        stamp = re.match(r"D:((?:19|20)\d{2})(\d{2})?", value)
        if stamp:
            return f"{stamp.group(1)}-{stamp.group(2)}" if stamp.group(2) else stamp.group(1)
        written = re.search(r"\b(" + "|".join(_MONTHS) + r")\b\D*?\b((?:19|20)\d{2})\b", value, re.IGNORECASE)
        if written:
            return f"{written.group(2)}-{_MONTHS.index(written.group(1).lower()) + 1:02d}"
        year = re.search(r"\b((?:19|20)\d{2})\b", value)
        if year:
            return year.group(1)
    return None


def document_text(path: str) -> tuple[str, str, Optional[str]]:
    """(opening text, closing text, file date) of a PDF, an HTML page or a text
    file. Editions are dated on the title or cover, or in a revision stamp on
    the back page; a PDF's own modified/created date is kept separately."""
    lowered = path.lower()
    try:
        if lowered.endswith(".pdf"):
            import fitz  # type: ignore[import-not-found]

            with fitz.open(path) as pdf:
                pages = [" ".join(str(page.get_text("text")).split()) for page in pdf]
                meta = pdf.metadata or {}
            text = " ".join(pages)
            closing = " ".join(pages[-2:])[-_CLOSING_CHARS:] if len(text) > _OPENING_CHARS else ""
            return text[:_OPENING_CHARS], closing, _file_date(meta)
        with open(path, "rb") as handle:
            raw = handle.read()
        if lowered.endswith((".html", ".htm")):
            from bs4 import BeautifulSoup

            soup = BeautifulSoup(raw, "html.parser")
            for tag in soup.find_all(["script", "style", "nav"]):
                tag.decompose()
            text = " ".join(soup.get_text(" ").split())
        else:
            text = " ".join(raw.decode("utf-8", errors="ignore").split())
        closing = text[-_CLOSING_CHARS:] if len(text) > _OPENING_CHARS else ""
        return text[:_OPENING_CHARS], closing, None
    except Exception:  # noqa: BLE001 - an unreadable file simply has no date
        return "", "", None


def read_edition(path: str, llm: Any = None) -> Optional[Edition]:
    """When a copy was published and which tax year it covers, as the document
    prints them (read by the model; a date counts only when its year is
    written there). With no printed publication date, the file's own modified
    (else created) date is used; a file date never overrides a printed one,
    since a yearly publication is often produced the year after the year it
    covers. None when there is no date at all, or the model is unavailable (it
    cannot then be told what is printed). The year a text mentions most is
    NOT used: measured on the real corpus it named 1960 for a 2026 benefits
    booklet and 2020 for a 2026 IRS page."""
    opening, closing, file_date = document_text(path)
    if not (opening or closing or file_date) or llm is None:
        return None
    from llama_index.core.base.llms.types import ChatMessage, MessageRole

    prompt = _EDITION_PROMPT.format(opening=opening or "(none)", closing=closing or "(none)")
    try:
        response = llm.chat([ChatMessage(role=MessageRole.USER, content=prompt)])
        reply = " ".join((response.message.content or "").split()).upper()
    except Exception:  # noqa: BLE001 - no date rather than a guessed one
        return None
    printed = f"{opening} {closing}"

    def written(year: str) -> bool:
        return bool(re.search(rf"\b{year}\b", printed))

    published = None
    match = re.search(r"PUBLISHED:\s*((?:19|20)\d{2})(?:-(\d{1,2}))?", reply)
    if match and written(match.group(1)):
        month = int(match.group(2)) if match.group(2) else 0
        published = f"{match.group(1)}-{month:02d}" if 1 <= month <= 12 else match.group(1)
    tax = re.search(r"TAX YEAR:\s*((?:19|20)\d{2})", reply)
    tax_year = int(tax.group(1)) if tax and written(tax.group(1)) else None
    published = published or file_date
    if published is None and tax_year is None:
        return None
    return Edition(published=published, tax_year=tax_year)


def _keep(folder: str, doc_name: str, source_path: str, edition: Edition) -> str:
    """Store ``source_path`` as the copy kept for ``edition.year`` (replacing an
    earlier copy for that year) and drop years beyond the newest EDITIONS_KEPT."""
    os.makedirs(folder, exist_ok=True)
    previous = _editions_of(folder, doc_name).get(edition.year)
    name = edition_name(doc_name, edition)
    shutil.copy2(source_path, os.path.join(folder, name))
    if previous and previous != name:
        os.remove(os.path.join(folder, previous))
    kept = _editions_of(folder, doc_name)
    for old_year in sorted(kept, reverse=True)[EDITIONS_KEPT:]:
        try:
            os.remove(os.path.join(folder, kept[old_year]))
        except OSError:
            pass
    return name


def archive_replaced(
    corpus_dir: str, doc_name: str, old_path: str, new_path: str, llm: Any = None
) -> tuple[Optional[str], str]:
    """Keep the copy a refresh is about to replace when the new copy is for a
    later year. A same-year revision is simply replaced. Returns (kept file's
    name or None, a note when a copy may have been lost because it carries no
    date)."""
    old = read_edition(old_path, llm)
    new = read_edition(new_path, llm)
    if old is None or new is None:
        return None, "not kept as an earlier edition: no publication date could be read"
    if old.year >= new.year:
        return None, ""
    return _keep(editions_dir(corpus_dir), doc_name, old_path, old), ""


def add_edition(corpus_dir: str, doc_name: str, source_path: str, llm: Any = None) -> tuple[Optional[str], str]:
    """Keep a given copy (e.g. a prior edition the publisher still hosts, or one
    restored from a backup) as an earlier edition of ``doc_name``. Refused when
    it carries no date, or is not for an earlier year than the current copy.
    Returns (kept name or None, explanation)."""
    edition = read_edition(source_path, llm)
    if edition is None:
        return None, "no publication date could be read from it"
    current = os.path.join(corpus_dir, doc_name)
    if os.path.exists(current):
        now = read_edition(current, llm)
        if now is None:
            return None, "no publication date could be read from the current copy"
        if edition.year >= now.year:
            return None, f"it is not earlier than the current copy ({now.label})"
    return _keep(editions_dir(corpus_dir), doc_name, source_path, edition), f"kept ({edition.label})"


_CURRENT_LABELS = ".current_editions.json"


def current_edition(corpus_dir: str, doc_name: str, llm: Any = None) -> Optional[Edition]:
    """The edition of a set's CURRENT copy of a document, so it can be told
    apart from earlier editions when they are searched together. Read once per
    copy (cached beside the earlier editions, keyed by size and modification
    time) and None when no date can be read."""
    return _cached_edition(
        os.path.join(corpus_dir, doc_name), os.path.join(editions_dir(corpus_dir), _CURRENT_LABELS), doc_name, llm
    )


def document_edition(path: str, cache_path: str, llm: Any = None) -> Optional[Edition]:
    """The edition of any document, wherever it is kept, read once per copy and
    cached in ``cache_path`` (keyed by the file's path, size and modification
    time); None when no date can be read."""
    return _cached_edition(path, cache_path, path, llm)


def _cached_edition(path: str, cache_path: str, entry: str, llm: Any = None) -> Optional[Edition]:
    """``read_edition`` of ``path``, kept under ``entry`` in the JSON file at
    ``cache_path`` until the file's size or modification time changes."""
    import json

    try:
        stat = os.stat(path)
    except OSError:
        return None
    key = f"{stat.st_size}:{int(stat.st_mtime)}"
    try:
        with open(cache_path, encoding="utf-8") as handle:
            cache = json.load(handle)
    except (OSError, ValueError):
        cache = {}
    cached = cache.get(entry) if isinstance(cache, dict) else None
    if isinstance(cached, dict) and cached.get("key") == key:
        if not cached.get("published") and cached.get("tax_year") is None:
            return None
        return Edition(published=cached.get("published"), tax_year=cached.get("tax_year"))
    edition = read_edition(path, llm)
    if llm is None:
        return edition  # nothing printed could be read; do not cache that
    cache = cache if isinstance(cache, dict) else {}
    cache[entry] = {"key": key, "published": edition.published if edition else None,
                    "tax_year": edition.tax_year if edition else None}
    try:
        with open(cache_path, "w", encoding="utf-8") as handle:
            json.dump(cache, handle, indent=1, sort_keys=True)
    except OSError:
        pass
    return edition


def lazy_model() -> Callable[[], Any]:
    """The answer model, built on first use only (a refresh that changes no
    document never loads it); None when it cannot be reached."""
    built: dict[str, Any] = {}

    def get() -> Any:
        if "llm" not in built:
            try:
                from jarvisrag.answer.bootstrap import _build_llm

                built["llm"] = _build_llm()
            except Exception:  # noqa: BLE001 - no date rather than a guessed one
                built["llm"] = None
        return built["llm"]

    return get
