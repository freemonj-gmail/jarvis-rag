"""How an answer is printed: the answer body and its References block.
"""

import re

from jarvisrag.speech import (
    _INLINE_CITATION_RE,
    _replace_source_names,
    _SOURCE_REFERENCE_RE,
    _source_label_words,
    _strip_label_citations,
)


def _extract_source_references(text: str) -> list[str]:
    """Collect unique source citations named in `text` into display lines.

    Scans for filename tokens ending in a known ingest extension (optionally
    followed by a page reference) and returns a de-duplicated, appearance-ordered
    list like ["Application.pdf (page 12)", "Rutgers_Transcript.JPG"]. Used to
    build the printed 'References' block; the answer prose itself is unchanged.
    """
    if not text:
        return []
    seen: set[tuple[str, str]] = set()
    references: list[str] = []
    for match in _SOURCE_REFERENCE_RE.finditer(text):
        file_name = match.group("file").rstrip(".,;:")
        page = match.group("page") or ""
        key = (file_name.lower(), page)
        if key in seen:
            continue
        seen.add(key)
        references.append(f"{file_name} (page {page})" if page else file_name)
    return references


def _strip_citations_for_display(text: str, source_names: list[str] | None = None) -> str:
    """Remove inline source citations from the answer BODY for display.

    Fully parenthetical citations like "(Resume.docx, page 3)" or "(page 12)"
    are deleted outright; bare filenames woven into sentence grammar ("listed in
    Application.pdf") are replaced with the neutral phrase "the document(s)" so
    the prose stays grammatical. ``source_names`` are the answer's own source
    files, so a name with spaces is replaced whole. Factual content (values,
    dates, names) is kept verbatim — only the source labels are removed, since
    they are listed once in the dedicated References block underneath. This
    mirrors the TTS citation suppression so the printed and spoken answers read
    consistently.
    """
    if not text:
        return text
    # 1. Drop fully parenthetical citations wholesale (incl. the parentheses).
    cleaned = _INLINE_CITATION_RE.sub("", text)
    # 2. Neutralize bare in-prose filenames (+ any trailing page) to a placeholder.
    cleaned = _replace_source_names(cleaned, "the document", source_names or ())
    # 3. Recapitalize the placeholder when it begins a sentence or line.
    cleaned = re.sub(
        r"(^|[.!?]\s+|\n)\s*the (documents?)\b",
        lambda m: f"{m.group(1)}The {m.group(2)}",
        cleaned,
    )
    # 4. Tidy artifacts left by removal: space before punctuation, space runs.
    cleaned = re.sub(r"\s+([.,;:!?])", r"\1", cleaned)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    return cleaned.strip()


def _excluded_reference_lines(excluded_files: list[str] | None, max_items: int = 25) -> list[str]:
    """Render launch-folder files that physically exist but produced no indexed
    chunk (unreadable / no extractable data) as annotated References entries, so
    they are surfaced next to the real sources rather than in the answer body.
    Returns an empty list when there is nothing to report."""
    if not excluded_files:
        return []
    shown = excluded_files[:max_items]
    lines = [
        f"{name} — present but not indexed (no extractable data)"
        for name in shown
    ]
    extra = len(excluded_files) - len(shown)
    if extra > 0:
        lines.append(f"...and {extra} more present but not indexed (no extractable data)")
    return lines


def _home_files_in_evidence(
    evidence_lines: list[str] | None, home_indexed_files: list[str] | None
) -> list[str]:
    """Return the launch-folder file basenames that actually appear in the
    retrieved evidence fed to the model this turn. These are genuine sources for
    the answer and must be representable in References regardless of whether the
    LLM happened to type their (often space-containing) filename in prose."""
    if not evidence_lines or not home_indexed_files:
        return []
    return [name for name in home_indexed_files if any(name in line for line in evidence_lines)]


_REF_PAGE_RE = re.compile(r"\s*(?:\(page\s*(\d+)\)|,\s*page\s*(\d+))\s*$", re.IGNORECASE)


def _ref_key(ref: str) -> tuple[str, str]:
    """(file name lowercased, page) of a reference line, whichever way its page
    is written: "x.pdf (page 2)" from the answer text, "x.pdf, page 2" from an
    evidence label."""
    match = _REF_PAGE_RE.search(ref)
    if not match:
        return ref.strip().lower(), ""
    return ref[: match.start()].strip().lower(), match.group(1) or match.group(2)


def _ref_basename(ref: str) -> str:
    """Strip a trailing page reference ("(page N)" or ", page N") from a reference line."""
    return _REF_PAGE_RE.sub("", ref).strip()


def _ensure_reference_lines(
    references: list[str], ensure_references: list[str] | None
) -> list[str]:
    """Guarantee each source in `ensure_references` appears in `references`.

    `references` are extracted from the LLM prose (and may miss files the model
    cited descriptively, or capture only a fragment of a space-containing
    filename). A source already listed for the same page (or, given without a
    page, for any page) is not listed again, however its page is written;
    otherwise any prose fragment that is a trailing piece of the full name (e.g.
    '11.07.25 AM.png' captured from 'Screenshot ... 11.07.25 AM.png') is dropped
    and the source is appended as "name (page N)", the form the prose
    references use."""
    if not ensure_references:
        return references
    merged = list(references)
    keys = {_ref_key(r) for r in merged}
    for ref in ensure_references:
        name, page = _ref_key(ref)
        if (name, page) in keys or (not page and any(key[0] == name for key in keys)):
            continue
        display_name = _ref_basename(ref)
        if " " in display_name:
            merged = [
                r for r in merged
                if not (_ref_key(r)[0] != name and name.endswith(_ref_key(r)[0]))
            ]
        merged.append(f"{display_name} (page {page})" if page else display_name)
        keys.add((name, page))
    return merged


def _format_response_for_display(
    response_text: str,
    excluded_files: list[str] | None = None,
    ensure_references: list[str] | None = None,
    drop_references: set[str] | None = None,
) -> str:
    """Render the answer followed by a 'References' block that lists each unique
    source (file + page) named in the answer.

    Inline source citations are stripped from the answer prose (see
    `_strip_citations_for_display`) and collected once into the de-duplicated
    References list appended underneath — every value, date, and name in the
    answer is preserved. If the answer names no sources, it is returned
    unchanged. Spoken/TTS output is produced elsewhere (`_spoken_response_text`)
    from the raw answer and is unaffected by this function. `ensure_references`
    forces launch-folder evidence files into the list even when the LLM did not
    cite them in prose; `excluded_files` lists launch-folder files that could not
    be indexed (bad/no extractable data), annotated. Both live inside the
    References block, never in the answer body."""
    excluded_refs = _excluded_reference_lines(excluded_files)
    body = response_text.strip() if response_text else ""
    references = _extract_source_references(body) if body else []
    if drop_references:
        references = [
            ref for ref in references if _ref_basename(ref).lower() not in drop_references
        ]
    references = _ensure_reference_lines(references, ensure_references)
    display_body = _strip_citations_for_display(body, ensure_references) if body else ""
    if drop_references and display_body:
        # The References list these sources by subject/sender/date, so a
        # citation the model wrote with their opaque label ("(49d4...)" for a
        # staged email, with or without its extension) is dropped from the
        # prose, the same rule speech applies to the evidence labels.
        display_body = _strip_label_citations(display_body, _source_label_words(drop_references)).strip()
    all_refs = references + excluded_refs
    if not all_refs:
        return display_body
    ref_block = "\n".join(f"  - {ref}" for ref in all_refs)
    if display_body:
        return f"{display_body}\n\nReferences:\n{ref_block}"
    return f"References:\n{ref_block}"
