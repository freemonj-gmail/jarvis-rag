"""Citation patterns and their removal from text that will be spoken.

The citation regexes are shared with the printed-display formatter.
"""

import re
from typing import Iterable


# Inline parenthetical source citations the model emits in prose, e.g.
# "(Resume_2026.docx)", "(report.pdf, page 3)", or "(a.docx, b.docx, c.docx)".
# Matched groups contain at least one filename-with-extension or a page
# reference. Used to clean spoken text only; printed/displayed output keeps
# citations untouched. The extension set mirrors every file type Jarvis can
# ingest (documents + images); add new extensions here if the ingest list in
# Jarvis.py grows.
_CITATION_FILE_EXT = (
    r"pdf|docx?|xlsx?|pptx?|csv|txt|rtf"          # documents
    r"|mht(?:ml)?|html?|emlx?"                    # web archives + mail messages
    r"|png|jpe?g|tiff?|bmp|gif|webp|heic"          # images
)


# Label on each evidence line holding a result Jarvis computed
# (jarvisrag/answer/calculations.py). The model cites it like a source, bare,
# "(Calculated by Jarvis)", or with the line's description, "(Calculated by
# Jarvis: percentage increase from 2024 to 2025)"; it names no document, so it
# is dropped with the other inline citations.
CALCULATED_LABEL = "Calculated by Jarvis"


_INLINE_CITATION_RE = re.compile(
    r"\s*(?:"
    # A file name may hold one balanced "(...)" ("Resume (1).pdf", an earlier
    # edition "Guide (2024 tax year, published 2025-01).pdf"), so the citation
    # around it is removed whole instead of leaving "(the document." behind.
    r"\((?:[^()\n]|\([^()\n]*\))*?(?:\.(?:" + _CITATION_FILE_EXT + r")\b|\bpages?\s*\d+|\bpp?\.\s*\d+)"
    r"(?:[^()\n]|\([^()\n]*\))*?\)"
    # The same citation in square brackets ("[report.pdf, page 3]").
    r"|\[[^\[\]\n]*?(?:\.(?:" + _CITATION_FILE_EXT + r")\b|\bpages?\s*\d+|\bpp?\.\s*\d+)[^\[\]\n]*?\]"
    r"|[\(\[]\s*" + re.escape(CALCULATED_LABEL) + r"(?:\s*[:;,\-][^()\[\]\n]*)?\s*[\)\]]"
    r")",
    re.IGNORECASE,
)


# The tag jarvisrag/mcp/connector.py puts on every MCP evidence line, e.g.
# "[MCP · taxmcp.io (IRC — cited) · live authoritative source · search-tax-law-tool]".
# The model copies it into the answer as a citation, whole or
# shortened, in square brackets or parentheses ("(MCP · taxmcp.io)"). The label may
# hold its own parenthetical, so one level of nesting is allowed inside. Any other
# bracketed note that ends a clause ("... as a residence [Section 280A(a)].") is a
# citation too (passage labels the model copies); one inside a sentence ("[the
# employee] shall") is wording and stays.
_MCP_SOURCE_TAG_RE = re.compile(
    r"\s*\[MCP\b[^\]\n]*\]|\s*\(MCP\b(?:[^()\n]|\([^()\n]*\))*\)"
    r"|[ \t]*\[[^\[\]\n]+\](?=[ \t]*(?:[.,;:!?]|$))",
    re.MULTILINE,
)


def _strip_source_tags(text: str) -> str:
    """Remove MCP evidence tags and clause-ending bracketed citations from spoken
    text; printed output keeps them."""
    if not text:
        return text
    stripped = _MCP_SOURCE_TAG_RE.sub("", text)
    return re.sub(r"\s+([.,;:!?])", r"\1", stripped)


def _strip_inline_citations(text: str) -> str:
    """Remove inline parenthetical source citations from spoken text.

    Drops groups like "(Resume_2026.docx)", "(report.pdf, page 3)", or
    "(a.docx, b.docx, c.docx)" so the TTS engine reads the prose answer without
    spelling out filenames and extensions ("Resume 2026 dot docx").

    Only the spoken string is cleaned; printed/displayed output is unaffected.
    The factual sentence content outside the parentheses is preserved, so the
    answer is never truncated. Parentheticals that are NOT citations (no file
    extension or page reference) are left in place.
    """
    if not text:
        return text
    stripped = _INLINE_CITATION_RE.sub("", text)
    # Tidy artifacts left by removal: space before punctuation and space runs.
    stripped = re.sub(r"\s+([.,;:!?])", r"\1", stripped)
    stripped = re.sub(r"[ \t]{2,}", " ", stripped)
    return stripped


# Runs of "the document" joined by commas/"and" that should collapse to the
# plural "the documents" after bare filenames are neutralized for speech.
_SPEECH_DOC_RUN_RE = re.compile(
    r"the document(?:\s*(?:,|and|, and)\s*the document)+",
    re.IGNORECASE,
)


def _strip_source_filenames_for_speech(text: str, source_labels: Iterable[str] = ()) -> str:
    """Neutralize bare in-prose source filenames so TTS never reads them aloud.

    `_strip_inline_citations` already removes fully parenthetical citations like
    "(report.pdf, page 3)". This handles filenames the model weaves directly
    into sentence grammar — as an object ("listed in Application.pdf") or even
    the subject ("JOB APPLICATION.pdf lists 3.65") — where simply deleting the
    token would leave a broken spoken sentence. Each bare filename (with any
    trailing page reference) is replaced by the neutral phrase "the document",
    and consecutive replacements joined by commas/"and" collapse to "the
    documents". ``source_labels`` are the labels of the answer's evidence, so
    a source name with spaces is replaced whole. Spoken path only; printed
    output keeps the real filenames and the dedicated 'References' block.
    Casing is irrelevant because the result is fed to the speech engine, never
    displayed."""
    if not text:
        return text
    spoken = _replace_source_names(text, "the document", source_labels)
    # Tidy artifacts: space before punctuation and collapsed space runs.
    spoken = re.sub(r"\s+([.,;:!?])", r"\1", spoken)
    spoken = re.sub(r"[ \t]{2,}", " ", spoken)
    return spoken


def _strip_label_citations(text: str, label_words: frozenset[str]) -> str:
    """Remove parenthetical citations made of the answer's own source labels.

    The model cites sources in its own shorthand, e.g. "(irc)" or "(irc,
    Result 3)" for a source labelled "taxmcp.io (IRC/Treasury Regs/IRS)", which
    has no file extension or page for ``_strip_inline_citations`` to key on. A
    parenthetical is dropped when one of its comma- or semicolon-separated parts
    consists only of words from those labels and contains a word, not just a
    number; parentheses that say something else are kept. A label token that
    mixes letters and digits counts as a word, so a message or file id such as
    "7c41d0e9b2fa" cited without its extension is dropped too, while "(2026)"
    or "(17)" stays.
    """
    if not text or not label_words:
        return text

    def is_citation(match: "re.Match[str]") -> bool:
        for part in re.split(r"[,;]", match.group(1)):
            words = re.findall(r"[a-z0-9]+", part.lower())
            if words and any(not w.isdigit() for w in words) and all(w in label_words for w in words):
                return True
        return False

    # A citation follows a space ("... 17 (irc)"), unlike "152(c)", and may hold
    # one level of nested parentheses ("(irc, Section 24(c)(1))").
    stripped = re.sub(
        r"\s+\(((?:[^()\n]|\([^()\n]*\))*)\)", lambda m: "" if is_citation(m) else m.group(0), text
    )
    stripped = re.sub(r"\s+([.,;:!?])", r"\1", stripped)
    return re.sub(r"[ \t]{2,}", " ", stripped)


def _source_label_words(source_labels: Iterable[str]) -> frozenset[str]:
    """Lowercase words of the source labels, the vocabulary of a citation."""
    return frozenset(
        word for label in source_labels or () for word in re.findall(r"[a-z0-9]+", str(label).lower())
    )


# Source references named inline in an answer, e.g. "Application.pdf (page 12)",
# "report.pdf, page 3", a bare "Rutgers_Transcript.JPG", or a spaced filename
# like "JOB APPLICATION.pdf" / "JHU Transcript.pdf". The file group absorbs any
# leading ALL-CAPS/numeric acronym words (filename fragments such as "JOB" or
# "JHU") but deliberately ignores mixed-case prose words ("While", "Also",
# "listed", "in") that merely precede a filename, then matches the final token
# ending in a known ingest extension; an optional trailing page number is
# captured too. This lets the printed 'References' block list each unique source
# once instead of repeating the whole answer. `(?i:...)` keeps the extension and
# page keyword case-insensitive while the leading-acronym class stays uppercase.
_PAGE_SUFFIX = r"(?:\s*[\(,]\s*(?i:on\s+)?(?i:pages?)\s*(?P<page>\d+)(?:\s*\))?)?"


# A file name in double quotes ('"report.pdf"') is replaced with its quotes; the
# name itself never starts with a quote, so it is not listed or replaced with one.
_SOURCE_REFERENCE_RE = re.compile(
    # A filename token may hold a balanced "[...]" ("report [final].pdf") but not a
    # lone bracket, so a bracketed citation ("FERS [report.pdf, page 3]") does not
    # glue the word before it onto the filename.
    r"(?P<quote>[\"\u201c])?"
    r"(?P<file>(?:[A-Z0-9][A-Z0-9._%\-]+\s+)*(?![\"\u201c\u201d])"
    r"(?:[^\s(),\[\]]|\[[^\s(),\[\]]*\])+\.(?i:" + _CITATION_FILE_EXT + r"))"
    r"(?(quote)[\"\u201d])" + _PAGE_SUFFIX,
)


# The file name a source label starts with: "report.pdf, page 3" -> "report.pdf".
_LABEL_FILE_RE = re.compile(r"(.+?\.(?i:" + _CITATION_FILE_EXT + r"))(?=$|,|\s*\()")


# An article left in front of the placeholder: 'The "report.pdf" lists' reads
# "The the document lists" once the name is replaced. ("that" is left out: it is
# also a conjunction, as in "shows that the document ...".)
_ARTICLE_BEFORE_PLACEHOLDER_RE = re.compile(r"\b(the|a|an|this)\s+the (documents?)\b", re.IGNORECASE)


def _spaced_source_names(source_labels: Iterable[str]) -> list[str]:
    """The file names in the answer's source labels that contain spaces, longest
    first. A name without spaces is one token that ``_SOURCE_REFERENCE_RE``
    matches whole; a spaced name in ordinary words ("Make a payment _ Bank.pdf")
    can only be told apart from the prose around it by knowing the name."""
    names = set()
    for label in source_labels or ():
        match = _LABEL_FILE_RE.match(str(label).strip())
        if match and len(match.group(1).split()) > 1:
            names.add(match.group(1))
    return sorted(names, key=len, reverse=True)


def _replace_source_names(text: str, placeholder: str, source_labels: Iterable[str] = ()) -> str:
    """Replace every source file name in ``text`` (with any quotes around it and a
    trailing page) by ``placeholder``: the answer's own source names first, so a
    spaced name is replaced whole, then any other file name. Runs of placeholders
    collapse to the plural and an article before one is folded into it."""
    names = _spaced_source_names(source_labels)
    if names:
        alternatives = "|".join(r"\s+".join(re.escape(part) for part in name.split()) for name in names)
        known = re.compile(
            r"(?<!\w)(?P<quote>[\"\u201c])?(?:" + alternatives + r")(?(quote)[\"\u201d])" + _PAGE_SUFFIX,
            re.IGNORECASE,
        )
        text = known.sub(placeholder, text)
    text = _SOURCE_REFERENCE_RE.sub(placeholder, text)
    text = _SPEECH_DOC_RUN_RE.sub("the documents", text)
    return _ARTICLE_BEFORE_PLACEHOLDER_RE.sub(
        lambda m: ("The" if m.group(1)[0].isupper() else "the") + " " + m.group(2), text
    )
