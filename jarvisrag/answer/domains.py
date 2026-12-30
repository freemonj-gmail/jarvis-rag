"""Domain corpora: which to consult, their evidence and references, email
attachments, and the cascade to corpora not consulted on the first pass.
"""

import hashlib
import os
import re
from typing import Callable

from jarvisrag.config import debug_print
from jarvisrag.extraction.mail import ATTACHMENT_MAX_BYTES as _ATTACHMENT_MAX_BYTES
from jarvisrag.iotools import Spinner
from jarvisrag.mcp.registry import routing_term_matches
from jarvisrag.retrieval import (
    _max_evidence_lines,
    _query_evidence_is_supported,
    _query_focused_snippet,
    _query_snippet_chars,
    _retrieve_query_supported_evidence,
)
from jarvisrag.text.query import _query_anchor_terms, _query_requests_values, _query_terms
from jarvisrag.text.textproc import is_low_information_text
from jarvisrag.answer.runtime import Domain
from jarvisrag.answer.verdicts import (
    _answer_completeness,
    _answer_is_outdated,
    _answer_means_question,
    _answer_period_year,
    _question_subject,
    _question_time,
    ANSWER_COMPLETE,
    ANSWER_UNANSWERED,
    QUESTION_CHANGE,
    QUESTION_NOW,
)
from jarvisrag.docsync.editions import current_edition, edition_name
from jarvisrag.answer.synthesis import _answer_with_review_loop
from jarvisrag.answer.evidence import _budget_combined_evidence, _evidence_budget


# ---------------------------------------------------------------------------
# Query handling pipeline
# ---------------------------------------------------------------------------



def _domains_for_turn(
    query: str, domains: list[Domain] | None, prior_domain_names: list | None = None
) -> tuple[list[Domain], list[Domain]]:
    """Select the domain corpora to consult this turn.

    Keyword matches take priority (an explicit on-topic query, or a topic switch).
    When nothing matches, fall back to STICKY routing: the domain(s) the previous
    turn used, so a follow-up that drops the subject keyword still reaches the
    right corpus. The sticky domain's own relevance gate then decides whether it
    actually applies. Returns (active_domains, keyword_matched_domains)."""
    if not domains:
        return [], []
    keyword_matched = [
        d for d in domains
        if any(routing_term_matches(str(term), query) for term in (d.match_any or []) if term)
    ]
    if keyword_matched:
        return keyword_matched, keyword_matched
    if prior_domain_names:
        # Earlier editions answer only through the cascade, which first decides
        # which time a question is about and searches them year by year; routed
        # to directly, a follow-up comparing two years skipped all of that.
        prior = set(prior_domain_names)
        return [d for d in domains if d.name in prior and not d.earlier_editions], []
    return [], []


def _corpus_relevance(query: str, index: object) -> float:
    """Top dense cosine similarity of ``query`` against a corpus's vector index.

    Used to arbitrate sticky domain routing. The domain and main indexes share
    the same embedding model, so their dense similarity scores are directly
    comparable, and a keyword-less follow-up is routed to whichever corpus fits
    it better. Fail-safe: any error yields 0.0."""
    if index is None:
        return 0.0
    try:
        nodes = index.as_retriever(similarity_top_k=3).retrieve(query)
    except Exception:  # noqa: BLE001 - arbitration must never break a turn
        return 0.0
    return max((float(getattr(n, "score", 0.0) or 0.0) for n in nodes), default=0.0)


_DOMAIN_EVIDENCE_LABEL_RE = re.compile(r"^-\s*(.+?):\s")


_EVIDENCE_PAGE_SUFFIX_RE = re.compile(r",\s*page\s*\d+\s*$", re.IGNORECASE)


def _email_reference_line(metadata: dict) -> str:
    """Cite a message the way a person can actually find it again.

    A staged message's filename is sha1(Message-ID), which identifies nothing to
    a reader, so ANY message metadata is preferred over it: Subject when present,
    otherwise sender and/or date, otherwise a bare marker. Returns "" only when
    the node carries no message metadata at all — i.e. it is not a message, and
    its own filename is the meaningful citation.
    """
    if not any(str(key).startswith("email_") for key in metadata):
        return ""
    subject = str(metadata.get("email_subject") or "").strip()
    sender = str(metadata.get("email_from") or "").strip()
    date = str(metadata.get("email_date") or "").strip()
    reference = f'Email: "{subject}"' if subject else "Email (no subject)"
    if sender:
        reference += f" from {sender}"
    if date:
        reference += f" ({date})"
    return reference


def _domain_reference_lines(
    evidence_lines: list[str], source_nodes: list | None
) -> tuple[list[str], set[str]]:
    """Guaranteed References for the domain evidence actually sent to the model.

    A domain-routed answer skips the launch-folder reference injection, so without
    this the References fall back to whatever filename the model types in prose —
    and a staged mail filename is sha1(Message-ID), which it will never reproduce.
    Source choice is driven by the node's own metadata, not by corpus name: a
    message cites Subject/From/Date, anything else keeps its file label. Returns
    the references plus the filenames they REPLACE, so the opaque original is not
    also listed when the model happens to name it in prose."""
    if not evidence_lines:
        return [], set()
    by_name: dict[str, dict] = {}
    for node in source_nodes or []:
        metadata = getattr(getattr(node, "node", node), "metadata", None) or {}
        name = os.path.basename(str(metadata.get("file_name") or metadata.get("file_path") or ""))
        if name and name not in by_name:
            by_name[name] = metadata
    references: list[str] = []
    superseded: set[str] = set()
    for line in evidence_lines:
        match = _DOMAIN_EVIDENCE_LABEL_RE.match(line)
        if not match:
            continue
        label = match.group(1).strip()
        name = _EVIDENCE_PAGE_SUFFIX_RE.sub("", label).strip()
        reference = _email_reference_line(by_name.get(name) or {})
        if reference:
            superseded.add(name.lower())
        else:
            reference = label
        if reference not in references:
            references.append(reference)
    return references, superseded


def _retrieve_domain_evidence(
    query: str,
    domains: list[Domain] | None,
    keep_file: Callable[[str], bool] | None = None,
    source_hints: list[str] | None = None,
) -> tuple[list[str], list[str], set[str]]:
    """Retrieve evidence from the already-selected domain corpora.

    Additive + fail-safe: no domains or any error yields []. Domain evidence
    carries its own source filenames (e.g. the OPM/SSA PDFs) so it is citeable
    like local evidence, and is merged at high precedence. Each domain index is
    SEPARATE from the main index, and its own relevance gate decides whether it
    contributes — so a sticky (prior-topic) domain that no longer applies simply
    returns nothing and the turn falls back to normal retrieval. Returns the
    evidence lines, the References they must be citeable by, and the filenames
    those references replace. ``keep_file`` narrows each domain's candidates to
    the files it accepts before the evidence is selected; ``source_hints`` are
    the files the user's latest message names."""
    if not domains:
        return [], [], set()
    # Domain evidence is capped at the SAME budget the retriever already applies to
    # the main index (JARVIS_MAX_EVIDENCE_LINES). A tighter, separate cap here (was
    # 15) silently discarded up to HALF the ranked lines the domain retriever had
    # already selected and deduped -- and for a cross-document answer the pieces that
    # rank lower are exactly a value phrased in different vocabulary than the query
    # (e.g. a $-figure in a "402(g) elective deferral" chunk vs a Roth/IRA question),
    # so the tighter cap cut precisely the evidence needed to link the answer.
    cap = _max_evidence_lines()
    per_domain: list[list[str]] = []
    nodes: list = []
    for domain in domains:
        try:
            evidence, source_nodes = _retrieve_query_supported_evidence(
                query, domain.retriever, keep_file=keep_file, source_hints=source_hints
            )
            per_domain.append(list(evidence))
            nodes.extend(source_nodes or [])
        except Exception as exc:  # noqa: BLE001 - never let a domain lookup break a turn
            debug_print(f"[domain] {domain.name} retrieval failed ({exc}); skipping.")
    # Interleave the domains' ranked lines (A1, B1, A2, B2, ...) under the one cap.
    # Filling the cap in domain order let the first domain's lines starve every
    # later domain, which was then never even searched. One domain = its own order.
    delivered: list[str] = []
    for rank in range(max((len(evidence) for evidence in per_domain), default=0)):
        for evidence in per_domain:
            if rank < len(evidence) and len(delivered) < cap:
                delivered.append(evidence[rank])
        if len(delivered) >= cap:
            break
    references, superseded = _domain_reference_lines(delivered, nodes)
    return delivered, references, superseded


# Per-turn bounds on runtime attachment reading: evidence emails opened and
# attachments read (the largest file read is shared with indexing).
_ATTACHMENT_MAX_EMAILS = 3


_ATTACHMENT_MAX_FILES = 5


def _evidence_email_paths(evidence_lines: list[str], domains: list[Domain]) -> list[tuple[str, str]]:
    """(evidence label, staged path) for each distinct email in evidence order.

    Evidence is already relevance-ranked, so the first emails are the likeliest
    carriers of an answer that sits in an attachment. Only labels that resolve to
    a file inside one of ``domains``' corpus directories count, so launch-folder
    and reference-corpus lines are ignored."""
    from jarvisrag.extraction.cache import _EMAIL_EXTENSIONS

    corpus_dirs = [d.corpus_dir for d in domains or [] if d.corpus_dir]
    found: list[tuple[str, str]] = []
    seen: set[str] = set()
    for line in evidence_lines:
        match = _DOMAIN_EVIDENCE_LABEL_RE.match(str(line))
        if not match:
            continue
        label = _EVIDENCE_PAGE_SUFFIX_RE.sub("", match.group(1).strip()).strip()
        if label in seen or not label.lower().endswith(_EMAIL_EXTENSIONS):
            continue
        seen.add(label)
        for corpus_dir in corpus_dirs:
            path = os.path.join(corpus_dir, label)
            if os.path.isfile(path):
                found.append((label, path))
                break
    return found


def _evidence_bodies(evidence_lines: list[str], label: str) -> list[str]:
    """Whitespace-normalised text of the evidence lines that cite ``label``."""
    prefix = f"- {label}: "
    return [" ".join(line[len(prefix):].split()) for line in evidence_lines if line.startswith(prefix)]


def _attachment_evidence_lines(query: str, evidence_lines: list[str], domains: list[Domain]) -> list[str]:
    """Dereference the attachments of the top evidence emails into evidence lines.

    Readable document attachments are also indexed as part of their email; this
    runtime read adds the most query-relevant passage of each attachment of the
    first few evidence emails (and covers images, which are not indexed),
    skipping one whose passage the evidence already holds. Extracted with the same
    readers and extraction cache as the rest of the corpus, trimmed to the
    query-relevant passage, and labelled with their parent email so they cite as
    that email. A passage is kept only if it passes the same query-support gate
    retrieval applies to every chunk, so an unrelated attachment never dilutes
    the evidence. Bounded per turn by email count, file count, and file size."""
    from jarvisrag.answer.bootstrap import EXTRACTION_CACHE_DIR, file_extractor
    from jarvisrag.extraction.cache import _EMAIL_EXTENSIONS
    from jarvisrag.extraction.extractors import load_documents_with_cache
    from jarvisrag.extraction.mail import staged_email_attachments

    snippet_chars = _query_snippet_chars()
    terms = _query_terms(query)
    anchors = _query_anchor_terms(query, terms)
    require_value = _query_requests_values(query)

    selected: list[tuple[str, str, str, str]] = []
    # The same file is often attached to several emails (a forwarded label, a
    # resent invoice). Read each distinct content once, from its highest-ranked
    # email, so a duplicate neither repeats evidence nor uses up a slot.
    seen_content: set[str] = set()
    emails_used = 0
    for label, staged in _evidence_email_paths(evidence_lines, domains):
        if emails_used >= _ATTACHMENT_MAX_EMAILS or len(selected) >= _ATTACHMENT_MAX_FILES:
            break
        readable = []
        for name, path in staged_email_attachments(staged):
            ext = os.path.splitext(path)[1].lower()
            try:
                size = os.path.getsize(path)
            except OSError:
                continue
            if ext not in file_extractor or ext in _EMAIL_EXTENSIONS or size > _ATTACHMENT_MAX_BYTES:
                continue
            try:
                with open(path, "rb") as handle:
                    digest = hashlib.sha256(handle.read()).hexdigest()
            except OSError:
                continue
            if digest in seen_content:
                continue
            seen_content.add(digest)
            readable.append((label, name, path, ext))
        if readable:
            emails_used += 1
            selected.extend(readable[: _ATTACHMENT_MAX_FILES - len(selected)])
    if not selected:
        return []

    lines: list[str] = []
    with Spinner("Reading attachments"):
        for label, name, path, ext in selected:
            try:
                docs = load_documents_with_cache(
                    input_dir=os.path.dirname(path),
                    required_exts=[ext],
                    file_extractor=file_extractor,
                    cache_dir=EXTRACTION_CACHE_DIR,
                    recursive=False,
                    quiet_when_cached=True,
                )
            except Exception as exc:  # noqa: BLE001 - one bad attachment never breaks a turn
                debug_print(f"[debug] Attachment extraction failed ({type(exc).__name__}); skipping.")
                continue
            target = os.path.normcase(os.path.abspath(path))
            text = "\n".join(
                str(doc.text or "")
                for doc in docs
                if os.path.normcase(os.path.abspath(str(doc.metadata.get("file_path") or ""))) == target
            ).strip()
            if not text or is_low_information_text(text):
                continue
            # Attachment text is also indexed with its email; when a passage of
            # this very attachment is already in the evidence, do not add it again.
            flat = " ".join(text.split())
            if any(len(body) >= 40 and body in flat for body in _evidence_bodies(evidence_lines, label)):
                continue
            snippet = _query_focused_snippet(text, terms, anchors, require_value, max_chars=snippet_chars)
            if _query_evidence_is_supported(snippet, terms, anchors, require_value):
                lines.append(f"- {label}: [Attachment: {name}] {snippet}")
    debug_print(f"[debug] Attachments: read {len(selected)}, kept {len(lines)} query-supported passage(s).")
    return lines


def _with_attachment_evidence(query: str, domain_lines: list[str], domains: list[Domain]) -> list[str]:
    """Domain evidence with the top emails' relevant attachment passages added.

    Runs BEFORE synthesis, not as a retry triggered by the answer's wording: a
    retry keyed on hedge phrases missed an answer that said a detail "is not
    provided", so the attachment holding it was never opened. Adding the
    query-supported attachment passages up front keeps it to ONE synthesis. The
    passages lead because they were opened specifically for this question. A
    no-op when no evidence email has a readable, relevant attachment."""
    if not domain_lines:
        return domain_lines
    attachment_lines = _attachment_evidence_lines(query, domain_lines, domains)
    return attachment_lines + list(domain_lines) if attachment_lines else domain_lines


def _cascade_domain_answer(
    query: str,
    unconsulted_domains: list[Domain],
    mcp_evidence: list[str],
    llm,
) -> dict | None:
    """Second-pass answer over domain corpora NOT consulted on the first pass.

    Runs ONLY when the primary (home/main + keyword-routed) answer did not fully
    answer: it broadens the search to the remaining domains -- e.g. the
    large personal mail index, which is gated behind explicit intent so it never
    dilutes an ordinary query -- and re-synthesizes. DOMAIN-AGNOSTIC and keyed on
    answer WEAKNESS, not any topic keyword: it consults whatever was left
    un-consulted this turn. Fail-safe: no domains, no supported evidence, or a
    failed re-synthesis / one that supplies none of what was asked yields None,
    so the caller simply proceeds to its normal fallback chain.

    The re-synthesis deliberately uses ONLY the un-consulted domain evidence
    (plus any authoritative MCP lines) and NOT the home/main evidence: that
    evidence already failed to answer on the first pass, and re-mixing it drags
    the second pass back into the same wrong framing (measured: a confusable
    same-entity home chunk -- e.g. a product PURCHASE receipt -- caused the mail
    RETURN answer, correct in isolation, to come back dismissive).

    Each un-consulted domain is likewise answered IN ISOLATION rather than pooled:
    pooled retrieval fills one shared evidence cap in domain order, so an
    unrelated corpus that happens to come first can occupy every slot and the
    relevant corpus is never retrieved at all (measured: 30/30 lines from an
    unrelated reference corpus, 0 from the mail index that held the answer at
    rank 0). Domains are tried in descending query relevance so the likeliest
    source is synthesized first; relevance only ORDERS the attempts and never
    excludes a domain. A domain whose answer is complete wins at once; otherwise
    the first answer that supplies at least part of what was asked is kept, and
    an answer that supplies none of it is never adopted, however it is worded.

    An answer judged outdated (it gives rules or figures as they stood earlier
    than the question asks about) is kept only as a LAST RESORT, marked
    ``dated`` with the ``year`` its passages state (None when they state none):
    returned when no current answer supplies anything. Of several, the NEWEST
    wins (a complete one breaks a tie), not the most relevant: last year's
    edition of a yearly publication is far closer to today's rules than an old
    email about a rule that has since lapsed. The caller decides how a dated
    answer may be used, always with a notice of its year.

    Returns a dict (response_text, review_reason, evidence_lines, refs,
    superseded, domain_names, completeness, dated, year) on a supported answer
    that supplies at least part of what was asked; otherwise None. When the
    only such answer was judged to be about something else, the first of those
    is returned marked ``closest_match`` for the caller to offer as such.
    """
    if not unconsulted_domains:
        return None
    question_time = (
        _question_time(query, llm) if any(d.earlier_editions for d in unconsulted_domains) else QUESTION_NOW
    )
    if question_time == QUESTION_NOW:
        # Earlier editions only answer about an earlier time or a change over
        # time; an ordinary question never pays for searching them.
        unconsulted_domains = [d for d in unconsulted_domains if not d.earlier_editions]
        if not unconsulted_domains:
            return None
    # For an earlier-time or change question the earlier editions are the
    # sources built for it, so they are tried first: a current-only source can
    # answer "completely" with this year's figure for a question about another.
    ordered = sorted(
        unconsulted_domains,
        key=lambda d: (d.earlier_editions, _corpus_relevance(query, d.index)),
        reverse=True,
    )
    first_partial = None
    best_dated = None
    closest = None
    subject = _question_subject(query, llm) if question_time == QUESTION_CHANGE else ""
    years = sorted({int(y) for y in _NAMED_YEAR_RE.findall(query or "")})
    for domain in ordered:
        if domain.earlier_editions and question_time == QUESTION_CHANGE and subject and len(years) >= 2:
            drafted = _year_by_year_answer(query, domain, subject, years, llm)
            if drafted is None:
                debug_print(f"[debug] Domain cascade: '{domain.name}' answered none of the years; trying next.")
                continue
            text, passed, reason, combined, casc_refs, casc_superseded = drafted
            casc_evidence = combined
        else:
            casc_evidence, casc_refs, casc_superseded, searched = _cascade_evidence(query, domain, question_time, llm)
            if not casc_evidence:
                continue
            casc_evidence = _with_attachment_evidence(query, casc_evidence, searched)
            combined = _budget_combined_evidence(
                mcp_evidence,
                casc_evidence,
                [],
                **_evidence_budget(),
            )
            text, passed, reason = _answer_with_review_loop(query, combined, llm)
        completeness = _answer_completeness(query, text, llm) if passed else ANSWER_UNANSWERED
        if completeness == ANSWER_UNANSWERED:
            debug_print(f"[debug] Domain cascade: '{domain.name}' did not answer; trying next.")
            continue
        result = {
            "response_text": text,
            "review_reason": reason,
            "evidence_lines": combined,
            "refs": casc_refs,
            "superseded": casc_superseded,
            "domain_names": [domain.name],
            "completeness": completeness,
            "dated": False,
            "year": None,
        }
        if not _answer_means_question(query, text, llm):
            # A source found because it shares the question's words can be about
            # another meaning of them; its answer still supplies "who" or "how
            # much", so completeness alone would adopt it, ahead of the right one.
            # The first such answer is kept as a closest match, offered only
            # when nothing else answers (a casual name for an item can be judged
            # a different item: "wall adapter" for a "Wall Connector").
            debug_print(f"[debug] Domain cascade: '{domain.name}' answered about something else; trying next.")
            if closest is None:
                closest = {**result, "closest_match": True}
            continue
        if _answer_is_outdated(query, text, casc_refs, llm):
            # A source consulted only because the first answer fell short can hold
            # rules or figures from an earlier time (an old email about a since
            # changed benefit); presented as the answer, they would read as current.
            year = _answer_period_year(text, casc_evidence, llm)
            debug_print(f"[debug] Domain cascade: '{domain.name}' answered for an earlier period ({year}); kept as a last resort.")
            dated = {**result, "dated": True, "year": year}
            if best_dated is None or _dated_rank(dated) > _dated_rank(best_dated):
                best_dated = dated
            continue
        if completeness == ANSWER_COMPLETE:
            return result
        if first_partial is None:
            first_partial = result
        debug_print(f"[debug] Domain cascade: '{domain.name}' answered in part; trying next.")
    return first_partial or best_dated or closest


def _cascade_evidence(
    query: str, domain: Domain, question_time: str, llm
) -> tuple[list[str], list[str], set[str], list[Domain]]:
    """The evidence one cascade attempt answers from, with its references, the
    file names those replace, and the domains searched. The question is
    searched in its own words, keeping only editions of the years it names."""
    searched = _domains_searched(domain, question_time)
    keep = _named_year_files(query, domain.current, llm) if domain.earlier_editions else None
    evidence, refs, superseded = _retrieve_domain_evidence(query, searched, keep)
    if evidence and len(searched) > 1:
        evidence, refs = _with_current_edition_labels(evidence, refs, domain.current, llm)
    return evidence, refs, superseded, searched


_CITED_PAGE_RE = re.compile(r",?\s*page\s*(\d+)\s*$", re.IGNORECASE)


def _cited_in(ref: str, text: str) -> bool:
    """Whether an answer cites a reference ("Guide.pdf, page 37")."""
    page = _CITED_PAGE_RE.search(ref)
    name = _CITED_PAGE_RE.sub("", ref).strip()
    return bool(name) and name in text and (page is None or f"page {page.group(1)}" in text)


def _year_by_year_answer(
    query: str, domain: Domain, subject: str, years: list[int], llm
) -> tuple[str, bool, str, list[str], list[str], set[str]] | None:
    """Answer a change between named years ONE YEAR AT A TIME, then compare.

    Each year is asked as its own question ("What was <subject> in 2024?"),
    searched in that year's edition only and answered on its own -- the lookup
    that reliably finds the page stating a year's figure -- and the change
    question is then answered from those per-year answers. Searched together,
    the years' editions competed for the same evidence and the earlier year's
    page was crowded out, so its figure was taken from another year (measured:
    "$4,700 both years" for a limit that was $4,700, then $5,050).

    Returns (answer, passed, reason, the per-year answers it was written from,
    the references they cite, the file names those replace), or None when no
    year could be answered."""
    searched = [domain.current, domain] if domain.current is not None else [domain]
    answers: list[str] = []
    refs: list[str] = []
    superseded: set[str] = set()
    for year in years:
        year_question = f"What was {subject} in {year}?"
        lines, year_refs, year_superseded = _retrieve_domain_evidence(
            year_question, searched, _named_year_files(str(year), domain.current, llm)
        )
        if not lines:
            continue
        if len(searched) > 1:
            lines, year_refs = _with_current_edition_labels(lines, year_refs, domain.current, llm)
        text, passed, _reason = _answer_with_review_loop(year_question, lines, llm)
        if not passed or _answer_completeness(year_question, text, llm) == ANSWER_UNANSWERED:
            debug_print(f"[debug] Domain cascade: '{domain.name}' has no answer for {year}.")
            continue
        answers.append(f"- {year}: {' '.join(text.split())}")
        refs.extend(ref for ref in year_refs if ref not in refs and _cited_in(ref, text))
        superseded |= year_superseded
    if not answers:
        return None
    text, passed, reason = _answer_with_review_loop(query, answers, llm)
    return text, passed, reason, answers, refs, superseded


def _dated_rank(candidate: dict) -> tuple[int, bool]:
    """Newest year first (no stated year ranks last), then a complete answer."""
    return (candidate["year"] or 0, candidate["completeness"] == ANSWER_COMPLETE)


_EDITION_LABEL_YEAR_RE = re.compile(r" \((?:(?P<tax>\d{4}) tax year)?(?:, )?(?:published (?P<pub>\d{4})(?:-\d{2})?)?\)")


_NAMED_YEAR_RE = re.compile(r"\b(?:19|20)\d{2}\b")


def _named_year_files(query: str, current: Domain | None, llm) -> Callable[[str], bool] | None:
    """A check that keeps only files from editions of the years a question
    names ("from 2024 to 2025" keeps the 2024 and 2025 editions). With a third
    edition beside them, its figure was read as one of the asked years', and
    its passages crowded the asked year's page out of the evidence. An edition
    is of the year it covers (its tax year), else the year it was published; a
    current-edition file is dated by its own label. Files whose edition cannot
    be told are kept. None when the question names no year (nothing filtered)."""
    years = {int(y) for y in _NAMED_YEAR_RE.findall(query or "")}
    if not years:
        return None
    seen: dict[str, bool] = {}

    def keep(file_name: str) -> bool:
        if file_name not in seen:
            match = _EDITION_LABEL_YEAR_RE.search(file_name)
            year = int(match.group("tax") or match.group("pub")) if match and (match.group("tax") or match.group("pub")) else None
            if year is None and current is not None and current.corpus_dir and os.path.isfile(
                    os.path.join(current.corpus_dir, file_name)):
                edition = current_edition(current.corpus_dir, file_name, llm)
                year = edition.year if edition else None
            seen[file_name] = year is None or year in years
        return seen[file_name]

    return keep


def _domains_searched(domain: Domain, question_time: str) -> list[Domain]:
    """The domains one cascade attempt searches. Earlier editions are searched
    ALONE for a question about one earlier time (with the current edition beside
    them, this year's undated wording outranked the earlier year's own page and
    was read as that year's figure), and TOGETHER with the current edition for a
    question about a change, which needs both."""
    if domain.earlier_editions and domain.current is not None and question_time == QUESTION_CHANGE:
        return [domain.current, domain]
    return [domain]


def _with_current_edition_labels(
    evidence_lines: list[str], refs: list[str], current: Domain | None, llm
) -> tuple[list[str], list[str]]:
    """Name the current edition's passages for when it was published, the way
    earlier editions are named, so evidence pooled from both says which year
    each passage is from: "Guide.pdf, page 36" becomes "Guide (2025 tax year,
    published 2026-01).pdf, page 36". Unchanged when no date can be read."""
    if current is None or not current.corpus_dir:
        return evidence_lines, refs
    names: dict[str, str] = {}
    for line in list(evidence_lines) + [f"- {ref}: " for ref in refs]:
        match = _DOMAIN_EVIDENCE_LABEL_RE.match(line)
        name = _EVIDENCE_PAGE_SUFFIX_RE.sub("", match.group(1)).strip() if match else ""
        if not name or name in names or not os.path.isfile(os.path.join(current.corpus_dir, name)):
            continue
        edition = current_edition(current.corpus_dir, name, llm)
        names[name] = edition_name(name, edition) if edition else name

    def relabel(text: str) -> str:
        for name, labelled in names.items():
            if labelled != name and (text.startswith(f"- {name}") or text.startswith(name)):
                return text.replace(name, labelled, 1)
        return text

    return [relabel(line) for line in evidence_lines], [relabel(ref) for ref in refs]
