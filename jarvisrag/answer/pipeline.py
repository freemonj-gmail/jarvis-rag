"""The top-level query pipeline for Jarvis RAG.

``handle_query`` turns one user turn into a printed and spoken answer. It sits on
top of ``text.query`` (analysis), ``retrieval`` (evidence), and ``speech``
(display/TTS), and composes the answer modules: ``synthesis`` (draft, review,
refine), ``verdicts``, ``grounding``, ``fallbacks``, ``clarify``, ``domains``,
``evidence``, ``previews``, and ``display``. The runtime it uses is
``answer.runtime.QueryRuntime``; the question's state travels as an
``answer.turn.Turn`` through the named steps below.
"""

import os
import re

from jarvisrag.answer.math import solve_math_query, suggest_math_correction
from jarvisrag.answer.runtime import QueryRuntime
from jarvisrag.answer.turn import Turn
from jarvisrag.common.dates import with_explicit_dates
from jarvisrag.config import debug_print
from jarvisrag.mcp.connector import fetch_mcp_evidence
from jarvisrag.retrieval import (
    _evidence_lines_for_turn,
    _retrieve_query_supported_evidence,
    _retriever_holds_files,
    source_paths,
)
from jarvisrag.speech import _resolve_spoken_tokens, SilentSpeaker, _spoken_response_text
from jarvisrag.text.query import (
    _effective_query_for_turn,
    _is_negative_evidence_feedback,
    _line_matches_source_hints,
    _one_message,
    _query_anchor_terms,
    _query_requests_authoring,
    _query_requests_corpus_details,
    _query_requests_source_details,
    _query_terms,
    _query_topic_terms,
)
from jarvisrag.answer.verdicts import (
    _answer_completeness,
    _evidence_concerns_question,
    _is_non_answer,
    _message_calculates_given_numbers,
    _turn_continues_previous,
    ANSWER_COMPLETE,
    ANSWER_PARTIAL,
    ANSWER_UNANSWERED,
)
from jarvisrag.answer.fallbacks import _answer_from_general_knowledge, _evidence_present_fallback
from jarvisrag.answer.identity import answer_about_self
from jarvisrag.answer.calculations import _document_arithmetic_note
from jarvisrag.answer.synthesis import _answer_with_review_loop, _author_from_evidence
from jarvisrag.answer.clarify import _clarifying_question_from_evidence, _dead_end_response
from jarvisrag.answer.display import _format_response_for_display, _home_files_in_evidence
from jarvisrag.answer.previews import (
    _build_corpus_details_preview,
    _build_source_details_preview,
    _build_topic_details_preview,
)
from jarvisrag.answer.evidence import _budget_combined_evidence, _evidence_budget, _evidence_source_labels
from jarvisrag.answer.domains import (
    _NAMED_YEAR_RE,
    _cascade_domain_answer,
    _corpus_relevance,
    _domains_for_turn,
    _retrieve_domain_evidence,
    _with_attachment_evidence,
)


# Hedging only signals an intent mismatch when there was plenty to work with; on
# a thin evidence set the answer is simply honest about a sparse corpus.
_HEDGE_MIN_EVIDENCE_LINES = 3


def _speak_answer(tts, llm_client, response_text: str, source_labels=()) -> None:
    """Hand the answer to the voice, worded on the speech thread: the context
    step (how abbreviations, codes and numbers are said here) needs a model
    call, which must not hold up the printed answer or the next prompt. A voice
    that is off never calls it, so no model time is spent."""
    spoken = _spoken_response_text(response_text, source_labels)
    if spoken:
        tts.speak(lambda: _resolve_spoken_tokens(spoken, llm_client))


def handle_query(
    user_query: str,
    runtime: QueryRuntime,
    prior_turn: dict[str, object] | None = None,
) -> dict[str, object]:
    """Process a single user query through the full RAG + fallback pipeline.

    Stateless: `prior_turn` supplies the previous conversational turn (or None /
    {} for a fresh start) and the new turn dict is returned, so callers (the REPL
    loop, smoke tests) can chain turns themselves. Uses the cached
    index/retriever/LLM carried on `runtime` — no re-initialization.

    The question travels as a ``Turn`` through named steps: understand it, answer
    directly when no evidence is needed, gather evidence, draft and review an
    answer, cascade to un-consulted domains, check the evidence is on topic,
    resolve an unanswered question or clarify a hedged one, then print and speak."""
    last_turn: dict[str, object] = dict(prior_turn) if prior_turn else {}
    tts = runtime.tts or SilentSpeaker()

    print("\n[📄 Context Results]")
    try:
        turn = _understand(user_query, last_turn, runtime)

        direct = _direct_answer(turn, runtime)
        if direct is not None:
            displayed, record = direct
            print(f"Jarvis: {displayed}\n")
            _speak_answer(tts, runtime.llm, turn.response_text)
            return record

        _gather_evidence(turn, runtime)

        if _authored_answer(turn, runtime):
            print(f"Jarvis: {_format_response_for_display(turn.response_text, turn.excluded_for_display, turn.home_evidence_refs, turn.domain_superseded)}\n")
            _speak_answer(tts, runtime.llm, turn.response_text)
            return turn.record(evidence_lines=turn.evidence_lines)

        _draft_answer(turn, runtime)
        _cascade_to_unconsulted_domains(turn, runtime)
        _check_evidence_topic(turn, runtime)
        if not turn.review_passed:
            _resolve_unanswered(turn, runtime)
        else:
            _clarify_hedged_answer(turn, runtime)
            if not turn.awaiting_clarification:
                note = _document_arithmetic_note(turn.response_text, turn.evidence_lines)
                if note:
                    debug_print("[debug] Added the document's arithmetic beside the answer.")
                    turn.response_text = f"{turn.response_text.rstrip()}\n\n{note}"

        print(f"Jarvis: {_format_response_for_display(turn.response_text, turn.excluded_for_display, turn.home_evidence_refs, turn.domain_superseded)}\n")
        _speak_answer(tts, runtime.llm, turn.response_text, _evidence_source_labels(turn.evidence_lines))
        last_turn = turn.record(
            evidence_lines=turn.evidence_lines,
            domain_names=turn.routed_domain_names,
            awaiting_clarification=turn.awaiting_clarification,
            # The source files behind the References shown with the answer; an
            # email is listed there by subject, sender and date, not by file name.
            reference_files=sorted(turn.domain_superseded),
        )
    except Exception as e:
        print("Context engine failed:", e)
        tts.speak("Sorry, I encountered an error processing your request.")
    return last_turn


def _understand(user_query: str, prior: dict[str, object], runtime: QueryRuntime) -> Turn:
    """The question this turn really asks: a follow-up is merged with the turn it
    continues, source hints are noted, and so is a rejection of the last evidence."""
    user_query = _one_message(user_query)
    turn = Turn(user_query=user_query, prior=prior)
    turn.effective_query, turn.is_follow_up, turn.source_hints = _effective_query_for_turn(
        user_query, prior, _turn_continues_previous(user_query, prior, getattr(runtime, "llm", None))
    )
    previous_question = str(prior.get("effective_query") or prior.get("user_query") or "").strip()
    turn.source_correction = (
        turn.is_follow_up and bool(turn.source_hints) and turn.effective_query.strip() == previous_question
    )
    # "last year" is searched and answered as the year it is today ("last year
    # (2025)"); the documents only ever name the year itself.
    dated = with_explicit_dates(turn.effective_query)
    if dated != turn.effective_query:
        debug_print(f"[debug] Relative dates resolved: {dated}")
    turn.effective_query = dated
    if turn.is_follow_up:
        debug_print("[debug] Treated user input as a follow-up clarification.")
        debug_print(f"[debug] Effective query: {turn.effective_query}")
    if turn.source_hints:
        debug_print(f"[debug] Source hints: {turn.source_hints}")
    turn.negative_feedback = _is_negative_evidence_feedback(user_query)
    if turn.negative_feedback:
        debug_print("[debug] User feedback rejected previous evidence; not merging prior evidence lines.")
    return turn


def _direct_answer(turn: Turn, runtime: QueryRuntime) -> tuple[str, dict[str, object]] | None:
    """Answers that need no evidence retrieval: a calculation, a suggested fix for
    a misspelled calculation, a scan of the corpus or of one source, a question
    about Jarvis itself, and the legacy chat mode. Returns (printed text, turn
    record), or None to continue."""
    user_query, last_turn = turn.user_query, turn.prior

    calculation = solve_math_query(user_query, last_turn)
    misspelling = None if calculation is not None else suggest_math_correction(user_query, last_turn)
    if (calculation is not None or misspelling is not None) and not _message_calculates_given_numbers(
        user_query, last_turn, getattr(runtime, "llm", None)
    ):
        debug_print("[debug] Calculator not used: the message asks for values to look up.")
        calculation = misspelling = None

    if calculation is not None:
        turn.response_text = calculation.response_text
        debug_print(
            f"[debug] Used deterministic math path: "
            f"{calculation.category}/{calculation.operation}."
        )
        return turn.response_text, turn.record(evidence_lines=[], calculation=calculation.metadata())

    if misspelling is not None:
        word, suggestion, corrected = misspelling
        turn.response_text = (
            f'Did you mean "{suggestion}" instead of "{word}"? '
            f"Read that way: {corrected.response_text} "
            "If not, ask again and I will search your documents instead."
        )
        debug_print(f"[debug] Suggested math operator correction: {word} -> {suggestion}.")
        return turn.response_text, turn.record(evidence_lines=[], calculation=corrected.metadata())

    if _query_requests_corpus_details(user_query):
        turn.response_text = _build_corpus_details_preview(runtime.all_docs)
        debug_print("[debug] Used direct corpus details scan.")
        return (
            _format_response_for_display(turn.response_text, runtime.home_excluded_files),
            turn.record(evidence_lines=[]),
        )

    if _query_requests_source_details(user_query):
        turn.response_text = _build_source_details_preview(turn.effective_query, runtime.all_docs, runtime.llm)
        debug_print("[debug] Used direct source details scan.")
        return (
            _format_response_for_display(turn.response_text, runtime.home_excluded_files),
            turn.record(evidence_lines=[]),
        )

    about_me = answer_about_self(turn.effective_query, getattr(runtime, "llm", None))
    if about_me is not None:
        turn.response_text = about_me
        return turn.response_text, turn.record(evidence_lines=[])

    if runtime.response_mode == "chat":
        if runtime.doc_chat_engine is None:
            raise RuntimeError("No chat engine available")

        response = runtime.doc_chat_engine.chat(user_query)
        response_text = str(response).strip()
        debug_print("[debug] Used legacy chat response mode.")
        if _is_non_answer(user_query, response_text, runtime.llm):
            if os.environ.get("JARVIS_ALLOW_GENERAL_KNOWLEDGE", "1") == "1":
                debug_print("[debug] Chat-mode response was dismissive; falling back to general LLM knowledge.")
                gk_answer = _answer_from_general_knowledge(turn.effective_query, runtime.llm)
                if gk_answer:
                    response_text = gk_answer
                else:
                    response_text = (
                        "I could not find a clear answer in the indexed documents. "
                        "Please try rephrasing the question or asking for the relevant source file first."
                    )
            else:
                response_text = (
                    "I could not find a clear answer in the indexed documents. "
                    "Please try rephrasing the question or asking for the relevant source file first."
                )
        turn.response_text = response_text
        return (
            _format_response_for_display(turn.response_text, runtime.home_excluded_files),
            turn.record(evidence_lines=[]),
        )
    return None


def _gather_evidence(turn: Turn, runtime: QueryRuntime) -> None:
    """Domain, main-index and MCP evidence, combined under one global budget, and
    the files the answer may cite."""
    if runtime.doc_retriever is None:
        raise RuntimeError("No retriever available")

    effective_user_query = turn.effective_query
    # A domain-routed query (e.g. federal benefits) is answered from the
    # domain + MCP sources, so suppress the home-corpus force-include: it
    # otherwise pins every launch-folder file into the evidence, bloating the
    # synthesis context and the References with unrelated local documents.
    # Consult gated domain corpora (e.g. federal-benefits PDFs) kept SEPARATE
    # from the main index. A keyword match routes explicitly. A follow-up that
    # drops the subject keyword STICKS to the previous turn's domain, but only
    # when that domain is MORE relevant to the query than the main index —
    # otherwise it is a real topic change and we fall back to normal routing.
    # A new question never inherits the previous turn's domains.
    domains = getattr(runtime, "domains", None)
    prior_domain_names = turn.prior.get("domain_names") if turn.is_follow_up else None
    active_domains, keyword_domains = _domains_for_turn(
        effective_user_query, domains, prior_domain_names
    )
    # A follow-up that names a file ("The answer is in X.pdf") stays with the
    # previous turn's domain only if that domain holds the file: sticking to the
    # mail domain kept a launch-folder file out of the answer.
    if active_domains and not keyword_domains and turn.source_hints:
        holding = [d for d in active_domains if _retriever_holds_files(d.retriever, turn.source_hints)]
        if len(holding) != len(active_domains):
            debug_print(f"[debug] Named file not in {[d.name for d in active_domains if d not in holding]}; "
                        "not sticking to it.")
        active_domains = holding
    if keyword_domains:
        turn.domain_routed = True
        turn.routed_domain_names = [d.name for d in keyword_domains]
        turn.domain_evidence, turn.domain_refs, turn.domain_superseded = _retrieve_domain_evidence(
            effective_user_query, keyword_domains, source_hints=turn.source_hints
        )
        turn.domain_evidence = _with_attachment_evidence(effective_user_query, turn.domain_evidence, keyword_domains)
    elif active_domains:
        domain_rel = max(
            (_corpus_relevance(effective_user_query, d.index) for d in active_domains),
            default=0.0,
        )
        main_rel = _corpus_relevance(effective_user_query, runtime.doc_index)
        debug_print(f"[debug] sticky arbitration: domain_rel={domain_rel:.4f} main_rel={main_rel:.4f}")
        if domain_rel > main_rel:
            turn.domain_routed = True
            turn.routed_domain_names = [d.name for d in active_domains]
            turn.domain_evidence, turn.domain_refs, turn.domain_superseded = _retrieve_domain_evidence(
                effective_user_query, active_domains, source_hints=turn.source_hints
            )
            turn.domain_evidence = _with_attachment_evidence(effective_user_query, turn.domain_evidence, active_domains)
    main_evidence, source_nodes = _retrieve_query_supported_evidence(
        effective_user_query,
        runtime.doc_retriever,
        home_corpus_dir=(None if turn.domain_routed else runtime.home_corpus_dir),
        source_hints=turn.source_hints,
    )
    main_evidence = _evidence_lines_for_turn(
        main_evidence,
        turn.prior,
        turn.is_follow_up,
        turn.negative_feedback,
        turn.source_hints,
    )
    # Pull fresh authoritative/account intelligence from matching MCP
    # connectors (e.g. taxmcp.io for IRS questions, Truthify for the
    # financial institutions). Fully gated + fail-safe: a non-matching
    # question, a disabled layer, or any fetch failure yields [].
    # Literal full-text back-ends (e.g. eCFR) need salient keywords, not a
    # raw question, so pass a compact set reusing the existing query analysis.
    # On a clarification answer the prior turn's evidence -- including any MCP
    # lines -- is already carried forward by _evidence_lines_for_turn, so skip
    # the fresh MCP round-trip: it only adds latency and can TIME OUT on the
    # follow-up (observed: a 20s taxmcp timeout) for no new information.
    if turn.answers_clarification:
        debug_print("[debug] Clarification answer: skipping MCP re-fetch; prior evidence is reused.")
        turn.mcp_evidence = []
    else:
        mcp_terms = _query_terms(effective_user_query)
        mcp_anchors = _query_anchor_terms(effective_user_query, mcp_terms)
        mcp_keywords = " ".join((mcp_anchors + _query_topic_terms(mcp_terms, mcp_anchors))[:4])
        turn.mcp_evidence = fetch_mcp_evidence(
            effective_user_query, runtime.mcp_registry, search_terms=mcp_keywords, llm_client=runtime.llm
        )
    # Combine the three tiers under ONE global ceiling. MCP is prepended so it
    # outranks the local corpus and the model's general knowledge; domain is
    # next; the general main index fills the remainder. The authoritative
    # tiers are never truncated -- this only bounds the diluting main-index
    # tail so the per-source caps cannot SUM into a ~70-line pile that buries
    # the answer and stalls synthesis.
    if turn.domain_evidence:
        debug_print(f"[debug] Injected {len(turn.domain_evidence)} domain-corpus evidence line(s).")
    if turn.mcp_evidence:
        debug_print(f"[debug] Injected {len(turn.mcp_evidence)} MCP evidence line(s) at highest precedence.")
    turn.evidence_lines = _budget_combined_evidence(
        turn.mcp_evidence,
        turn.domain_evidence,
        main_evidence,
        **_evidence_budget(),
    )
    # "The answer is in X.pdf" is answered from X alone: with other files
    # beside it, the answer came from them (another person's license).
    named = [line for line in turn.evidence_lines if _line_matches_source_hints(line, turn.source_hints)]
    if turn.source_correction and named:
        debug_print(f"[debug] Answering from the named file(s) only: {turn.source_hints}")
        turn.evidence_lines = named
    tiered = set(turn.mcp_evidence) | set(turn.domain_evidence)
    turn.domain_mixed_with_main = bool(turn.domain_evidence) and any(
        line not in tiered for line in turn.evidence_lines
    )
    debug_print(f"[debug] Retrieved source chunks: {len(source_nodes)}")
    debug_print(f"[debug] Query-supported evidence lines: {len(turn.evidence_lines)}")
    for evidence_line in turn.evidence_lines:
        debug_print(f"[debug] Evidence: {evidence_line}")

    # Launch-folder files actually present in this turn's evidence must be
    # representable in References even if the LLM cites them descriptively or
    # their filename contains spaces (which the prose citation regex mangles).
    # Domain-routed answers come from the domain/MCP sources, not the launch
    # folder, so they cite their OWN evidence instead (a staged mail filename
    # is sha1(Message-ID), which the model can never reproduce in prose).
    turn.home_evidence_refs = turn.domain_refs if turn.domain_routed else _home_files_in_evidence(
        turn.evidence_lines, runtime.home_indexed_files
    )
    turn.excluded_for_display = None if turn.domain_routed else runtime.home_excluded_files


def _authored_answer(turn: Turn, runtime: QueryRuntime) -> bool:
    """A composition request (write, draft, summarize ...) answered in one pass
    from the evidence, without the review loop. False when it does not apply or
    produced nothing, so the standard pipeline runs."""
    if not _query_requests_authoring(turn.user_query):
        return False
    response_text = _author_from_evidence(turn.effective_query, turn.evidence_lines, runtime.llm)
    if response_text:
        debug_print("[debug] Used authoring/composition path (single pass, no review loop).")
        turn.response_text = response_text
        return True
    debug_print("[debug] Authoring path returned empty; falling through to standard pipeline.")
    return False


def _draft_answer(turn: Turn, runtime: QueryRuntime) -> None:
    """Draft, review and refine an answer from the evidence; a reviewed answer
    that only says the evidence lacks the answer is demoted to a failure."""
    if turn.evidence_lines:
        prior_answer_for_refinement = ""
        # A clarifying QUESTION is not a prior answer to refine; feeding
        # it back would have the model rework the question instead of
        # answering it now that the missing detail has arrived.
        if turn.is_follow_up and not turn.prior_awaited_clarification:
            prior_answer_for_refinement = str(turn.prior.get("response_text") or "")
        turn.response_text, turn.review_passed, turn.review_reason = _answer_with_review_loop(
            turn.effective_query,
            turn.evidence_lines,
            runtime.llm,
            prior_answer=prior_answer_for_refinement,
        )
    else:
        turn.response_text = ""
        turn.review_passed = False
        turn.review_reason = "no query-supported evidence was retrieved"

    turn.answer_was_dismissive = bool(turn.response_text) and _is_non_answer(
        turn.effective_query, turn.response_text, runtime.llm
    )

    if turn.review_passed and turn.answer_was_dismissive:
        debug_print("[debug] Reviewed answer is dismissive; demoting to trigger fallback chain.")
        turn.review_passed = False
        turn.review_reason = turn.review_reason or "reviewed answer indicated no information in evidence"
        turn.response_text = ""


_COMPLETENESS_RANK = {ANSWER_UNANSWERED: 0, ANSWER_PARTIAL: 1, ANSWER_COMPLETE: 2}


def _dated_cascade_answer(cascade: dict, turn: Turn, llm) -> dict | None:
    """How a cascade answer judged outdated may be used: it never displaces
    current figures. After a first answer that supplied part of what was asked
    it is ADDED below that answer; it replaces a first answer that supplied
    nothing, or whose evidence is about something else (judged by the same
    meaning check as the evidence topic check: an unrelated document that
    merely shares words, such as a savings plan's "family member" list for a
    tax-dependent question, is not part of the answer). Either way it opens
    with a notice of the year it is from, so dated rules or figures never read
    as current. When it supplies no more than the first answer did, the first
    answer stands (None)."""
    primary = turn.answer_completeness if turn.review_passed else ANSWER_UNANSWERED
    if _COMPLETENESS_RANK.get(cascade["completeness"], 0) <= _COMPLETENESS_RANK.get(primary, 0):
        debug_print("[debug] Domain cascade: only a dated answer, no stronger than the first; keeping the first.")
        return None
    if primary == ANSWER_PARTIAL and not _evidence_concerns_question(turn.effective_query, turn.evidence_lines, llm):
        debug_print("[debug] Domain cascade: the first answer's evidence is about something else; replacing it.")
        primary = ANSWER_UNANSWERED
    when = f"from {cascade['year']}" if cascade.get("year") else "from an earlier year"
    if primary == ANSWER_UNANSWERED:
        notice = f"Note: this answer is {when} and is dated; the current rules or amounts may differ."
        return {**cascade, "response_text": f"{notice}\n\n{cascade['response_text']}"}
    notice = f"Note: the following is {when} and is dated; the current rules or amounts may differ."
    refs = list(turn.home_evidence_refs or [])
    return {
        **cascade,
        "response_text": f"{turn.response_text}\n\n{notice}\n\n{cascade['response_text']}",
        "review_reason": turn.review_reason,
        "evidence_lines": list(turn.evidence_lines or []) + list(cascade["evidence_lines"]),
        "refs": refs + [ref for ref in cascade["refs"] if ref not in refs],
        "superseded": set(turn.domain_superseded or ()) | set(cascade["superseded"]),
    }


def _closest_match_answer(cascade: dict, turn: Turn) -> dict | None:
    """How a cascade answer judged to be about something else may be used: only
    when the first answer supplied nothing, and never as a confirmed answer. It
    opens with a notice that it is the closest match and may concern a
    different item, and closes by inviting more detail if another item was
    meant, so a casual name for an item ("wall adapter" for a "Wall Connector")
    still finds the record while a different item is never presented as the
    answer. It asks no question: the match is already shown, and a reply to a
    question would be read as a clarification, which searches no other source."""
    primary = turn.answer_completeness if turn.review_passed else ANSWER_UNANSWERED
    if primary != ANSWER_UNANSWERED:
        debug_print("[debug] Domain cascade: only a closest match; the first answer supplied part, keeping it.")
        return None
    notice = "I found no exact match for what you asked. The closest match I found may be about a different item:"
    steer = "If you meant something else, tell me more about it."
    return {**cascade, "response_text": f"{notice}\n\n{cascade['response_text']}\n\n{steer}"}


def _named_file_in_evidence(turn: Turn) -> bool:
    """Whether a file the user's latest message names is in the evidence."""
    return bool(turn.source_hints) and any(
        _line_matches_source_hints(line, turn.source_hints) for line in turn.evidence_lines
    )


_EVIDENCE_PAGE_RE = re.compile(r",\s*page\s*\d+\s*$", re.IGNORECASE)


def _answer_for_another_year(turn: Turn, runtime: QueryRuntime) -> tuple[int, int, str] | None:
    """(the year asked, the year it is from, the file) when an answer to a
    question naming one year comes only from documents printed for another
    tax year: a 2024-year Pub 17 in a tax folder answered "in 2023" with its
    own figure. Each cited document's edition is read from the document
    itself, wherever it is kept; only a printed tax year counts (a notice
    published in 2026 about 2027 limits is not "for 2026"), and an email has a
    sent date, not an edition. None when any cited document is for the year
    asked, or none states its tax year."""
    from jarvisrag.answer.bootstrap import PERSIST_DIR
    from jarvisrag.docsync.editions import document_edition
    from jarvisrag.extraction.cache import _EMAIL_EXTENSIONS

    years = {int(year) for year in _NAMED_YEAR_RE.findall(turn.effective_query or "")}
    if len(years) != 1 or runtime.llm is None:
        return None
    asked = years.pop()
    names = []
    for line in turn.evidence_lines:
        name = _EVIDENCE_PAGE_RE.sub("", str(line).lstrip("- ").split(": ", 1)[0]).strip()
        if name and name not in names and not name.lower().endswith(_EMAIL_EXTENSIONS):
            names.append(name)
    # The files the answer cites; the References only when it cites none (they
    # can list a file the answer did not use).
    cited = [name for name in names if name in turn.response_text] or [
        name for name in names if any(name in str(ref) for ref in turn.home_evidence_refs or [])]
    cache = os.path.join(PERSIST_DIR, "document_editions.json")
    other: tuple[int, int, str] | None = None
    for name in cited:
        for path in sorted(source_paths(name)):
            edition = document_edition(path, cache, runtime.llm)
            if edition is None or edition.tax_year is None:
                continue
            if edition.tax_year == asked:
                return None
            other = other or (asked, edition.tax_year, name)
    return other


def _cascade_to_unconsulted_domains(turn: Turn, runtime: QueryRuntime) -> None:
    """Failure-triggered domain cascade (G1): the primary answer (home/main +
    any keyword-routed domain) did not fully answer -- either it failed
    review / was demoted as dismissive, OR it passed review yet does not
    supply everything the question asked for. Whether it did is judged on
    MEANING (_answer_completeness), not on hedge phrases: a non-answer can
    be worded endlessly ("is not provided", "isn't listed", ...) and a
    phrase list missed most of them. Either way the consulted corpora lack
    it, so broaden to domains NOT consulted this turn -- e.g. the large
    personal mail index, kept behind explicit intent so it does not dilute
    ordinary queries. A complete answer never cascades, and it stays
    domain-agnostic: it consults whatever is un-consulted, keyed on answer
    completeness, not any topic keyword. State is mutated ONLY on a
    successful adoption, so a partial primary answer is preserved when the
    cascade finds nothing.

    A domain the first answer drew on TOGETHER WITH the main index is tried
    again on its own as well, the way every cascade domain is answered: a
    same-item document in the main index (a purchase receipt beside a return
    email) framed the mixed answer wrongly ("the tracking number is not
    provided", with the tracking number in the evidence) while the domain alone
    answered correctly.

    A file the user's latest message names ("The answer is in X.pdf") that is
    in the evidence is the source the user chose: no other source's answer
    replaces it (an email's answer did, for a license scan that does not
    label its expiry date)."""
    all_domains = getattr(runtime, "domains", None) or []
    unconsulted = [d for d in all_domains if d.name not in turn.routed_domain_names]
    if turn.domain_mixed_with_main:
        unconsulted += [d for d in all_domains if d.name in turn.routed_domain_names]
    cascade_possible = bool(unconsulted) and not turn.answers_clarification and not _named_file_in_evidence(turn)
    # Computed once per answer and reused by the clarification check below.
    turn.answer_completeness = ""
    if turn.review_passed and cascade_possible:
        turn.answer_completeness = _answer_completeness(turn.effective_query, turn.response_text, runtime.llm)
    primary_unanswered = (not turn.review_passed) or turn.answer_completeness != ANSWER_COMPLETE
    other_year = None
    if turn.review_passed and (turn.answer_completeness == ANSWER_COMPLETE or not cascade_possible):
        other_year = _answer_for_another_year(turn, runtime)
        if other_year:
            debug_print(f"[debug] Answer is for {other_year[1]} ({other_year[2]}), not {other_year[0]}; "
                        "searching for the year asked.")
            primary_unanswered = True
    adopted = False
    if primary_unanswered and cascade_possible:
        cascade = _cascade_domain_answer(
            turn.effective_query, unconsulted, turn.mcp_evidence, runtime.llm
        )
        if cascade and cascade.get("dated"):
            cascade = _dated_cascade_answer(cascade, turn, runtime.llm)
        if cascade and cascade.get("closest_match"):
            cascade = _closest_match_answer(cascade, turn)
        if cascade:
            debug_print(
                f"[debug] Domain cascade answered from {cascade['domain_names']}; adopting it."
            )
            turn.response_text = cascade["response_text"]
            turn.review_passed = True
            turn.review_reason = cascade["review_reason"]
            turn.evidence_lines = cascade["evidence_lines"]
            turn.home_evidence_refs = cascade["refs"]
            turn.excluded_for_display = None
            turn.domain_superseded = cascade["superseded"]
            turn.answer_completeness = cascade["completeness"]
            turn.routed_domain_names = turn.routed_domain_names + [
                name for name in cascade["domain_names"] if name not in turn.routed_domain_names
            ]
            turn.answer_was_dismissive = False
            turn.offered_closest_match = bool(cascade.get("closest_match"))
            adopted = True
    if other_year and not adopted:
        asked, edition_year, name = other_year
        turn.response_text = (
            f"Note: this comes from {name}, which is for the {edition_year} tax year, not {asked}; "
            f"I found nothing for {asked}.\n\n{turn.response_text}"
        )


def _check_evidence_topic(turn: Turn, runtime: QueryRuntime) -> None:
    """Retrieval admits evidence on shared words, so it can be about something
    else entirely. Whenever that evidence did not yield an answer -- the
    draft failed review, or passed while supplying none of what was asked --
    judge by meaning whether it is about the question at all. If not, the
    question is outside the indexed documents: answer from general
    knowledge instead of presenting unrelated text as "relevant evidence".
    An answered question never reaches the check, so it costs nothing there.
    Evidence from a file the user named is about the question by the user's
    own word."""
    if not turn.evidence_lines or _named_file_in_evidence(turn):
        return
    if turn.review_passed and not turn.answer_completeness:
        turn.answer_completeness = _answer_completeness(turn.effective_query, turn.response_text, runtime.llm)
    if (not turn.review_passed or turn.answer_completeness == ANSWER_UNANSWERED) and not _evidence_concerns_question(
        turn.effective_query, turn.evidence_lines, runtime.llm
    ):
        debug_print("[debug] Retrieved evidence is about something else; treating the question as uncovered.")
        turn.evidence_off_topic = True
        turn.review_passed = False
        turn.review_reason = "retrieved evidence is about something else"
        turn.evidence_lines = []
        turn.home_evidence_refs = []
        turn.answer_was_dismissive = False


def _resolve_unanswered(turn: Turn, runtime: QueryRuntime) -> None:
    """No reviewed answer: show on-topic evidence (or ask for the one missing
    detail), else a topic preview, a general-knowledge answer, or a dead end."""
    debug_print(f"[debug] Initial answer did not pass review: {turn.review_reason}")
    effective_user_query = turn.effective_query
    # Evidence reaching this branch was judged to be about the question
    # (see the topic check above). Surface it rather than routing to a
    # general-knowledge answer that would wrongly deny the corpus. This
    # holds even when the drafted LLM answer was dismissive because the
    # chunks don't literally spell out the asked-for detail — showing what
    # WAS found is more honest and trustworthy than pretending indexed
    # files don't exist. No explicit filename mention is required to reach
    # this path.
    if turn.evidence_lines:
        if turn.answer_was_dismissive:
            debug_print(
                "[debug] Drafted answer was dismissive but on-topic evidence exists; "
                "showing the evidence preview instead of a general-knowledge denial."
            )
        else:
            debug_print("[debug] Returning evidence-present fallback instead of no-evidence response.")
        # Before dumping an evidence preview, check whether ONE detail only
        # the user can supply (a year, which account/plan, a jurisdiction)
        # would make this answerable. Asking beats a wall of text. Capped at
        # one round per chain: if the user already answered a clarification
        # and it still failed, show the evidence instead of asking again.
        clarifying = (
            ""
            if turn.prior_awaited_clarification
            else _clarifying_question_from_evidence(
                effective_user_query, turn.evidence_lines, runtime.llm
            )
        )
        if clarifying:
            debug_print("[debug] Asking the user one clarifying question.")
            turn.awaiting_clarification = True
            turn.response_text = (
                "I have relevant source material, but one detail would let me answer it "
                f"precisely:\n\n{clarifying}"
            )
        else:
            turn.response_text = _evidence_present_fallback(turn.evidence_lines, turn.review_reason)
    else:
        # Evidence already judged unrelated must not be re-surfaced by the
        # word-overlap topic preview, which matches the same way retrieval did.
        topic_preview = (
            ""
            if turn.evidence_off_topic
            else _build_topic_details_preview(effective_user_query, runtime.all_docs, runtime.llm)
        )
        if topic_preview:
            debug_print("[debug] Applied direct topic corpus fallback.")
            turn.response_text = topic_preview
        elif os.environ.get("JARVIS_ALLOW_GENERAL_KNOWLEDGE", "1") == "1":
            debug_print("[debug] No corpus evidence found; falling back to general LLM knowledge.")
            gk_answer = _answer_from_general_knowledge(effective_user_query, runtime.llm)
            turn.response_text = gk_answer or _dead_end_response(
                effective_user_query, runtime.llm, turn.prior, turn.review_reason
            )
            turn.awaiting_clarification = not gk_answer and turn.response_text.endswith("?")
        else:
            turn.response_text = _dead_end_response(
                effective_user_query, runtime.llm, turn.prior, turn.review_reason
            )
            turn.awaiting_clarification = turn.response_text.endswith("?")


def _clarify_hedged_answer(turn: Turn, runtime: QueryRuntime) -> None:
    """An answer that PASSED review while still not supplying everything
    asked for is the signature of an intent mismatch: the question was
    answered literally, but the retrieved material is about a related
    frame the user actually meant. The reviewer cannot catch this --
    the answer is faithful to the evidence, just to the wrong reading.
    Keep the answer in full and APPEND one disambiguating question, so
    nothing is lost and the next turn can resolve it. Uses the same
    meaning-based completeness verdict as the cascade, not hedge phrases."""
    debug_print("[debug] Returning reviewed answer.")
    if (
        not turn.prior_awaited_clarification
        and not turn.offered_closest_match
        and len(turn.evidence_lines) >= _HEDGE_MIN_EVIDENCE_LINES
        and (
            turn.answer_completeness
            or _answer_completeness(turn.effective_query, turn.response_text, runtime.llm)
        ) != ANSWER_COMPLETE
    ):
        clarifying = _clarifying_question_from_evidence(
            turn.effective_query, turn.evidence_lines, runtime.llm
        )
        if clarifying:
            debug_print("[debug] Answer hedged despite strong evidence; appending a clarifying question.")
            turn.awaiting_clarification = True
            turn.response_text = (
                f"{turn.response_text}\n\n"
                f"One thing would let me answer this precisely: {clarifying}"
            )
