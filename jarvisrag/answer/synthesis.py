"""Answer synthesis from evidence and the review-and-refine loop.

Writes an answer from the retrieved evidence, has it reviewed, refines it with
the review's feedback, and falls back to grounded alternatives when review
never passes. Also the authoring lane, which composes a new document.
"""

import os
import time
from typing import Any

from llama_index.core.base.llms.types import ChatMessage, MessageRole
from llama_index.llms.ollama import Ollama

from jarvisrag.config import debug_print
from jarvisrag.iotools import Spinner
from jarvisrag.text.query import _query_requests_reasoning
from jarvisrag.answer.calculations import _calculation_evidence
from jarvisrag.answer.generation import _ANSWER_MAX_TOKENS, _hit_output_cap, _llm_output_budget
from jarvisrag.answer.grounding import _review_answer_against_evidence, _unsupported_answer_values
from jarvisrag.answer.prompts import _evidence_prompt, _synthesis_task
from jarvisrag.answer.verdicts import _objection_claims_unsupported
from jarvisrag.answer.fallbacks import (
    _distill_answer_from_evidence,
    _extractive_reasoning_answer_from_evidence,
    _extractive_summary_answer_from_evidence,
    _forced_extractive_summary_from_evidence,
)


def _synthesize_evidence_answer(
    user_query: str,
    evidence_lines: list[str],
    llm_client: Ollama,
    review_feedback: str = "",
    prior_answer: str = "",
) -> str:
    if not evidence_lines:
        return ""

    prompt = _evidence_prompt(user_query, evidence_lines, _synthesis_task(user_query, review_feedback, prior_answer))
    try:
        with _llm_output_budget(llm_client, _ANSWER_MAX_TOKENS):
            response = llm_client.chat([ChatMessage(role=MessageRole.USER, content=prompt)])
        if _hit_output_cap(response):
            debug_print(f"[debug] Synthesis reached the {_ANSWER_MAX_TOKENS}-token ceiling (runaway); discarding it.")
            return ""
        answer = (response.message.content or "").strip()
        if not answer:
            debug_print("[debug] Synthesis LLM returned an empty completion.")
        return answer
    except Exception as exc:
        debug_print(f"[debug] Synthesis LLM call failed: {exc}")
        return ""


def _answer_with_review_loop(
    user_query: str,
    evidence_lines: list[str],
    llm_client: Ollama,
    prior_answer: str = "",
) -> tuple[str, bool, str]:
    max_attempts = max(1, int(os.environ.get("JARVIS_ANSWER_REVIEW_ATTEMPTS", "3")))
    # A number the question asks for that no document states (a percentage
    # change, a total) is calculated from figures copied out of the evidence
    # and joins it, so the answer can state it and the figure check accepts it.
    evidence_lines = [*evidence_lines, *_calculation_evidence(user_query, evidence_lines, llm_client)]
    # Wall-clock budget for STARTING another refine attempt (attempt 1 is never
    # skipped). Overridable because the right value tracks machine speed: the
    # same 3 attempts cost minutes on one box and seconds on another.
    answer_time_budget = float(os.environ.get("JARVIS_ANSWER_TIME_BUDGET_SECONDS", "300"))
    loop_started = time.monotonic()

    def _answer_budget_left() -> bool:
        """False once the per-turn wall-clock budget is spent. Gates STARTING a
        new slow LLM fallback (distillation) anywhere in the fallback chain, so a
        blown budget can never stack another multi-minute generation on top of an
        already-slow synthesis. The fast pure-Python extractive fallbacks always
        run regardless, so the turn still returns an answer -- just without paying
        for another model call it does not have time for."""
        return time.monotonic() - loop_started < answer_time_budget

    def _states_only_supported_values(text: str) -> bool:
        """Every figure in model-written ``text`` appears in the evidence, the
        question, or the answer being refined. Applied to every model-written
        answer this loop returns, not only to drafts that passed review."""
        unsupported = _unsupported_answer_values(text, [*evidence_lines, user_query, prior_answer])
        if unsupported:
            debug_print(f"[debug] Discarded a model answer stating values absent from the evidence: {sorted(unsupported)}.")
        return not unsupported

    def _grounded_distillation() -> str:
        """The LLM-distilled answer, or "" when the turn budget is spent or the
        distillation states a figure the evidence does not give."""
        if not _answer_budget_left():
            return ""
        distilled = _distill_answer_from_evidence(user_query, evidence_lines, llm_client)
        return distilled if distilled and _states_only_supported_values(distilled) else ""

    review_feedback = ""
    last_review_reason = ""
    # Set when the last failure was this module's own finding that the answer
    # states values absent from the evidence (not the reviewer's free text).
    last_failure_unsupported_values = False
    best_answer = ""
    # When the user is asking for reasoning/implications, the value-shaped
    # fallbacks (distillation, value extractor) will recycle a dollar figure
    # instead of producing an inference. Gate those off so reasoning queries
    # route to the reasoning extractor or surface the unverified LLM answer
    # with a caveat instead.
    reasoning_requested = _query_requests_reasoning(user_query)

    # One elegant in-place status line spans every attempt. Each attempt runs one
    # or two uncapped 31B generations over a large evidence context, so without
    # this the multi-minute wait between the retrieval log and the final answer
    # looks like a hang. The label switches per phase instead of reprinting.
    with Spinner("Synthesizing") as spin:
        for attempt in range(1, max_attempts + 1):
            if attempt > 1:
                spin.update("Refining")
            answer = _synthesize_evidence_answer(
                user_query,
                evidence_lines,
                llm_client,
                review_feedback=review_feedback,
                prior_answer=prior_answer,
            )
            if not answer:
                if best_answer:
                    # A refinement produced nothing (e.g. it ran away and was
                    # capped): keep the earlier draft and its review outcome.
                    debug_print(f"[debug] Refinement attempt {attempt} produced no answer; keeping the earlier draft.")
                    break
                fallback_answer = _extractive_reasoning_answer_from_evidence(user_query, evidence_lines)
                if fallback_answer:
                    debug_print(f"[debug] Used extractive reasoning fallback on attempt {attempt}.")
                    return fallback_answer, True, "answered with extractive reasoning fallback"
                # Prefer an LLM-distilled answer over a raw snippet dump: when primary
                # synthesis returns empty, first ask the model to distill the (possibly
                # noisy) evidence into a succinct answer. Only if that also yields
                # nothing do we surface raw snippets. This keeps every query getting a
                # synthesized answer when one is possible, instead of pasting chunks.
                # Skipped once the turn budget is spent so it cannot stack another
                # multi-minute generation behind a slow synthesis.
                if _answer_budget_left():
                    spin.update("Distilling")
                    distilled = _grounded_distillation()
                    if distilled:
                        debug_print(f"[debug] Used LLM distillation fallback on attempt {attempt}.")
                        return distilled, True, "answered with LLM-distilled evidence fallback"
                else:
                    debug_print("[debug] Answer budget spent; skipping distillation, using extractive fallback.")
                fallback_answer = _extractive_summary_answer_from_evidence(user_query, evidence_lines)
                if fallback_answer:
                    debug_print(f"[debug] Used extractive summary fallback on attempt {attempt}.")
                    return fallback_answer, True, "answered with extractive evidence summary fallback"
                fallback_answer = _forced_extractive_summary_from_evidence(user_query, evidence_lines)
                if fallback_answer:
                    debug_print(f"[debug] Used forced extractive summary fallback on attempt {attempt}.")
                    return fallback_answer, True, "answered with forced extractive evidence summary fallback"
                last_review_reason = "answer synthesis returned no text"
                break

            if not best_answer:
                best_answer = answer

            spin.update("Reviewing")
            review_passed, review_reason = _review_answer_against_evidence(
                user_query,
                answer,
                evidence_lines,
                llm_client,
            )
            unsupported_values_failure = False
            if review_passed:
                # The model reviewer can pass an answer that states a figure the
                # evidence never gives (a GPA read out of garbled scanned text).
                # A stated value must appear in the evidence, the question, or the
                # answer being refined; otherwise the pass does not stand and the
                # named values go back to the model as review feedback.
                unsupported = _unsupported_answer_values(answer, [*evidence_lines, user_query, prior_answer])
                if unsupported:
                    review_passed = False
                    unsupported_values_failure = True
                    review_reason = (
                        "The answer states values that are not in the evidence: "
                        f"{', '.join(sorted(unsupported))}. State only values the evidence gives."
                    )
            if review_passed:
                debug_print(f"[debug] Answer review passed on attempt {attempt}.")
                return answer, True, review_reason

            debug_print(f"[debug] Answer review failed on attempt {attempt}: {review_reason}")
            last_review_reason = review_reason
            last_failure_unsupported_values = unsupported_values_failure
            review_feedback = review_reason
            best_answer = answer

            # Circuit breaker. Each refine attempt is another long generation
            # over the full evidence set, so on a slow model or a large evidence
            # context the retries can silently stack into a many-minute turn that
            # looks like a hang. Attempt 1 always runs in full; further attempts
            # start only while the turn still has budget, and the best answer so
            # far is used otherwise. The budget is wall-clock because the cost
            # driver is hardware speed, not attempt count.
            if attempt < max_attempts and time.monotonic() - loop_started >= answer_time_budget:
                debug_print(
                    f"[debug] Answer time budget ({answer_time_budget:.0f}s) reached after attempt "
                    f"{attempt}; keeping the best answer instead of refining again."
                )
                break

    if best_answer:
        looks_hallucinated = last_failure_unsupported_values or _objection_claims_unsupported(
            last_review_reason, llm_client
        )
        if looks_hallucinated and not _unsupported_answer_values(
            best_answer, [*evidence_lines, user_query, prior_answer]
        ):
            # Measured: the reviewer routinely claims figures are "not present"
            # when they are. Discard only when a concrete value really is missing
            # from the evidence; otherwise the objection is not corroborated.
            debug_print("[debug] Reviewer flagged hallucination, but every concrete value is in the evidence; keeping the answer.")
            return best_answer, True, f"kept answer; reviewer objection not corroborated by the evidence: {last_review_reason}"
        if looks_hallucinated:
            debug_print("[debug] Best LLM answer was flagged as hallucinated; falling back to extractive evidence summary.")
            if reasoning_requested:
                extractive = (
                    _extractive_reasoning_answer_from_evidence(user_query, evidence_lines)
                    or _extractive_summary_answer_from_evidence(user_query, evidence_lines)
                    or _forced_extractive_summary_from_evidence(user_query, evidence_lines)
                )
            else:
                extractive = (
                    _extractive_reasoning_answer_from_evidence(user_query, evidence_lines)
                    or _extractive_summary_answer_from_evidence(user_query, evidence_lines)
                    or _grounded_distillation()
                    or _forced_extractive_summary_from_evidence(user_query, evidence_lines)
                )
            if extractive:
                return extractive, True, f"replaced ungrounded LLM answer with extractive evidence: {last_review_reason}"
            return "", False, last_review_reason
        # Review failed for non-hallucination reasons (generic, off-topic, missing value).
        # Prefer a strict evidence-only distillation over surfacing the unreviewed best_answer.
        # For reasoning queries, distillation is value-shaped and would recycle a number;
        # try the reasoning extractor first instead.
        if reasoning_requested:
            reasoning_answer = _extractive_reasoning_answer_from_evidence(user_query, evidence_lines)
            if reasoning_answer:
                debug_print("[debug] Used extractive reasoning answer instead of value-shaped distillation.")
                return reasoning_answer, True, f"reasoning extractor (review failed): {last_review_reason}"
        distilled = _grounded_distillation()
        if distilled:
            debug_print("[debug] Used LLM-distilled evidence answer instead of unverified best answer.")
            return distilled, True, f"distilled answer (review failed): {last_review_reason}"
        if not _states_only_supported_values(best_answer):
            forced = _forced_extractive_summary_from_evidence(user_query, evidence_lines)
            if forced:
                return forced, True, f"forced extractive summary (draft stated unsupported values): {last_review_reason}"
            return "", False, last_review_reason
        debug_print("[debug] All review attempts failed and distillation empty; returning best LLM reasoning with caveat.")
        caveat = (
            "Note: the reviewer was not fully satisfied this answer is strictly grounded in the indexed evidence; "
            "treat the reasoning below as my best read of the retrieved snippets and verify against the cited sources."
        )
        composed = f"{best_answer}\n\n{caveat}"
        return composed, True, f"unverified reasoning surfaced: {last_review_reason}"

    # Final unconditional safety net: prefer an LLM-distilled succinct answer
    # over a raw snippet dump. The distillation prompt is strict evidence-only
    # and only re-asks the model to pick the value(s) that answer the question.
    # Reasoning queries skip distillation (value-shaped) and use the reasoning
    # extractor as their last-chance grounded answer.
    if reasoning_requested:
        reasoning_answer = _extractive_reasoning_answer_from_evidence(user_query, evidence_lines)
        if reasoning_answer:
            debug_print("[debug] Returning extractive reasoning answer as final safety net.")
            return reasoning_answer, True, f"reasoning extractor (review never passed): {last_review_reason or 'no answer produced'}"
    else:
        distilled = _grounded_distillation()
        if distilled:
            debug_print("[debug] Returning LLM-distilled evidence answer as final safety net.")
            return distilled, True, f"distilled answer (review never passed): {last_review_reason or 'no answer produced'}"
    forced = _forced_extractive_summary_from_evidence(user_query, evidence_lines)
    if forced:
        print(
            "[jarvis] The LLM returned no synthesized answer for this query; "
            "showing the matching evidence snippets so you can read them directly."
        )
        debug_print("[debug] Returning forced extractive summary as final safety net.")
        return forced, True, f"forced extractive summary (review never passed): {last_review_reason or 'no answer produced'}"

    return "", False, last_review_reason or "answer synthesis failed"


def _author_from_evidence(
    user_query: str,
    evidence_lines: list[str],
    llm_client: Any,
) -> str:
    """Compose a NEW document of any kind (summary, report, letter, brief, bio,
    resume, etc.) from the retrieved corpus evidence.

    Unlike ``_synthesize_evidence_answer`` (factual lookup under a strict
    grounding contract + review loop), this is the AUTHORING lane: the model may
    organize, summarize, rephrase, and format the supplied facts into a polished
    document. It runs a SINGLE uncapped generation pass with NO answer-review
    loop — that loop is tuned to reject composed/structured output as "not
    traceable to a single evidence line". The prompt is intentionally
    DOMAIN-AGNOSTIC: it makes no assumption about the subject matter (career,
    legal, financial, scientific, narrative, etc.). Retrieved evidence is the
    preferred source of facts; the model is told not to fabricate specifics
    (names, dates, numbers, quotes) absent from the material.
    """
    query = (user_query or "").strip()
    if not query:
        return ""
    material = "\n".join(evidence_lines).strip()
    if material:
        source_block = (
            "Source material — excerpts retrieved from the user's own indexed "
            "documents. Use these as the factual basis:\n"
            f"{material}\n\n"
        )
        grounding_note = (
            "- Base every concrete fact (names, dates, numbers, amounts, terms, "
            "quotations, identifiers) on the source material below.\n"
            "- Do NOT invent specifics (names, dates, numbers, or quotations) that "
            "are absent from the material. If a useful detail is missing, write a "
            "strong line without fabricating specifics, or leave a clearly marked "
            "[ADD: ...] placeholder for the user to fill in.\n"
            "- You MAY rephrase, summarize, reorganize, condense, and write "
            "polished prose and appropriate formatting from those facts.\n"
        )
    else:
        source_block = ""
        grounding_note = (
            "- No indexed source material was retrieved for this request. Produce a "
            "well-structured document and use clearly marked [ADD: ...] placeholders "
            "for any specific facts the user must supply.\n"
        )
    prompt = (
        "You are an expert writer and editor. Compose exactly the document the "
        "user requests, in whatever form, subject, and structure they describe, "
        "fully formatted and ready to use.\n"
        "Infer the appropriate document type, tone, and layout from the user's "
        "request itself — do not assume any particular domain.\n"
        "Follow every structural, formatting, and length instruction in the "
        "request precisely.\n\n"
        + grounding_note
        + "\n"
        + source_block
        + f"User request:\n{query}\n\nDocument:\n"
    )
    try:
        with Spinner("Composing document"), _llm_output_budget(llm_client, -1):
            response = llm_client.chat([ChatMessage(role=MessageRole.USER, content=prompt)])
        answer = (response.message.content or "").strip()
        if not answer:
            debug_print("[debug] Authoring LLM returned empty completion despite uncapped num_predict.")
        return answer
    except Exception as exc:
        debug_print(f"[debug] Authoring LLM call failed: {exc}")
        return ""
