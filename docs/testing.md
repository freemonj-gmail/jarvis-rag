# Tests and evaluation

[← Back to the README](../README.md)

The fast test suite, the evaluation harnesses and the regression gate.

## Tests

```bash
# Fast, model-free suite: interrupt, math, retrieval-eval, answer-eval, and mail
# unit tests plus the helper smoke test (no model downloads, no Milvus/Ollama needed)
make test

# Fast helper smoke test (no heavy model downloads)
make smoke-test
# or
uv run python tests/smoke_test.py

# Full Jarvis init smoke test (reuses extraction cache + index)
uv run python tests/smoke_test_jarvis.py "What is in my documents?"
# or
make smoke-test-e2e ARGS='"What is in my documents?"'

# Retrieval-only quality metrics (no answer synthesis or MCP calls).
# Keep case files and reports under jarvis_storage/evaluation/ so they remain private.
make retrieval-eval ARGS='"/path/to/corpus" "jarvis_storage/evaluation/cases.json" --persist-dir "jarvis_storage/evaluation/baseline" --output "jarvis_storage/evaluation/baseline.json"'

# Compare retrieval methods from one runtime build: hybrid (production), dense-only
# and BM25-only, one report per method. Use an isolated MILVUS_COLLECTION so the
# evaluation never writes into the production collection.
MILVUS_COLLECTION=jarvis_eval_example make retrieval-eval ARGS='"/path/to/corpus" "jarvis_storage/evaluation/cases.json" --persist-dir "jarvis_storage/evaluation/compare" --retrievers hybrid,dense,bm25 --output "jarvis_storage/evaluation/compare.json"'

# Answer-quality metrics through the real query pipeline: checks that required facts
# appear, forbidden claims do not, expected sources are cited, and answers are not
# refusals. Runs the model, so it is slow and deliberately opt-in. MCP is force-disabled
# so no query text leaves the machine. Add --repeat 3 to expose unstable cases.
make answer-eval ARGS='"/path/to/corpus" "jarvis_storage/evaluation/answer_cases.json" --case-details'

# Regression gate: run the same cases before and after a change and compare. The
# report also measures hallucinated figures (values absent from the answer's own
# evidence), startup time, time to answer, answer and spoken length, follow-up handling in
# multi-turn "conversations" from the case file, and memory (process peak and
# growth across the run, lowest free system memory, swap added during the run). --baseline exits 1 when
# any metric is worse than the saved report and stays worse in an automatic second
# run (one flaky answer cannot fail the gate); a hallucination flag that does not
# repeat is still printed as a warning, with the flagged figures, which --case-details
# reports record per question. The comparator's rules are unit-tested in make test.
# Close Jarvis while it runs so memory and timing are comparable, and keep the Mac
# awake for the whole run (e.g. caffeinate -i -s make answer-eval ...).
make answer-eval ARGS='"/path/to/corpus" "jarvis_storage/evaluation/answer_cases.json" --repeat 2 --case-details --output "jarvis_storage/evaluation/baseline.json"'
make answer-eval ARGS='"/path/to/corpus" "jarvis_storage/evaluation/answer_cases.json" --repeat 2 --case-details --output "jarvis_storage/evaluation/after.json" --baseline "jarvis_storage/evaluation/baseline.json"'

# Speech wording: grades the words handed to the voice against labelled readings
# (natural and acceptable rates) and times the context step. No audio is made.
# --baseline exits 1 when a rate falls or the step slows beyond tolerance and the
# drop repeats in a second run.
make speech-eval ARGS='"jarvis_storage/evaluation/speech_cases.json" --output "jarvis_storage/evaluation/speech.json" --baseline "jarvis_storage/evaluation/speech_baseline.json"'

# Voice check (audio): renders the same labelled sentences with the real voice and
# transcribes them with a local Whisper model (openai/whisper-small.en, offline once
# cached), scoring how many words the voice dropped or garbled; numbers written in
# another notation ("VIII" for "the eighth") count as the same words. Run it after
# updating Python, PyTorch, macOS or the voice package, not on every change.
# --baseline exits 1 when the voice drops clearly more words than before.
uv run python scripts/evaluate_voice.py "jarvis_storage/evaluation/speech_cases.json" --engine kokoro --output "jarvis_storage/evaluation/voice.json" --baseline "jarvis_storage/evaluation/voice_baseline.json"

# Live Milvus validation (requires a running Milvus server)
uv run python tests/milvus_live_test.py
```
