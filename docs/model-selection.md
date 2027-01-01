# Choosing the language model

[← Back to the README](../README.md)

**Current model:** `gemma4:26b-mlx` (Gemma 4 26B-A4B, a 4-bit MLX mixture-of-experts build,
run locally through Ollama).
**Last checked:** January 1, 2027.

Jarvis's answer model is not chosen once and forgotten. New open-weight models appear
often, and each promising one is tested against the current model on Jarvis's own work
before anything changes. This page records how that test is run and what each round found.

## How a candidate is tested

A higher score on public benchmarks is not a reason to switch. A candidate replaces the
current model only if it does better **on Jarvis's own questions and documents**, with no
new kinds of mistakes, at a speed and memory cost the machine can carry.

1. **An isolated copy of Jarvis.** Candidates run in a separate staging copy: its own
   code checkout and Python environment, its own copy of the stored indexes, its own
   vector database and its own Ollama with its own model folder. Nothing a candidate does
   can change the production setup, and a fingerprint of production taken before and
   after every session must match exactly.
2. **Calibration.** Before any candidate counts, the staging copy runs the current model
   and must reproduce the production scorecard.
3. **A same-runtime control.** When a candidate needs a newer Ollama, the current model is
   also measured on that newer Ollama, so the effect of the runtime is separated from the
   effect of the model.
4. **Thresholds fixed before any run.** Hard gates: no hallucinated figures, no forbidden
   claims, no question the current model answers correctly answered wrongly in every run,
   no extra spoken leaks, and time and memory within the release gate's limits. To be
   adopted, a candidate must also answer clearly more questions correctly, reproducibly,
   and be preferred in a blind side-by-side review.
5. **The same tests as every release.** The candidate answers the regression-gate
   suites: federal tax and retirement-benefit rules from public IRS and OPM documents, a
   private résumé collection, and the speech-wording suite that decides how abbreviations,
   codes and numbers are read aloud. Each question is asked twice. The scorer checks
   answers by plain text matching (expected facts present, forbidden claims absent,
   figures supported by the evidence), with no model involved.
6. **A fairness check.** Jarvis's prompts, reply budgets and answer-review loop were
   tuned with the current model, which gives it a home-field advantage. So before a
   candidate is ruled out, each failure is classified as either a formatting mismatch
   with what Jarvis expects or a genuine error. Formatting mismatches are re-run with a
   minimal adjustment for that model; only genuine errors count against it.

Only production-ready models are tested; models their makers label preview or beta wait
until they are released.

## December 2026

Candidates: Muse Glimmer 1.5 (`muse-glimmer-1.5:30b-nvfp4`) and Inkling 2 Mini
(`inkling-2-mini:26b-a5b-nvfp4`), both 4-bit MLX builds on Ollama 0.40.25, compared with
Gemma 4 on the same Ollama and with the production scorecard (Gemma 4 on Ollama 0.40.16).

| | Gemma 4 (production) | Gemma 4 on 0.40.25 | Muse Glimmer 1.5 | Muse Glimmer 1.5, adjusted | Inkling 2 Mini |
|---|---|---|---|---|---|
| Tax and benefit rules: questions passed / facts found | 0.917 / 0.867 | 0.875 / 0.833 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 |
| Résumé questions: passed / facts found | 0.909 / 1.000 | 0.909 / 1.000 | 0.773 / 0.938 | 0.864 / 1.000 | 0.818 / 0.875 |
| Forbidden claims (of 22 résumé runs) | 0 | 0 | 2 | 1 | 1 |
| Spoken leaks (of 22 résumé runs) | 0 | 0 | 2 | 2 | 1 |
| Median answer time, tax / résumés | 8.4 / 7.2 s | 4.3 / 6.4 s | 12.5 / 26.8 s | 7.6 / 17.7 s | 15.6 / 20.0 s |
| 95th-percentile answer time, tax / résumés | 12.6 / 11.7 s | 14.3 / 12.5 s | 38.5 / 40.6 s | 37.6 / 39.6 s | 23.1 / 160 s |
| Speech wording: natural / acceptable readings | 0.920 / 1.000 | 0.920 / 1.000 | 0.563 / 0.618 | 0.970 / 0.995 | 0.382 / 0.437 |
| Time to word a line for speech (median) | 1.3 s | 1.2 s | 4.2 s | 4.1 s | 3.7 s |
| Model memory in use | 27 GB | 71 GB | 69 GB | 65 GB | 78 GB |

"Adjusted" means the fairness re-run: every short reply budget raised to 2,048 tokens.

What the round showed:

- **Both candidates made a genuine factual error.** Asked which jobs a person had held,
  both listed an organisation that appears in the documents only in an offer letter and
  benefits paperwork, not as an employer. With the fairness adjustment, Muse Glimmer still
  did so in one of two runs.
- **Their tax-rule gain is mostly measurement noise.** The one tax question they gained
  asks for figures that happen to equal the previous year's. In their own test answers,
  both models said the new year's figure was not in the documents.
- **Hidden reasoning costs time.** Muse Glimmer keeps reasoning even when asked not to,
  and Inkling spends about 14 times as many tokens as Gemma on the same short reply. Within
  Jarvis's reply budgets that produced empty replies. Given room to finish, Muse Glimmer
  worded speech better than Gemma (0.970 vs 0.920), but it took about 3.4 times as long
  before the voice could start, and its slowest answers took three times longer.
- **The newer Ollama is a separate problem.** On Ollama 0.40.25 the same Gemma model uses
  about 2.6 times the memory it uses on 0.40.16 (tracked upstream as
  [ollama/ollama#19994](https://github.com/ollama/ollama/issues/19994)). Jarvis stays on
  0.40.16 until a release fixes this, and no model that needs a newer Ollama can be
  adopted before then.

**Decision: keep Gemma 4.** Both candidates failed the hard gates for forbidden claims,
spoken leaks and answer time, with and without the fairness adjustment.

## January 2027

Candidate: the 8-bit build of the same model (`gemma4:26b-mxfp8`), tried on one known
weakness: reading which amount on a bill is the year's charge when the bill also shows
payments and a remaining balance. Same Ollama (0.40.16), same documents and questions,
three runs each.

- It corrected one of the questions the current build misreads, but misread the same
  balance line on the others in every run, exactly as the current build does.
- It uses more memory (37 GB against 28 GB in the same test).

**Decision: keep the current build.** The misread comes from how the bill labels its
balance, not from the model's precision, so it is being fixed in Jarvis itself.
Mistral 5 Nano is still labelled a preview release.

## Queued for testing

Models to test as soon as they qualify:

- **Mistral 5 Nano.** Its maker currently labels it a preview release; it will be tested
  the same way as soon as it is generally available.
- **Any candidate on a newer Ollama**, re-measured once an Ollama release fixes the memory
  growth above.

New open-weight models are reviewed every month; promising ones are added here and tested
in the same way.
