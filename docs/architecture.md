# How Jarvis works

[← Back to the README](../README.md)

Document extraction, retrieval, conversation handling and the math lane.

## Document extraction & OCR

Jarvis extracts text from scanned pages and images through a **confidence-routed
page pipeline** that is **always on**. Native text is read directly; low-confidence
regions and image-only pages are routed to OCR.

On **macOS**, the default document-OCR engine is **Apple Vision OCR** (via the
on-device `Vision` framework) — it is verbatim, fast (~200 ms/image), fully local,
and free. It runs ahead of everything else on the OCR path, so text is transcribed
exactly as written rather than paraphrased or hallucinated.

The solution **remains cross-platform**. Apple Vision is *preferred* on macOS, not
required: off macOS it self-disables and the pipeline automatically falls back to
the pytesseract / easyocr OCR path. A vision-language model (VLM)
remains available for **optional image captioning** only (`JARVIS_VLM_CAPTION=1`);
it is no longer on the verbatim-text path.

> **Note on the Surya stage.** The confidence-routed pipeline also contains an
> integrated Surya layout + recognition stage (`JARVIS_ENABLE_SURYA`), but it is
> **dormant by default and not part of the active OCR path**. Current `surya-ocr`
> releases pin `pillow<11`, which conflicts with this project's `pillow>=13.0.0`,
> so Surya is intentionally **not declared as a dependency** and does not resolve
> in the standard environment. The integration is retained on purpose — like
> unused SDK surface kept for forward compatibility — so the stage can be enabled
> in an isolated environment once a `pillow>=12`-compatible `surya-ocr` ships. It
> has no effect on normal operation.

To disable Apple Vision OCR on macOS (e.g. to force the cross-platform OCR path),
set `JARVIS_ENABLE_APPLE_OCR=0`.

Word (`.docx`), PowerPoint (`.pptx`), Excel (`.xlsx`) and web pages (`.html`,
`.htm`, and saved `.mhtml` pages) are read by Docling. Word page headers and
footers are kept, because they often carry document text such as a reference
number. A web page's site menus (`<nav>` and `role="navigation"` blocks) are
removed before reading, so the same menu links on every page of a site do not
crowd the page's own content out of search results. Cached extractions of these
files are keyed to the installed Docling version, so a Docling upgrade re-reads
them on the next start; other file types keep their cache.

## Retrieval architecture (hybrid search)

Jarvis retrieves with **hybrid search by default** — it runs a **BM25 sparse
lexical** retriever and a **dense vector** retriever (Milvus, or the local store)
on *every* query and merges their results with **Reciprocal Rank Fusion (RRF)**.
This is the native runtime. (`JARVIS_HYBRID=0` is a diagnostic switch that forces
dense-only retrieval when isolating a retrieval issue.)

Why hybrid: this corpus (resumes, contracts, PDFs) is full of exact tokens —
names, dates, dollar amounts, IDs, defined terms — where pure embedding search can
underperform. BM25 closes that lexical recall gap, while the dense path keeps
semantic matching. Everything runs **100% locally** (no OpenAI / external calls).

The dense path searches Milvus **exactly** (a `FLAT` index that compares the query
against every stored vector), not approximately. On a ~330k-vector mail corpus an
approximate HNSW index returned only about two-thirds of the true top 32 for
natural-language questions, while exact search costs roughly 0.2 s per search
there. Collections created with the older HNSW index switch to `FLAT` in place on
first open; stored vectors are kept, nothing is re-embedded.

**It is a merge, not an either-or.** Both retrievers always run. RRF scores each
chunk by `sum(1 / (k + rank))` across the lists it appears in, so:

- chunks found by **both** retrievers get a consensus boost and rank highest,
- chunks found by **only one** are still included,
- the fused pool is a genuine **union** (BM25-only + dense-only + shared) that the
  LLM answers from — it never settles for one source while the other had a hit.

```mermaid
flowchart LR
    Q[user query] --> EXP[multi-query expansion]
    EXP --> B[BM25 sparse<br/>lexical top-k]
    EXP --> M[Milvus dense<br/>exact vector top-k]
    B --> RRF[Reciprocal Rank Fusion<br/>sum 1/k+rank across both lists]
    M --> RRF
    RRF --> U[fused pool<br/>BM25-only + dense-only + shared]
    U --> FI[filename force-include]
    FI --> SC[lexical re-rank / filter]
    SC --> LLM[LLM answers from merged evidence]
    LLM --> DIS{non-answer / empty?<br/>judged by meaning}
    DIS -->|no| ANS[answer]
    DIS -->|yes| TOP{evidence about<br/>the question?}
    TOP -->|yes| PRE[evidence preview or<br/>one clarifying question]
    TOP -->|no| GK[general-knowledge fallback<br/>corpus-miss only]
```

Hybrid degrades gracefully: if the BM25 package is unavailable or the docstore is
empty, Jarvis logs the reason and uses dense-only retrieval so queries never
hard-fail. BM25 is Jarvis's own index, not the vector store's, so the vector store
can be replaced without losing keyword search. It is built from the already-loaded
docstore, independent of the Milvus embedding / reindex-skip path (enabling it does
not trigger re-embedding), and saved beside the docstore (`keyword_index/`): later
starts reload it in seconds while the chunks are unchanged, instead of rebuilding it
(about 35 s for a 275,000-chunk mail corpus). Any change to a chunk's text or
metadata, or to the tokenizer, rebuilds it; a reloaded index ranks exactly like a
freshly built one.

## Conversation & output

Jarvis keeps lightweight conversational state across turns in a single session:

- **Knows itself.** A question about Jarvis ("What is your name?", "Who am I talking
  to?", "What can you do?", "How do you read scanned PDFs?", "Which embedding model
  does Jarvis use?", "How do I quit?") is recognised by meaning, with the same routing
  step that chooses MCP sources, and answered in the first person from the README's
  introduction and Highlights and every guide the README's documentation table links
  to, so the answer follows the documentation. "What is your name?" gets "My name is
  Jarvis. How can I help you?"; "What are you?" gets a short, plain-language list of
  abilities; a question about how Jarvis works or how to use it is explained from the
  guides, naming a command or setting only when you need one. If the documentation
  does not give the detail asked for, Jarvis says so rather than guessing. A question
  only partly about Jarvis ("What is this release note about, and is Jarvis using
  it?") is answered on both parts, the other part from the text it was asked about.
  The line is drawn by structure: how Jarvis finds facts, what it is built from or
  uses, and how to use it are about Jarvis; the facts it would look up for you ("Is
  the child tax credit refundable?", "What is my name?") are not, and are answered
  normally; if one is routed here anyway, the answer step declines it. Text you
  paste is never taken as information about Jarvis: every statement an answer makes
  about Jarvis is then checked against the description and the guides, as every
  document answer is checked against its evidence. A statement they do not support
  ("the model I use is <the version named in your pasted text>") sends the answer
  back once, and if the retry still makes one, Jarvis says it does not have that
  detail. The documentation is the same for every such question and comes before it
  in the prompt, so the model's prompt cache serves it after the first. Measured on
  64 labelled questions about Jarvis's workings and use (36 held out from tuning):
  60 answers gave every required fact (with the README alone, 12 of the first 48 did),
  3 were passed to the normal pipeline and 1 left out a detail; none answered wrongly.
  None of 98 questions on other subjects (tax law, federal benefits, your own
  documents, everyday how-to) or 5 questions about pasted text was taken as a
  question about Jarvis. Four messages that ask about Jarvis next to pasted text, 6
  runs each: no false statement about Jarvis in 24 answers (a question next to text
  naming another version of a model Jarvis uses was right in 9 of 12 runs and
  answered "I do not have that detail" in 3). The 64 earlier name-and-abilities
  questions are all still handled correctly. The check adds about 0.1 s to other
  questions; a self answer takes about 1 s (about 5 s for the first in a session).
- **Follow-ups understood by meaning.** The model judges whether each new message
  continues the previous exchange or starts a new question, so "How long did **he**
  work **there**?" and a short "And for heads of household?" carry the previous
  question into retrieval, while a self-contained question that merely contains
  "it" ("Who qualifies for the child tax credit, and how much is it?") starts
  fresh. A reply to a clarifying question ("Which year?") is linked back to it,
  unless the user moved on to a new question. Clear cases (a bare number, a named
  file) are decided without the model, and word rules are the fallback when the
  model is unavailable.
- **Unrelated text is never presented as evidence.** Retrieval admits text that
  shares words with a question, so a question outside your documents ("Who was the
  first woman to win a Nobel Prize?") can pull in pages that merely contain "first"
  or "prize". When that evidence yields no answer, the model judges by meaning
  whether it is about the question at all; if not, Jarvis answers from general
  knowledge (labelled as such) instead of listing the unrelated pages. Evidence
  that *is* about the question but lacks the detail asked for is still shown, or
  prompts one clarifying question.
- **Non-answers recognized by meaning.** A short reply that gives none of what
  was asked, however it is worded ("The resume doesn't list a GPA", "Nothing here
  names the plumber"), is judged a non-answer by the model and starts the fallback
  chain above. A short answer that merely sounds like a refusal ("No, the bar does
  not contain peanuts") is kept. When review keeps failing, the model also reads
  the reviewer's objection to tell an answer that states things the evidence does
  not support (replaced by an evidence-based answer) from one that is only
  incomplete.
- **Every stated figure is checked against the evidence.** After the model
  reviewer approves an answer, each number it states (amounts, rates, years,
  scores) must appear in the retrieved evidence or the question; numbers are
  compared by value, so "2.54" matches "2.540". An answer stating a figure from
  nowhere is sent back with that figure named, and the earlier answer is replaced
  by an evidence-based fallback if the retries do not fix it.
- **Clean source list.** The printed answer keeps its values, dates and names, but
  its citations move out of the sentences into a de-duplicated **References** block
  that lists each unique source (`file (page N)`) once; a file name woven into a
  sentence reads "the document" (see [Using Jarvis](usage.md#the-references-list)).
- **Citations are never spoken.** Text-to-speech reads the answer's prose and
  values but never reads filenames, extensions, or page numbers aloud, nor a
  citation the model writes in the words of the answer's own source labels (such
  as "(irc)" for a tax-law source), nor a bracketed citation that ends a clause
  ("... as a residence [Section 280A(a)]."); a bracket inside a sentence ("[the
  employee] shall") is wording and is read. Filenames the model weaves into a
  sentence are spoken as "the document" / "the documents" so the audio stays
  natural; the printed output is unaffected.
- **Abbreviations, codes and numbers are read by context.** How a token is said
  often depends on its meaning: "Ct." is Court in an address and carat on a
  diamond, "1903" is a year in "won in 1903" but a count in "1903 workers", a
  postal code is read digit by digit and a form number in pairs ("ten forty").
  Before speaking, Jarvis finds such tokens by their shape (digits, symbols,
  abbreviations with a period, capitals, a unit after a number) and asks the
  answer model how each is said in its sentence. Only those tokens change, and a
  reading is used only if it is plain words that keep every number's exact value;
  otherwise the fixed wording rules apply, as they do when the model is
  unavailable. This runs on the speech thread, so the printed answer and the next
  prompt are not delayed; audio starts a second or so later on long answers.
  Roman numerals are read by meaning too ("Henry the Eighth", "World War Two",
  "Rocky Four"). On 188 labelled tokens across 26 subjects, every token is read
  correctly or acceptably and about 94% in the most natural way, against 37% with
  the fixed rules alone. Both voices benefit.

## Math & calculations

Jarvis answers self-contained math **deterministically, before any retrieval**.
A dedicated calculator lane parses the question, computes the result with Python
`Decimal`, and returns it directly. The model never does the arithmetic, so the
result is **exact and reproducible** (no hallucinated numbers) and costs no
retrieval or generation time. Anything that is not self-contained math falls
through to the normal RAG pipeline unchanged — not every RAG assistant does
this, so it is worth knowing the lane exists.

What it handles, by category:

- **Arithmetic** — add, subtract, multiply, divide, and multi-step expressions,
  in symbols (`+ - * / %`) or words (`plus`, `times`, `product of`, ...).
- **Percentages** — percent *of* a value, an unknown *rate* (`30 is what percent
  of 80?`), percent *change* between two numbers, and applying a rate *to* a base
  (increase / decrease / discount).
- **Statistics** — mean, median, mode, and both sample and population variance /
  standard deviation (the answer states which estimator ran).
- **Probability** — finite equally-likely experiments (an N-sided die, a coin),
  conditioned events (even/odd, greater/less than, at least/at most), and exact
  binomial probabilities.
- **Ratios & proportions** — simplify to lowest terms, solve a proportion for its
  unknown (colon or `is to ... as` form, unknown in any position), and divide a
  quantity by a ratio.
- **Finance & business** — three families: **interest and time value** (simple
  and compound interest, future and present value, fixed-rate loan amortization,
  effective annual rate, rule-of-70/72 doubling time); **growth and return** (ROI,
  CAGR); and **pricing** (markup and margin, sales-tax / tip totals, discounts and
  original-price recovery, break-even quantity, straight-line depreciation). Each
  states the rate, term, or unit it used, so the result is self-explanatory.

Conversational and format-aware:

- **Follow-ups reuse the previous answer.** After a result, `Divide that by 4 and
  take away 27%` continues from the verified value — no need to restate the base.
- **Operator words and symbols are equivalent**, including `%` vs `percent`, and a
  misspelled operator gets a `Did you mean ...?` suggestion when the correction
  actually computes.
- **Currency-aware.** A value written as money (`$50,000`, `500 dollars`) is
  answered as money and spoken as dollars and cents; magnitude shorthand is
  understood (`$1.5M`, `5k`) and scales read naturally (`$4 million`). The currency
  carries across follow-up turns; plain numbers stay plain.

The lane is deliberately **domain-agnostic and conservative**: before a
calculated answer is used, one short model verdict (~0.05 s) checks by meaning
that the message gives the numbers to calculate with. A message that asks for
values to look up — "What is 10% of my 2024 bonus?", "the percentage increase of
my water bill from 2023 to 2025" — goes to retrieval instead, so years, dates and
counts that only name what to look up are never calculated with. The verdict
runs only when the calculator would answer; without a model the calculator
answers as before.

**Calculations on figures in your documents.** A question such as "the
percentage increase of my property tax from 2024 to 2026" asks for a number no
document states. A second short verdict (~0.05 s) judges by meaning whether the
question needs a new number combined from two or more looked-up figures. If so,
the model names each calculation as an operation (percentage change, change from
an earlier to a later figure, percentage of, difference, sum, average, quotient,
product) with figures copied from the
evidence, one per period or item the question names; it never computes. Jarvis
checks that every figure appears in the evidence, and a second short verdict
reads each figure in its own document text (marked where it appears) to confirm
it is the amount the calculation needs — not another period, or a total that
also holds other charges. Jarvis then builds the calculator's wording itself
(naming a fall a decrease, so a change is never a negative amount), computes it
with the same deterministic calculator,
and adds each result to the evidence as a "Calculated by Jarvis" line, which the
answer may then state (that label is never printed or spoken). A question read as
stated ("What is my escrow shortage?") asks for no calculation.

**A document's own arithmetic beside an answer.** When an answer gives an amount
written with cents that, in the same document, is one of its amounts minus another
— a bill's "Total Annual Amount Due" that is the total charge minus a payment
already made — Jarvis adds a note saying so ("Note: in the bill, 650.40 is 1,300.80
minus 650.40"), unless the answer already gives
both amounts. A bill labels its remaining balance as if it were the year's charge,
and the model read it that way however it was instructed; the note puts the whole
charge and the payment beside the answer without relying on the model's reading.
Only amounts from one document combine, and whole numbers (limits, counts, years)
are never used.

**Dates and the time between them.** A time named relative to when the question
is asked is given its date from the system clock before the question is searched
and answered: "last year" is read as "last year (2025)", "two years ago" as
"(2024)", "last month" as "(November 2026)", "in the past 3 months" as "(since
September 27, 2026)". The phrase itself is kept, a phrase already dated is left
alone, and so is a period of something else ("the last week of June"). A question
about how long something took, how long ago it happened or how much time passed
between two events is a calculation too: the model copies the two dates as the
evidence writes them (or "today"), Jarvis checks that the evidence writes each
date (in any form — "Fri, 18 Sep 2026 16:27:21 +0000", "September 18, 2026 at
12:26 PM EDT", "09/18/2026"), the figure verdict confirms each is the date the
calculation needs, and Jarvis measures the span exactly (calendar days, with
weeks or months and years beside a long span; hours and minutes, or minutes and
seconds, between two times less than two days apart). Today's date is read from
the clock at question time and named only in that calculated line ("to today
(December 28, 2026)"), so an answer that states it is backed by the evidence;
it is never placed in the fixed part of a prompt. Each email's subject and sent
date are recorded from its own metadata whenever it appears in the evidence,
and only the calculation step sees them: an excerpt that does not show its own
sent date (only a message's first part carries its headers) is led there by its
subject and sent date, so a forwarded message's quoted date is not taken for the
date it was forwarded. The evidence an answer is written from is unchanged —
shown there, the sent month was read as the month a question names ("the April
2023 email" for a statement sent in March).
