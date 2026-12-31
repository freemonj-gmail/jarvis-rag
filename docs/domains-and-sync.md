# Domain corpora and keeping sources fresh

[← Back to the README](../README.md)

Routed subject corpora and the docsync refresh step, including Apple Mail.

## Domain corpora (routed sub-indexes)

Some subjects deserve their own **authoritative reference corpus** kept apart from
your everyday documents — e.g. a set of federal-benefits handbooks (OPM/SSA/TSP) that
should answer retirement questions without diluting résumé or contract retrieval.
Jarvis supports this with **routed domain sub-indexes**, declared as data in
`document_sources.json` and **on by default** (no flag).

How it works:

- **Separate index, not a filter.** Each domain builds its **own** index with its
  **own** docstore and vector collection. This is deliberate: the BM25 sparse
  retriever indexes the whole docstore and has no metadata-filter support, so a
  single shared collection could not keep domain text from leaking into — or
  crowding — ordinary queries. A separate index is the only clean isolation.
- **Gated by routing terms.** A domain is consulted when the query matches one of
  its `match_any` terms (e.g. `fers`, `tsp`, `federal annuity`), matched like MCP
  routing terms: at the start of a word, so `opm` never matches "development". Otherwise it is
  searched only as a fallback: when the first answer fails, or does not supply
  everything the question asked for (judged by the model on meaning, however the
  answer words it), each unconsulted domain is tried on its own (most relevant
  first). A domain that answers fully wins; otherwise the first one that answers
  at least part of the question is kept. A domain that was consulted together with
  your own documents (routed by a keyword, or kept for a follow-up) is tried again
  on its own when that first answer falls short: a document about the same item
  (a purchase receipt beside a return email) can frame the mixed answer wrongly.
  An answer about something else that only
  shares the question's words — a health plan's "dependents" for a question about
  tax dependents, a store's "exclusions" for the gift tax exclusion — is never
  adopted as the answer, however complete; one short model verdict judges this by
  meaning, reading the answer without its source citations (a run of file names
  can sway it). When nothing else answers and the first answer supplied nothing,
  the first such answer is offered as a closest match instead: it opens with "I
  found no exact match for what you asked. The closest match I found may be about
  a different item" and ends with "If you meant something else, tell me more about
  it.", so asking
  for an item by a casual name ("wall adapter" for a "Wall Connector") still finds
  the record without a different item ever being presented as the answer. A fallback answer that gives rules, rates,
  prices or limits as they stood before the time the question asks about (now, when
  it names no time) — an old email about a since-changed benefit — is used only as
  a last resort, when no current answer supplies anything, and never displaces
  current figures: it is added below a first answer that supplied part of what
  was asked, and replaces only one that supplied nothing. Of several such answers
  the newest is used, not the most relevant. It always opens with a notice of the
  year its passages state ("the following is from 2025 and is dated"; "an earlier
  year" when they state none), so a publication between editions still answers
  without reading as current. One short model verdict judges this from today's
  date and the sources' own dates; another reads the year, which is shown only
  when the passages or the answer contain it.
  Answers that already succeed never touch a non-matching domain.
- **Merged like MCP evidence.** When a domain matches, its evidence is prepended
  as high-precedence context (after any MCP evidence, before local evidence).
  When several domains match the same question, their ranked lines alternate
  (first of each, then second of each, ...) under one shared limit, so every
  matched domain is represented instead of the first one filling it.
- **Clean references.** For a domain-routed query, the normal home-corpus
  force-include is suppressed, so the answer cites the domain sources rather than
  pulling in unrelated files from your working folder.
- **Persistent.** Each domain persists into its own collection + directory and
  **reloads** on later startups instead of re-embedding every launch; after a
  `make docs-refresh` changes a file, only the changed documents are re-embedded,
  and the old chunks of changed or deleted files are removed from the index.

A domain self-activates when its entry has `match_any` routing terms (or is
fallback-only, below) and its `corpus_dir` exists; otherwise it is silently
skipped. Any per-domain failure is logged and never blocks startup.

**Fallback-only domains.** A broad reference that touches nearly every question
in its field — IRS Publication 17 covers almost all of federal income tax — would
add its full detail to every answer its terms matched, making answers longer and
slower without making them more correct. Mark such a set `"fallback_only": true`
(and give it no `match_any`): it is never routed to by terms and is consulted only
by the fallback above, when the answer from the other sources falls short (for
example, who qualifies for a credit when the focused sources give only its amount).

## Keeping remote sources fresh (docsync)

Reference corpora that come from the web (e.g. OPM/SSA benefit handbooks) are
refreshed with a small **document-sync** step, driven by the same
`document_sources.json` recipe:

```bash
make docs-refresh                         # every set
make docs-refresh ARGS="--type remote"    # only web-downloaded corpora
make docs-refresh ARGS="--set mail"       # a single named set
```

`--type` selects sets by their `type` field, so `--type remote` covers every
downloaded corpus — including any added later — without naming them one by one.
That split matters on macOS: only a `type: "mail"` set reads the protected
`~/Library/Mail` and therefore needs Full Disk Access granted to the terminal
you run it from (see below), while `--type remote` needs no special permission.
Refreshing the two from different terminals is expected. `--force` re-downloads
regardless of the cached hash/ETag, and `--config` points at an alternate recipe.
Before refreshing, each set prints when it was last refreshed and how many
documents changed then (kept in a `.docsync_last_refresh.json` beside the set's
files).

**Private documents.** Some sources would reveal where you live if they were
listed in the committed recipe — a state's 529 college-savings plan, for example.
List those in `document_sources.local.json` beside `document_sources.json` (it is
git-ignored). A local set named like a committed one adds its documents and
routing terms to it; any other local set must give its own `corpus_dir`. The local
file is merged only when no explicit recipe is given, so `--config` and the
evaluations' `JARVIS_DOCUMENT_SOURCES` read their recipe alone:

```json
{"sets": [{"name": "education", "match_any": ["<state> 529"],
           "documents": [{"name": "State_529_Plan_Description.pdf", "url": "https://..."}]}]}
```

It downloads each declared document into its `corpus_dir`, compares the new bytes
against the on-disk copy by SHA-256, and **rewrites only when the content changed**
(atomic replace). Requests carry browser-like headers because several publishers
(including opm.gov, ssa.gov, and tsp.gov) reject a bare user agent outright. Where
the server supports it, a conditional `ETag` / `Last-Modified` request avoids
re-downloading unchanged files entirely; a small state sidecar tracks those
validators. Because a rewrite happens only on real change, the domain index's
delta-sync then re-embeds just the documents that moved.

**Previous editions.** Publishers replace yearly documents at the same address
(IRS Publication 17 each January), so a refresh would otherwise lose last year's
edition. When a refresh brings a copy for a *later year*, the copy it replaces is
kept in a folder beside the set, `<corpus_dir>_editions`, named for when it was
published — `TSP_BK25_Distributions (published 2026-09).pdf`, or for a document
that covers a tax year, `IRS_Pub_17_Your_Federal_Income_Tax (2025 tax year,
published 2026-01).pdf`. The dates are read by the model from what the document
prints (title, cover, or a revision stamp such as "(9/2026)" on the back page) and
count only when written there; with no printed publication date, the PDF's own
modified (else created) date is used, and a copy with no date at all is not kept
(the refresh prints a note). One copy is kept per year — the tax year when there
is one, else the publication year — so a same-year revision just replaces the
current file; the newest three years are kept.

Earlier editions are never part of the set's own index, so they cannot change
current answers. Jarvis loads each set's editions folder as one more fallback-only
domain. One short model verdict sorts each question that reaches the fallback:
about now (earlier editions are not searched), about one earlier time ("What was
the limit in 2024?": the earlier editions are searched alone, keeping only
editions of the years the question names), or about a change ("How did the limit
change from 2024 to 2025?"). A change between named years is answered one year at
a time — each year asked on its own in that year's edition, then the years'
answers compared — because the years' editions searched together crowded each
other's pages out. A change that names no year is searched in the current and
earlier editions together, with the current edition's passages labelled by year.
A follow-up is never routed straight to earlier editions; it goes through the
same verdict.

A question that names one year reaches the fallback even when an answer was found,
if every document that answer cites is printed for another tax year — wherever
the document is kept, including your own folders (a 2024 Publication 17 in a tax
folder answering "in 2023"). Each cited document's edition is read from the
document itself, once per copy (cached in `jarvis_storage/document_editions.json`);
only a printed tax year counts, not a publication date, and emails are not
editions. When no source holds that year, the answer is kept and says which tax
year it comes from.

To add an earlier edition yourself — one the publisher still hosts, or a copy
restored from a backup — name the set, the document and the file or URL; it is
refused unless it is for an earlier year than the current copy:

```bash
make docs-refresh ARGS='--add-edition taxguide IRS_Pub_17_Your_Federal_Income_Tax.pdf https://www.irs.gov/pub/irs-prior/p17--2024.pdf'
```

### Full Disk Access: keep it with you, not with any AI

Full Disk Access lets a program read everything on your Mac: mail, messages,
browser data, other apps' files and their stored tokens. Grant it carefully:

- **Jarvis never needs it and will never ask for it.** Answering questions,
  indexing, and reading email attachments all work from the copies the mail
  refresh stages, without Full Disk Access.
- **Only the mail refresh needs it**, to copy messages out of `~/Library/Mail`.
  Grant Full Disk Access to the one terminal app you type in yourself (for
  example Terminal), and run `make docs-refresh ARGS="--type mail"` there
  yourself.
- **Switch it off again when the refresh is done.** The permission belongs to
  the terminal app and stays on until you remove it, so every later command in
  that terminal could read your whole disk. In System Settings → Privacy &
  Security → Full Disk Access, turn the terminal's switch off once the refresh
  finishes, and back on only for the next refresh. (Quit and reopen the terminal
  after either change; macOS applies it to newly started sessions.)
- **Never grant Full Disk Access to an AI tool**: not to Jarvis, an AI coding
  assistant, a code editor whose built-in terminal an AI agent drives, or any
  agent that runs commands for you. If an AI needs a command that requires Full
  Disk Access, have it show you the command, read it, and run it yourself.
- Review the list now and then in System Settings → Privacy & Security → Full
  Disk Access, and switch off anything you do not recognise or no longer need.

### Local mail refresh and benchmarking

Sets with `type: "mail"` use the same `make docs-refresh` command to copy local
Apple Mail `.emlx` files into the configured corpus (`ARGS="--type mail"` limits a
run to them). Refresh does not build the index. Only the copy operation needs
access to the live Mail directory; it does not open Mail's database or write back
to Mail.

Two filters narrow what is staged. `exclude_folders` on the set skips mailboxes by
name (matched on whole path segments, so `Trash` never matches `Trashed Drafts`),
and `JARVIS_MAIL_ACCOUNTS` limits staging to named accounts. Both drop a message
only when *every* copy of it is out of scope, so mail filed in both an excluded and
an included location is kept. Leaving `JARVIS_MAIL_ACCOUNTS` unset indexes every
account. Narrowing either filter prunes the now-out-of-scope staged copies on the
next refresh; the originals in Mail are never touched.

Apple Mail stores most attachment files outside the message, so refresh also
mirrors each staged message's attachment files into a sibling
`<corpus_dir>_attachments/` directory, as APFS clones where possible, so the mirror
takes almost no extra disk. The staged message's MIME headers act as the pointer.
Readable document attachments (PDF, Word, Excel, PowerPoint, HTML, RTF, text, CSV)
are indexed as part of their email, so a question can find an answer that only an
attachment holds, and the answer cites the email. A small inventory beside the
mail index records each email's attachments, so only new or changed emails are
re-checked. When an answer is built from mail, the attachments of the top few
evidence emails are also read for their most relevant passage (this covers images,
which are not indexed); a passage joins the evidence only if it passes the same
relevance check as every retrieved chunk and is not already there. Reading
attachments needs no Full Disk Access. Attachments Mail never downloaded to this
Mac cannot be read.

Run refresh before indexing, not concurrently. The first build of a mail domain
index runs only on a launch with `JARVIS_BUILD_MAIL_INDEX=1` (it takes hours and
resumes from its checkpoint if interrupted); after that, every startup reloads the
index and picks up refreshed messages. Keep the machine awake for a long build (for
example `caffeinate -i -s` on macOS); a sleeping Mac pauses it. Unchanged messages reuse
caches; incomplete refreshes and indexing failures must be resolved before using
the affected mail index. Legacy refresh state can require a one-time copy-and-hash
verification, and older interrupted builds without checkpoints cannot reuse their
uncheckpointed embeddings.

Checkpointed mail indexing requires `JARVIS_CONTEXT_MODE=chunk` and a persistent
`milvus` or `local` backend. Keep `owned_index.sqlite3` beside the domain index to
resume interrupted work. This private checkpoint contains message text and
embeddings; allow disk space for it and for old and replacement vectors during
updates. Milvus capacity is governed by available resources and server configuration,
not an application vector-count quota.

Run the service-free email checks with `make mail-test`, also included in `make test`.
They live in `tests/test_email.py` and use synthetic data. For live storage validation,
start local Milvus on `127.0.0.1:19530` and run the following through `uv`. It creates
and removes a uniquely named disposable collection, never the production collections:

```bash
uv run --offline python -c 'import runpy; runpy.run_path("tests/test_email.py")["verify_live_milvus"]()'
```

The standalone benchmark reads a bounded sample from the completed local copy
and its extraction cache, retaining the current chunking, metadata, model, and
float32 precision. It does not refresh mail, load the answer runtime, or write to
Milvus. Model files must already be cached:

```bash
uv run --offline python scripts/bench_mail_embedding.py --sample 128 --repeat 2 --candidate-batch-sizes 8
```

Output contains aggregate timings, vector comparisons, and memory measurements,
not message text or identifiers. Projections cover embedding only, not a complete
build. Near-identical vectors are not proof of unchanged answer accuracy; batch
experiments do not change production defaults. A full build of a mailbox of about
330,000 chunks has completed on Apple Silicon, embedding at roughly 10 chunks per
second (about 9 hours of embedding), so the two-hour first-build target has not been
met. Spot checks of mail answers (including answers read from attachments) were
correct; there is no systematic mail answer-quality evaluation yet. MIME/thread
context handling and mail-only/no-egress answer routing remain unresolved; separate
vector collections alone do not enforce those boundaries. Do not treat the benchmark
or storage tests as full-feature readiness approval.
