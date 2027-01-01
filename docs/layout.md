# Source layout

[← Back to the README](../README.md)

What lives where in the repository.

## Layout

```
Jarvis.py              # Application entry point (thin CLI)
jarvis_helpers.py      # Facade re-exporting the public API surface
document_sources.json  # Remote-document + domain-corpus recipe (docsync + routing)
jarvisrag/             # Umbrella package (organized by function)
  config/              # Settings + env-var configuration
  common/              # Code shared across packages
    numbers.py         #   one reading of numbers in text (thousands commas, decimals) for every consumer
  iotools/             # File I/O helpers (named to avoid shadowing stdlib io)
  text/                # Text processing + query parsing
  extraction/          # Extractors + indexing
    extractors.py      #   extension -> reader map + cached directory loader
    office.py          #   ZIP, Excel, PowerPoint, Docling/Unstructured, MHTML readers
    pdf.py             #   PDF text, tables, and OCR fallback for scanned pages
    images.py          #   image OCR engines + optional vision-language model
    mail.py            #   Apple Mail (.emlx) messages + staged attachments
    cache.py           #   per-file extraction cache (versions, signatures, format)
    pagepipe.py        #   confidence-routed page extraction pipeline
    apple_ocr.py       #   Apple Vision OCR engine (macOS, default document OCR)
    persistence.py     #   persistent index lifecycle (delta sync, stale-chunk cleanup)
  vectorstore/         # Milvus vector store
  retrieval/           # Hybrid retrieval + fusion
  answer/              # Answer synthesis + runtime bootstrap
    pipeline.py        #   handle_query: the question-to-answer pipeline, as named steps
    turn.py            #   Turn: one question's state as it moves through those steps
    synthesis.py       #   answer drafting, review-and-refine loop, authoring
    prompts.py         #   evidence-first prompts (answer, review, distill) sharing one cached opening
    verdicts.py        #   model verdicts: non-answer, completeness, on-topic evidence, follow-up
    grounding.py       #   stated-figure check and the evidence reviewer
    fallbacks.py       #   extractive, distilled, and general-knowledge fallback answers
    clarify.py         #   clarifying questions when one detail is missing
    domains.py         #   domain corpora: selection, evidence, attachments, cascade
    evidence.py        #   combining and budgeting evidence across sources
    previews.py        #   topic, source, and corpus preview answers
    display.py         #   answer body and References block for printing
    generation.py      #   output token budgets and the runaway cap
    runtime.py         #   QueryRuntime + Domain: the session's shared runtime objects
    bootstrap.py       #   builds the runtime at startup (models, indexes, voice)
    math/              #   deterministic calculation lane (arithmetic, %, stats, probability)
  speech/              # TTS / speech
    speaker.py         #   Speaker interface every engine presents + SilentSpeaker
    kokoro.py          #   Kokoro engine (KokoroSpeaker)
    chatterbox.py      #   Chatterbox engine client (ChatterboxSpeaker)
    wording.py         #   wording rules (numerals, units, dates, addresses) + engine-independent spoken semantics
    context.py         #   context-aware token readings (one model call)
    citations.py       #   citation patterns and their removal before speaking
    spoken.py          #   the text to speak for an answer
    playback.py        #   platform audio player
  mcp/                 # MCP connector layer (OAuth, built-in tools, keyless stdio, PII guard)
    connector.py       #   fetches MCP evidence for a question; `make mcp-login` entry point
    registry.py        #   connector definitions and routing rules
    transport.py       #   HTTP, built-in and stdio transports
    builtin.py         #   connector tools in Jarvis's own code (eCFR search via ecfr.gov's API)
    oauth.py           #   OAuth sign-in (DCR + PKCE) and secret resolution
    guard.py           #   outbound PII guard + external-content sanitizing
    registry.json      #   MCP connector registry (pure data)
  docsync/             # Remote-document refresh (SHA-256 + conditional GET)
    sources.py         #   source recipe, fetch state, change-detected downloads
    mail.py            #   Apple Mail staging: account/mailbox scope, attachment mirror
  evaluation/          # Privacy-safe retrieval, answer-quality, speech-wording and voice harnesses, regression gate
scripts/               # Evaluation CLIs (evaluate_retrieval.py, evaluate_answers.py, evaluate_speech.py, evaluate_voice.py),
                       # benchmarks, the monthly release watch (release_watch.py), and the out-of-process
                       # Chatterbox TTS worker
tests/                 # Unit + smoke + Milvus tests
jarvis_storage/        # Generated data, outside the code package (gitignored): persistent index,
                       # extraction cache, synced corpora, evaluation files, MCP tokens
```
