# Configuration

[← Back to the README](../README.md)

Every environment variable, grouped by purpose.

## Environment variables

Grouped by purpose. Every default is sensible — you rarely need to set any of
these. The **Performance tuning** knobs exist for adapting to your hardware,
memory, latency, and corpus; the **Diagnostic** and **Debug** groups are for
development, not day-to-day use.

### Backend & storage

| Variable | Default | Purpose |
| --- | --- | --- |
| `JARVIS_VECTOR_BACKEND` | `milvus` | The single, extensible vector-store selector: `milvus`, `local`, or `memory` |
| `JARVIS_REQUIRE_MILVUS` | `1` | When the backend is `milvus`, require it — error if unreachable rather than silently using a local store. Set `0` to allow local fallback |
| `JARVIS_PERSIST_DIR` | `jarvis_storage/` (repository root) | Location of local index metadata + extraction cache; point at an ignored directory to isolate evaluations |
| `JARVIS_REBUILD_INDEX` | `0` | Force a full re-embed of the corpus |
| `JARVIS_SYNC_EXISTING_INDEX` | `0` | Reconcile the persistent index against the current corpus on load |
| `JARVIS_DISABLE_EXTRACTION_CACHE` | `0` | Bypass the per-file extraction cache (always re-extract) |
| `JARVIS_DOCUMENT_SOURCES` | `document_sources.json` | Path to the docsync / domain-corpus recipe |
| `JARVIS_BUILD_MAIL_INDEX` | `0` | Set `1` for the launch that builds a mail domain index for the first time (a long, resumable run); without it, startup skips an unbuilt mail index so launching stays fast. Built indexes reload on every startup |
| `JARVIS_MAIL_ACCOUNTS` | _(unset — all accounts)_ | Comma-separated Apple Mail account directory names to index; kept out of the committed recipe because the identifier is machine-specific |
| `MILVUS_HOST` / `MILVUS_PORT` / `MILVUS_COLLECTION` | `127.0.0.1` / `19530` / `jarvis_context` | Milvus connection + collection (used when the backend is `milvus`) |
| `HF_TOKEN` | _(unset)_ | Hugging Face token for authenticated embedding-model downloads |

### Retrieval & answering

| Variable | Default | Purpose |
| --- | --- | --- |
| `JARVIS_CONTEXT_MODE` | `chunk` | `chunk` or `source_window` context assembly |
| `JARVIS_RESPONSE_MODE` | `query` | `query` or `chat` synthesis mode |
| `JARVIS_ALLOW_GENERAL_KNOWLEDGE` | `1` | On a corpus miss, allow a general-knowledge fallback answer; `0` refuses instead |
| `JARVIS_ENABLE_IMAGE_CHAT_ENGINE` | `0` | Build the image chat engine when image documents are present |

### Document extraction & OCR

| Variable | Default | Purpose |
| --- | --- | --- |
| `JARVIS_ENABLE_APPLE_OCR` | `1` | macOS: use on-device Apple Vision OCR as the default document-OCR engine (verbatim, fast, local). Self-disables off macOS (falls back to pytesseract / easyocr). Set `0` to force the cross-platform path |
| `JARVIS_APPLE_OCR_LANGS` | `en-US` | Comma-separated language preferences for Apple Vision OCR |
| `JARVIS_APPLE_OCR_LEVEL` | `accurate` | Apple Vision recognition level: `accurate` or `fast` |
| `JARVIS_ENABLE_VLM` | `0` | Enable the vision-language model for optional image captioning |
| `JARVIS_VLM_MODEL` | `HuggingFaceTB/SmolVLM2-2.2B-Instruct` | VLM used for captioning when enabled |
| `JARVIS_VLM_CAPTION` | `0` | Also caption figure/photo regions and image-only pages |
| `JARVIS_ENABLE_SURYA` | `0` | Enable the (dormant) Surya layout + recognition stage; requires an optional dependency |
| `JARVIS_VOCAB_FILE` | _(built-in)_ | Path to a custom English vocabulary used by the OCR-garbage check |

### Text-to-speech

| Variable | Default | Purpose |
| --- | --- | --- |
| `JARVIS_ENABLE_TTS` | `1` | Text-to-speech on/off (set `0` in tests) |
| `JARVIS_TTS_VOICE` | _(built-in)_ | Voice name |
| `JARVIS_TTS_SPEED` | `1.0` | Speech-rate multiplier |
| `JARVIS_TTS_GOODBYE` | `0` | Speak a goodbye line on exit |
| `JARVIS_TTS_ENGINE` | `kokoro` | Speech engine: `kokoro` or `chatterbox` (opt-in cloned voice, out-of-process) |
| `JARVIS_CHATTERBOX_DIR` | _(unset)_ | Chatterbox checkout; its `.venv/bin/python` runs the synthesis worker |
| `JARVIS_CHATTERBOX_PYTHON` | _(from DIR)_ | Explicit Chatterbox venv interpreter (overrides `<DIR>/.venv/bin/python`) |
| `JARVIS_CHATTERBOX_REF_WAV` | _(unset)_ | Reference voice clip to clone |
| `JARVIS_CHATTERBOX_EXAGGERATION` | `0.3` | Chatterbox expressiveness |
| `JARVIS_CHATTERBOX_CFG_WEIGHT` | `0.5` | Chatterbox guidance weight |
| `JARVIS_CHATTERBOX_SILENCE_MS` | `125` | Breath inserted between synthesized chunks |

### External data (MCP)

| Variable | Default | Purpose |
| --- | --- | --- |
| `JARVIS_ENABLE_MCP` | `0` | Force-enable the MCP layer regardless of the registry. The packaged registry already sets `settings.enabled=true`, so the layer is **on by default**; each connector still only fires when a query matches it and has credentials. Leaving this `0` does **not** turn the layer off: to turn it off, set `settings.enabled` to `false` in the registry (or point `JARVIS_MCP_CONFIG` at a registry that does). See [External data via MCP connectors](mcp.md#external-data-via-mcp-connectors) |
| `JARVIS_MCP_CONFIG` | _(packaged registry)_ | Path to a custom MCP registry; empty uses `jarvisrag/mcp/registry.json` (pure data; add a source = add an entry) |
| `JARVIS_MCP_TIMEOUT` | `20` | Per-call timeout (seconds) for an MCP request |
| `JARVIS_MCP_TOKEN_CACHE` | `jarvis_storage/.mcp_tokens.json` | Where OAuth tokens are cached (written `0600`, holds tokens only, gitignored) |
| `JARVIS_MCP_PII_GUARD` | `redact` | Outbound PII guard: `redact` (sanitize + warn), `block` (skip if PII is present), or `off` |

### Performance tuning (per-hardware)

Numeric knobs tuned to sensible defaults on the evaluation set. Adjust for your
hardware, memory, latency, or corpus — you rarely need to.

| Variable | Default | Purpose |
| --- | --- | --- |
| `JARVIS_RETRIEVAL_TOP_K` | `32` | Candidates each retriever returns per query paraphrase, and the default for the BM25/fusion settings below. Tuned on the eval set: wider values added candidate noise that cost ranking quality and latency without improving recall |
| `JARVIS_BM25_TOP_K` | `= RETRIEVAL_TOP_K` | Sparse (BM25) candidates retrieved before fusion |
| `JARVIS_FUSION_TOP_K` | `= RETRIEVAL_TOP_K` | Results kept after Reciprocal Rank Fusion |
| `JARVIS_QUERY_TOP_K` | `48` | Dense candidates for the direct query engine |
| `JARVIS_MAX_EVIDENCE_LINES` | `30` | Max evidence lines assembled into the prompt |
| `JARVIS_HOME_CORPUS_MAX_CHUNKS` | `60` | Cap on home-folder chunks force-included as candidates |
| `JARVIS_DUPLICATE_EVIDENCE_THRESHOLD` | `0.9` | Word-overlap ratio at which two evidence passages count as duplicates (near-duplicate suppression is always on); lower suppresses more aggressively |
| `JARVIS_ANSWER_REVIEW_ATTEMPTS` | `3` | Max synthesis/review attempts |
| `JARVIS_ANSWER_TIME_BUDGET_SECONDS` | `300` | Wall-clock budget for starting another refinement attempt or slow fallback in one turn; the first attempt always runs |
| `JARVIS_SYNTHESIS_EVIDENCE_BUDGET` | `40` | Total evidence lines sent to the model across MCP, domain, and main-index sources (MCP and domain lines are never trimmed) |
| `JARVIS_MAIN_INDEX_RESERVE` | `6` | Main-index lines kept when a domain corpus answered the question |
| `JARVIS_QUERY_SNIPPET_CHARS` | `6000` | Char cap per query-focused evidence line on the ordinary retrieval path |
| `JARVIS_LLM_MODEL` | `gemma4:26b-mlx` | Ollama tag for the primary synthesis model |
| `JARVIS_NUM_CTX` | `131072` | Primary model context window (128K, ChatGPT-class). Bounded worst-case prompt is ~100k tokens so this never truncates, while halving KV-cache memory vs the model's 262144 max. Raise toward `262144` for more headroom; `0` keeps the model default |
| `JARVIS_LLM_KEEP_ALIVE` | `-1` | Ollama `keep_alive` for the primary model: `-1` keeps it (and Ollama's cached prompt prefix) loaded for the whole session and Jarvis unloads it on exit; use e.g. `30m` or `0` to free memory sooner on a shared machine |
| `JARVIS_CONTEXT_WINDOW_WORDS` | `2500` | Words per `source_window` context document |
| `JARVIS_ENUM_CHUNK_CHARS` | `8000` | Char cap per evidence line for enumeration queries |
| `JARVIS_SOURCE_HINT_CHUNK_CHARS` | `16000` | Char cap per evidence line for explicitly named files |
| `JARVIS_HOME_CHUNK_CHARS` | `8000` | Char cap per home-folder evidence line |
| `JARVIS_METADATA_EMBED_BUDGET_CHARS` | `1024` | Per-node embedded-metadata budget (largest keys excluded past this) |
| `JARVIS_INDEX_BATCH_SIZE` | `64` | Documents per embedding/insert batch |
| `JARVIS_EMBED_DEVICE` | _(auto: `mps`, else `cuda`, else `cpu`)_ | Torch device for the embedding model; set only to override the automatic choice |
| `JARVIS_OCR_MIN_CONF` | `0.65` | Region confidence at/above which OCR text is trusted as-is |
| `JARVIS_OCR_VOCAB_THRESHOLD` | `0.25` | Min fraction of recognized English words before text is treated as OCR garbage |
| `JARVIS_VLM_CONF` | `0.75` | Confidence assigned to VLM-recovered text |
| `JARVIS_PDF_MIN_CHARS_PER_PAGE` | `40` | Min native-text chars before a PDF page is treated as born-digital (else OCR) |
| `JARVIS_PDF_OCR_DPI` | `300` | Rasterization DPI when a PDF page is sent to OCR |
| `JARVIS_PDF_FILE_TIMEOUT_SECONDS` | `90` | Per-file PDF extraction timeout |

### Diagnostic switches

Kept for isolating issues during development — not user features.

| Variable | Default | Purpose |
| --- | --- | --- |
| `JARVIS_HYBRID` | `1` | `0` forces dense-only retrieval (to isolate a retrieval issue); auto-falls back to dense-only if BM25 is unavailable or the docstore is empty |
| `JARVIS_ENABLE_ANSWER_REVIEW` | `1` | `0` skips the answer review loop (faster, for quick tests) |

### Debug logging

| Variable | Default | Purpose |
| --- | --- | --- |
| `JARVIS_DEBUG` | `0` | Verbose Jarvis debug logging |
| `JARVIS_DEBUG_HTTP` | `0` | Show underlying HTTP client logs |
| `JARVIS_TTS_DEBUG` | `0` | Verbose TTS debug logging |
