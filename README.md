# Jarvis RAG

A local document Retrieval-Augmented Generation (RAG) assistant with multi-format
parsing, on-device OCR, a Milvus / local vector store, and optional text-to-speech.

**Quick start:** `ollama pull gemma4:26b-mlx && uv sync && uv run python Jarvis.py /path/to/your/documents` — see [Installation](docs/installation.md) for full prerequisites.

## Highlights

- **Runs locally.** The language model (Ollama), the embedding model, OCR,
  the vector store and the voice all run on your machine, and your documents never
  leave it. Jarvis never needs or asks for Full Disk Access, and you should
  [never grant it to any AI tool](docs/domains-and-sync.md#full-disk-access-keep-it-with-you-not-with-any-ai).
- **Reads almost any document.** PDF, Word, Excel, PowerPoint, images and Apple Mail,
  with a confidence-routed OCR pipeline (Apple Vision on macOS) for scanned pages.
- **Hybrid search.** Keyword (BM25) and vector search run on every question and are
  merged with Reciprocal Rank Fusion, so exact names, dates, amounts and IDs are found
  as reliably as meaning.
- **Grounded answers.** Answers are drafted from the retrieved evidence, reviewed
  against it, and cite their sources; follow-up questions are understood by meaning.
- **Exact math.** Self-contained calculations are answered deterministically, without
  a model.
- **Optional live data.** Model Context Protocol (MCP) connectors add current facts
  (e.g. U.S. tax law) as top-precedence evidence. Only the question text is sent to
  such a source, behind an outbound PII guard.
- **Subject corpora and fresh sources.** Routed domain sub-indexes and a docsync step
  that keeps web and mail sources up to date.
- **Spoken answers.** Kokoro text-to-speech, or a cloned voice with Chatterbox.
- **Measured, not guessed.** Evaluation harnesses and a regression gate check accuracy,
  hallucinated figures, speed, memory and speech before changes ship.

## Run

```bash
# Point Jarvis at a folder of documents (PDF, DOCX, XLSX, PPTX, images, etc.)
uv run python Jarvis.py /path/to/your/documents
```

## Documentation

| Guide | What it covers |
|---|---|
| [Installation](docs/installation.md) | System requirements, Ollama and models, the vector backend, native tools, verifying the install |
| [How Jarvis works](docs/architecture.md) | Document extraction & OCR, hybrid retrieval, conversation & output, the math lane |
| [Configuration](docs/configuration.md) | Every environment variable, grouped by purpose |
| [External data (MCP)](docs/mcp.md) | MCP connectors, transports, OAuth sign-in, what leaves your machine |
| [Domain corpora and docsync](docs/domains-and-sync.md) | Routed subject corpora, refreshing remote sources, local mail refresh |
| [Tests and evaluation](docs/testing.md) | The fast test suite, evaluation harnesses, the regression gate |
| [Source layout](docs/layout.md) | What lives where in the repository |
