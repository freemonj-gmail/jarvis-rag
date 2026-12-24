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
- **Exact math.** Self-contained calculations, and calculations on figures found in
  your documents, are computed deterministically; the model never does the arithmetic.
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
| [Installation](docs/installation.md) | System requirements, Ollama and the language model, the embedding and voice models, the vector database (Milvus), native tools, verifying the install |
| [Using Jarvis](docs/usage.md) | Asking questions at the prompt (long or pasted text, a file as the question, cancelling and quitting), asking about one file, clarifying questions, the References list, spoken answers and the voices |
| [How Jarvis works](docs/architecture.md) | Reading documents and OCR, hybrid keyword and vector search, how answers are drafted, reviewed and checked against the evidence, follow-up questions, questions outside your documents, how answers are printed and read aloud, the math lane |
| [Configuration](docs/configuration.md) | Every environment variable (setting), grouped by purpose: storage, retrieval, OCR, voice, external data, performance, debugging |
| [External data (MCP)](docs/mcp.md) | Live sources such as current U.S. tax law and federal regulations: how they are chosen, sign-in, protection against untrusted content, what leaves your machine |
| [Domain corpora and docsync](docs/domains-and-sync.md) | Subject corpora such as federal benefits handbooks and your email, refreshing web and mail sources, Full Disk Access |
| [Choosing the language model](docs/model-selection.md) | Why Jarvis uses its current answer model, how candidate models are tested against it, each round's results, and which models are queued for testing |
| [Tests and evaluation](docs/testing.md) | The fast test suite, evaluation harnesses, the regression gate that checks changes before release |
| [Source layout](docs/layout.md) | What lives where in the repository: which folder and file holds each part |
