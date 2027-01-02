# Installation

[← Back to the README](../README.md)

How to install everything Jarvis needs and run it.

## Installation

Jarvis runs **100% locally**. Beyond the Python packages, it relies on a local
LLM runtime (Ollama), an embedding model, a vector backend, and a handful of
native command-line tools that some document extractors shell out to. This
section lists **everything** needed for a full-featured install; each piece notes
whether it is required or only needed for a specific feature.

### 1. System requirements

- **Operating system** — macOS, Linux, or Windows.
  - On **macOS** the default document-OCR engine is on-device **Apple Vision**
    (installed automatically via the `ocrmac` / `pyobjc` dependency, which is
    resolved only on macOS). No manual OCR setup is needed.
  - Off macOS, OCR falls back to **Tesseract + EasyOCR** (see the native tools
    below).
- **Python >= 3.13** (tested on 3.13 and 3.14). The repo pins **3.14.11** in
  `.python-version`; `uv sync` installs a uv-managed 3.14.11 if needed
  (`uv python install 3.14.11`).
- **[uv](https://docs.astral.sh/uv/)** for dependency management and running the app.
- **Disk / memory** — the models are large (the default LLM is a 26B
  Mixture-of-Experts model, ~18 GB, and the `bge-m3` embedding model is ~2 GB).
  Plan for several GB of free disk and enough RAM/VRAM to run a model of that
  size. Apple Silicon or a discrete GPU is recommended for acceptable latency. On
  Apple Silicon, embedding runs on the GPU in a bounded set of batch shapes, so
  GPU memory stays flat even when indexing a large new folder.

### 2. Local LLM runtime (Ollama) + models

Jarvis synthesizes answers with a local model served by
**[Ollama](https://ollama.com/)**. Install Ollama, then pull the model Jarvis
uses by default:

```bash
# Install Ollama (macOS): brew install --cask ollama   (or download from ollama.com)
ollama serve                      # start the Ollama server (default: 127.0.0.1:11434)
ollama pull gemma4:26b-mlx        # default synthesis model Jarvis loads
```

- The default synthesis model tag is **`gemma4:26b-mlx`** — the Gemma 4 26B
  Mixture-of-Experts build (set in `jarvisrag/answer/bootstrap.py`, overridable
  with env `JARVIS_LLM_MODEL`). It matched the dense `gemma4:31b-mlx` on the answer
  harness at ~4x faster median latency, so it is the default; set
  `JARVIS_LLM_MODEL=gemma4:31b-mlx` to use the dense build instead. The tag must be
  available in your local Ollama. On non–Apple-Silicon hardware, pull an equivalent
  Gemma tag your machine can run and set `JARVIS_LLM_MODEL` to it.

### 3. Embedding + speech models (auto-downloaded)

These download automatically on first run (an internet connection is needed
once; they are then cached locally):

- **Embedding model** — `BAAI/bge-m3` (from Hugging Face). Set `HF_TOKEN` only if
  you need authenticated downloads.
- **Text-to-speech** — the Kokoro TTS model. TTS is on by default; set
  `JARVIS_ENABLE_TTS=0` to skip it entirely (no audio, no TTS model download).
- **Optional cloned voice (Chatterbox)** — set `JARVIS_TTS_ENGINE=chatterbox` to
  read answers in a voice cloned from a reference clip instead of Kokoro.
  Chatterbox pins dependencies that cannot co-resolve with Jarvis's, so it runs
  **out-of-process**: point `JARVIS_CHATTERBOX_DIR` at a separate Chatterbox
  checkout (with its own virtualenv) and `JARVIS_CHATTERBOX_REF_WAV` at the
  reference clip. The worker loads Chatterbox's original English model
  (`ChatterboxTTS`, fetched from Hugging Face on first use and then cached), so the
  cloned voice speaks English; Chatterbox's multilingual models are not used. If it
  is unconfigured or unavailable, Jarvis falls back to Kokoro, so the default
  install needs nothing extra.

### 4. Vector backend

The default backend is **[Milvus](https://milvus.io/)**. The easiest way to run
it locally is Docker:

```bash
# Milvus standalone (listens on 127.0.0.1:19530 by default)
# See https://milvus.io/docs/install_standalone-docker.md
docker compose up -d
```

Connection is configured via `MILVUS_HOST` / `MILVUS_PORT` / `MILVUS_COLLECTION`.

If you do **not** want to run Milvus, select an in-process backend instead — no
server required:

```bash
export JARVIS_VECTOR_BACKEND=local    # persistent local vector store
# or
export JARVIS_VECTOR_BACKEND=memory   # ephemeral, rebuilt each run
```

### 5. Native command-line tools

Several document extractors call out to native binaries. Install the ones for the
file types and features you need. On macOS use `brew`; on Debian/Ubuntu use
`apt`.

| Tool | Powers | Required? | macOS (`brew`) | Debian/Ubuntu (`apt`) |
| --- | --- | --- | --- | --- |
| **Tesseract** | `pytesseract` OCR (cross-platform OCR fallback; primary OCR off macOS) | Needed for OCR off macOS | `brew install tesseract` | `apt install tesseract-ocr` |
| **Java (JRE 8+)** | `tabula-py` — extracts tables from PDFs | Needed for PDF table extraction | `brew install openjdk` | `apt install default-jre` |
| **libmagic** | `unstructured` — file-type detection | Recommended for robust extraction | `brew install libmagic` | `apt install libmagic1` |
| **Pandoc** | `pypandoc` — legacy document/RTF conversion | Needed for some `.rtf` / legacy docs | `brew install pandoc` | `apt install pandoc` |
| **espeak-ng** | Kokoro TTS phoneme fallback | Optional (only if TTS phonemization needs it) | `brew install espeak-ng` | `apt install espeak-ng` |

> The macOS Apple Vision OCR path does not need Tesseract; it is the
> cross-platform fallback. Install it if you run off macOS or set
> `JARVIS_ENABLE_APPLE_OCR=0`. Poppler is not needed: PDF pages are rendered for
> OCR with PyMuPDF, which is installed with the Python dependencies.

### 6. Install the Python dependencies

From the project root:

```bash
uv sync
```

This creates a virtual environment and installs every Python dependency pinned in
`uv.lock` (LlamaIndex, Milvus client, Docling, EasyOCR/pytesseract, PyMuPDF,
pdfplumber, tabula-py, python-pptx, transformers, Kokoro TTS, etc.). On
macOS it also installs `ocrmac` (Apple Vision); that dependency is skipped on
other platforms automatically.

### 7. Verify the install

Run the fast, model-free test suite (no Ollama/Milvus/model downloads required):

```bash
make test
```

If that passes, your Python environment is set up correctly. To exercise the full
runtime (models + vector backend), make sure Ollama (and Milvus, if using it) are
running, then use the **Run** command below.

### 8. Check for new releases (optional)

`scripts/release_watch.py` lists, for every part of Jarvis, the version installed, the
newest release and where to read what changed: Python packages, the native tools above,
Python, uv, Ollama, Milvus (give your Milvus Docker compose file), the models named in the
code, and open Dependabot security alerts. It only reports; it never upgrades anything.

```bash
uv run python scripts/release_watch.py --since 2026-12-01 --milvus-compose /path/to/docker-compose.yml
```

Releases published after `--since` are marked NEW. Upgrade a part only when its release
notes suggest a gain for Jarvis and the test suites confirm it.

## Run

```bash
# Point Jarvis at a folder of documents (PDF, DOCX, XLSX, PPTX, images, etc.)
uv run python Jarvis.py /path/to/your/documents
```
