# Infrared-GPT

A fully **private, on-device** RAG (Retrieval-Augmented Generation) chatbot for infrared and thermography professionals. Ask questions about thermal cameras, calibration, detectors, LWIR/MWIR physics, and more — all answers are grounded in your own document library and generated locally with no external API calls.

---

## Why Infrared-GPT?

Infrared and thermography knowledge is highly specialized and scattered across datasheets, standards, and academic papers. Generic LLMs hallucinate on domain-specific details (NETD, NUC, emissivity corrections, MRTD curves). Infrared-GPT solves this by:

- **Grounding every answer in your documents** via semantic search (RAG)
- **Running 100% locally** — no data leaves your machine, making it safe for proprietary or export-controlled material
- **Refusing off-topic questions** via a keyword/tag guardrail, so answers stay within the IR domain

---

## Architecture

```
data/                  ← your PDFs, text files, datasheets
  ├── physics/
  ├── calibration/
  ├── detectors/
  └── ...

ingest.py              ← one-time indexer: chunks → embeds → stores in ChromaDB
.chroma/               ← persisted vector index (auto-created, not committed)

rag.py                 ← retrieval + context-budget fitting + LLM call
local_llm.py           ← Qwen2.5-3B-Instruct GGUF via llama-cpp-python
guard.py               ← topic guardrail (fuzzy keyword + metadata tag check)
config.py              ← central config (model, chunk size, top-k, system prompt)
app.py                 ← Streamlit UI
```

**Embedding model:** `BAAI/bge-large-en` (SentenceTransformers)  
**LLM:** `Qwen2.5-3B-Instruct` Q4_K_M GGUF (runs on CPU or GPU)  
**Vector store:** ChromaDB (local, persistent)

---

## Setup

### 1. Clone the repo

```bash
git clone https://github.com/s27ath/infrared-gpt.git
cd infrared-gpt
```

### 2. Create a virtual environment and install dependencies

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

> **Note:** `llama-cpp-python` may need a build step if no pre-built wheel is available for your platform. See [llama-cpp-python docs](https://github.com/abetlen/llama-cpp-python) for GPU-enabled builds.

### 3. Download the LLM

Download `qwen2.5-3b-instruct-q4_k_m.gguf` from Hugging Face and place it in `models/`:

```bash
mkdir models
# Download from: https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF
```

### 4. Add your documents

Place PDFs, `.txt`, or `.md` files under `data/`. Use subfolders as topic tags:

```
data/
  physics/emissivity_tutorial.pdf
  calibration/nuc_procedure.pdf
  detectors/microbolometer_datasheet.pdf
```

Subfolder names become searchable tags (e.g. `physics`, `calibration`, `detectors`).

### 5. Ingest documents

```bash
python ingest.py
```

This chunks your documents, embeds them with `BAAI/bge-large-en`, and stores them in `.chroma/`. Re-run whenever you add new files.

### 6. Launch the app

```bash
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

---

## Usage

1. Type an infrared/thermography question in the text box
2. Toggle **Fast mode** for shorter answers (192 tokens) or turn it off for detailed responses (512 tokens)
3. Click **Ask** — the answer appears with cited source filenames

Questions outside the IR domain are rejected with a warning.

---

## Configuration

Edit `config.py` to tune behavior:

| Parameter | Default | Description |
|---|---|---|
| `EMBEDDING_MODEL` | `BAAI/bge-large-en` | SentenceTransformers model for embeddings |
| `CHUNK_SIZE` | 500 words | Words per chunk (re-ingest after changing) |
| `CHUNK_OVERLAP` | 100 words | Overlap between consecutive chunks |
| `TOP_K` | 3 | Number of chunks retrieved per query |
| `N_CTX` | 4096 | LLM context window (tokens) |
| `MAX_NEW_TOKENS` | 512 | Default max generation length |
| `SIM_THRESHOLD` | 0.32 | Similarity threshold for retrieval |

---

## Requirements

- Python 3.10+
- ~4 GB disk space for the model
- 8 GB RAM minimum (16 GB recommended)
- GPU optional but speeds up inference significantly

---

## License

MIT
