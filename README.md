# LangChain RAG Crash Course Project

A step-by-step **Retrieval-Augmented Generation (RAG)** application built with **LangChain**. The project starts from core concepts (documents, loaders, chunking, embeddings) and ends with a modular pipeline you can run from `app.py`.

## What this project does

RAG improves LLM answers by grounding them in your own documents:

1. **Ingest** documents (PDF, TXT, CSV, etc.)
2. **Split** them into chunks
3. **Embed** chunks into vectors
4. **Store** vectors in a local vector database (FAISS)
5. **Retrieve** the most relevant chunks for a user question
6. **Generate** an answer using an LLM (Groq) with the retrieved context

This reduces hallucinations and makes answers traceable to source documents.

---

## Project structure

```text
langchain-rag-app/
├── app.py                      # Main entry point (end-to-end demo / CLI)
├── requirements.txt            # Python dependencies
├── .env.example                # Environment variable template
├── README.md
├── data/
│   └── sample.txt              # Sample document for quick testing
├── notebooks/
│   └── 01_rag_basics.ipynb     # Concept walkthrough notebook
├── vector_store/               # Saved FAISS index (created after ingestion)
└── src/
    ├── __init__.py
    ├── config.py               # Central configuration
    ├── data_loader.py          # Document loading/parsing (PDF/TXT/CSV/directory)
    ├── embedding.py            # Chunking + embedding model setup
    ├── vector_store.py         # FAISS vector store build/save/load
    ├── retriever.py            # Similarity search / retrieval helpers
    └── pipeline.py             # RAG pipelines (basic, enhanced, search-and-summarize)
```

---

## Prerequisites

- Python 3.10+ recommended (Python 3.13/3.12 is the smoothest for FAISS wheels)
- (Optional) A Groq API key if you want cloud LLM generation instead of local Ollama: https://console.groq.com/

> Note: Ingestion (loading, chunking, embeddings, vector store) works without any LLM.  
> By default, answer generation uses a local Ollama model (`qwen3:4b`). You can switch to Groq by setting `LLM_PROVIDER=groq` and `GROQ_API_KEY`.

---

## Step-by-step setup

### Step 1: Create and activate a virtual environment

**Windows (PowerShell):**
```powershell
cd langchain-rag-app
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS/Linux:**
```bash
cd langchain-rag-app
python -m venv .venv
source .venv/bin/activate
```

### Step 2: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 3: Configure environment variables

Copy `.env.example` to `.env`:

```powershell
copy .env.example .env
```

Default local setup (Ollama + Qwen):

```env
LLM_PROVIDER=ollama
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=qwen3:4b
```

Optional Groq setup:

```env
LLM_PROVIDER=groq
GROQ_API_KEY=your_groq_api_key_here
GROQ_MODEL=llama-3.1-8b-instant
```

### Step 4: Add documents

Put your files in the `data/` folder. Supported examples in this project:
- `.pdf` (via `PyPDFLoader`)
- `.txt` / `.md` (via `TextLoader`)
- `.csv` (via `CSVLoader`)
- `.xlsx` / `.xls` (Excel via pandas/openpyxl)
- `.json`
- Web pages via `data/urls.txt` (one URL per line)

Sample mixed data is included (`sample_web.pdf`, CSVs, Excel, TXT/MD) so you can run immediately.

---

## Step-by-step: how the RAG system works

### 1) Data ingestion (load documents)

`src/data_loader.py` loads files into LangChain `Document` objects.

Each `Document` has:
- `page_content`: the actual text
- `metadata`: source info (file path, page number, row, etc.)

This metadata is important for traceability (you can show where an answer came from).

### 2) Chunking (split documents)

`src/embedding.py` uses `RecursiveCharacterTextSplitter` to split large documents into smaller chunks.

Why chunk?
- LLMs have context limits
- Smaller chunks improve retrieval precision
- Embeddings work better on focused text segments

Default settings (configurable in `src/config.py`):
- `chunk_size = 1000`
- `chunk_overlap = 200`

### 3) Embeddings (text -> vectors)

The project uses Sentence Transformers embeddings:
- model: `all-MiniLM-L6-v2`

The embedding model converts each chunk into a numeric vector that captures semantic meaning.

### 4) Vector store persistence (FAISS)

`src/vector_store.py` stores embeddings + documents in a FAISS index and saves it locally to:

```text
vector_store/faiss_index/
```

This means you can ingest once and query many times without recomputing embeddings.

### 5) Retrieval (query -> relevant chunks)

When a user asks a question:
- the question is embedded using the same embedding model
- FAISS performs similarity search
- top-k relevant chunks are returned (optionally with scores)

### 6) Augmentation + generation (RAG answer)

`src/pipeline.py` builds a prompt containing:
- the user question
- retrieved context chunks

Then it sends the prompt to the configured LLM to generate a grounded answer. By default this project uses a local Ollama model (`qwen3:4b`); you can also switch to Groq.

The project includes three workflows:
- **Basic RAG**: retrieve context + answer
- **Enhanced RAG**: retrieve with confidence/similarity scores + answer
- **Search-and-summarize**: retrieve context and produce a structured summary-style response

---

## Running the project

### Option A: Run the full end-to-end demo (recommended)

```bash
python app.py
```

What it does:
- loads documents from `data/`
- chunks and embeds them
- builds and saves a FAISS vector store
- runs a similarity search
- runs RAG pipelines (basic/enhanced/search-and-summarize)

### Option B: Rebuild the vector store only

```bash
python app.py --ingest
```

### Option C: Ask a question (uses saved vector store)

```bash
python app.py --ask "What is this document about?"
```

### Option D: Interactive Q&A mode

```bash
python app.py --chat
```

### Option E: Run a quick search without LLM generation

```bash
python app.py --search "retrieval augmented generation"
```

---

## Example questions to try

- "What is RAG and why is it useful?"
- "How are documents processed in this project?"
- "Which embedding model is used?"
- "Where is the vector store saved?"

---

## Module overview (detailed)

### `src/config.py`
Central place for settings:
- data paths
- vector store path
- embedding model name
- chunk size/overlap
- retriever `k`
- Groq model name

### `src/data_loader.py`
Responsible for ingestion:
- loads a single file by type
- loads all supported files from a directory
- attaches/normalizes useful metadata
- prints a preview of loaded documents

### `src/embedding.py`
Responsible for preprocessing for retrieval:
- splits documents into chunks
- creates the embedding model

### `src/vector_store.py`
Responsible for vector DB lifecycle:
- build FAISS index from chunks
- persist locally
- load persisted index

### `src/retriever.py`
Responsible for query-time retrieval:
- simple similarity search
- search with scores (confidence proxy)
- formatting retrieved results for display/prompts

### `src/pipeline.py`
Responsible for end-to-end RAG generation:
- formats retrieved docs into context
- builds prompts
- calls the configured LLM via LangChain (Ollama local by default, Groq optional)
- returns answer + sources/confidence details

### `app.py`
CLI entry point that wires everything together.

---

## Common issues & fixes

### LLM generation fails
- **Ollama mode (default):** make sure Ollama is running and the model is pulled (e.g. `ollama pull qwen3:4b`).
- **Groq mode:** make sure `.env` contains a valid `GROQ_API_KEY` and `LLM_PROVIDER=groq`.

### PDF loading issues
- Ensure the PDF is text-based (not scanned image-only)
- For scanned PDFs, you would need OCR (not included in this basic project)

### First run is slow
- The first run downloads the Sentence Transformer model (`all-MiniLM-L6-v2`)
- Later runs are faster

### FAISS load error
- Rebuild the index:
  ```bash
  python app.py --ingest
  ```

### `faiss-cpu` won't install (e.g., Python 3.15)
- The project falls back to a built-in persistent `InMemoryVectorStore` when FAISS is unavailable.
- Use the venv Python and install dependencies with:
  ```powershell
  .\.venv\Scripts\python.exe -m pip install -r requirements.txt
  ```
- For the full FAISS backend, use Python 3.12/3.13 and recreate the venv.

---

## Next improvements (good practice extensions)

- Add a web UI (Streamlit/FastAPI)
- Add citations with page-level highlighting
- Add Chroma as an alternative vector store
- Add reranking (cross-encoder) for better retrieval quality
- Add evaluation (RAGAS / custom QA eval set)
- Add support for DOCX/HTML/Markdown loaders
- Add caching and incremental ingestion

---

## Quick mental model

> **RAG = Retrieval + Prompt Augmentation + LLM Generation**

The LLM is not answering from memory alone; it answers using the documents you retrieved for the current question.

## Fast/verified architecture (experimental)

- **LangChain (Python)** orchestrates the RAG workflow.
- **Rust (`native/rust_fastchunk`)** is provided for performance-critical chunking (FFI/subprocess bridge). Build it when Rust is installed:
  ```bash
  cd native/rust_fastchunk
  cargo build --release
  ```
  Then set `CHUNKING_MODE=fast` in `.env`.
- **Rattle (`native/rattle/chunk_bounds.rt`)** is included as a mathematically verified module example for chunk-bound invariants (Rattle toolchain required).
- If native tools are not present, the app falls back to fast Python processing automatically.
