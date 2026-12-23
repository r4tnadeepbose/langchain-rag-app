# RAG LangChain Project

I just learned this thing and I understood what it is and how it works.

## 1. What is this?
This is a simple **Retrieval-Augmented Generation (RAG)** project built with LangChain.

## 2. Answer
RAG means: take my documents, split them into chunks, convert them into embeddings, store them in a vector store, retrieve the most relevant chunks for a question, and then use an LLM to give a grounded answer.

In this project, I can put files like PDF, TXT, CSV, Excel, Markdown, JSON, and even web URLs, then ask questions from that data and get answers based on the stored context.

## 3. Why am I learning this?
I am learning this because I want to build practical AI projects and also connect this kind of RAG pipeline with cybersecurity stuff later (for example, asking questions from logs, reports, notes, or security documents).

## 4. From where did I learn?
I learned this from:

- **Complete RAG Crash Course With Langchain In 2 Hours** — Krish Naik
- GitHub reference: https://github.com/krishnaik06/RAG-Tutorials
- Course covered: data ingestion, parsing, embeddings, vector DB, retrieval, and RAG pipeline building with LangChain.

## 5. Project structure (necessary stuff)

```text
langchain-rag-app/
├── app.py                      # Main app (ingest / ask / search / chat)
├── requirements.txt            # Dependencies
├── .env.example                # Env template
├── data/                       # Put your documents here
│   ├── sample.txt
│   ├── sample_notes.md
│   ├── sample_products.xlsx
│   ├── sample_states.csv
│   ├── sample_tips.csv
│   ├── sample_web.pdf
│   └── urls.txt
├── finetune/                   # Optional fine-tuning starter
├── notebooks/                  # Practice notebooks
├── native/                     # Optional Rust/Rattle fast/verified modules
├── src/
│   ├── config.py               # Settings
│   ├── data_loader.py          # Load files (PDF/TXT/CSV/Excel/JSON/MD/Web)
│   ├── embedding.py            # Chunking + embeddings
│   ├── vector_store.py         # Vector store save/load/search
│   ├── retriever.py            # Retrieval helpers
│   ├── pipeline.py             # RAG answer pipeline
│   ├── structured.py           # Accurate CSV/Excel factual context
│   └── fast_ingest.py          # Fast chunking fallback/bridge
└── vector_store/               # Saved local index (created after ingest)
```

## How to run

```powershell
cd C:\Users\boser\Downloads\langchain-rag-app
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
```

Set `.env` (local Qwen with Ollama):

```env
LLM_PROVIDER=ollama
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=qwen3:4b
```

Run:

```powershell
.\.venv\Scripts\python.exe app.py --ingest
.\.venv\Scripts\python.exe app.py --ask "What is RAG in this project?"
.\.venv\Scripts\python.exe app.py --chat
```

## Notes
- This project uses local Ollama Qwen by default (no API key needed for local mode).
- CSV/Excel questions use computed file facts for better accuracy.
- Rust/Rattle files are optional (kept for future fast/verified processing).
