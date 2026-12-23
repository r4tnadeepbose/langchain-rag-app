# What is this?
This is a simple RAG (Retrieval-Augmented Generation) project that I learned and built.

It takes documents (PDF, TXT, CSV, Excel, Markdown, JSON, etc.), splits them into chunks, makes embeddings, stores them in a vector store, retrieves relevant context, and then uses an LLM to answer questions.

## Why?
Because I wanted to understand how RAG works in a practical way, not just theory.

## Why did I learn this?
I am learning this because I want to build real AI projects and later connect this kind of RAG pipeline with cybersecurity work (for example, asking questions from logs, reports, notes, or security documents).

## From where did I learn this?
- **Complete RAG Crash Course With Langchain In 2 Hours** — Krish Naik
- GitHub reference: https://github.com/krishnaik06/RAG-Tutorials

## What I built in this project
- Data ingestion (PDF/TXT/CSV/Excel/JSON/MD/web URLs)
- Chunking
- Embeddings
- Vector store (local)
- Retrieval
- LLM answer generation (local Qwen via Ollama)

## Project structure
```text
langchain-rag-app/
├── app.py
├── requirements.txt
├── .env.example
├── data/
├── finetune/
├── notebooks/
├── native/
└── src/
    ├── config.py
    ├── data_loader.py
    ├── embedding.py
    ├── vector_store.py
    ├── retriever.py
    ├── pipeline.py
    ├── structured.py
    └── fast_ingest.py
```

## How to run
```powershell
cd C:\Users\boser\Downloads\langchain-rag-app
.\.venv\Scripts\python.exe app.py --ingest
.\.venv\Scripts\python.exe app.py --chat
```

## Notes
- Uses local Ollama Qwen by default.
- CSV/Excel answers use computed file facts for better accuracy.
