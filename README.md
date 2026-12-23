# What is this?
This is a simple RAG (Retrieval-Augmented Generation) project that I learned and built.

It takes documents (PDF, TXT, CSV, Excel, Markdown, JSON, etc.), splits them into chunks, makes embeddings, stores them in a vector store, retrieves relevant context, and then uses an LLM to answer questions.

## Why?
Because I wanted to understand how RAG works in a practical way, not just theory.

## Why did I learn this?
I am learning this because I want to build real AI projects and later connect this kind of RAG pipeline with cybersecurity work (for example, asking questions from logs, reports, notes, or security documents).

## How this project works (flowchart)

```mermaid
flowchart LR
    A[📂 Documents<br/>PDF / CSV / Excel / TXT / MD / JSON / Web] --> B[🧩 Data Loading<br/>Parse and create Document objects]
    B --> C[✂️ Chunking<br/>Split into smaller pieces]
    C --> D[🔢 Embeddings<br/>Convert text to vectors]
    D --> E[(🗄️ Vector Store<br/>Save vectors locally)]
    F[❓ User Question] --> G[🔎 Embed Question]
    G --> H[📌 Similarity Search<br/>Find relevant chunks]
    E --> H
    H --> I[🧠 LLM + Context<br/>Local or API model]
    I --> J[✅ Grounded Answer]

    style A fill:#FFE082,stroke:#FF8F00,stroke-width:2px,color:#333
    style B fill:#BBDEFB,stroke:#1E88E5,stroke-width:2px,color:#333
    style C fill:#C8E6C9,stroke:#43A047,stroke-width:2px,color:#333
    style D fill:#D1C4E9,stroke:#5E35B1,stroke-width:2px,color:#333
    style E fill:#B2DFDB,stroke:#00897B,stroke-width:2px,color:#333
    style F fill:#FFCCBC,stroke:#F4511E,stroke-width:2px,color:#333
    style G fill:#F8BBD0,stroke:#D81B60,stroke-width:2px,color:#333
    style H fill:#FFF59D,stroke:#F9A825,stroke-width:2px,color:#333
    style I fill:#B3E5FC,stroke:#039BE5,stroke-width:2px,color:#333
    style J fill:#C5E1A5,stroke:#7CB342,stroke-width:2px,color:#333
```

## From where did I learn this?
- **Complete RAG Crash Course With Langchain In 2 Hours** — Krish Naik
- GitHub reference: https://github.com/krishnaik06/RAG-Tutorials

## What I built in this project
- Data ingestion (PDF/TXT/CSV/Excel/JSON/MD/web URLs)
- Chunking
- Embeddings
- Vector store (local)
- Retrieval
- LLM answer generation (local model or API model)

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

## Use API models (without local model)
Set these in `.env`.

### Ollama (local, default)
```env
LLM_PROVIDER=ollama
OLLAMA_MODEL=qwen3:4b
```

### Groq
```env
LLM_PROVIDER=groq
GROQ_API_KEY=your_key
GROQ_MODEL=llama-3.1-8b-instant
```

### Google Gemini
```env
LLM_PROVIDER=google
GOOGLE_API_KEY=your_key
GOOGLE_MODEL=gemini-1.5-flash
```
Install if needed: `pip install langchain-google-genai`

### OpenAI
```env
LLM_PROVIDER=openai
OPENAI_API_KEY=your_key
OPENAI_MODEL=gpt-4o-mini
```
Install if needed: `pip install langchain-openai`

### DeepSeek
```env
LLM_PROVIDER=deepseek
DEEPSEEK_API_KEY=your_key
DEEPSEEK_MODEL=deepseek-chat
```
Install if needed: `pip install langchain-openai`

### Any OpenAI-compatible API (OpenRouter, Together, etc.)
```env
LLM_PROVIDER=openai
OPENAI_API_KEY=your_key
OPENAI_BASE_URL=https://your-provider-endpoint/v1
OPENAI_MODEL=provider-model-name
```

## Notes
- Local Ollama works without API keys.
- API providers need their own keys and packages.
- CSV/Excel answers use computed file facts for better accuracy.

## Screenshot

![Chat screenshot](screenshots/chat-screenshot.png)

