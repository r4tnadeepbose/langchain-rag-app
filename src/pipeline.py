"""
RAG pipelines (retrieval + prompt augmentation + LLM generation).

Includes:
- Basic RAG answer
- Enhanced RAG answer with confidence/score details
- Search-and-summarize workflow

The generation step uses a local Ollama model by default (e.g. qwen3:4b),
or Groq when configured.
"""

from __future__ import annotations

from typing import Any, Dict, List

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from src.config import (
    DEFAULT_TOP_K,
    DEEPSEEK_API_KEY,
    DEEPSEEK_BASE_URL,
    DEEPSEEK_MODEL_NAME,
    GOOGLE_API_KEY,
    GOOGLE_MODEL_NAME,
    GROQ_API_KEY,
    GROQ_MODEL_NAME,
    LLM_BASE_URL,
    LLM_MODEL,
    LLM_PROVIDER,
    LLM_TEMPERATURE,
    OLLAMA_BASE_URL,
    OLLAMA_MODEL_NAME,
    OPENAI_API_KEY,
    OPENAI_BASE_URL,
    OPENAI_MODEL_NAME,
)
from src.retriever import (
    distance_to_confidence,
    format_docs_for_context,
    retrieve_similar_docs,
    retrieve_similar_docs_with_scores,
)
from src.structured import build_structured_context


# ---------------------------------------------------------------------------
# LLM setup
# ---------------------------------------------------------------------------

def get_llm(
    model_name: str | None = None,
    temperature: float = LLM_TEMPERATURE,
    provider: str | None = None,
    api_key: str | None = None,
):
    """Create a chat model client.

    Supported providers:
    - ollama (local, default)
    - groq
    - google / gemini
    - openai (also OpenAI-compatible APIs via OPENAI_BASE_URL)
    - deepseek (OpenAI-compatible convenience)
    """
    selected_provider = (provider or LLM_PROVIDER).strip().lower()
    chosen_model = model_name or LLM_MODEL or None

    if selected_provider == "groq":
        from langchain_groq import ChatGroq

        key = api_key or GROQ_API_KEY
        if not key:
            raise ValueError("GROQ_API_KEY is missing. Add it to .env.")
        return ChatGroq(
            model=chosen_model or GROQ_MODEL_NAME,
            temperature=temperature,
            groq_api_key=key,
        )

    if selected_provider == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(
            model=chosen_model or OLLAMA_MODEL_NAME,
            base_url=LLM_BASE_URL or OLLAMA_BASE_URL,
            temperature=temperature,
        )

    if selected_provider in {"google", "gemini"}:
        try:
            from langchain_google_genai import ChatGoogleGenerativeAI
        except Exception as e:
            raise ImportError(
                "Google Gemini provider requires 'langchain-google-genai'. "
                "Install it with: pip install langchain-google-genai"
            ) from e

        key = api_key or GOOGLE_API_KEY
        if not key:
            raise ValueError("GOOGLE_API_KEY is missing. Add it to .env.")
        return ChatGoogleGenerativeAI(
            model=chosen_model or GOOGLE_MODEL_NAME,
            temperature=temperature,
            google_api_key=key,
        )

    if selected_provider == "deepseek":
        try:
            from langchain_openai import ChatOpenAI
        except Exception as e:
            raise ImportError(
                "DeepSeek provider requires 'langchain-openai'. "
                "Install it with: pip install langchain-openai"
            ) from e

        key = api_key or DEEPSEEK_API_KEY or OPENAI_API_KEY
        if not key:
            raise ValueError("DEEPSEEK_API_KEY (or OPENAI_API_KEY) is missing. Add it to .env.")
        return ChatOpenAI(
            model=chosen_model or DEEPSEEK_MODEL_NAME,
            temperature=temperature,
            api_key=key,
            base_url=LLM_BASE_URL or DEEPSEEK_BASE_URL,
        )

    if selected_provider in {"openai", "openai-compatible"}:
        try:
            from langchain_openai import ChatOpenAI
        except Exception as e:
            raise ImportError(
                "OpenAI provider requires 'langchain-openai'. "
                "Install it with: pip install langchain-openai"
            ) from e

        key = api_key or OPENAI_API_KEY
        if not key:
            raise ValueError("OPENAI_API_KEY is missing. Add it to .env.")
        kwargs: Dict[str, Any] = {
            "model": chosen_model or OPENAI_MODEL_NAME,
            "temperature": temperature,
            "api_key": key,
        }
        base_url = LLM_BASE_URL or OPENAI_BASE_URL
        if base_url:
            kwargs["base_url"] = base_url
        return ChatOpenAI(**kwargs)

    raise ValueError(
        f"Unsupported LLM_PROVIDER '{selected_provider}'. "
        "Use one of: ollama, groq, google, gemini, openai, deepseek."
    )


# ---------------------------------------------------------------------------
# Prompt templates
# ---------------------------------------------------------------------------

BASIC_RAG_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a careful RAG assistant. Answer using ONLY the provided context. "
            "For CSV/Excel questions, prefer the 'Structured file facts' section because it is computed from the actual files. "
            "Do not guess missing values. If the context is insufficient, say exactly what is missing.",
        ),
        (
            "human",
            "Question:\n{question}\n\n"
            "Context:\n{context}\n\n"
            "Answer:",
        ),
    ]
)

ENHANCED_RAG_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a careful RAG assistant. Use the provided context to answer the question. "
            "If the context is weak or incomplete, explicitly mention the limitation. "
            "When helpful, mention which source numbers support the answer.",
        ),
        (
            "human",
            "Question:\n{question}\n\n"
            "Retrieved context (with source labels):\n{context}\n\n"
            "Retrieval confidence notes:\n{confidence_notes}\n\n"
            "Write a grounded answer. If confidence is low, be cautious.",
        ),
    ]
)

SUMMARY_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a RAG assistant that produces structured, grounded summaries. "
            "Use only the provided context.",
        ),
        (
            "human",
            "User request:\n{question}\n\n"
            "Context:\n{context}\n\n"
            "Return the response in this format:\n"
            "1. Short answer\n"
            "2. Key points (bullets)\n"
            "3. Sources used (file names/pages if available)\n"
            "4. What is missing / uncertainty (if any)",
        ),
    ]
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _source_summary(docs: List[Document]) -> List[Dict[str, Any]]:
    """Collect compact source metadata for display or API responses."""
    sources = []
    for doc in docs:
        sources.append(
            {
                "source": doc.metadata.get("source"),
                "file_name": doc.metadata.get("file_name"),
                "page": doc.metadata.get("page"),
                "chunk_index": doc.metadata.get("chunk_index"),
            }
        )
    return sources


def _build_context(vector_store, question: str, k: int) -> tuple[str, List[Document], str]:
    """Build prompt context from retrieved docs + structured tabular facts when relevant."""
    docs = retrieve_similar_docs(vector_store, question, k=k)
    context = format_docs_for_context(docs)
    structured = build_structured_context(question)
    if structured:
        context = (
            context
            + "\n\n[Structured file facts (computed directly from CSV/Excel files)]\n"
            + structured
        )
    return context, docs, structured


def _confidence_notes(scored_docs: List[tuple[Document, float]]) -> str:
    if not scored_docs:
        return "No retrieved documents."

    lines = []
    for i, (doc, distance) in enumerate(scored_docs, start=1):
        name = doc.metadata.get("file_name") or doc.metadata.get("source", "unknown")
        conf = distance_to_confidence(distance)
        lines.append(f"Source {i} ({name}): distance={distance:.4f}, confidence~{conf}%")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Pipelines
# ---------------------------------------------------------------------------

def basic_rag_answer(
    vector_store,
    question: str,
    k: int = DEFAULT_TOP_K,
    llm: Any = None,
) -> Dict[str, Any]:
    """
    Basic RAG workflow:
    1) retrieve top-k chunks
    2) add structured file facts when relevant
    3) generate an answer with the LLM
    """
    context, docs, structured = _build_context(vector_store, question, k=k)
    model = llm or get_llm()

    chain = BASIC_RAG_PROMPT | model | StrOutputParser()
    answer = chain.invoke({"question": question, "context": context})

    return {
        "question": question,
        "answer": answer,
        "sources": _source_summary(docs),
        "retrieved_docs": docs,
        "used_structured_data": bool(structured),
    }


def enhanced_rag_answer(
    vector_store,
    question: str,
    k: int = DEFAULT_TOP_K,
    llm: Any = None,
) -> Dict[str, Any]:
    """
    Enhanced RAG workflow:
    - retrieves docs with scores
    - includes confidence notes in the prompt
    - adds structured file facts for CSV/Excel questions
    - returns score details for transparency
    """
    scored_docs = retrieve_similar_docs_with_scores(vector_store, question, k=k)
    docs = [doc for doc, _ in scored_docs]
    context = format_docs_for_context(docs)
    structured = build_structured_context(question)
    if structured:
        context = context + "\n\n[Structured file facts (computed directly from CSV/Excel files)]\n" + structured
    notes = _confidence_notes(scored_docs)
    model = llm or get_llm()

    chain = ENHANCED_RAG_PROMPT | model | StrOutputParser()
    answer = chain.invoke(
        {
            "question": question,
            "context": context,
            "confidence_notes": notes,
        }
    )

    scored_sources = []
    for doc, distance in scored_docs:
        scored_sources.append(
            {
                "file_name": doc.metadata.get("file_name"),
                "page": doc.metadata.get("page"),
                "chunk_index": doc.metadata.get("chunk_index"),
                "distance": round(float(distance), 4),
                "confidence_percent": distance_to_confidence(distance),
            }
        )

    return {
        "question": question,
        "answer": answer,
        "confidence_notes": notes,
        "scored_sources": scored_sources,
        "retrieved_docs": docs,
    }


def search_and_summarize(
    vector_store,
    question: str,
    k: int = DEFAULT_TOP_K,
    llm: Any = None,
) -> Dict[str, Any]:
    """
    Modular search-and-summarize workflow:
    - retrieval step (search)
    - generation step (structured summary)
    """
    context, docs, structured = _build_context(vector_store, question, k=k)
    model = llm or get_llm()

    chain = SUMMARY_PROMPT | model | StrOutputParser()
    summary = chain.invoke({"question": question, "context": context})

    return {
        "question": question,
        "summary": summary,
        "sources": _source_summary(docs),
        "retrieved_docs": docs,
        "used_structured_data": bool(structured),
    }
