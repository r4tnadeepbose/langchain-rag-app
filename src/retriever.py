"""
Retrieval utilities.

This module wraps vector-store search into reusable functions for:
- plain similarity search
- similarity search with scores (a simple confidence proxy)
- formatting retrieved documents for prompts/display
"""

from __future__ import annotations

from typing import Any, List, Tuple

from langchain_core.documents import Document

from src.config import DEFAULT_TOP_K


def retrieve_similar_docs(
    vector_store: Any,
    query: str,
    k: int = DEFAULT_TOP_K,
) -> List[Document]:
    """Return top-k similar documents for a query."""
    return vector_store.similarity_search(query, k=k)


def retrieve_similar_docs_with_scores(
    vector_store: Any,
    query: str,
    k: int = DEFAULT_TOP_K,
) -> List[Tuple[Document, float]]:
    """
    Return top-k similar documents with similarity/distance scores.

    For FAISS, the score is typically an L2 distance (lower = more similar).
    For other stores it may be a distance or similarity score depending on backend.
    We convert it to a rough confidence percentage for display.
    """
    return vector_store.similarity_search_with_score(query, k=k)


def distance_to_confidence(distance: float) -> float:
    """
    Convert an L2 distance into a rough 0-100 confidence score.

    This is a simple heuristic for demos (not a calibrated probability).
    """
    confidence = 1.0 / (1.0 + max(distance, 0.0))
    return round(confidence * 100, 2)


def format_docs_for_context(docs: List[Document]) -> str:
    """Format retrieved documents into a context block for LLM prompting."""
    if not docs:
        return "No relevant context found."

    parts: List[str] = []
    for i, doc in enumerate(docs, start=1):
        source = doc.metadata.get("file_name") or doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page")
        page_info = f", page={page}" if page is not None else ""
        chunk_idx = doc.metadata.get("chunk_index")
        chunk_info = f", chunk={chunk_idx}" if chunk_idx is not None else ""
        header = f"[Source {i}: {source}{page_info}{chunk_info}]"
        parts.append(f"{header}\n{doc.page_content.strip()}")

    return "\n\n".join(parts)


def format_docs_with_scores(results: List[Tuple[Document, float]]) -> str:
    """Format retrieved docs + score details for display."""
    if not results:
        return "No relevant context found."

    lines: List[str] = []
    for i, (doc, distance) in enumerate(results, start=1):
        source = doc.metadata.get("file_name") or doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page")
        page_info = f" page={page}" if page is not None else ""
        confidence = distance_to_confidence(distance)
        preview = doc.page_content.strip().replace("\n", " ")
        preview = preview[:220] + ("..." if len(preview) > 220 else "")
        lines.append(
            f"{i}. {source}{page_info} | distance={distance:.4f} | confidence~{confidence}%\n"
            f"   {preview}"
        )
    return "\n".join(lines)


def get_retriever(vector_store: Any, k: int = DEFAULT_TOP_K):
    """
    Return a LangChain retriever interface.

    Useful when you want to plug retrieval into LangChain chains/runnables.
    """
    return vector_store.as_retriever(search_type="similarity", search_kwargs={"k": k})
