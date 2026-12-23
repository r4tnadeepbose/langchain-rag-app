"""
Vector store management (FAISS).

Responsibilities:
- Build a FAISS index from document chunks
- Save the index locally
- Load the index back for querying
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

from src.config import FAISS_INDEX_DIR
from src.embedding import get_embedding_model


def build_vector_store(
    chunks: List[Document],
    embedding_model=None,
) -> FAISS:
    """Create an in-memory FAISS vector store from chunks."""
    if not chunks:
        raise ValueError("Cannot build a vector store from an empty chunk list.")

    embeddings = embedding_model or get_embedding_model()
    print(f"[vector-store] Building FAISS index from {len(chunks)} chunk(s)...")
    vector_store = FAISS.from_documents(documents=chunks, embedding=embeddings)
    print("[vector-store] FAISS index built.")
    return vector_store


def save_vector_store(vector_store: FAISS, index_dir: str | Path = FAISS_INDEX_DIR) -> Path:
    """Persist a FAISS vector store to disk."""
    path = Path(index_dir)
    path.mkdir(parents=True, exist_ok=True)
    vector_store.save_local(str(path))
    print(f"[vector-store] Saved FAISS index to: {path}")
    return path


def load_vector_store(
    index_dir: str | Path = FAISS_INDEX_DIR,
    embedding_model=None,
) -> FAISS:
    """
    Load a persisted FAISS vector store.

    Note: `allow_dangerous_deserialization=True` is required by FAISS local load
    in LangChain. Only load indexes you created/trust.
    """
    path = Path(index_dir)
    if not path.exists():
        raise FileNotFoundError(
            f"FAISS index not found at '{path}'. Run ingestion first (python app.py --ingest)."
        )

    embeddings = embedding_model or get_embedding_model()
    print(f"[vector-store] Loading FAISS index from: {path}")
    vector_store = FAISS.load_local(
        str(path),
        embeddings=embeddings,
        allow_dangerous_deserialization=True,
    )
    print("[vector-store] FAISS index loaded.")
    return vector_store


def build_and_save_vector_store(
    chunks: List[Document],
    index_dir: str | Path = FAISS_INDEX_DIR,
    embedding_model=None,
) -> FAISS:
    """Convenience helper: build a FAISS store and persist it."""
    embeddings = embedding_model or get_embedding_model()
    vector_store = build_vector_store(chunks, embedding_model=embeddings)
    save_vector_store(vector_store, index_dir=index_dir)
    return vector_store


def get_or_create_vector_store(
    chunks: Optional[List[Document]] = None,
    index_dir: str | Path = FAISS_INDEX_DIR,
    embedding_model=None,
) -> FAISS:
    """
    Load an existing index if present; otherwise build from provided chunks.
    """
    path = Path(index_dir)
    if path.exists():
        return load_vector_store(index_dir=path, embedding_model=embedding_model)

    if not chunks:
        raise ValueError("No existing index found and no chunks provided to build one.")

    return build_and_save_vector_store(
        chunks=chunks,
        index_dir=path,
        embedding_model=embedding_model,
    )
