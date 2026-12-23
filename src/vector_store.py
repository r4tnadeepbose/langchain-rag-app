"""
Vector store management.

Primary backend: FAISS (local, persistent).
Fallback backend: LangChain InMemoryVectorStore (persistent via local pickle)
when FAISS is not available for the current Python/platform.

Responsibilities:
- Build a vector index from document chunks
- Save the index locally
- Load the index back for querying
"""

from __future__ import annotations

import importlib.util
import pickle
from pathlib import Path
from typing import Any, List, Optional

from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore

from src.config import FAISS_INDEX_DIR
from src.embedding import get_embedding_model

try:
    from langchain_community.vectorstores import FAISS  # type: ignore
except Exception:  # pragma: no cover - depends on environment
    FAISS = None  # type: ignore


def _pickle_path(index_dir: str | Path) -> Path:
    return Path(index_dir) / "inmemory_vector_store.pkl"


def _faiss_available() -> bool:
    """Return True only if the FAISS backend package is actually installed."""
    return FAISS is not None and importlib.util.find_spec("faiss") is not None


def build_vector_store(
    chunks: List[Document],
    embedding_model=None,
):
    """Create a vector store from chunks (FAISS preferred, in-memory fallback)."""
    if not chunks:
        raise ValueError("Cannot build a vector store from an empty chunk list.")

    embeddings = embedding_model or get_embedding_model()

    if _faiss_available():
        try:
            print(f"[vector-store] Building FAISS index from {len(chunks)} chunk(s)...")
            vector_store = FAISS.from_documents(documents=chunks, embedding=embeddings)
            print("[vector-store] FAISS index built.")
            return vector_store
        except Exception as e:
            print(f"[vector-store] FAISS unavailable at runtime ({e}). Falling back to InMemoryVectorStore.")

    print(
        f"[vector-store] FAISS package not installed; building InMemoryVectorStore from {len(chunks)} chunk(s)..."
    )
    vector_store = InMemoryVectorStore.from_documents(documents=chunks, embedding=embeddings)
    print("[vector-store] InMemoryVectorStore built (fallback mode).")
    return vector_store


def save_vector_store(vector_store: Any, index_dir: str | Path = FAISS_INDEX_DIR) -> Path:
    """Persist a vector store to disk."""
    path = Path(index_dir)
    path.mkdir(parents=True, exist_ok=True)

    # FAISS has native persistence.
    if _faiss_available() and FAISS is not None and isinstance(vector_store, FAISS):
        vector_store.save_local(str(path))
        print(f"[vector-store] Saved FAISS index to: {path}")
        return path

    # Fallback: pickle the in-memory store.
    pkl_path = _pickle_path(path)
    with open(pkl_path, "wb") as f:
        pickle.dump(vector_store, f)
    print(f"[vector-store] Saved InMemoryVectorStore to: {pkl_path}")
    return path


def load_vector_store(
    index_dir: str | Path = FAISS_INDEX_DIR,
    embedding_model=None,
):
    """
    Load a persisted vector store.

    For FAISS, this uses LangChain's local loader. For the fallback store,
    this loads a local pickle file.
    """
    path = Path(index_dir)
    pkl_path = _pickle_path(path)

    # Prefer FAISS index when present.
    if _faiss_available() and FAISS is not None and path.exists() and any(path.iterdir()):
        # If it's a fallback pickle store, load it below.
        if pkl_path.exists() and not (path / "index.faiss").exists():
            pass
        else:
            embeddings = embedding_model or get_embedding_model()
            print(f"[vector-store] Loading FAISS index from: {path}")
            vector_store = FAISS.load_local(
                str(path),
                embeddings=embeddings,
                allow_dangerous_deserialization=True,
            )
            print("[vector-store] FAISS index loaded.")
            return vector_store

    if pkl_path.exists():
        print(f"[vector-store] Loading InMemoryVectorStore from: {pkl_path}")
        with open(pkl_path, "rb") as f:
            vector_store = pickle.load(f)
        print("[vector-store] InMemoryVectorStore loaded.")
        return vector_store

    raise FileNotFoundError(
        f"No vector store found at '{path}'. Run ingestion first (python app.py --ingest)."
    )


def build_and_save_vector_store(
    chunks: List[Document],
    index_dir: str | Path = FAISS_INDEX_DIR,
    embedding_model=None,
):
    """Convenience helper: build a vector store and persist it."""
    embeddings = embedding_model or get_embedding_model()
    vector_store = build_vector_store(chunks, embedding_model=embeddings)
    save_vector_store(vector_store, index_dir=index_dir)
    return vector_store


def get_or_create_vector_store(
    chunks: Optional[List[Document]] = None,
    index_dir: str | Path = FAISS_INDEX_DIR,
    embedding_model=None,
):
    """
    Load an existing index if present; otherwise build from provided chunks.
    """
    path = Path(index_dir)
    if path.exists() and any(path.iterdir()):
        return load_vector_store(index_dir=path, embedding_model=embedding_model)

    if not chunks:
        raise ValueError("No existing index found and no chunks provided to build one.")

    return build_and_save_vector_store(
        chunks=chunks,
        index_dir=path,
        embedding_model=embedding_model,
    )

