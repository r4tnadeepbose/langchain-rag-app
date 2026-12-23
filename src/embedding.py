"""
Chunking and embedding utilities.

Responsibilities:
- Split loaded Documents into smaller chunks for retrieval
- Optionally apply semantic chunking (embedding-similarity based)
- Optionally create sub-chunks (finer granularity)
- Create an embedding model (Sentence Transformers)
"""

from __future__ import annotations

from typing import List

from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    CHUNKING_MODE,
    EMBEDDING_MODEL_NAME,
    SUB_CHUNK_OVERLAP,
    SUB_CHUNK_SIZE,
    USE_SUB_CHUNKING,
)
from src.fast_ingest import fast_chunk_documents


def create_text_splitter(
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> RecursiveCharacterTextSplitter:
    """
    Create the chunking strategy.

    RecursiveCharacterTextSplitter tries to split on natural boundaries
    (paragraphs/newlines/spaces) before falling back to character splits.
    """
    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", " ", ""],
    )


def split_documents(
    documents: List[Document],
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> List[Document]:
    """Split documents into smaller chunks while preserving metadata."""
    if not documents:
        return []

    splitter = create_text_splitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks = splitter.split_documents(documents)

    # Add chunk index metadata for easier debugging/tracing.
    for idx, chunk in enumerate(chunks):
        chunk.metadata = dict(chunk.metadata or {})
        chunk.metadata["chunk_index"] = idx
        chunk.metadata["chunking_mode"] = "recursive"

    print(
        f"[splitter] Split {len(documents)} document(s) into {len(chunks)} chunk(s) "
        f"(chunk_size={chunk_size}, overlap={chunk_overlap}, mode=recursive)"
    )
    return chunks


def _cosine_similarity(a: List[float], b: List[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = sum(x * x for x in a) ** 0.5
    nb = sum(y * y for y in b) ** 0.5
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


def semantic_split_documents(
    documents: List[Document],
    embedding_model: HuggingFaceEmbeddings,
    max_chunk_chars: int = CHUNK_SIZE,
    similarity_threshold: float = 0.75,
) -> List[Document]:
    """
    Simple semantic chunking (embedding-similarity based).

    How it works:
    - split text into paragraphs/sentences-ish units
    - embed units
    - start a new chunk when similarity drops below threshold or chunk gets too large

    This is a lightweight demo (not a perfect semantic chunker).
    """
    chunks: List[Document] = []
    chunk_idx = 0

    for doc in documents:
        text = (doc.page_content or "").strip()
        if not text:
            continue

        # Split into small units first.
        units = [u.strip() for u in re_split_units(text) if u.strip()]
        if not units:
            continue

        vectors = embedding_model.embed_documents(units)
        current: List[str] = [units[0]]
        current_len = len(units[0])

        for i in range(1, len(units)):
            sim = _cosine_similarity(vectors[i - 1], vectors[i])
            next_len = current_len + 1 + len(units[i])
            should_split = sim < similarity_threshold or next_len > max_chunk_chars

            if should_split and current:
                chunks.append(
                    Document(
                        page_content="\n".join(current).strip(),
                        metadata={**dict(doc.metadata or {}), "chunk_index": chunk_idx, "chunking_mode": "semantic"},
                    )
                )
                chunk_idx += 1
                current = [units[i]]
                current_len = len(units[i])
            else:
                current.append(units[i])
                current_len = next_len

        if current:
            chunks.append(
                Document(
                    page_content="\n".join(current).strip(),
                    metadata={**dict(doc.metadata or {}), "chunk_index": chunk_idx, "chunking_mode": "semantic"},
                )
            )
            chunk_idx += 1

    print(
        f"[splitter] Semantic split {len(documents)} document(s) into {len(chunks)} chunk(s) "
        f"(max_chunk_chars={max_chunk_chars}, threshold=0.75)"
    )
    return chunks


def re_split_units(text: str) -> List[str]:
    """Split text into paragraph/sentence-like units for semantic grouping."""
    import re

    # Prefer paragraph breaks, then sentence-like breaks.
    paras = [p.strip() for p in re.split(r"\n\s*\n+", text) if p.strip()]
    units: List[str] = []
    for p in paras:
        if len(p) <= 400:
            units.append(p)
            continue
        parts = [s.strip() for s in re.split(r"(?<=[.!?])\s+", p) if s.strip()]
        units.extend(parts if parts else [p])
    return units


def sub_chunk_documents(
    chunks: List[Document],
    chunk_size: int = SUB_CHUNK_SIZE,
    chunk_overlap: int = SUB_CHUNK_OVERLAP,
) -> List[Document]:
    """Optional second-pass chunking to create finer sub-chunks for retrieval."""
    if not chunks:
        return []
    splitter = create_text_splitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    sub_chunks = splitter.split_documents(chunks)
    for idx, chunk in enumerate(sub_chunks):
        chunk.metadata = dict(chunk.metadata or {})
        chunk.metadata["sub_chunk_index"] = idx
        chunk.metadata["is_sub_chunk"] = True
    print(
        f"[splitter] Sub-chunked {len(chunks)} chunk(s) into {len(sub_chunks)} sub-chunk(s) "
        f"(chunk_size={chunk_size}, overlap={chunk_overlap})"
    )
    return sub_chunks


def chunk_documents(
    documents: List[Document],
    embedding_model: HuggingFaceEmbeddings | None = None,
    mode: str = CHUNKING_MODE,
) -> List[Document]:
    """
    Main chunking entry point.

    Modes:
    - recursive: rule-based chunking (default)
    - semantic: embedding-similarity grouping (needs embedding model)
    - fast: Rust fastchunk binary if available, else fast Python fallback
    """
    mode = (mode or "recursive").strip().lower()
    if mode == "semantic":
        emb = embedding_model or get_embedding_model()
        chunks = semantic_split_documents(documents, embedding_model=emb)
    elif mode == "fast":
        chunks = fast_chunk_documents(documents, chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
        print(f"[splitter] Fast-chunked {len(documents)} document(s) into {len(chunks)} chunk(s)")
    else:
        chunks = split_documents(documents)

    if USE_SUB_CHUNKING:
        chunks = sub_chunk_documents(chunks)

    return chunks


def get_embedding_model(model_name: str = EMBEDDING_MODEL_NAME) -> HuggingFaceEmbeddings:
    """
    Create the embedding model.

    Default: sentence-transformers/all-MiniLM-L6-v2
    - Small and fast
    - Good quality for local demos
    - Runs locally (after first model download)
    """
    print(f"[embeddings] Loading embedding model: {model_name}")
    return HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
