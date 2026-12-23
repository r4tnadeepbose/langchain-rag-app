"""
Chunking and embedding utilities.

Responsibilities:
- Split loaded Documents into smaller chunks for retrieval
- Create an embedding model (Sentence Transformers)
"""

from __future__ import annotations

from typing import List

from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config import CHUNK_OVERLAP, CHUNK_SIZE, EMBEDDING_MODEL_NAME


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

    print(
        f"[splitter] Split {len(documents)} document(s) into {len(chunks)} chunk(s) "
        f"(chunk_size={chunk_size}, overlap={chunk_overlap})"
    )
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
