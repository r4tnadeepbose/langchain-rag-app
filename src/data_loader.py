"""
Data ingestion utilities.

This module loads files into LangChain Document objects.

A LangChain Document has:
- page_content: the text content
- metadata: information about the source (file path, page, row, etc.)
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, List

from langchain_community.document_loaders import CSVLoader, PyPDFLoader, TextLoader
from langchain_core.documents import Document

from src.config import SUPPORTED_EXTENSIONS


def _normalize_metadata(doc: Document, source_path: Path) -> Document:
    """Ensure metadata is consistent and useful for citations/debugging."""
    metadata = dict(doc.metadata or {})
    metadata.setdefault("source", str(source_path))
    metadata.setdefault("file_name", source_path.name)
    metadata.setdefault("file_type", source_path.suffix.lower())
    doc.metadata = metadata
    return doc


def load_pdf(file_path: str | Path) -> List[Document]:
    """Load a PDF into one Document per page."""
    path = Path(file_path)
    loader = PyPDFLoader(str(path))
    docs = loader.load()
    return [_normalize_metadata(doc, path) for doc in docs]


def load_text(file_path: str | Path, encoding: str = "utf-8") -> List[Document]:
    """Load a plain text file into Document objects."""
    path = Path(file_path)
    loader = TextLoader(str(path), encoding=encoding)
    docs = loader.load()
    return [_normalize_metadata(doc, path) for doc in docs]


def load_csv(file_path: str | Path, encoding: str = "utf-8") -> List[Document]:
    """Load a CSV file into Document objects (one per row by default)."""
    path = Path(file_path)
    loader = CSVLoader(str(path), encoding=encoding)
    docs = loader.load()
    return [_normalize_metadata(doc, path) for doc in docs]


def load_document(file_path: str | Path) -> List[Document]:
    """Load a single supported file based on its extension."""
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    ext = path.suffix.lower()
    if ext == ".pdf":
        return load_pdf(path)
    if ext == ".txt":
        return load_text(path)
    if ext == ".csv":
        return load_csv(path)

    raise ValueError(
        f"Unsupported file type '{ext}'. Supported: {sorted(SUPPORTED_EXTENSIONS)}"
    )


def discover_files(data_dir: str | Path) -> List[Path]:
    """Recursively discover supported files in a directory."""
    root = Path(data_dir)
    if not root.exists():
        raise FileNotFoundError(f"Data directory not found: {root}")

    files = [
        p
        for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    ]
    return sorted(files)


def load_documents_from_directory(data_dir: str | Path) -> List[Document]:
    """
    Load all supported documents from a directory.

    This is the main ingestion entry point for the project.
    """
    files = discover_files(data_dir)
    if not files:
        raise ValueError(
            f"No supported files found in {data_dir}. "
            f"Add one of: {sorted(SUPPORTED_EXTENSIONS)}"
        )

    all_docs: List[Document] = []
    for file_path in files:
        docs = load_document(file_path)
        all_docs.extend(docs)
        print(f"[loader] Loaded {len(docs):>3} document(s) from {file_path.name}")

    print(f"[loader] Total loaded documents: {len(all_docs)}")
    return all_docs


def preview_documents(docs: Iterable[Document], limit: int = 2) -> None:
    """Print a small preview of loaded documents (useful for learning/debugging)."""
    for i, doc in enumerate(list(docs)[:limit], start=1):
        content = doc.page_content.strip().replace("\n", " ")
        preview = content[:240] + ("..." if len(content) > 240 else "")
        print(f"\n--- Document Preview {i} ---")
        print(f"metadata: {doc.metadata}")
        print(f"content : {preview}")
