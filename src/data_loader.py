"""
Data ingestion utilities.

This module loads files/URLs into LangChain Document objects.

A LangChain Document has:
- page_content: the text content
- metadata: information about the source (file path, page, row, url, etc.)
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Iterable, List

from langchain_community.document_loaders import CSVLoader, PyPDFLoader, TextLoader
from langchain_core.documents import Document

from src.config import SUPPORTED_EXTENSIONS


def _clean_text(text: str) -> str:
    """Light cleanup for parsed text (keeps it readable but less noisy)."""
    text = text.replace("\x00", " ")
    text = re.sub(r"\r\n?", "\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _normalize_metadata(doc: Document, source: str, source_path: Path | None = None) -> Document:
    """Ensure metadata is consistent and useful for citations/debugging."""
    metadata = dict(doc.metadata or {})
    metadata.setdefault("source", source)
    if source_path is not None:
        metadata.setdefault("file_name", source_path.name)
        metadata.setdefault("file_type", source_path.suffix.lower())
    else:
        metadata.setdefault("file_name", source)
        metadata.setdefault("file_type", "web")
    doc.metadata = metadata
    doc.page_content = _clean_text(doc.page_content or "")
    return doc


def load_pdf(file_path: str | Path) -> List[Document]:
    """Load a PDF into one Document per page."""
    path = Path(file_path)
    loader = PyPDFLoader(str(path))
    docs = loader.load()
    return [_normalize_metadata(doc, str(path), path) for doc in docs if (doc.page_content or "").strip()]


def load_text(file_path: str | Path, encoding: str = "utf-8") -> List[Document]:
    """Load a plain text/markdown file into Document objects."""
    path = Path(file_path)
    loader = TextLoader(str(path), encoding=encoding)
    docs = loader.load()
    return [_normalize_metadata(doc, str(path), path) for doc in docs if (doc.page_content or "").strip()]


def load_csv(file_path: str | Path, encoding: str = "utf-8") -> List[Document]:
    """Load a CSV file into Document objects (one per row by default)."""
    path = Path(file_path)
    loader = CSVLoader(str(path), encoding=encoding)
    docs = loader.load()
    return [_normalize_metadata(doc, str(path), path) for doc in docs if (doc.page_content or "").strip()]


def load_json(file_path: str | Path, encoding: str = "utf-8") -> List[Document]:
    """Load a JSON file into readable Document objects."""
    path = Path(file_path)
    raw = path.read_text(encoding=encoding)
    data = json.loads(raw)

    docs: List[Document] = []
    if isinstance(data, list):
        for i, item in enumerate(data):
            content = json.dumps(item, ensure_ascii=False, indent=2) if not isinstance(item, str) else item
            docs.append(Document(page_content=content, metadata={"source": str(path), "file_name": path.name, "file_type": ".json", "record_index": i}))
    elif isinstance(data, dict):
        # Store whole object plus top-level keys as separate docs if values are large.
        docs.append(Document(page_content=json.dumps(data, ensure_ascii=False, indent=2), metadata={"source": str(path), "file_name": path.name, "file_type": ".json"}))
    else:
        docs.append(Document(page_content=str(data), metadata={"source": str(path), "file_name": path.name, "file_type": ".json"}))

    return [_normalize_metadata(doc, str(path), path) for doc in docs if (doc.page_content or "").strip()]


def load_excel(file_path: str | Path) -> List[Document]:
    """Load Excel sheets into Document objects (one per sheet)."""
    path = Path(file_path)
    try:
        import pandas as pd  # type: ignore
    except Exception as e:
        raise ImportError("Excel loading requires pandas and openpyxl. Install them first.") from e

    sheets = pd.read_excel(path, sheet_name=None)
    docs: List[Document] = []
    for sheet_name, df in sheets.items():
        if df is None or df.empty:
            continue
        text = df.fillna("").to_string(index=False)
        docs.append(
            Document(
                page_content=text,
                metadata={
                    "source": str(path),
                    "file_name": path.name,
                    "file_type": path.suffix.lower(),
                    "sheet_name": sheet_name,
                    "rows": len(df),
                    "columns": list(map(str, df.columns)),
                },
            )
        )
    return [_normalize_metadata(doc, str(path), path) for doc in docs if (doc.page_content or "").strip()]


def load_web_page(url: str, timeout: int = 20) -> List[Document]:
    """Load a web page URL into a Document (simple HTML-to-text extraction)."""
    try:
        import requests
        from bs4 import BeautifulSoup  # type: ignore
    except Exception as e:
        raise ImportError(
            "Web loading requires requests and beautifulsoup4. Install them with: pip install requests beautifulsoup4"
        ) from e

    resp = requests.get(url, timeout=timeout, headers={"User-Agent": "Mozilla/5.0 (RAG-Demo)"})
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "html.parser")

    for tag in soup(["script", "style", "noscript", "svg"]):
        tag.decompose()

    title = (soup.title.string or "").strip() if soup.title and soup.title.string else ""
    text = soup.get_text("\n")
    lines = [ln.strip() for ln in text.splitlines()]
    text = "\n".join([ln for ln in lines if ln])

    doc = Document(
        page_content=text,
        metadata={"source": url, "file_name": url, "file_type": "web", "title": title},
    )
    return [_normalize_metadata(doc, url, None)]


def load_urls_from_file(file_path: str | Path) -> List[Document]:
    """Load URLs listed in a text file (one URL per line)."""
    path = Path(file_path)
    urls = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.lstrip("\ufeff").strip()
        if not line or line.startswith("#"):
            continue
        urls.append(line)

    docs: List[Document] = []
    for url in urls:
        try:
            docs.extend(load_web_page(url))
            print(f"[loader] Loaded web page: {url}")
        except Exception as e:
            print(f"[loader] Skipped URL {url}: {e}")
    return docs


def load_document(file_path: str | Path) -> List[Document]:
    """Load a single supported file based on its extension."""
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    ext = path.suffix.lower()
    if ext == ".pdf":
        return load_pdf(path)
    if ext in {".txt", ".md"}:
        return load_text(path)
    if ext == ".csv":
        return load_csv(path)
    if ext == ".json":
        return load_json(path)
    if ext in {".xlsx", ".xls"}:
        return load_excel(path)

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


def load_documents_from_directory(data_dir: str | Path, include_urls_file: bool = True) -> List[Document]:
    """
    Load all supported documents from a directory.

    Also loads URLs from `urls.txt` inside the directory when present.
    """
    root = Path(data_dir)
    files = discover_files(root)
    all_docs: List[Document] = []

    for file_path in files:
        # urls.txt is handled separately as web sources
        if file_path.name.lower() == "urls.txt":
            continue
        try:
            docs = load_document(file_path)
            all_docs.extend(docs)
            print(f"[loader] Loaded {len(docs):>3} document(s) from {file_path.name}")
        except Exception as e:
            print(f"[loader] Skipped {file_path.name}: {e}")

    urls_file = root / "urls.txt"
    if include_urls_file and urls_file.exists():
        all_docs.extend(load_urls_from_file(urls_file))

    if not all_docs:
        raise ValueError(
            f"No supported documents loaded from {data_dir}. "
            f"Add one of: {sorted(SUPPORTED_EXTENSIONS)} or a urls.txt file."
        )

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
