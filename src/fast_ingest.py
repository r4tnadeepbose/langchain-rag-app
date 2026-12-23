"""
Fast ingestion/chunking helpers.

Architecture:
- LangChain orchestrates the RAG workflow (Python).
- Performance-critical chunking can be delegated to a Rust binary (native/rust_fastchunk).
- Rattle module (native/rattle/chunk_bounds.rt) documents/proves chunk-bound invariants.
- If native binaries are unavailable, a fast Python fallback is used.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import List

from langchain_core.documents import Document


def _rust_binary() -> Path:
    root = Path(__file__).resolve().parents[1]
    exe = "fastchunk.exe" if os.name == "nt" else "fastchunk"
    return root / "native" / "rust_fastchunk" / "target" / "release" / exe


def fast_chunk_text(text: str, chunk_size: int = 1000, chunk_overlap: int = 200) -> List[str]:
    """Chunk text using Rust binary when available, else fast Python fallback."""
    binary = _rust_binary()
    if binary.exists():
        payload = {
            "text": text,
            "source": None,
            "chunk_size": chunk_size,
            "chunk_overlap": chunk_overlap,
        }
        proc = subprocess.run(
            [str(binary)],
            input=json.dumps(payload),
            text=True,
            capture_output=True,
            check=True,
        )
        data = json.loads(proc.stdout)
        return [item["text"] for item in data]

    # Fast Python fallback (simple char-window chunking).
    text = (text or "").strip()
    if not text:
        return []
    size = max(1, chunk_size)
    overlap = min(max(0, chunk_overlap), size - 1)
    chunks: List[str] = []
    start = 0
    n = len(text)
    while start < n:
        end = min(start + size, n)
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end == n:
            break
        start = end - overlap
    return chunks


def fast_chunk_documents(documents: List[Document], chunk_size: int = 1000, chunk_overlap: int = 200) -> List[Document]:
    out: List[Document] = []
    idx = 0
    for doc in documents:
        for piece in fast_chunk_text(doc.page_content or "", chunk_size=chunk_size, chunk_overlap=chunk_overlap):
            meta = dict(doc.metadata or {})
            meta["chunk_index"] = idx
            meta["chunking_mode"] = "fast_native_or_python"
            out.append(Document(page_content=piece, metadata=meta))
            idx += 1
    return out
