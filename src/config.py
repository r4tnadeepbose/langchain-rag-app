"""
Central configuration for the RAG application.

Keep paths and model settings in one place so the rest of the code stays clean.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

# Load environment variables from a .env file if present.
load_dotenv()

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
VECTOR_STORE_DIR = PROJECT_ROOT / "vector_store"
FAISS_INDEX_DIR = VECTOR_STORE_DIR / "faiss_index"

# ---------------------------------------------------------------------------
# Embedding / chunking settings
# ---------------------------------------------------------------------------
EMBEDDING_MODEL_NAME = os.getenv(
    "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
)

# Chunking controls how documents are split before embedding.
# - chunk_size: max characters per chunk
# - chunk_overlap: shared characters between adjacent chunks to preserve context
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1000"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "200"))

# Optional second-pass "sub-chunking" for finer retrieval granularity.
SUB_CHUNK_SIZE = int(os.getenv("SUB_CHUNK_SIZE", "400"))
SUB_CHUNK_OVERLAP = int(os.getenv("SUB_CHUNK_OVERLAP", "80"))
USE_SUB_CHUNKING = os.getenv("USE_SUB_CHUNKING", "false").strip().lower() == "true"

# Chunking mode: "recursive" (default) or "semantic" (embedding-based)
CHUNKING_MODE = os.getenv("CHUNKING_MODE", "recursive").strip().lower()

# ---------------------------------------------------------------------------
# Retrieval settings
# ---------------------------------------------------------------------------
DEFAULT_TOP_K = int(os.getenv("TOP_K", "4"))

# ---------------------------------------------------------------------------
# LLM settings
# ---------------------------------------------------------------------------
# Supported providers: "ollama" (local) or "groq" (cloud)
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "ollama").strip().lower()

# Local Ollama settings (default)
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL_NAME = os.getenv("OLLAMA_MODEL", "qwen3:4b")

# Groq settings (optional cloud fallback)
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL_NAME = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")

LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.2"))

# ---------------------------------------------------------------------------
# Supported file types for ingestion
# ---------------------------------------------------------------------------
SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".csv", ".md", ".json", ".xlsx", ".xls"}


def ensure_directories() -> None:
    """Create required project directories if they do not exist."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    VECTOR_STORE_DIR.mkdir(parents=True, exist_ok=True)
