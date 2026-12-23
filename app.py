"""
LangChain RAG Crash Course - Main application entry point.

Examples:
  python app.py                         # Run full end-to-end demo
  python app.py --ingest                 # Build/rebuild the local vector store
  python app.py --search "What is RAG?"  # Retrieve relevant chunks (no LLM)
  python app.py --ask "What is RAG?"     # Ask a question using RAG + Groq LLM
  python app.py --chat                   # Interactive RAG chat
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Ensure project root is on sys.path when running as a script.
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DATA_DIR, DEFAULT_TOP_K, FAISS_INDEX_DIR, ensure_directories
from src.data_loader import load_documents_from_directory, preview_documents
from src.embedding import chunk_documents, get_embedding_model
from src.pipeline import basic_rag_answer, enhanced_rag_answer, search_and_summarize
from src.retriever import format_docs_with_scores, retrieve_similar_docs_with_scores
from src.vector_store import build_and_save_vector_store, load_vector_store


def print_header(title: str) -> None:
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)


def ingest_documents(data_dir: Path = DATA_DIR, index_dir: Path = FAISS_INDEX_DIR):
    """Step 1-4: load -> chunk -> embed -> store."""
    ensure_directories()

    print_header("STEP 1: Load documents")
    documents = load_documents_from_directory(data_dir)
    preview_documents(documents, limit=2)

    print_header("STEP 2: Chunk documents")
    embedding_model = get_embedding_model()
    chunks = chunk_documents(documents, embedding_model=embedding_model)

    print_header("STEP 3 & 4: Embed chunks and build/persist vector store")
    vector_store = build_and_save_vector_store(
        chunks=chunks,
        index_dir=index_dir,
        embedding_model=embedding_model,
    )

    print("\n[done] Ingestion complete.")
    print(f"       Documents loaded : {len(documents)}")
    print(f"       Chunks created   : {len(chunks)}")
    print(f"       Index saved to   : {index_dir}")
    return vector_store


def load_or_ingest(index_dir: Path = FAISS_INDEX_DIR, data_dir: Path = DATA_DIR):
    """Load an existing vector store, or build one if missing."""
    ensure_directories()
    if index_dir.exists() and any(index_dir.iterdir()):
        return load_vector_store(index_dir=index_dir)

    print("[info] No existing vector store found. Running ingestion first...")
    return ingest_documents(data_dir=data_dir, index_dir=index_dir)


def run_search(query: str, k: int = DEFAULT_TOP_K) -> None:
    """Retrieve top-k chunks without calling the LLM."""
    vector_store = load_or_ingest()
    print_header("RETRIEVAL: Similarity search (with scores)")
    print(f"Query: {query}\n")
    results = retrieve_similar_docs_with_scores(vector_store, query, k=k)
    print(format_docs_with_scores(results))


def run_ask(query: str, k: int = DEFAULT_TOP_K, mode: str = "basic") -> None:
    """Run RAG generation for a single question."""
    vector_store = load_or_ingest()

    print_header(f"RAG ANSWER ({mode.upper()})")
    print(f"Question: {query}\n")

    if mode == "enhanced":
        result = enhanced_rag_answer(vector_store, query, k=k)
        print("Confidence notes:")
        print(result["confidence_notes"])
        print("\nAnswer:")
        print(result["answer"])
        print("\nScored sources:")
        for src in result["scored_sources"]:
            print(
                f"- {src['file_name']} (page={src['page']}, chunk={src['chunk_index']}) "
                f"distance={src['distance']} confidence~{src['confidence_percent']}%"
            )
    elif mode == "summary":
        result = search_and_summarize(vector_store, query, k=k)
        print(result["summary"])
    else:
        result = basic_rag_answer(vector_store, query, k=k)
        print(result["answer"])
        print("\nSources:")
        for src in result["sources"]:
            print(f"- {src['file_name']} (page={src['page']}, chunk={src['chunk_index']})")


def run_chat(k: int = DEFAULT_TOP_K, mode: str = "basic") -> None:
    """Interactive CLI chat loop."""
    vector_store = load_or_ingest()
    print_header("INTERACTIVE RAG CHAT")
    print("Type your question and press Enter.")
    print("Commands: /mode basic|enhanced|summary, /exit\n")

    current_mode = mode
    while True:
        try:
            user_input = input("You> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting chat.")
            break

        if not user_input:
            continue
        if user_input.lower() in {"/exit", "exit", "quit", "/quit"}:
            print("Goodbye!")
            break
        if user_input.lower().startswith("/mode "):
            new_mode = user_input.split(maxsplit=1)[1].strip().lower()
            if new_mode in {"basic", "enhanced", "summary"}:
                current_mode = new_mode
                print(f"[mode] Switched to: {current_mode}")
            else:
                print("[mode] Use: /mode basic|enhanced|summary")
            continue

        try:
            if current_mode == "enhanced":
                result = enhanced_rag_answer(vector_store, user_input, k=k)
                print("\nAssistant>\n" + result["answer"])
                print("\n[confidence]\n" + result["confidence_notes"] + "\n")
            elif current_mode == "summary":
                result = search_and_summarize(vector_store, user_input, k=k)
                print("\nAssistant>\n" + result["summary"] + "\n")
            else:
                result = basic_rag_answer(vector_store, user_input, k=k)
                print("\nAssistant>\n" + result["answer"] + "\n")
        except Exception as e:
            print(f"\n[error] {e}\n")


def run_demo() -> None:
    """Run the full step-by-step demo from ingestion to generation."""
    print_header("RAG CRASH COURSE DEMO (LangChain)")
    vector_store = ingest_documents()

    demo_query = "What is Retrieval-Augmented Generation and how does this project implement it?"

    print_header("STEP 5: Retrieve relevant chunks (query -> vector search)")
    results = retrieve_similar_docs_with_scores(vector_store, demo_query, k=DEFAULT_TOP_K)
    print(f"Query: {demo_query}\n")
    print(format_docs_with_scores(results))

    # Generation step uses the configured LLM (Ollama local by default).
    print_header("STEP 6: Augment prompt and generate answer with LLM")
    try:
        basic = basic_rag_answer(vector_store, demo_query, k=DEFAULT_TOP_K)
        print("\n[BASIC RAG ANSWER]\n")
        print(basic["answer"])

        enhanced = enhanced_rag_answer(vector_store, demo_query, k=DEFAULT_TOP_K)
        print("\n[ENHANCED RAG ANSWER WITH CONFIDENCE]\n")
        print(enhanced["answer"])
        print("\nConfidence notes:")
        print(enhanced["confidence_notes"])

        summary = search_and_summarize(
            vector_store,
            "Summarize how the ingestion and retrieval pipeline works in this project.",
            k=DEFAULT_TOP_K,
        )
        print("\n[SEARCH + SUMMARIZE WORKFLOW]\n")
        print(summary["summary"])

    except Exception as e:
        print("[warning] LLM generation step skipped/failed.")
        print(f"Reason: {e}")
        print("\nYou can still use retrieval without an LLM:")
        print('  python app.py --search "your question here"')
        print("\nTo enable generation, check your LLM settings in .env (Ollama or Groq) and rerun:")
        print('  python app.py --ask "your question here"')

    print_header("DEMO COMPLETE")
    print("Next commands:")
    print('  python app.py --search "What embedding model is used?"')
    print('  python app.py --ask "How does chunking work in this project?"')
    print("  python app.py --chat")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="LangChain RAG crash course app")
    parser.add_argument("--ingest", action="store_true", help="Ingest data and rebuild the local vector store")
    parser.add_argument("--search", type=str, help="Run similarity search (no LLM)")
    parser.add_argument("--ask", type=str, help="Ask a question using RAG + LLM")
    parser.add_argument("--chat", action="store_true", help="Interactive RAG chat mode")
    parser.add_argument(
        "--mode",
        choices=["basic", "enhanced", "summary"],
        default="basic",
        help="RAG answer mode for --ask/--chat",
    )
    parser.add_argument("--k", type=int, default=DEFAULT_TOP_K, help="Number of chunks to retrieve")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.ingest:
        ingest_documents()
        return
    if args.search:
        run_search(args.search, k=args.k)
        return
    if args.ask:
        run_ask(args.ask, k=args.k, mode=args.mode)
        return
    if args.chat:
        run_chat(k=args.k, mode=args.mode)
        return

    run_demo()


if __name__ == "__main__":
    main()
