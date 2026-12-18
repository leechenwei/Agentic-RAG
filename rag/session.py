"""Per-session state container.

Each Streamlit user (each browser session) gets isolated:
  - ChromaDB client (in-memory)  — their documents
  - BM25 cache                    — their lexical index
  - API key                       — their Gemini credentials (never persisted)
  - Golden dataset                — their eval Q&A pairs
  - Eval history                  — their past evaluation runs

This module abstracts away Streamlit so `rag/` and `eval/` don't import
streamlit directly. Tests / CLI get a module-global fallback session.
"""
from __future__ import annotations

import os
import threading
import uuid

import chromadb
from chromadb.utils import embedding_functions

EMBED_MODEL = "all-MiniLM-L6-v2"
COLLECTION_NAME = "docs"

# Single shared session for tests, CLI, and other non-Streamlit contexts.
_fallback_session: dict | None = None


def _new_session() -> dict:
    """Initialize all per-session state for a new user."""
    return {
        "session_id": uuid.uuid4().hex[:8],
        "chroma_client": chromadb.EphemeralClient(),
        "bm25_cache": None,
        "api_key": None,
        "golden_dataset": [],
        "eval_history": [],
    }


def get_session() -> dict:
    """Return the active session state.

    Inside Streamlit: state scoped to the user's browser tab via session_state.
    Outside Streamlit: a single module-global session for tests / CLI.
    """
    try:
        import streamlit as st
        # Accessing session_state outside a Streamlit script run raises.
        if "rag_session" not in st.session_state:
            st.session_state["rag_session"] = _new_session()
        return st.session_state["rag_session"]
    except Exception:
        global _fallback_session
        if _fallback_session is None:
            _fallback_session = _new_session()
        return _fallback_session


def reset_session() -> None:
    """Re-initialize the current session (used by 'reset' buttons in the UI)."""
    try:
        import streamlit as st
        st.session_state["rag_session"] = _new_session()
        return
    except Exception:
        global _fallback_session
        _fallback_session = _new_session()


_embed_lock = threading.Lock()
_embed_fn = None


def get_embedding_function():
    """Load the embedding model once per process, shared by every session.

    The model is loaded from local files first: with the model on disk this
    takes ~0.5s, while the default online load spends ~6s on Hugging Face Hub
    checks. The online load runs only on a fresh host, to download the model.
    The lock makes a warm-up thread and a user request share one load.
    """
    global _embed_fn
    with _embed_lock:
        if _embed_fn is None:
            ef = embedding_functions.SentenceTransformerEmbeddingFunction
            try:
                _embed_fn = ef(model_name=EMBED_MODEL, local_files_only=True)
            except OSError:
                _embed_fn = ef(model_name=EMBED_MODEL)
        return _embed_fn


def embedding_model_loaded() -> bool:
    return _embed_fn is not None


def get_collection():
    """Get the user's Chroma collection (creates it if needed)."""
    client = get_session()["chroma_client"]
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=get_embedding_function(),
        metadata={"hnsw:space": "cosine"},
    )


# ---------------------------------------------------------------------------
# Gemini API key — BYOK (Bring Your Own Key)
# ---------------------------------------------------------------------------

class MissingAPIKey(RuntimeError):
    """Raised when an LLM call is attempted with no Gemini API key set.
    The Streamlit UI catches this and shows a friendly sidebar prompt."""


def get_api_key() -> str | None:
    """Return the active Gemini key. Session takes precedence over env var
    so a logged-in user always uses their own key; env var is a local-dev
    convenience that won't override a user's choice."""
    return get_session().get("api_key") or os.environ.get("GEMINI_API_KEY")


def set_api_key(key: str | None) -> None:
    """Store (or clear) the session's Gemini API key. Never persisted to disk."""
    get_session()["api_key"] = (key or "").strip() or None


def require_api_key() -> str:
    """Return the API key or raise MissingAPIKey with a clear message."""
    key = get_api_key()
    if not key:
        raise MissingAPIKey(
            "No Gemini API key set. Paste your key in the sidebar to enable "
            "chat and agent-based evaluation. Get a free key at "
            "https://aistudio.google.com/apikey"
        )
    return key
