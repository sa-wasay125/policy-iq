"""
file_handler.py
---------------
Single configuration authority for PolicyIQ.

Every other module imports its settings from here, so this file:
  - resolves PROJECT_ROOT and loads backend/.env explicitly (cwd-independent)
  - exposes absolute UPLOAD_DIR / FAISS_INDEX_DIR paths
  - exposes RAG settings (chunk size/overlap, TOP_K, CONFIDENCE_THRESHOLD,
    EMBEDDING_MODEL)
  - exposes GROQ_API_KEY and GROQ_MODEL
  - repairs a broken SSL_CERT_FILE (conda-on-Windows quirk) before any
    HTTPS client is created
  - provides small helpers for saving uploaded files
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# ──────────────────────────────────────────────
# PROJECT ROOT + ENV (cwd-independent)
# ──────────────────────────────────────────────
# This file lives at <root>/backend/utils/file_handler.py, so the project
# root is two directories up. Resolving everything against this means the app
# works no matter which directory uvicorn/streamlit is launched from.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
ENV_PATH = PROJECT_ROOT / "backend" / ".env"

# Load backend/.env explicitly. A bare load_dotenv() searches from the current
# working directory upward and silently misses backend/.env when the server is
# started from the repo root.
load_dotenv(ENV_PATH)

# Some conda-on-Windows activations set SSL_CERT_FILE to a path that does not
# exist in this environment, which makes httpx (used by the Groq client) fail
# with FileNotFoundError at client init. If the configured cert bundle is
# missing, fall back to certifi's bundle so TLS keeps working.
_ssl_cert = os.environ.get("SSL_CERT_FILE")
if _ssl_cert and not os.path.exists(_ssl_cert):
    try:
        import certifi
        os.environ["SSL_CERT_FILE"] = certifi.where()
    except Exception:
        os.environ.pop("SSL_CERT_FILE", None)


def _abs_path(value: str) -> str:
    """Resolve a path from .env to an absolute path under PROJECT_ROOT."""
    p = Path(value)
    return str(p if p.is_absolute() else PROJECT_ROOT / p)


# Paths (always absolute)
UPLOAD_DIR = _abs_path(os.getenv("UPLOAD_DIR", "data/uploads"))
FAISS_INDEX_DIR = _abs_path(os.getenv("FAISS_INDEX_DIR", "data/faiss_index"))

# RAG settings
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 500))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 50))
TOP_K = int(os.getenv("TOP_K", 5))
# Upper bound on passages sent to the LLM after query expansion.
MAX_CONTEXT_CHUNKS = int(os.getenv("MAX_CONTEXT_CHUNKS", 10))
CONFIDENCE_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", 0.45))

# Embedding model (sentence-transformers id). The threshold above is
# calibrated for this model — change both together.
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-base-en-v1.5")

# API key (secret — lives only in backend/.env, never in git)
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# LLM model id (Groq). Configurable so a provider lineup change needs no code
# edit — just update GROQ_MODEL in backend/.env.
GROQ_MODEL = os.getenv("GROQ_MODEL", "qwen/qwen3.8-27b")


def ensure_dirs():
    """Create required directories if they don't exist."""
    os.makedirs(UPLOAD_DIR, exist_ok=True)
    os.makedirs(FAISS_INDEX_DIR, exist_ok=True)


def save_uploaded_file(file_bytes: bytes, filename: str) -> str:
    """
    Save raw bytes of an uploaded file to the uploads directory.

    The filename is reduced to its basename so a crafted name such as
    "../../evil.pdf" cannot escape UPLOAD_DIR.

    Returns the absolute path where the file was saved.
    """
    ensure_dirs()
    safe_name = Path(filename).name
    save_path = os.path.join(UPLOAD_DIR, safe_name)

    with open(save_path, "wb") as f:
        f.write(file_bytes)

    print(f"[OK] File saved: {save_path}")
    return save_path


def get_upload_path(filename: str) -> str:
    """Return the full path for a given filename in uploads dir."""
    return os.path.join(UPLOAD_DIR, Path(filename).name)


def file_exists(filename: str) -> bool:
    """Check if a file already exists in uploads dir."""
    return os.path.exists(get_upload_path(filename))


if __name__ == "__main__":
    ensure_dirs()
    print(f"[OK] Upload dir     : {UPLOAD_DIR}")
    print(f"[OK] FAISS index dir: {FAISS_INDEX_DIR}")
    print(f"[OK] Chunk size     : {CHUNK_SIZE}")
    print(f"[OK] Top-K          : {TOP_K}")
    print(f"[OK] Confidence     : {CONFIDENCE_THRESHOLD}")
    print(f"[OK] Embedding model: {EMBEDDING_MODEL}")
    print(f"[OK] Groq model     : {GROQ_MODEL}")
    print(f"[OK] Groq key loaded: {'Yes' if GROQ_API_KEY else 'NO - CHECK backend/.env'}")
