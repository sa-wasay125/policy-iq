"""
embedder.py
-----------
Embedding + vector-store stage of the RAG pipeline.

  - Embeds text locally with sentence-transformers all-MiniLM-L6-v2
    (384-dim, no API key, ~90 MB download on first run, offline after)
  - Builds a FAISS IndexFlatIP over L2-normalised vectors, so the inner
    product equals cosine similarity and scores fall in [-1, 1]
  - Persists the index (index.faiss) and chunk metadata (metadata.pkl)
  - Searches the index for the top-K chunks closest to a query
"""

import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import pickle
from typing import List, Dict, Any, Tuple
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
from tqdm import tqdm

# ──────────────────────────────────────────────
# CONFIG — absolute paths, cwd-independent (loads backend/.env)
# ──────────────────────────────────────────────
from backend.utils.file_handler import FAISS_INDEX_DIR, TOP_K

# Loaded once at import; shared by indexing and query-time search.
_model = SentenceTransformer("all-MiniLM-L6-v2")

INDEX_FILE = os.path.join(FAISS_INDEX_DIR, "index.faiss")
METADATA_FILE = os.path.join(FAISS_INDEX_DIR, "metadata.pkl")


# ──────────────────────────────────────────────
# EMBED SINGLE TEXT
# ──────────────────────────────────────────────
def embed_text(text: str) -> List[float]:
    """Embed one string into a unit-length 384-dim vector."""
    return _model.encode(text, normalize_embeddings=True).tolist()


# ──────────────────────────────────────────────
# EMBED CHUNKS
# ──────────────────────────────────────────────
def embed_chunks(chunks: List[Dict[str, Any]]) -> Tuple[np.ndarray, List[Dict]]:
    """
    Embed every chunk and collect its metadata.

    Returns (embeddings, metadata) where row i of the float32 embeddings
    array corresponds to metadata[i]. A chunk that fails to embed is
    skipped (and logged) rather than aborting the whole document.
    """
    embeddings = []
    metadata = []

    print(f"[OK] Embedding {len(chunks)} chunks...")

    for chunk in tqdm(chunks):
        try:
            vector = embed_text(chunk["text"])
            embeddings.append(vector)

            metadata.append({
                "text": chunk["text"],
                "source": chunk["source"],
                "page_number": chunk["page_number"],
                "chunk_index": chunk["chunk_index"],
                "chunk_on_page": chunk["chunk_on_page"]
            })


        except Exception as e:
            print(f"[!] Chunk {chunk['chunk_index']} failed: {e}")

    if len(embeddings) == 0:
        raise ValueError("No embeddings created. Check the document text and embedding model.")

    embeddings_array = np.array(embeddings, dtype=np.float32)
    print(f"[OK] Embeddings shape: {embeddings_array.shape}")

    return embeddings_array, metadata


# ──────────────────────────────────────────────
# BUILD FAISS INDEX
# ──────────────────────────────────────────────
def build_faiss_index(embeddings: np.ndarray):
    """
    Build an exact (brute-force) inner-product FAISS index.

    Vectors are L2-normalised first, so inner product == cosine similarity.
    Flat search is exact and fast enough for a single policy document
    (hundreds of chunks).
    """
    if embeddings.size == 0:
        raise ValueError("Empty embeddings")

    dimension = embeddings.shape[1]

    faiss.normalize_L2(embeddings)

    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings)

    print(f"[OK] FAISS index built ({index.ntotal} vectors)")

    return index


# ──────────────────────────────────────────────
# SAVE INDEX
# ──────────────────────────────────────────────
def save_index(index, metadata):
    """Write the FAISS index and its chunk metadata to FAISS_INDEX_DIR."""
    os.makedirs(FAISS_INDEX_DIR, exist_ok=True)

    faiss.write_index(index, INDEX_FILE)

    with open(METADATA_FILE, "wb") as f:
        pickle.dump(metadata, f)

    print("[OK] Index + metadata saved")


# ──────────────────────────────────────────────
# LOAD INDEX
# ──────────────────────────────────────────────
def load_index():
    """
    Load the FAISS index and metadata from disk.

    Raises FileNotFoundError / RuntimeError if no document has been indexed.
    """
    index = faiss.read_index(INDEX_FILE)

    with open(METADATA_FILE, "rb") as f:
        metadata = pickle.load(f)

    return index, metadata


# ──────────────────────────────────────────────
# SEARCH
# ──────────────────────────────────────────────
def search_index(query: str, index, metadata, top_k=TOP_K):
    """
    Return the top_k chunks most similar to `query`.

    Each result is a copy of the chunk's metadata plus a "score" key
    (cosine similarity, higher is better), ordered best-first.
    """
    query_vector = embed_text(query)
    query_array = np.array([query_vector], dtype=np.float32)

    faiss.normalize_L2(query_array)

    scores, indices = index.search(query_array, top_k)

    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx == -1:
            continue

        result = metadata[idx].copy()
        result["score"] = float(score)
        results.append(result)

    return results


# ──────────────────────────────────────────────
# FULL PIPELINE
# ──────────────────────────────────────────────
def process_and_index(chunks):
    """Embed chunks, build the FAISS index and save it (replaces any previous index)."""
    embeddings, metadata = embed_chunks(chunks)
    index = build_faiss_index(embeddings)
    save_index(index, metadata)

    print("\n[OK] DONE - Ready for queries")


# ──────────────────────────────────────────────
# TEST RUN
# ──────────────────────────────────────────────
if __name__ == "__main__":
    # Run from the project root:  python -m backend.embedder
    from backend.rag_pipeline import process_pdf
    from backend.utils.file_handler import PROJECT_ROOT

    TEST_PDF = str(PROJECT_ROOT / "docs" / "sample_policy.pdf")

    print("\nSTEP 1 - PDF Processing")
    chunks = process_pdf(TEST_PDF)

    print("\nSTEP 2 - Embedding")
    process_and_index(chunks)

    print("\nSTEP 3 - Search Test")

    index, metadata = load_index()

    results = search_index("claim limit", index, metadata)

    for r in results:
        print("\n---")
        print("Page:", r["page_number"])
        print("Score:", r["score"])
        print("Text:", r["text"][:100])