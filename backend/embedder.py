"""
embedder.py
-----------
Embedding + vector-store stage of the RAG pipeline.

  - Embeds text locally with a sentence-transformers model
    (default BAAI/bge-base-en-v1.5: 768-dim, no API key, ~440 MB download
    on first run, offline after). BGE models expect an instruction prefix
    on queries (not on passages); that is applied automatically.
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

# ──────────────────────────────────────────────
# CONFIG — absolute paths, cwd-independent (loads backend/.env)
# ──────────────────────────────────────────────
from backend.utils.file_handler import FAISS_INDEX_DIR, TOP_K, EMBEDDING_MODEL

# Loaded once at import; shared by indexing and query-time search.
_model = SentenceTransformer(EMBEDDING_MODEL)

# BGE retrieval models are trained with this instruction on the query side.
QUERY_PREFIX = (
    "Represent this sentence for searching relevant passages: "
    if "bge" in EMBEDDING_MODEL.lower() else ""
)

INDEX_FILE = os.path.join(FAISS_INDEX_DIR, "index.faiss")
METADATA_FILE = os.path.join(FAISS_INDEX_DIR, "metadata.pkl")


# ──────────────────────────────────────────────
# EMBED SINGLE TEXT
# ──────────────────────────────────────────────
def embed_text(text: str, is_query: bool = False) -> List[float]:
    """Embed one string into a unit-length vector (queries get QUERY_PREFIX)."""
    if is_query:
        text = QUERY_PREFIX + text
    return _model.encode(text, normalize_embeddings=True).tolist()


# ──────────────────────────────────────────────
# EMBED CHUNKS
# ──────────────────────────────────────────────
def embed_chunks(chunks: List[Dict[str, Any]]) -> Tuple[np.ndarray, List[Dict]]:
    """
    Embed every chunk (in batches) and collect its metadata.

    Returns (embeddings, metadata) where row i of the float32 embeddings
    array corresponds to metadata[i].
    """
    if not chunks:
        raise ValueError("No chunks to embed. Check the document text.")

    print(f"[OK] Embedding {len(chunks)} chunks with {EMBEDDING_MODEL}...")
    embeddings = _model.encode(
        [c["text"] for c in chunks],
        normalize_embeddings=True,
        batch_size=32,
        show_progress_bar=True,
    ).astype(np.float32)

    metadata = [
        {
            "text": c["text"],
            "source": c["source"],
            "page_number": c["page_number"],
            "chunk_index": c["chunk_index"],
            "chunk_on_page": c["chunk_on_page"],
        }
        for c in chunks
    ]

    print(f"[OK] Embeddings shape: {embeddings.shape}")
    return embeddings, metadata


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
    query_vector = embed_text(query, is_query=True)
    query_array = np.array([query_vector], dtype=np.float32)

    if query_array.shape[1] != index.d:
        raise RuntimeError(
            f"The saved index was built with a different embedding model "
            f"({index.d}-dim, current model is {query_array.shape[1]}-dim). "
            f"Please upload the PDF again to rebuild it."
        )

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