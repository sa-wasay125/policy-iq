"""
tests/test_integration.py
-------------------------
Integration & edge-case tests for the PolicyIQ API.

Runs the real FastAPI app in-process via TestClient, exercising the full
RAG pipeline (PDF -> chunks -> embeddings -> FAISS -> retrieve -> LLM) plus
input-validation and hallucination-gate edge cases.

Run from the project root:
    pytest -v

Notes:
- The valid-upload fixture rebuilds the real FAISS index from the sample
  policy, so after the suite runs the index holds the real document.
- Edge-case uploads (non-PDF, empty, oversized, text-less) are all rejected
  *before* indexing, so they never touch the on-disk index.
- Retrieval/validation assertions are deterministic. Assertions that depend
  on the Groq LLM are skipped gracefully if the call returns an error
  (e.g. an invalid key or a decommissioned model), so the suite still
  verifies the pipeline end-to-end without being flaky on credentials.
"""

import io
import os

import pytest
from fastapi.testclient import TestClient
from pypdf import PdfWriter

from backend.main import app
from backend.utils.file_handler import PROJECT_ROOT, CONFIDENCE_THRESHOLD

SAMPLE_PDF = PROJECT_ROOT / "docs" / "sample_policy.pdf"
THRESHOLD_PCT = int(CONFIDENCE_THRESHOLD * 100)


# ──────────────────────────────────────────────
# FIXTURES
# ──────────────────────────────────────────────
@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


@pytest.fixture(scope="module")
def indexed(client):
    """Upload the real policy once; downstream query tests depend on this."""
    assert SAMPLE_PDF.exists(), f"missing fixture PDF: {SAMPLE_PDF}"
    with open(SAMPLE_PDF, "rb") as f:
        resp = client.post(
            "/upload",
            files={"file": ("sample_policy.pdf", f.read(), "application/pdf")},
        )
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["chunks_created"] > 0
    return data


def _blank_pdf_bytes() -> bytes:
    """A structurally valid PDF with a page but no extractable text."""
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


# ──────────────────────────────────────────────
# HEALTH
# ──────────────────────────────────────────────
def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


# ──────────────────────────────────────────────
# UPLOAD — edge cases (all rejected before indexing)
# ──────────────────────────────────────────────
def test_upload_rejects_non_pdf(client):
    r = client.post("/upload", files={"file": ("notes.txt", b"hello", "text/plain")})
    assert r.status_code == 400
    assert "pdf" in r.json()["detail"].lower()


def test_upload_rejects_empty_file(client):
    r = client.post("/upload", files={"file": ("empty.pdf", b"", "application/pdf")})
    assert r.status_code == 400
    assert "empty" in r.json()["detail"].lower()


def test_upload_rejects_oversized_file(client):
    big = b"%PDF-1.4\n" + b"0" * (50 * 1024 * 1024 + 1)  # just over 50 MB
    r = client.post("/upload", files={"file": ("big.pdf", big, "application/pdf")})
    assert r.status_code == 400
    assert "large" in r.json()["detail"].lower()


def test_upload_rejects_textless_pdf(client):
    r = client.post(
        "/upload",
        files={"file": ("blank.pdf", _blank_pdf_bytes(), "application/pdf")},
    )
    assert r.status_code == 422
    assert "extract" in r.json()["detail"].lower()


# ──────────────────────────────────────────────
# UPLOAD — happy path
# ──────────────────────────────────────────────
def test_upload_valid_policy(indexed):
    assert indexed["filename"] == "sample_policy.pdf"
    assert indexed["chunks_created"] >= 100  # ~261 for the sample policy


# ──────────────────────────────────────────────
# QUERY — validation edge cases
# ──────────────────────────────────────────────
def test_query_rejects_empty(client):
    r = client.post("/query", json={"question": ""})
    assert r.status_code == 400


def test_query_rejects_whitespace(client):
    r = client.post("/query", json={"question": "   "})
    assert r.status_code == 400


def test_query_rejects_too_long(client):
    r = client.post("/query", json={"question": "x" * 501})
    assert r.status_code == 400


def test_query_rejects_missing_field(client):
    r = client.post("/query", json={})
    assert r.status_code == 422


# ──────────────────────────────────────────────
# QUERY — hallucination gate (deterministic, no LLM call)
# ──────────────────────────────────────────────
def test_query_offtopic_is_rejected(client, indexed):
    r = client.post("/query", json={"question": "Who is the CEO of Apple?"})
    assert r.status_code == 200
    body = r.json()
    assert body["found"] is False
    assert body["confidence_pct"] < THRESHOLD_PCT
    assert body["sources"] == []
    assert "not found" in body["answer"].lower()


# ──────────────────────────────────────────────
# QUERY — grounded end-to-end
# ──────────────────────────────────────────────
def test_query_grounded_retrieval(client, indexed):
    """Retrieval-level assertions are deterministic (no LLM dependency)."""
    r = client.post(
        "/query", json={"question": "What is the grace period for premium payment?"}
    )
    assert r.status_code == 200
    body = r.json()
    # The policy clearly contains this, so retrieval must clear the threshold.
    assert body["confidence_pct"] >= THRESHOLD_PCT

    if body.get("error"):
        pytest.skip(f"LLM unavailable, retrieval verified only: {body['error']}")

    # LLM answered: verify grounding + source attribution.
    assert body["found"] is True
    assert body["sources"], "grounded answer must cite sources"
    assert all("page" in s and "relevance_pct" in s for s in body["sources"])
    assert len(body["answer"]) > 0


def test_query_broad_question_is_answered(client, indexed):
    """Broad questions must be answered (via query expansion), not refused."""
    r = client.post("/query", json={"question": "What are the main exclusions?"})
    assert r.status_code == 200
    body = r.json()
    assert body["confidence_pct"] >= THRESHOLD_PCT

    if body.get("error"):
        pytest.skip(f"LLM unavailable, retrieval verified only: {body['error']}")

    assert body["found"] is True
    assert body["sources"], "broad answer must cite sources"
    assert len(body["answer"]) > 100


def test_health_reports_threshold(client):
    body = client.get("/health").json()
    assert body["confidence_threshold"] == CONFIDENCE_THRESHOLD
    assert body["embedding_model"]


def test_query_response_schema(client, indexed):
    r = client.post("/query", json={"question": "What is covered under room rent?"})
    assert r.status_code == 200
    body = r.json()
    for key in ("question", "answer", "found", "confidence_pct", "sources"):
        assert key in body
    assert isinstance(body["confidence_pct"], int)
    assert isinstance(body["sources"], list)
