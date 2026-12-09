"""
main.py
-------
PolicyIQ FastAPI backend.

Endpoints:
  GET  /health  → Health check
  POST /upload  → Upload PDF, process, embed, index (replaces previous doc)
  POST /query   → Ask question, get grounded answer with sources

Run from the project root:
    python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
Interactive docs: http://127.0.0.1:8000/docs
"""

import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Some log lines (and PDF-derived text) contain non-ASCII characters.
# On Windows the default console encoding is cp1252, which raises
# UnicodeEncodeError when those lines are printed during a request. Force
# UTF-8 on stdout/stderr so logging never crashes an endpoint.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from backend.rag_pipeline import process_pdf
from backend.embedder import process_and_index
from backend.retriever import reload_index, get_index
from backend.answer_engine import generate_answer
from backend.utils.file_handler import (
    save_uploaded_file,
    CONFIDENCE_THRESHOLD,
    EMBEDDING_MODEL,
)

# Config (.env, paths, keys) is loaded by backend.utils.file_handler on import.

# ──────────────────────────────────────────────
# APP SETUP
# ──────────────────────────────────────────────

app = FastAPI(
    title="PolicyIQ API",
    description="RAG-based document QA system for insurance and policy documents",
    version="1.0.0"
)

# Allow frontend to call the API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ──────────────────────────────────────────────
# REQUEST / RESPONSE MODELS
# ──────────────────────────────────────────────

class QueryRequest(BaseModel):
    question: str


class SourceItem(BaseModel):
    page: int
    source: str
    relevance_pct: int
    excerpt: str


class QueryResponse(BaseModel):
    question: str
    answer: str
    found: bool
    confidence_pct: int
    sources: list
    error: str | None = None


class UploadResponse(BaseModel):
    filename: str
    chunks_created: int
    message: str


class HealthResponse(BaseModel):
    status: str
    version: str
    confidence_threshold: float
    embedding_model: str
    document: dict | None = None


# ──────────────────────────────────────────────
# ENDPOINTS
# ──────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse)
def health_check():
    """
    Health check endpoint.
    Also reports the active confidence threshold and embedding model, so
    the UI can display the same threshold the backend enforces.
    """
    return {
        "status": "ok",
        "version": "1.0.0",
        "confidence_threshold": CONFIDENCE_THRESHOLD,
        "embedding_model": EMBEDDING_MODEL,
        "document": _indexed_document(),
    }


def _indexed_document():
    """Filename and chunk count of the currently indexed PDF, or None."""
    try:
        _, metadata = get_index()
    except Exception:
        return None
    if not metadata:
        return None
    return {"filename": metadata[0]["source"], "chunks": len(metadata)}


@app.post("/upload", response_model=UploadResponse)
def upload_pdf(file: UploadFile = File(...)):
    """
    Upload a PDF file and build the FAISS index.

    Steps:
    1. Validate file is a PDF
    2. Save to disk
    3. Extract text and chunk
    4. Embed chunks and build FAISS index
    5. Reload in-memory index
    6. Return chunk count

    This endpoint is called once per document.
    After upload, use /query to ask questions.

    Deliberately a plain (non-async) endpoint: FastAPI runs it in a worker
    thread, so CPU-heavy embedding doesn't block /health or /query.
    """

    # Validate file type
    if not file.filename.endswith(".pdf"):
        raise HTTPException(
            status_code=400,
            detail="Only PDF files are supported. Please upload a .pdf file."
        )

    # Read file bytes
    file_bytes = file.file.read()

    if len(file_bytes) == 0:
        raise HTTPException(
            status_code=400,
            detail="Uploaded file is empty."
        )

    if len(file_bytes) > 50 * 1024 * 1024:  # 50MB limit
        raise HTTPException(
            status_code=400,
            detail="File too large. Maximum size is 50MB."
        )

    # Save to disk
    try:
        file_path = save_uploaded_file(file_bytes, file.filename)
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to save file: {str(e)}"
        )

    # Process PDF → chunks
    try:
        chunks = process_pdf(file_path)
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to process PDF: {str(e)}"
        )

    if not chunks:
        raise HTTPException(
            status_code=422,
            detail="Could not extract text from PDF. The file may be scanned or image-based."
        )

    # Embed + index
    try:
        process_and_index(chunks)
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to build index: {str(e)}"
        )

    # Reload in-memory index so /query uses the new index immediately
    try:
        reload_index()
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to reload index: {str(e)}"
        )

    return {
        "filename": file.filename,
        "chunks_created": len(chunks),
        "message": f"Successfully processed '{file.filename}'. {len(chunks)} chunks indexed. Ready for queries."
    }


@app.post("/query", response_model=QueryResponse)
def query_document(request: QueryRequest):
    """
    Ask a question about the uploaded document.

    Returns:
    - answer: grounded answer from the document
    - found: whether relevant content was found
    - confidence_pct: retrieval confidence score
    - sources: page numbers and excerpts supporting the answer
    - error: any error message

    If no document is uploaded yet, returns an appropriate message.
    If question is not answerable from the document, returns "not found".
    """

    # Validate question
    if not request.question or not request.question.strip():
        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty."
        )

    if len(request.question) > 500:
        raise HTTPException(
            status_code=400,
            detail="Question too long. Maximum 500 characters."
        )

    # Generate answer
    try:
        result = generate_answer(request.question.strip())
    except FileNotFoundError:
        raise HTTPException(
            status_code=404,
            detail="No document has been uploaded yet. Please upload a PDF first using /upload."
        )
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to generate answer: {str(e)}"
        )

    return {
        "question":       result["question"],
        "answer":         result["answer"],
        "found":          result["found"],
        "confidence_pct": result["confidence_pct"],
        "sources":        result["sources"],
        "error":          result.get("error")
    }