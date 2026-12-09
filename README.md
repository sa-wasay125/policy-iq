# PolicyIQ

**Ask questions about an insurance policy PDF and get answers that come only from the document, with page citations.**

PolicyIQ is a Retrieval-Augmented Generation (RAG) system for insurance and policy documents. You upload a policy PDF and ask questions in plain English. Each answer:

- is grounded **strictly in the uploaded document**,
- cites the **page numbers** and shows the **source passages** it used,
- carries a **retrieval-confidence score**, and
- is **refused** with *"This information was not found in the document."* when the document doesn't contain the answer.

The design goal is **zero hallucination**. A two-layer gate makes sure the model never answers from its own general knowledge.

---

## Architecture

```mermaid
flowchart LR
    subgraph Ingestion["Ingestion  (POST /upload)"]
        A[Policy PDF] --> B[PyPDF<br/>page-by-page text]
        B --> C[Clean text]
        C --> D[RecursiveCharacterTextSplitter<br/>500 chars / 50 overlap<br/>+ page metadata]
        D --> E[all-MiniLM-L6-v2<br/>384-dim embeddings]
        E --> F[(FAISS IndexFlatIP<br/>+ metadata.pkl)]
    end

    subgraph Query["Query  (POST /query)"]
        Q[User question] --> QE[Embed question]
        QE --> S[Top-K cosine search]
        F --> S
        S --> G1{Layer 1<br/>best score ≥ 0.35?}
        G1 -- no --> NF[Not found in document]
        G1 -- yes --> P[Grounded prompt<br/>context + page tags]
        P --> L[Groq LLM]
        L --> G2{Layer 2<br/>LLM self-check:<br/>refusal detected?}
        G2 -- yes --> NF
        G2 -- no --> ANS[Answer + confidence<br/>+ pages + excerpts]
    end

    UI[Streamlit UI] <--> API[FastAPI]
    API --- Ingestion
    API --- Query
```

### The two-layer hallucination gate

| Layer | Where | What it does |
|---|---|---|
| **1. Retrieval confidence** | `retriever.py` | Chunks are scored by cosine similarity. If no chunk reaches `CONFIDENCE_THRESHOLD` (0.35), the LLM is **never called** and the request returns "not found" immediately. Off-topic questions such as *"Who is the CEO of Apple?"* stop here. |
| **2. LLM self-check** | `answer_engine.py` | Relevant context still may not contain the answer. The prompt tells the model to answer only from the supplied context and otherwise reply with an exact refusal sentence. That reply (and common paraphrases) is detected, and the answer is returned with `found: false` and no sources. |

Every context chunk sent to the LLM is tagged `[Source: file | Page: N | Relevance: X%]`, so the model can cite page numbers. The API also returns the supporting passages so a user can check the answer.

---

## Tech stack

| Layer | Choice | Why |
|---|---|---|
| PDF parsing | **PyPDF** | Page-by-page extraction keeps page numbers available for citations |
| Chunking | **LangChain RecursiveCharacterTextSplitter** (500 / 50) | Splits on paragraph → sentence → word boundaries; the overlap keeps answers that straddle a boundary |
| Embeddings | **sentence-transformers `all-MiniLM-L6-v2`** | Runs locally, 384-dim, no API key or cost, works offline after first download |
| Vector store | **FAISS `IndexFlatIP`** | Exact search; with normalised vectors, inner product = cosine similarity |
| LLM | **Groq** (`qwen/qwen3.8-27b`, configurable) | Fast inference, temperature 0.1 for deterministic, grounded answers |
| API | **FastAPI** | `/health`, `/upload`, `/query`, auto-generated OpenAPI docs |
| UI | **Streamlit** | Chat interface, confidence bar, expandable source panel |
| Tests | **pytest** + FastAPI `TestClient` | 13 integration tests over the real pipeline |

---

## Project structure

```
policy-iq/
├── backend/
│   ├── main.py              FastAPI app: /health, /upload, /query
│   ├── rag_pipeline.py      PDF → clean text → chunks (with page metadata)
│   ├── embedder.py          Embeddings + FAISS build / save / load / search
│   ├── retriever.py         Confidence filter, context builder, source formatting
│   ├── answer_engine.py     Groq call + two-layer hallucination gate
│   ├── utils/
│   │   └── file_handler.py  Single config authority (.env, paths, settings)
│   └── .env                 Local secrets (git-ignored, see Setup)
├── frontend/
│   └── app.py               Streamlit UI
├── tests/
│   └── test_integration.py  End-to-end + edge-case tests
├── docs/
│   └── sample_policy.pdf    Sample 27-page health insurance policy
├── data/                    Runtime data (git-ignored)
│   ├── uploads/             Uploaded PDFs
│   └── faiss_index/         index.faiss + metadata.pkl
├── conftest.py
└── requirements.txt
```

---

## Setup

### 1. Prerequisites
- Python 3.10 (a conda environment is recommended)
- A free **Groq API key**: <https://console.groq.com/keys>

### 2. Install

```bash
git clone https://github.com/sa-wasay125/policy-iq.git
cd policy-iq

conda create -n policyiq python=3.10 -y
conda activate policyiq
pip install -r requirements.txt
```

The embedding model (~90 MB) downloads automatically the first time the backend starts.

### 3. Configure

Create `backend/.env`:

```ini
GROQ_API_KEY=your-groq-api-key
GROQ_MODEL=qwen/qwen3.8-27b

UPLOAD_DIR=data/uploads
FAISS_INDEX_DIR=data/faiss_index
CHUNK_SIZE=500
CHUNK_OVERLAP=50
TOP_K=5
CONFIDENCE_THRESHOLD=0.35
```

Relative paths are resolved against the project root, so it doesn't matter which directory you launch from.

### 4. Run

Start the API (terminal 1, from the project root):

```bash
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Start the UI (terminal 2):

```bash
streamlit run frontend/app.py
```

Open <http://localhost:8501>, upload `docs/sample_policy.pdf` from the sidebar, and start asking questions. Interactive API docs are at <http://127.0.0.1:8000/docs>.

---

## Using the API directly

**Upload a document** (replaces any previously indexed document):

```bash
curl -X POST http://127.0.0.1:8000/upload \
     -F "file=@docs/sample_policy.pdf"
```

```json
{
  "filename": "sample_policy.pdf",
  "chunks_created": 261,
  "message": "Successfully processed 'sample_policy.pdf'. 261 chunks indexed. Ready for queries."
}
```

**Ask a question:**

```bash
curl -X POST http://127.0.0.1:8000/query \
     -H "Content-Type: application/json" \
     -d '{"question": "What is the grace period for premium payment?"}'
```

Response shape (abridged; for this question the sample policy retrieves passages from pages 3, 6, 15 and 17, with a top score of 65%):

```json
{
  "question": "What is the grace period for premium payment?",
  "answer": "…answer drawn from the policy, citing its page numbers…",
  "found": true,
  "confidence_pct": 65,
  "sources": [
    { "page": 15, "source": "sample_policy.pdf", "relevance_pct": 65, "excerpt": "…" }
  ],
  "error": null
}
```

An off-topic question such as *"Who is the CEO of Apple?"* scores about 24%, below the 35% threshold. It returns `"found": false`, the fixed answer *"This information was not found in the document."* and an empty `sources` list.

### Validation rules
| Case | Result |
|---|---|
| Non-PDF, empty or > 50 MB upload | `400` |
| PDF with no extractable text (scanned/image-only) | `422` |
| Empty / whitespace-only question | `400` |
| Question longer than 500 characters | `400` |
| Missing `question` field | `422` |

---

## Configuration reference

| Variable | Default | Description |
|---|---|---|
| `GROQ_API_KEY` | — (required) | Groq API key. The API refuses to start without it. |
| `GROQ_MODEL` | `qwen/qwen3.8-27b` | Groq model id. Change it here if Groq retires a model. |
| `CONFIDENCE_THRESHOLD` | `0.35` | Minimum cosine similarity for a chunk to count as evidence (Layer 1). |
| `TOP_K` | `5` | Chunks retrieved per question. |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `500` / `50` | Chunking parameters (characters). |
| `UPLOAD_DIR` / `FAISS_INDEX_DIR` | `data/uploads` / `data/faiss_index` | Storage locations (relative to project root). |
| `POLICYIQ_API_URL` | `http://127.0.0.1:8000` | Backend URL used by the Streamlit UI (can also be changed in the sidebar). |

Settings are read at import time, so **restart uvicorn after editing `.env`**.

---

## Testing

```bash
pytest -v
```

The suite has 13 integration tests. It runs the real FastAPI app in-process and covers:

- health check
- upload validation (non-PDF, empty, oversized, text-less PDF)
- a real upload of the sample policy (full PDF → chunks → embeddings → FAISS pipeline)
- query validation (empty, whitespace, too long, missing field)
- the hallucination gate: an off-topic question must be refused with no sources
- grounded retrieval: a policy question must clear the confidence threshold and cite pages
- the response schema

LLM-dependent assertions are skipped (not failed) if the Groq call errors, for example with an invalid key, so the retrieval pipeline is still verified. The full run takes about a minute because it loads the model and computes real embeddings.

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| `GROQ_API_KEY is not set` on startup | Create `backend/.env` (see Setup). |
| Answers return a `404 model not found` error | Groq retired the model. List current models with `Groq().models.list()` and update `GROQ_MODEL`. Avoid `gpt-oss-*` models, which put the answer in a separate reasoning channel. |
| `FileNotFoundError` from httpx / TLS errors on Windows + conda | Handled automatically: if `SSL_CERT_FILE` points to a missing file, PolicyIQ falls back to `certifi`'s bundle. |
| "No document indexed yet" | Upload a PDF first via the UI or `/upload`. |
| UI shows "API not reachable" | Start uvicorn first, and check the API URL in the sidebar's settings. |

---

## Limitations & next steps

- **One document at a time**: each upload replaces the index. Multi-document collections with per-document filtering would be the next step.
- **Text-based PDFs only**: scanned PDFs are rejected. OCR (e.g. Tesseract) could be added at the ingestion stage.
- **Keyword-based refusal detection** in Layer 2. A structured-output or NLI-based faithfulness check would be stricter.
- **Dense retrieval only**: hybrid BM25 + dense search and a cross-encoder re-ranker would improve recall on exact policy terms such as clause numbers.

---

## Author

**sa-wasay125**: [github.com/sa-wasay125](https://github.com/sa-wasay125)
