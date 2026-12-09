<p align="center">
  <img src="docs/banner.png" alt="PolicyIQ: read the fine print, faster." width="100%">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.10-1C232B?style=flat-square&logo=python&logoColor=white" alt="Python 3.10">
  <img src="https://img.shields.io/badge/FastAPI-0.115-1F5C4A?style=flat-square&logo=fastapi&logoColor=white" alt="FastAPI">
  <img src="https://img.shields.io/badge/Streamlit-1.38-1F5C4A?style=flat-square&logo=streamlit&logoColor=white" alt="Streamlit">
  <img src="https://img.shields.io/badge/vector_store-FAISS-1F5C4A?style=flat-square" alt="FAISS">
  <img src="https://img.shields.io/badge/LLM-Groq-1F5C4A?style=flat-square" alt="Groq">
  <img src="https://img.shields.io/badge/tests-13_passing-1F5C4A?style=flat-square&logo=pytest&logoColor=white" alt="13 tests passing">
</p>

<p align="center">
  <a href="#how-it-works">How it works</a> &nbsp;·&nbsp;
  <a href="#quick-start">Quick start</a> &nbsp;·&nbsp;
  <a href="#api">API</a> &nbsp;·&nbsp;
  <a href="#testing">Testing</a> &nbsp;·&nbsp;
  <a href="#design-decisions">Design decisions</a>
</p>

---

Insurance policies are long, dense and full of definitions that change the meaning of everything around them. General-purpose chatbots answer policy questions confidently, and often wrongly, because they fill gaps from what policies *usually* say.

**PolicyIQ only answers from the document you give it.** Upload a policy PDF, ask a question in plain English, and every answer comes with:

- **the page numbers** it was drawn from,
- **the exact source passages**, so you can check the wording yourself,
- **a retrieval-match score**, shown against the evidence threshold,
- and **a refusal** when the policy doesn't cover the question.

<br>

<p align="center">
  <img src="docs/screenshots/answer.png" alt="An answered question with match score and cited pages" width="100%">
</p>

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/screenshots/sources.png" alt="Expanded source passages">
      <p align="center"><sub><b>Every claim is traceable.</b> Expand an answer to read the retrieved passages, each with its page and match score.</sub></p>
    </td>
    <td width="50%" valign="top">
      <img src="docs/screenshots/refusal.png" alt="An off-topic question being refused">
      <p align="center"><sub><b>It knows when to stop.</b> An off-topic question scores 23%, below the 35% threshold, so the LLM is never called.</sub></p>
    </td>
  </tr>
</table>

---

## How it works

PolicyIQ is a retrieval-augmented generation (RAG) pipeline with **two independent gates** between a question and an answer.

```mermaid
flowchart LR
    subgraph ingest["Ingestion · POST /upload"]
        direction TB
        A["Policy PDF"] --> B["PyPDF<br/>text per page"]
        B --> C["Clean + chunk<br/>500 chars, 50 overlap<br/>page number kept"]
        C --> D["all-MiniLM-L6-v2<br/>384-dim, local"]
        D --> E[("FAISS index<br/>+ metadata")]
    end

    subgraph answer["Answering · POST /query"]
        direction TB
        Q["Question"] --> R["Embed + top-5<br/>cosine search"]
        R --> G1{"Gate 1<br/>best match ≥ 35%?"}
        G1 -- "no" --> X["Not stated in<br/>this document"]
        G1 -- "yes" --> L["Groq LLM<br/>context-only prompt"]
        L --> G2{"Gate 2<br/>model declined?"}
        G2 -- "yes" --> X
        G2 -- "no" --> OK["Answer + pages<br/>+ passages + score"]
    end

    E -.-> R

    style G1 fill:#E3EDE8,stroke:#1F5C4A,color:#1C232B
    style G2 fill:#E3EDE8,stroke:#1F5C4A,color:#1C232B
    style X fill:#F5E6E1,stroke:#9A3A2C,color:#1C232B
    style OK fill:#FFFDF9,stroke:#1F5C4A,color:#1C232B
```

| | Gate | What it catches |
|---|---|---|
| **1** | **Retrieval confidence** (`retriever.py`) | Questions the document has nothing to say about. If no passage reaches the cosine-similarity threshold, the request stops before any LLM call, which costs nothing and can't hallucinate. |
| **2** | **LLM self-check** (`answer_engine.py`) | Questions where related passages exist but don't actually contain the answer. The prompt allows answers only from the supplied context, with one exact refusal sentence otherwise. That refusal is detected and the response is marked `found: false`, with no sources attached. |

Each passage sent to the model is tagged `[Source: file | Page: N | Relevance: X%]`, which is how answers can cite page numbers precisely.

---

## Quick start

**You'll need** Python 3.10 and a free [Groq API key](https://console.groq.com/keys).

```bash
git clone https://github.com/sa-wasay125/policy-iq.git
cd policy-iq

conda create -n policyiq python=3.10 -y
conda activate policyiq
pip install -r requirements.txt
```

Create `backend/.env`:

```ini
GROQ_API_KEY=your-groq-api-key
GROQ_MODEL=qwen/qwen3.8-27b
CONFIDENCE_THRESHOLD=0.35
TOP_K=5
```

Run the API and the UI in two terminals, both from the project root:

```bash
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

```bash
streamlit run frontend/app.py
```

Open **http://localhost:8501**, upload `docs/sample_policy.pdf` (a 27-page health insurance policy) from the sidebar, and try one of the suggested questions.

> The embedding model (~90 MB) downloads on first start and runs locally after that. Only the final answer-writing step calls an external API.

---

## API

Interactive docs are served at **http://127.0.0.1:8000/docs**.

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/health` | Liveness check |
| `POST` | `/upload` | Index a PDF (multipart `file`). Replaces the previous document. |
| `POST` | `/query` | Ask a question: `{"question": "..."}` |

```bash
curl -X POST http://127.0.0.1:8000/upload -F "file=@docs/sample_policy.pdf"

curl -X POST http://127.0.0.1:8000/query \
     -H "Content-Type: application/json" \
     -d '{"question": "What is the grace period for premium payment?"}'
```

<details>
<summary><b>Example response</b></summary>

```json
{
  "question": "What is the grace period for premium payment?",
  "answer": "The grace period for premium payment is 15 days immediately following the premium due date. (Page 3)",
  "found": true,
  "confidence_pct": 65,
  "sources": [
    {
      "page": 3,
      "source": "sample_policy.pdf",
      "relevance_pct": 65,
      "excerpt": "\"Family\" means and includes Insured Person ... \"Grace Period\" means the specified period of 15 days ..."
    }
  ],
  "error": null
}
```

For a refused question, `found` is `false`, `answer` is *"This information was not found in the document."* and `sources` is empty.
</details>

<details>
<summary><b>Validation rules</b></summary>

| Case | Status |
|---|---|
| Non-PDF, empty or > 50 MB upload | `400` |
| PDF with no extractable text (scanned / image-only) | `422` |
| Empty or whitespace-only question | `400` |
| Question longer than 500 characters | `400` |
| Missing `question` field | `422` |
</details>

<details>
<summary><b>All configuration options</b></summary>

Set in `backend/.env`. Relative paths resolve against the project root, so the launch directory doesn't matter.

| Variable | Default | Description |
|---|---|---|
| `GROQ_API_KEY` | (required) | The API refuses to start without it. |
| `GROQ_MODEL` | `qwen/qwen3.8-27b` | Any Groq chat model. Change it here if Groq retires one. |
| `CONFIDENCE_THRESHOLD` | `0.35` | Minimum cosine similarity for a passage to count as evidence (Gate 1). |
| `TOP_K` | `5` | Passages retrieved per question. |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `500` / `50` | Chunking, in characters. |
| `UPLOAD_DIR` / `FAISS_INDEX_DIR` | `data/uploads` / `data/faiss_index` | Storage locations. |
| `POLICYIQ_API_URL` | `http://127.0.0.1:8000` | Backend URL used by the UI (also editable in its sidebar). |

Settings are read at import time, so restart uvicorn after changing them.
</details>

---

## Testing

```bash
pytest -v
```

The 13 integration tests run the real FastAPI app in-process against the real pipeline, with no mocks on the retrieval path:

| Area | Covered |
|---|---|
| Upload | non-PDF, empty, oversized and text-less PDFs are rejected; the sample policy indexes end-to-end |
| Query validation | empty, whitespace, too long, missing field |
| Hallucination gate | an off-topic question is refused with no sources |
| Grounding | a policy question clears the threshold and cites pages |
| Contract | response schema |

Assertions that depend on the LLM are skipped, not failed, if Groq is unreachable or the key is invalid, so the retrieval pipeline is always verified. The suite runs in about a minute.

---

## Project structure

```
policy-iq/
├── backend/
│   ├── main.py              FastAPI app: /health, /upload, /query
│   ├── rag_pipeline.py      PDF → clean text → chunks with page metadata
│   ├── embedder.py          Local embeddings, FAISS build / save / load / search
│   ├── retriever.py         Gate 1: confidence filter, context builder, sources
│   ├── answer_engine.py     Gate 2: grounded prompt, Groq call, refusal detection
│   └── utils/file_handler.py   Single config authority (.env, paths, settings)
├── frontend/
│   ├── app.py               Streamlit UI
│   ├── style.css            UI styling
│   └── assets/favicon.png
├── .streamlit/config.toml   UI theme
├── tests/test_integration.py
└── docs/                    Sample policy, banner, screenshots
```

---

## Design decisions

**Local embeddings, hosted generation.** Embedding happens at upload time and on every query, so it runs locally (`all-MiniLM-L6-v2`) at no cost and with no rate limits. Only the short final generation step goes to Groq, chosen for its low latency, at temperature 0.1.

**Exact search over approximate.** A single policy is a few hundred chunks, so `IndexFlatIP` brute force is exact and still instant. Vectors are L2-normalised, so the inner product is cosine similarity and the scores are meaningful as percentages.

**Refuse cheaply, then refuse carefully.** Gate 1 is a single number comparison and handles clearly irrelevant questions without an LLM call. Gate 2 handles the subtler case where retrieval finds related text that doesn't contain the answer.

**Page numbers are carried, not inferred.** Chunking happens per page, so every chunk keeps its page number through embedding, search and prompting. Citations come from metadata, not from the model's memory.

**One config authority.** `file_handler.py` loads `backend/.env` explicitly, resolves every path to an absolute one and repairs a broken `SSL_CERT_FILE` (a conda-on-Windows quirk). The app behaves the same whichever directory it's launched from.

---

## Limitations and roadmap

- [ ] **Multiple documents.** Each upload currently replaces the index. Next step: per-document collections with filtering.
- [ ] **Scanned PDFs.** These are rejected today. Add OCR (Tesseract) at ingestion.
- [ ] **Stricter Gate 2.** Replace phrase-matching refusal detection with structured output or an NLI faithfulness check.
- [ ] **Hybrid retrieval.** BM25 alongside dense search, plus a cross-encoder re-ranker, for exact terms like clause numbers.

<details>
<summary><b>Troubleshooting</b></summary>

| Symptom | Fix |
|---|---|
| `GROQ_API_KEY is not set` on startup | Create `backend/.env` as shown in Quick start. |
| Answers return a "model not found" error | Groq retired the model. Check `Groq().models.list()` and update `GROQ_MODEL`. Avoid `gpt-oss-*` models, which put the answer in a separate reasoning channel. |
| TLS / `FileNotFoundError` from httpx on Windows + conda | Handled automatically: PolicyIQ falls back to `certifi`'s certificate bundle. |
| UI shows "Backend unreachable" | Start uvicorn first, or fix the API URL under Settings in the sidebar. |
| "No document indexed yet" | Upload a PDF first. |
</details>

---

<p align="center">
  <sub>Built by <a href="https://github.com/sa-wasay125">sa-wasay125</a></sub>
</p>
