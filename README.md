<p align="center">
  <img src="docs/banner.png" alt="PolicyIQ: read the fine print, faster." width="100%">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.10-1C232B?style=flat-square&logo=python&logoColor=white" alt="Python 3.10">
  <img src="https://img.shields.io/badge/FastAPI-0.115-1F5C4A?style=flat-square&logo=fastapi&logoColor=white" alt="FastAPI">
  <img src="https://img.shields.io/badge/Streamlit-1.38-1F5C4A?style=flat-square&logo=streamlit&logoColor=white" alt="Streamlit">
  <img src="https://img.shields.io/badge/vector_store-FAISS-1F5C4A?style=flat-square" alt="FAISS">
  <img src="https://img.shields.io/badge/LLM-Groq-1F5C4A?style=flat-square" alt="Groq">
  <img src="https://img.shields.io/badge/tests-22_passing-1F5C4A?style=flat-square&logo=pytest&logoColor=white" alt="22 tests passing">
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

**PolicyIQ only answers from the document you give it.** Upload a policy PDF (or a contract, or a quotation), ask in plain English, broad or specific, and every answer comes with:

- **the page numbers** it was drawn from,
- **the exact source passages**, so you can check the wording yourself,
- **a retrieval-match score**, shown against the evidence threshold,
- and **a refusal** when the policy doesn't cover the question.

<br>

<p align="center">
  <img src="docs/screenshots/answer.png" alt="A broad question answered as a structured, cited overview" width="100%">
</p>

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/screenshots/sources.png" alt="A specific question with its source passage expanded">
      <p align="center"><sub><b>Every claim is traceable.</b> Specific questions get exact figures, with only the passages from the cited pages attached.</sub></p>
    </td>
    <td width="50%" valign="top">
      <img src="docs/screenshots/refusal.png" alt="An off-topic question being refused">
      <p align="center"><sub><b>It knows when to stop.</b> An off-topic question scores 37%, below the 45% threshold, so the LLM is never called.</sub></p>
    </td>
  </tr>
</table>

---

## How it works

PolicyIQ is a retrieval-augmented generation (RAG) pipeline with **two independent gates** between a question and an answer, and a query-expansion step between them so broad questions get complete answers.

<p align="center">
  <img src="docs/architecture.png" alt="PolicyIQ architecture: ingestion pipeline and two-gate answering pipeline" width="100%">
</p>

| | Gate | What it catches |
|---|---|---|
| **1** | **Retrieval confidence** (`retriever.py`) | Questions the document has nothing to say about. If no passage reaches the cosine-similarity threshold, the request stops before any LLM call, which costs nothing and can't hallucinate. |
| **2** | **LLM self-check** (`answer_engine.py`) | Questions where related passages exist but don't actually contain the answer. The prompt allows answers only from the supplied context, with one exact refusal sentence otherwise. That refusal is detected and the response is marked `found: false`, with no sources attached. |

**Broad questions.** A question like *"what is covered?"* matches vaguely related text, so the passage that answers it (say, the *Scope of Cover* section) may not rank in the top five. Once Gate 1 passes, the LLM rewrites the question into four searches in the document's own vocabulary (*"scope of cover"*, *"benefits payable"*, …). Their results are merged, keeping only passages that clear the threshold, and up to 10 reach the model, which is told to give a structured overview. The rewrites only steer the search; the answer is still written solely from document text.

Each passage sent to the model is tagged `[Source: file | Page: N | Relevance: X%]`. The answer cites pages as `(Page N)`, and the sources returned are the passages from exactly those pages.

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
CONFIDENCE_THRESHOLD=0.45
```

Run the API and the UI in two terminals, both from the project root:

```bash
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

```bash
streamlit run frontend/app.py
```

Open **http://localhost:8501**, upload `docs/sample_policy.pdf` (a 27-page health insurance policy) from the sidebar, and try one of the suggested questions.

> The embedding model (`BAAI/bge-base-en-v1.5`, ~440 MB) downloads on first start and runs locally after that. Only query expansion and answer writing call an external API.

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
  "answer": "The grace period is the specified period of 15 days immediately following the premium due date, during which a payment can be made to renew or continue a Policy in force without loss of continuity benefits ... (Page 3).",
  "found": true,
  "confidence_pct": 78,
  "sources": [
    {
      "page": 3,
      "source": "sample_policy.pdf",
      "relevance_pct": 78,
      "excerpt": "\"Grace Period\" means the specified period of 15 days immediately following the premium due date ..."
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
| `CONFIDENCE_THRESHOLD` | `0.45` | Minimum cosine similarity for a passage to count as evidence (Gate 1). Calibrated for the default embedding model. |
| `EMBEDDING_MODEL` | `BAAI/bge-base-en-v1.5` | Any sentence-transformers model. Re-calibrate the threshold (and re-upload) if you change it. |
| `TOP_K` | `5` | Passages retrieved per search query. |
| `MAX_CONTEXT_CHUNKS` | `10` | Passages sent to the LLM after query expansion. |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `500` / `50` | Chunking, in characters. |
| `UPLOAD_DIR` / `FAISS_INDEX_DIR` | `data/uploads` / `data/faiss_index` | Storage locations. |
| `POLICYIQ_API_URL` | `http://127.0.0.1:8000` | Backend URL used by the UI (also editable in its sidebar). |

Settings are read at import time, so restart uvicorn after changing them.
</details>

---

## Evaluation

End-to-end through the API, on two very different documents: the bundled 27-page health policy and a 2-page software quotation.

| Document | Broad questions | Specific questions | Off-topic questions |
|---|---|---|---|
| Health insurance policy (27 pp.) | 6 / 6 answered | 4 / 4 answered | 4 / 4 refused |
| Software quotation (2 pp.) | 5 / 5 answered | 4 / 4 answered | 4 / 4 refused |

**27 / 27 as expected.** Broad questions included *"what is covered"*, *"Summarise this policy"*, *"What are the waiting periods?"* and *"How do I make a claim?"*. Off-topic ones included *"Who is the CEO of Apple?"*, *"What is the price of bitcoin today?"* and *"Is mental illness covered?"* asked of the quotation. Every refusal happened at Gate 1, with no LLM call.

---

## Testing

```bash
pytest -v
```

22 tests. The integration tests run the real FastAPI app in-process against the real pipeline, with no mocks on the retrieval path; unit tests cover text cleaning, refusal detection and citation parsing:

| Area | Covered |
|---|---|
| Upload | non-PDF, empty, oversized and text-less PDFs are rejected; the sample policy indexes end-to-end |
| Query validation | empty, whitespace, too long, missing field |
| Hallucination gate | an off-topic question is refused with no sources |
| Broad questions | "What are the main exclusions?" is answered with sources, not refused |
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
│   ├── embedder.py          Local BGE embeddings, FAISS build / save / load / search
│   ├── retriever.py         Gate 1, multi-query context merge, sources
│   ├── answer_engine.py     Query expansion, grounded prompt, Gate 2
│   └── utils/file_handler.py   Single config authority (.env, paths, settings)
├── frontend/
│   ├── app.py               Streamlit UI
│   ├── style.css            UI styling
│   └── assets/favicon.png
├── .streamlit/config.toml   UI theme
├── tests/                   Integration + unit tests
└── docs/                    Sample policy, banner, screenshots
```

---

## Design decisions

**An embedding model chosen by measurement.** The first version used `all-MiniLM-L6-v2`. On a real quotation PDF it scored the in-scope question *"what is covered"* at 19%, *lower* than the off-topic *"Who is the CEO of Apple?"* scored on the sample policy (24%), so no threshold could separate them. `bge-base-en-v1.5`, a retrieval-trained model used with its query instruction, puts every in-scope question tested at ≥ 46% and every off-topic one at ≤ 43%, hence the 0.45 threshold. It runs locally, so embedding costs nothing and has no rate limits.

**Exact search over approximate.** A single policy is a few hundred chunks, so `IndexFlatIP` brute force is exact and still instant. Vectors are L2-normalised, so the inner product is cosine similarity and the scores are meaningful as percentages.

**Refuse cheaply, then refuse carefully.** Gate 1 is a single number comparison on the user's own question and handles clearly irrelevant questions without any LLM call. Query expansion never influences it. Gate 2 handles the subtler case where retrieval finds related text that doesn't contain the answer. It counts only a genuine refusal, so a good partial answer that notes a missing detail isn't thrown away.

**Answer broad questions instead of refusing them.** Users rarely ask clause-precise questions. Query expansion, a larger merged context and a prompt that asks for a structured overview turn *"what is covered?"* into a cited summary rather than a refusal, and the model must say when the excerpts may not show the full picture.

**Page numbers are carried, not inferred.** Chunking happens per page, so every chunk keeps its page number through embedding, search and prompting. Citations come from metadata, not from the model's memory.

**One config authority.** `file_handler.py` loads `backend/.env` explicitly, resolves every path to an absolute one and repairs a broken `SSL_CERT_FILE` (a conda-on-Windows quirk). The app behaves the same whichever directory it's launched from.

---

## Limitations and roadmap

- [ ] **Multiple documents.** Each upload currently replaces the index. Next step: per-document collections with filtering.
- [ ] **Scanned PDFs.** These are rejected today. Add OCR (Tesseract) at ingestion.
- [ ] **Stricter Gate 2.** Replace phrase-matching refusal detection with structured output or an NLI faithfulness check per claim.
- [ ] **Better PDF extraction.** PyPDF sometimes splits words (`"c ommencement"`); a layout-aware extractor would improve retrieval on such files.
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
| "…built with a different embedding model…" | The saved index predates a model change. Upload the PDF again. |
</details>

---

<p align="center">
  <sub>Built by <a href="https://github.com/sa-wasay125">sa-wasay125</a></sub>
</p>
