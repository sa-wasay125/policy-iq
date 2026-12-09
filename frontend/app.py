"""
app.py
------
Streamlit UI for PolicyIQ

A thin client over the FastAPI backend:
  - Sidebar : upload a policy PDF (POST /upload) + live API health
  - Main    : chat interface (POST /query)
  - Answers : grounded answer + confidence bar + page numbers + source panel

Run (from the project root, with the API already running on :8000):
    streamlit run frontend/app.py
"""

import os
import requests
import streamlit as st

# ──────────────────────────────────────────────
# CONFIG
# ──────────────────────────────────────────────
DEFAULT_API_URL = os.getenv("POLICYIQ_API_URL", "http://127.0.0.1:8000")
REQUEST_TIMEOUT = 120  # seconds — embedding a PDF can take a while

st.set_page_config(
    page_title="PolicyIQ — Ask your policy",
    page_icon="📄",
    layout="centered",
)


# ──────────────────────────────────────────────
# API HELPERS
# ──────────────────────────────────────────────
def api_url() -> str:
    """Base URL of the backend (editable in the sidebar), without trailing slash."""
    return st.session_state.get("api_url", DEFAULT_API_URL).rstrip("/")


def check_health() -> bool:
    """Return True if the backend answers /health."""
    try:
        r = requests.get(f"{api_url()}/health", timeout=5)
        return r.status_code == 200
    except requests.RequestException:
        return False


def upload_pdf(file) -> dict:
    """POST a PDF to /upload. Returns {ok, data|detail}."""
    files = {"file": (file.name, file.getvalue(), "application/pdf")}
    try:
        r = requests.post(f"{api_url()}/upload", files=files, timeout=REQUEST_TIMEOUT)
    except requests.RequestException as e:
        return {"ok": False, "detail": f"Could not reach the API: {e}"}

    if r.status_code == 200:
        return {"ok": True, "data": r.json()}
    return {"ok": False, "detail": _extract_detail(r)}


def ask_question(question: str) -> dict:
    """POST a question to /query. Returns {ok, data|detail}."""
    try:
        r = requests.post(
            f"{api_url()}/query",
            json={"question": question},
            timeout=REQUEST_TIMEOUT,
        )
    except requests.RequestException as e:
        return {"ok": False, "detail": f"Could not reach the API: {e}"}

    if r.status_code == 200:
        return {"ok": True, "data": r.json()}
    return {"ok": False, "detail": _extract_detail(r)}


def _extract_detail(response) -> str:
    """Pull FastAPI's {"detail": ...} out of an error response."""
    try:
        body = response.json()
        detail = body.get("detail", body)
        if isinstance(detail, list):  # 422 validation errors
            return "; ".join(d.get("msg", str(d)) for d in detail)
        return str(detail)
    except ValueError:
        return f"HTTP {response.status_code}: {response.text[:200]}"


# ──────────────────────────────────────────────
# RENDERING
# ──────────────────────────────────────────────
def confidence_color(pct: int) -> str:
    """Traffic-light emoji for a retrieval-confidence percentage."""
    if pct >= 70:
        return "🟢"
    if pct >= 45:
        return "🟡"
    return "🔴"


def render_answer(result: dict):
    """Render a /query result: answer, confidence, sources."""
    answer = result.get("answer", "")
    found = result.get("found", False)
    confidence = int(result.get("confidence_pct", 0))
    sources = result.get("sources", []) or []
    error = result.get("error")

    # LLM/backend error (e.g. invalid API key) — surface it clearly
    if error:
        st.error(f"⚠️ The answer engine reported an error:\n\n`{error}`")
        return

    st.markdown(answer)

    # Confidence bar
    st.caption(f"{confidence_color(confidence)} Retrieval confidence: **{confidence}%**")
    st.progress(min(max(confidence, 0), 100) / 100)

    if not found:
        st.info("No supporting passage cleared the confidence threshold, "
                "so no sources are attached.")
        return

    # Page numbers summary
    pages = sorted({s["page"] for s in sources})
    if pages:
        page_label = ", ".join(str(p) for p in pages)
        st.caption(f"📑 Found on page(s): **{page_label}**")

    # Source attribution panel
    if sources:
        with st.expander(f"🔍 View {len(sources)} source passage(s)"):
            for i, s in enumerate(sources, 1):
                st.markdown(
                    f"**{i}. Page {s['page']}** · `{s['source']}` · "
                    f"{s['relevance_pct']}% match"
                )
                st.write(s["excerpt"])
                if i < len(sources):
                    st.divider()


# ──────────────────────────────────────────────
# SESSION STATE
# ──────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []  # list of {role, content|result}
if "api_url" not in st.session_state:
    st.session_state.api_url = DEFAULT_API_URL
if "doc_ready" not in st.session_state:
    st.session_state.doc_ready = False


# ──────────────────────────────────────────────
# SIDEBAR — upload + status
# ──────────────────────────────────────────────
with st.sidebar:
    st.header("📄 PolicyIQ")
    st.caption("Ask questions about any insurance / policy PDF — answered "
               "strictly from the document, with page-level sources.")

    st.divider()

    # API status
    healthy = check_health()
    if healthy:
        st.success("API connected", icon="✅")
    else:
        st.error("API not reachable", icon="🚫")
        st.caption(f"Expected at `{api_url()}`. Start it with:")
        st.code("python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000", language="bash")

    with st.expander("⚙️ API settings"):
        new_url = st.text_input("API base URL", value=st.session_state.api_url)
        if new_url != st.session_state.api_url:
            st.session_state.api_url = new_url
            st.rerun()

    st.divider()

    # Upload
    st.subheader("1 · Upload a policy")
    uploaded = st.file_uploader("Choose a PDF", type=["pdf"], disabled=not healthy)

    if uploaded is not None:
        if st.button("Process document", type="primary", use_container_width=True):
            with st.spinner(f"Processing '{uploaded.name}' — extracting, "
                            "chunking, embedding…"):
                res = upload_pdf(uploaded)
            if res["ok"]:
                data = res["data"]
                st.session_state.doc_ready = True
                st.success(
                    f"Indexed **{data['chunks_created']}** chunks from "
                    f"'{data['filename']}'. Ask away!"
                )
            else:
                st.error(f"Upload failed: {res['detail']}")

    if st.session_state.doc_ready:
        st.caption("✅ A document is indexed and ready for questions.")

    st.divider()
    if st.button("🗑️ Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()


# ──────────────────────────────────────────────
# MAIN — chat
# ──────────────────────────────────────────────
st.title("Ask your policy")
st.caption("Answers come only from the uploaded document. If it's not in the "
           "document, PolicyIQ will say so rather than guess.")

# Replay history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        if msg["role"] == "user":
            st.markdown(msg["content"])
        else:
            render_answer(msg["result"])

# Input
placeholder = ("e.g. What is the grace period for premium payment?"
               if st.session_state.doc_ready
               else "Upload a policy PDF in the sidebar to begin…")
prompt = st.chat_input(placeholder)

if prompt:
    # Show user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Get answer
    with st.chat_message("assistant"):
        with st.spinner("Searching the document…"):
            res = ask_question(prompt)
        if res["ok"]:
            render_answer(res["data"])
            st.session_state.messages.append(
                {"role": "assistant", "result": res["data"]}
            )
        else:
            st.error(res["detail"])
            # Store a minimal error result so history replay stays consistent
            st.session_state.messages.append(
                {"role": "assistant",
                 "result": {"answer": "", "found": False, "confidence_pct": 0,
                            "sources": [], "error": res["detail"]}}
            )
