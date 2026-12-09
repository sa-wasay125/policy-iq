"""
app.py
------
Streamlit UI for PolicyIQ.

A thin client over the FastAPI backend:
  - Sidebar : backend status, policy PDF upload (POST /upload),
              a short "how answers work" note, settings
  - Main    : question/answer thread (POST /query)
  - Answers : grounded answer, retrieval-match meter (with the evidence
              threshold marked), cited pages and the source passages

Visual styling lives in frontend/style.css; theme colours in
.streamlit/config.toml.

Run (from the project root, with the API already running on :8000):
    streamlit run frontend/app.py
"""

import html
import os
from pathlib import Path

import requests
import streamlit as st

# ──────────────────────────────────────────────
# CONFIG
# ──────────────────────────────────────────────
DEFAULT_API_URL = os.getenv("POLICYIQ_API_URL", "http://127.0.0.1:8000")
# Mirror of the backend's CONFIDENCE_THRESHOLD, used only to draw the
# threshold marker on the match meter.
THRESHOLD_PCT = int(float(os.getenv("CONFIDENCE_THRESHOLD", 0.35)) * 100)
REQUEST_TIMEOUT = 120  # seconds — embedding a PDF can take a while

FRONTEND_DIR = Path(__file__).resolve().parent
FAVICON = FRONTEND_DIR / "assets" / "favicon.png"

SUGGESTED_QUESTIONS = [
    "What is the grace period for premium payment?",
    "Is ambulance cover included, and up to what limit?",
    "What is the waiting period for pre-existing diseases?",
    "Which treatments are excluded in the first two years?",
]

st.set_page_config(
    page_title="PolicyIQ",
    page_icon=str(FAVICON) if FAVICON.exists() else None,
    layout="centered",
    initial_sidebar_state="expanded",
)

st.markdown(
    f"<style>{(FRONTEND_DIR / 'style.css').read_text(encoding='utf-8')}</style>",
    unsafe_allow_html=True,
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
def _match_tier(pct: int) -> tuple:
    """(label, css class) describing how strong the best retrieval match is."""
    if pct >= 60:
        return "strong", "tier-strong"
    if pct >= 45:
        return "moderate", "tier-moderate"
    if pct >= THRESHOLD_PCT:
        return "weak", "tier-weak"
    return "below threshold", "tier-none"


def _meter_html(pct: int) -> str:
    """Thin match meter with the evidence threshold marked on the track."""
    pct = min(max(pct, 0), 100)
    label, cls = _match_tier(pct)
    return f"""
    <div class="meter {cls}">
      <div class="meter-head">
        <span class="eyebrow">Retrieval match</span>
        <span class="mono">{pct}% &middot; {label}</span>
      </div>
      <div class="track">
        <div class="fill" style="width:{pct}%"></div>
        <div class="tick" style="left:{THRESHOLD_PCT}%" title="Evidence threshold"></div>
      </div>
      <div class="meter-foot mono">threshold {THRESHOLD_PCT}%</div>
    </div>"""


def render_question(text: str):
    """Render the user's question as a serif pull-quote."""
    st.html(f'<div class="q"><div class="eyebrow">Question</div>'
            f'<div class="q-text">{html.escape(text)}</div></div>')


def render_answer(result: dict):
    """Render a /query result: answer, match meter, cited pages, sources."""
    answer = result.get("answer", "")
    found = result.get("found", False)
    confidence = int(result.get("confidence_pct", 0))
    sources = result.get("sources", []) or []
    error = result.get("error")

    # Backend / LLM error (e.g. invalid API key or unreachable API)
    if error:
        st.html(f"""
        <div class="notice notice-error">
          <div class="notice-title">Something went wrong</div>
          <div class="notice-body mono">{html.escape(str(error))}</div>
        </div>""")
        return

    # Refusal — explain which gate stopped it
    if not found:
        if confidence < THRESHOLD_PCT:
            why = (f"The closest passage matched at {confidence}%, below the "
                   f"{THRESHOLD_PCT}% evidence threshold, so no answer was generated.")
        else:
            why = ("Related sections were found, but none of them actually "
                   "answer the question, so PolicyIQ declined rather than guess.")
        st.html(f"""
        <div class="notice notice-refusal">
          <div class="notice-title">Not stated in this document</div>
          <div class="notice-body">{why}</div>
        </div>""")
        st.html(_meter_html(confidence))
        return

    st.html('<div class="eyebrow answer-label">Answer</div>')
    st.markdown(answer)

    pages = sorted({s["page"] for s in sources})
    chips = "".join(f'<span class="chip">p.&nbsp;{p}</span>' for p in pages)
    st.html(f"""
    <div class="answer-meta">
      {_meter_html(confidence)}
      <div class="pages">
        <div class="eyebrow">Cited pages</div>
        <div class="chips">{chips}</div>
      </div>
    </div>""")

    if sources:
        with st.expander(f"Source passages  ·  {len(sources)}"):
            blocks = []
            for s in sources:
                blocks.append(f"""
                <div class="src">
                  <div class="src-head mono">
                    <span>p. {s['page']}</span>
                    <span class="muted">{s['relevance_pct']}% match &middot; {html.escape(s['source'])}</span>
                  </div>
                  <blockquote>{html.escape(s['excerpt'].lstrip('.,;: '))}</blockquote>
                </div>""")
            st.html("".join(blocks))


# ──────────────────────────────────────────────
# SESSION STATE
# ──────────────────────────────────────────────
defaults = {
    "messages": [],         # list of {role, content|result}
    "api_url": DEFAULT_API_URL,
    "doc": None,            # {"filename", "chunks"} once a PDF is indexed
    "pending": None,        # question queued by a suggestion button
}
for key, value in defaults.items():
    st.session_state.setdefault(key, value)


# ──────────────────────────────────────────────
# SIDEBAR
# ──────────────────────────────────────────────
with st.sidebar:
    st.html('<div class="brand"><span class="mark">§</span>'
            '<span class="brand-name">PolicyIQ</span></div>')

    healthy = check_health()
    status_cls = "online" if healthy else "offline"
    status_txt = "Backend online" if healthy else "Backend unreachable"
    st.html(f'<div class="status {status_cls}"><span class="dot"></span>{status_txt}'
            f'<span class="mono muted">{html.escape(api_url().split("//")[-1])}</span></div>')
    if not healthy:
        st.caption("Start the API from the project root:")
        st.code("python -m uvicorn backend.main:app --port 8000", language="bash")

    st.html('<div class="side-section eyebrow">Document</div>')

    if st.session_state.doc:
        doc = st.session_state.doc
        st.html(f"""
        <div class="doc-card">
          <div class="doc-name">{html.escape(doc['filename'])}</div>
          <div class="mono muted">{doc['chunks']} passages indexed</div>
        </div>""")

    uploaded = st.file_uploader(
        "Upload a policy PDF",
        type=["pdf"],
        disabled=not healthy,
        label_visibility="collapsed",
    )
    if uploaded is not None:
        if st.button("Index document", type="primary", use_container_width=True):
            with st.spinner("Reading, chunking and embedding…"):
                res = upload_pdf(uploaded)
            if res["ok"]:
                data = res["data"]
                st.session_state.doc = {"filename": data["filename"],
                                        "chunks": data["chunks_created"]}
                st.rerun()
            else:
                st.error(res["detail"])

    st.html(f"""
    <div class="side-section eyebrow">How answers work</div>
    <ol class="how">
      <li>Your question is matched against every passage of the policy.</li>
      <li>If no passage clears the <b>{THRESHOLD_PCT}%</b> evidence threshold, PolicyIQ stops and says so.</li>
      <li>Otherwise the model answers <i>only</i> from those passages and cites their pages.</li>
    </ol>""")

    st.html('<div class="side-section"></div>')
    with st.expander("Settings"):
        new_url = st.text_input("API base URL", value=st.session_state.api_url)
        if new_url != st.session_state.api_url:
            st.session_state.api_url = new_url
            st.rerun()
        if st.button("Clear conversation", use_container_width=True):
            st.session_state.messages = []
            st.rerun()


# ──────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────
st.html("""
<div class="masthead">
  <div class="eyebrow">Policy document Q&amp;A</div>
  <h1>Read the fine print, <em>faster.</em></h1>
  <p>Ask a question about your policy. Answers are drawn from the document
  itself and cite the page they came from. If the policy doesn't say,
  neither will PolicyIQ.</p>
</div>
""")

# Empty state: suggested questions
if not st.session_state.messages and not st.session_state.pending:
    st.html('<div class="eyebrow suggest-label">Try asking</div>')
    cols = st.columns(2)
    for i, q in enumerate(SUGGESTED_QUESTIONS):
        if cols[i % 2].button(q, key=f"suggest_{i}", use_container_width=True):
            st.session_state.pending = q
            st.rerun()

# Replay history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        if msg["role"] == "user":
            render_question(msg["content"])
        else:
            render_answer(msg["result"])

# Input (typed or queued from a suggestion)
prompt = st.chat_input("Ask about cover, limits, exclusions, waiting periods…")
if st.session_state.pending:
    prompt, st.session_state.pending = st.session_state.pending, None

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        render_question(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Searching the policy…"):
            res = ask_question(prompt)
        result = res["data"] if res["ok"] else {
            "answer": "", "found": False, "confidence_pct": 0,
            "sources": [], "error": res["detail"],
        }
        render_answer(result)
        st.session_state.messages.append({"role": "assistant", "result": result})
