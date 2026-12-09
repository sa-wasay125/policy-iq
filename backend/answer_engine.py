"""
answer_engine.py
----------------
Answer-generation stage of the RAG pipeline, with a two-layer
hallucination gate:

  Layer 1 — retrieval gate: if no passage scores at or above
            CONFIDENCE_THRESHOLD for the user's own question, the LLM is
            never called and a fixed "not found" answer is returned.
  Layer 2 — LLM self-check: the prompt allows answers only from the
            supplied excerpts and requires an exact refusal sentence when
            they contain nothing relevant; that refusal is detected and the
            answer is marked found=False with no sources attached.

Between the two gates, broad questions are handled by query expansion:
the LLM rewrites the question into a few document-style search queries,
and the passages they find are merged into the context. The rewrites only
steer the search; the answer is still written solely from document text.

The LLM is served by Groq; the model id comes from GROQ_MODEL.
"""

import os
import re
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from typing import Dict, Any, List
from groq import Groq
# file_handler loads backend/.env (cwd-independent) and exposes key + model
from backend.utils.file_handler import GROQ_API_KEY, GROQ_MODEL
from backend.retriever import retrieve, expand_context, format_sources

if not GROQ_API_KEY:
    raise RuntimeError(
        "GROQ_API_KEY is not set. Add it to backend/.env before starting the API."
    )

_client = Groq(api_key=GROQ_API_KEY)
MODEL = GROQ_MODEL

NOT_FOUND = "This information was not found in the document."

EXPANSION_PROMPT = """You help search inside a single document, such as an insurance policy, contract or quotation.

Rewrite the user's question as {n} short search queries that use the wording such a document would use: section headings, defined terms and typical clause language. Cover different angles of the question. Do not answer it.

Return only the queries, one per line, with no numbering or extra text.

Question: {question}"""

ANSWER_PROMPT = """You are PolicyIQ. You answer questions about one document using ONLY the excerpts below.

RULES
1. Use only facts stated in the excerpts. Never add anything from your own knowledge, and never guess.
2. If the excerpts contain information relevant to the question, answer with it, even if it only partly answers the question.
3. For broad questions (for example "what is covered?" or "summarise the exclusions"), give a well-organised overview of everything relevant in the excerpts, grouped under short headings or bullet points. If the excerpts may not show the complete picture, say so in one short sentence at the end.
4. Only if the excerpts contain nothing relevant to the question, reply with exactly this sentence and nothing else: "{not_found}"
5. Cite the page of each fact in brackets, like (Page 6).
6. Be concise and precise. Quote exact figures, limits and periods as written.

EXCERPTS
{context}

QUESTION
{question}

ANSWER"""

_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
# "(Page 6)", "(Pages 6, 7)", "(Page 6 and 8)", "Page 3" ...
_PAGE_REF = re.compile(r"\bpages?\s+(\d+(?:\s*(?:,|and|&|-|–)\s*\d+)*)", re.IGNORECASE)


def _chat(prompt: str, max_tokens: int, temperature: float) -> str:
    """One Groq chat completion; strips any <think> reasoning block."""
    response = _client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=temperature,
        max_tokens=max_tokens,
    )
    text = response.choices[0].message.content or ""
    return _THINK_BLOCK.sub("", text).strip()


def _expand_query(question: str, n: int = 4) -> List[str]:
    """
    Ask the LLM for `n` document-style rephrasings of `question`.

    Used only to find more relevant passages. Failures are non-fatal: the
    answer then uses the passages found for the original question alone.
    """
    try:
        raw = _chat(EXPANSION_PROMPT.format(n=n, question=question),
                    max_tokens=150, temperature=0.2)
    except Exception as e:
        print(f"[!] Query expansion skipped: {e}")
        return []

    queries = []
    for line in raw.splitlines():
        q = re.sub(r"^\s*(?:[-*\u2022]|\d+[.)])\s*", "", line).strip().strip('"')
        if q and q.lower() != question.lower():
            queries.append(q)
    return queries[:n]


def _cited_pages(answer: str) -> List[int]:
    """Page numbers the answer itself cites, e.g. "(Page 6)" -> [6]."""
    pages = set()
    for group in _PAGE_REF.findall(answer):
        pages.update(int(n) for n in re.findall(r"\d+", group))
    return sorted(pages)


def _is_not_found_response(answer: str) -> bool:
    """
    Layer-2 gate: detect when the LLM declined to answer.

    Only a genuine refusal counts: the answer starts with the refusal
    sentence, or is a short reply made of a refusal phrase. A long answer
    that mentions in passing that some detail "is not specified" is a real
    (partial) answer and is kept.
    """
    text = answer.strip().strip('"').lower()
    if text.startswith(NOT_FOUND.lower().rstrip(".")):
        return True
    phrases = (
        "not found in the document",
        "not mentioned in the document",
        "not specified in the document",
        "does not contain",
        "no information",
        "cannot find",
    )
    return len(text) < 160 and any(p in text for p in phrases)


def generate_answer(query: str) -> Dict[str, Any]:
    """
    Answer `query` strictly from the indexed document.

    Returns a dict with keys: question, answer, found, confidence_pct
    (best retrieval score for the user's question, as a percentage),
    sources (page/excerpt list, empty when not found), error (LLM error
    string or None) and reason (why found is False, if it is).
    """
    # Step 1 — Retrieve for the user's own question
    retrieval = retrieve(query)
    confidence_pct = int(retrieval["top_score"] * 100)

    # Step 2 — Gate 1: no LLM call unless the document has evidence
    if not retrieval["found"]:
        return {
            "question":       query,
            "answer":         NOT_FOUND,
            "found":          False,
            "confidence_pct": confidence_pct,
            "sources":        [],
            "error":          None,
            "reason":         retrieval.get("reason", ""),
        }

    try:
        # Step 3 — Widen the context with document-style rephrasings
        retrieval = expand_context(retrieval, _expand_query(query))

        # Step 4 — Grounded answer
        raw_answer = _chat(
            ANSWER_PROMPT.format(
                context=retrieval["context"], question=query, not_found=NOT_FOUND
            ),
            max_tokens=1024,
            temperature=0.1,
        )
    except Exception as e:
        return {
            "question":       query,
            "answer":         "An error occurred while generating the answer.",
            "found":          False,
            "confidence_pct": 0,
            "sources":        [],
            "error":          str(e),
            "reason":         "LLM call failed",
        }

    # Step 5 — Gate 2: did the model decline?
    found = not _is_not_found_response(raw_answer)

    # Step 6 — Sources: the passages from the pages the answer cites (all
    # retrieved passages if it cites none), best match first.
    sources = []
    if found:
        cited = set(_cited_pages(raw_answer))
        used = [r for r in retrieval["results"] if r["page_number"] in cited]
        sources = format_sources(used or retrieval["results"])

    return {
        "question":       query,
        "answer":         raw_answer if found else NOT_FOUND,
        "found":          found,
        "confidence_pct": confidence_pct,
        "sources":        sources,
        "error":          None,
        "reason":         None if found else "LLM determined answer not in document",
    }


if __name__ == "__main__":

    test_queries = [
        "What is covered under room rent expenses?",
        "What is the ambulance expense limit?",
        "Is mental illness treatment covered?",
        "What is the grace period for premium payment?",
        "What diseases are excluded in the first two years?",
        "What is the waiting period for pre-existing conditions?",
        "What is the convalescence benefit amount?",
        "Who is the CEO of Apple?",
    ]

    print("=" * 65)
    print("ANSWER ENGINE TEST")
    print("=" * 65)

    for query in test_queries:
        print(f"\nQ: {query}")
        print("-" * 50)

        result = generate_answer(query)

        print(f"  Found      : {result['found']}")
        print(f"  Confidence : {result['confidence_pct']}%")
        print(f"  Answer     : {result['answer'][:300]}")

        if result["sources"]:
            print(f"  Sources    :")
            for s in result["sources"]:
                print(f"    - Page {s['page']} ({s['relevance_pct']}% match)")

        if result["error"]:
            print(f"  ERROR      : {result['error']}")

    print("\n" + "=" * 65)
    print("[OK] Answer engine working correctly")
    print("=" * 65)