"""
tests/test_units.py
-------------------
Fast unit tests for the pure helpers behind retrieval and the
hallucination gate. No model download, index or LLM call is needed beyond
importing the modules.
"""

from backend.rag_pipeline import clean_text
from backend.answer_engine import NOT_FOUND, _cited_pages, _is_not_found_response


# ──────────────────────────────────────────────
# TEXT CLEANING
# ──────────────────────────────────────────────
def test_clean_text_rejoins_letter_spaced_headings():
    raw = "S O F T W A R E  D E V E L O P E R S  &  C O N S U L T A N T S"
    assert clean_text(raw) == "SOFTWARE DEVELOPERS & CONSULTANTS"


def test_clean_text_leaves_normal_text_alone():
    raw = "Plan A covers 2 adults and 1 child.\nSee page 3."
    assert clean_text(raw) == "Plan A covers 2 adults and 1 child. See page 3."


# ──────────────────────────────────────────────
# GATE 2 — refusal detection
# ──────────────────────────────────────────────
def test_exact_refusal_is_detected():
    assert _is_not_found_response(NOT_FOUND)
    assert _is_not_found_response(f'"{NOT_FOUND}"')


def test_short_paraphrased_refusal_is_detected():
    assert _is_not_found_response("The document does not contain this information.")


def test_partial_answer_is_not_treated_as_refusal():
    answer = (
        "The policy covers in-patient hospitalisation, ICU charges and ambulance "
        "expenses up to 1% of the Sum Insured (Page 7). The exact room-rent cap is "
        "not specified in the document excerpts provided."
    )
    assert not _is_not_found_response(answer)


# ──────────────────────────────────────────────
# CITATIONS
# ──────────────────────────────────────────────
def test_cited_pages_parses_common_formats():
    answer = "Grace period (Page 3). Exclusions (Pages 8, 9) and limits (page 10 and 12)."
    assert _cited_pages(answer) == [3, 8, 9, 10, 12]


def test_cited_pages_empty_when_no_citation():
    assert _cited_pages("No page references here.") == []
