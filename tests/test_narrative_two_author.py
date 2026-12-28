"""Narrative two-author citations key on the FIRST author.

"(Howard and Ruder, 2018)" already keys to howard2018, but the narrative
form "Howard and Ruder (2018)" matched only the second surname, producing
ruder2018, which maps to no bibliography entry (entries key on the first
author), so the claim was checked against nothing / reported unresolved.
"""
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "web"))

from pdf_claim_extractor import _author_year_refs, extract_cited_claims_from_text  # noqa: E402


def test_narrative_two_author_keys_first_author():
    assert _author_year_refs("Howard and Ruder (2018) showed this.") == ["howard2018"]
    assert _author_year_refs("Howard & Ruder (2018) showed this.") == ["howard2018"]


def test_narrative_single_and_etal_unchanged():
    assert _author_year_refs("Vaswani et al. (2017) proposed it.") == ["vaswani2017"]
    assert _author_year_refs("Devlin (2019) proposed it.") == ["devlin2019"]


def test_parenthetical_two_author_unchanged():
    assert _author_year_refs("It works (Howard and Ruder, 2018).") == ["howard2018"]


def test_claim_carries_first_author_key():
    claims = extract_cited_claims_from_text(
        "Howard and Ruder (2018) showed that fine-tuning a language model "
        "improves classification accuracy on every benchmark they tested.")
    assert len(claims) == 1
    assert claims[0]["cited_refs"] == ["howard2018"]
