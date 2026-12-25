"""Author-year bibliographies under numbered / punctuated headings.

PDF extraction commonly yields "7. References" or "References:" instead of a
bare "References" line. The resolver only recognised the bare form, so for an
author-year paper (no "[1]" fallback to rescue it) resolve_references
returned {} and every cited claim was unverifiable.
"""
import importlib.util
import os

import pytest

BASE = os.path.join(os.path.dirname(__file__), "..", "web")


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, os.path.join(BASE, path))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


cr = _load("citation_resolver", "citation_resolver.py")
pe = _load("pdf_claim_extractor", "pdf_claim_extractor.py")

BODY = (
    "We use BERT (Devlin et al., 2019) as the encoder for all experiments here.\n"
    "Attention (Vaswani et al., 2017) introduced the transformer architecture.\n"
)
BIB = (
    "Jacob Devlin, Ming-Wei Chang, Kenton Lee, and Kristina Toutanova. 2019. BERT:\n"
    "Pre-training of deep bidirectional transformers for language understanding.\n"
    "Ashish Vaswani, Noam Shazeer, Niki Parmar, and Jakob Uszkoreit. 2017.\n"
    "Attention is all you need. In Advances in neural information processing systems.\n"
)


@pytest.mark.parametrize("heading", [
    "References",
    "7. References",
    "7 References",
    "7.1 References",
    "References:",
    "REFERENCES AND NOTES",
    "Literature Cited",
    "Reference List",
])
def test_author_year_refs_under_heading_variants(heading):
    refs = cr.resolve_references(f"{BODY}\n{heading}\n{BIB}")
    assert "devlin2019" in refs
    assert "vaswani2017" in refs


def test_numbered_heading_does_not_pollute_claims():
    claims = pe.extract_cited_claims_from_text(f"{BODY}\n7. References\n{BIB}")
    keys = {r for c in claims for r in c["cited_refs"]}
    assert keys == {"devlin2019", "vaswani2017"}
    assert all("7." not in c["claim_text"] for c in claims)


def test_prose_mention_of_references_is_not_a_heading():
    # A body line that merely starts with a number and the word references
    # must not truncate the document / become the bibliography.
    doc = (
        "We use BERT (Devlin et al., 2019) as the encoder for all experiments.\n"
        "7 references were excluded after screening for relevance and quality.\n"
        "Attention (Vaswani et al., 2017) introduced the transformer architecture.\n"
        "\nReferences\n" + BIB
    )
    refs = cr.resolve_references(doc)
    assert "devlin2019" in refs and "vaswani2017" in refs
    claims = pe.extract_cited_claims_from_text(doc)
    keys = {r for c in claims for r in c["cited_refs"]}
    assert keys == {"devlin2019", "vaswani2017"}
