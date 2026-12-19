"""Mixed citation markers like [1, 3-5] must keep every reference.

The extractor treated a marker containing "-" as one range and tried
int("1, 3"), so a mixed list/range marker dropped the whole claim.
A pure range had no size cap either: [1-10000] expanded to ten thousand
cited_refs, while the comma form already refuses numbers over 300 as
statistics rather than citations.
"""
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "web"))

from pdf_claim_extractor import extract_cited_claims_from_text


def _refs(marker):
    text = f"Prior work established this important result clearly and convincingly {marker}."
    claims = extract_cited_claims_from_text(text)
    assert len(claims) == 1, claims
    return sorted(claims[0]["cited_refs"])


def test_mixed_list_and_range():
    assert _refs("[1, 3-5]") == [1, 3, 4, 5]


def test_range_then_list():
    assert _refs("[1-3, 7]") == [1, 2, 3, 7]


def test_plain_range_unchanged():
    assert _refs("[1-3]") == [1, 2, 3]


def test_oversized_range_is_capped_like_the_comma_form():
    # Same plausibility cap as the comma form: numbers over 300 are
    # statistics, not citations, and are filtered out one by one.
    refs = _refs("[1-10000]")
    assert refs == list(range(1, 301))


def test_range_crossing_the_cap_keeps_plausible_refs():
    assert _refs("[298-302]") == [298, 299, 300]


def test_reversed_range_yields_no_refs():
    text = "Prior work established this important result clearly and convincingly [3-1]."
    assert extract_cited_claims_from_text(text) == []
