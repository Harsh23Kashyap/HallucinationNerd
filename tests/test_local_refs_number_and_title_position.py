import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "web"))
from local_references import match_uploaded_references  # noqa: E402

REFS = {
    "1": {"title": "Attention Is All You Need", "raw": ""},
    "2": {"title": "Deep Residual Learning for Image Recognition", "raw": ""},
    "3": {"title": "Batch Normalization Accelerating Deep Network Training", "raw": ""},
}
ATT = "Attention Is All You Need Ashish Vaswani Noam Shazeer abstract"
RES = "Deep Residual Learning for Image Recognition Kaiming He abstract"
# a references page quoting the title far into the text, never at its start
DEEP = "some other paper " + "filler words " * 60 + ATT

BIG = dict(REFS, **{"1234": {"title": "A Survey of Quantization Methods", "raw": ""}})


def test_long_number_matching_a_bibliography_entry_wins():
    matched, names, unmatched = match_uploaded_references(BIG, [("1234.pdf", "any text")])
    assert matched == {"1234": "any text"} and names == {"1234": "1234.pdf"} and unmatched == []


def test_long_number_entry_wins_over_a_title_match_elsewhere():
    matched, _, unmatched = match_uploaded_references(BIG, [("1234.pdf", ATT)])
    assert matched == {"1234": ATT} and unmatched == []


def test_long_unknown_number_still_falls_back_to_title():
    matched, _, unmatched = match_uploaded_references(REFS, [("1706.pdf", ATT)])
    assert matched == {"1": ATT} and unmatched == []


def test_long_unknown_number_with_no_title_match_is_unmatched():
    matched, _, unmatched = match_uploaded_references(REFS, [("1706.pdf", "unrelated text here")])
    assert matched == {} and unmatched == ["1706.pdf"]


def test_small_unknown_number_still_unmatched():
    matched, _, unmatched = match_uploaded_references(REFS, [("99.pdf", ATT)])
    assert matched == {} and unmatched == ["99.pdf"]


def test_two_files_with_the_same_long_number_stay_unmatched():
    matched, _, unmatched = match_uploaded_references(BIG, [("1234.pdf", "a"), ("1234 copy.pdf", "b")])
    assert matched == {} and len(unmatched) == 2


def test_long_number_entry_with_empty_text_is_unmatched():
    matched, _, unmatched = match_uploaded_references(BIG, [("1234.pdf", "")])
    assert matched == {} and unmatched == ["1234.pdf"]


def test_title_at_the_start_still_matches():
    matched, _, unmatched = match_uploaded_references(REFS, [("1706.03762.pdf", ATT)])
    assert matched == {"1": ATT} and unmatched == []


def test_title_only_deep_in_the_text_does_not_match():
    matched, _, unmatched = match_uploaded_references(REFS, [("1706.03762.pdf", DEEP)])
    assert matched == {} and unmatched == ["1706.03762.pdf"]


def test_deep_title_does_not_match_even_for_a_plain_named_file():
    matched, _, unmatched = match_uploaded_references(REFS, [("attention.pdf", DEEP)])
    assert matched == {} and unmatched == ["attention.pdf"]


def test_deep_title_with_second_matching_file_stays_unmatched():
    matched, _, unmatched = match_uploaded_references(REFS, [("1706.03762.pdf", DEEP), ("x.pdf", ATT)])
    assert matched == {"1": ATT} and unmatched == ["1706.03762.pdf"]


def test_title_ending_right_after_the_window_does_not_match():
    head = "opening words " * 30 + "padding"
    matched, _, unmatched = match_uploaded_references(REFS, [("1706.03762.pdf", head + " " + ATT)])
    assert matched == {} and unmatched == ["1706.03762.pdf"]
