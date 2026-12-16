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


@pytest.mark.parametrize("name", ["1706.03762.pdf", "2017_attention.pdf", "2017 Vaswani.pdf",
                                  "10.5555_attention.pdf"])
def test_file_named_with_non_reference_number_matches_by_title(name):
    matched, names, unmatched = match_uploaded_references(REFS, [(name, ATT)])
    assert matched == {"1": ATT} and names == {"1": name} and unmatched == []


def test_arxiv_id_and_year_names_in_one_upload():
    matched, _, unmatched = match_uploaded_references(
        REFS, [("1706.03762.pdf", ATT), ("2015_resnet.pdf", RES)])
    assert sorted(matched) == ["1", "2"] and unmatched == []


def test_non_reference_number_with_no_title_match_is_unmatched():
    matched, _, unmatched = match_uploaded_references(REFS, [("2020.pdf", "unrelated text here")])
    assert matched == {} and unmatched == ["2020.pdf"]


def test_non_reference_number_with_empty_text_is_unmatched():
    matched, _, unmatched = match_uploaded_references(REFS, [("1706.03762.pdf", "")])
    assert matched == {} and unmatched == ["1706.03762.pdf"]


def test_reference_number_still_wins_over_title():
    matched, _, _ = match_uploaded_references(REFS, [("2.pdf", ATT)])
    assert matched == {"2": ATT}


def test_bracket_number_still_wins():
    matched, _, _ = match_uploaded_references(REFS, [("[3] anything.pdf", ATT)])
    assert matched == {"3": ATT}


def test_fallback_title_ambiguity_is_still_unmatched():
    refs = dict(REFS, **{"4": {"title": "Attention Is All You Need", "raw": ""}})
    matched, _, unmatched = match_uploaded_references(refs, [("1706.03762.pdf", ATT)])
    assert matched == {} and unmatched == ["1706.03762.pdf"]


def test_two_files_same_reference_stay_unmatched():
    matched, _, unmatched = match_uploaded_references(
        REFS, [("1706.03762.pdf", ATT), ("attention_v2.pdf", ATT)])
    assert matched == {} and sorted(unmatched) == ["1706.03762.pdf", "attention_v2.pdf"]


def test_numbered_file_and_arxiv_file_for_same_reference_conflict():
    matched, _, unmatched = match_uploaded_references(
        REFS, [("1.pdf", ATT), ("1706.03762.pdf", ATT)])
    assert matched == {} and len(unmatched) == 2


def test_plain_title_named_file_still_matches():
    matched, _, _ = match_uploaded_references(REFS, [("resnet.pdf", RES)])
    assert matched == {"2": RES}


def test_ligature_title_matches_after_fallback():
    refs = {"1": {"title": "Efficient Transformers A Survey", "raw": ""}}
    matched, _, _ = match_uploaded_references(refs, [("2009.06732.pdf", "E\ufb03cient Transformers A Survey Tay")])
    assert matched == {"1": "E\ufb03cient Transformers A Survey Tay"}


def test_unmatched_nothing_uploaded():
    assert match_uploaded_references(REFS, []) == ({}, {}, [])


def test_small_unknown_number_is_not_reassigned_by_title():
    matched, _, unmatched = match_uploaded_references(REFS, [("99.pdf", ATT)])
    assert matched == {} and unmatched == ["99.pdf"]


def test_bibliography_number_at_or_above_1000_still_wins():
    refs = dict(REFS, **{"1000": {"title": "Some Thousandth Reference Title", "raw": ""},
                         "1706": {"title": "Another Reference Entirely Here", "raw": ""}})
    matched, names, unmatched = match_uploaded_references(refs, [("1000.pdf", ATT)])
    assert matched == {"1000": ATT} and unmatched == []
    # but the dotted arXiv form is still an id, not entry 1706
    matched, names, unmatched = match_uploaded_references(refs, [("1706.03762.pdf", ATT)])
    assert matched == {"1": ATT} and unmatched == []


def test_title_after_header_lines_still_matches():
    head = "Proceedings of the Example Conference volume twelve pages one to nine\n" + ATT
    matched, _, unmatched = match_uploaded_references(REFS, [("1706.03762.pdf", head)])
    assert matched == {"1": head} and unmatched == []


def test_title_only_mentioned_in_later_prose_does_not_match():
    prose = " ".join(["filler"] * 100) + " we build on Attention Is All You Need throughout"
    matched, _, unmatched = match_uploaded_references(REFS, [("1706.03762.pdf", prose)])
    assert matched == {} and unmatched == ["1706.03762.pdf"]
    # same for an unnumbered file
    matched, _, unmatched = match_uploaded_references(REFS, [("paper.pdf", prose)])
    assert matched == {} and unmatched == ["paper.pdf"]
