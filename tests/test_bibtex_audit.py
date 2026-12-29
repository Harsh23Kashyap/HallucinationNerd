"""BibTeX audit: parse a .bib file, flag bibliography defects, cross-check
against the keys a .tex file actually cites, and export entries in the
retrieved_articles shape verify_hallucinations.py already accepts.
All offline, standard library only."""
import json

from bibtex_audit import (
    audit_entries,
    extract_cited_keys,
    main,
    parse_bibtex,
    to_retrieved_articles,
)

BIB = r"""
% a comment line
@string{neurips = {Advances in Neural Information Processing Systems}}
@comment{this whole entry is ignored}

@article{smith2020,
  author  = {Smith, Jane and Doe, John},
  title   = {A {Nested} Title with {Braces}},
  journal = neurips,
  year    = {2020},
  doi     = {10.1000/xyz123},
}

@inproceedings{lee2021,
  author    = "Lee, Kim",
  title     = "Quoted " # {Title},
  booktitle = neurips,
  year      = 2021,
  eprint    = {2101.01234},
  archivePrefix = {arXiv},
}
"""


def test_parse_nested_braces_quotes_and_string_expansion():
    entries = parse_bibtex(BIB)
    assert [e.key for e in entries] == ["smith2020", "lee2021"]
    smith, lee = entries
    assert smith.entry_type == "article"
    assert smith.fields["title"] == "A {Nested} Title with {Braces}"
    assert smith.fields["journal"] == (
        "Advances in Neural Information Processing Systems")
    assert lee.fields["title"] == "Quoted Title"
    assert lee.fields["year"] == "2021"


def test_parse_keeps_duplicate_keys_for_the_audit_to_flag():
    entries = parse_bibtex(
        "@misc{a, title={One}, year={2020}}\n@misc{a, title={Two}, year={2021}}\n")
    assert len(entries) == 2
    codes = [f["code"] for f in audit_entries(entries)]
    assert "duplicate_key" in codes


def test_audit_flags_duplicate_doi_and_title_across_spellings():
    entries = parse_bibtex(r"""
@article{a, author={A}, title={Same Title!}, journal={J}, year={2020},
         doi={https://doi.org/10.1000/XYZ123}}
@article{b, author={B}, title={same title}, journal={J}, year={2021},
         doi={doi:10.1000/xyz123}}
""")
    findings = audit_entries(entries)
    by_code = {f["code"]: f for f in findings}
    assert by_code["duplicate_doi"]["keys"] == ["a", "b"]
    assert by_code["duplicate_title"]["keys"] == ["a", "b"]


def test_audit_flags_missing_fields_and_malformed_identifiers():
    entries = parse_bibtex(r"""
@article{broken, title={No author, journal or year}, doi={not-a-doi}}
@misc{badarxiv, title={T}, year={20x1}, eprint={9999.99999},
      archivePrefix={arXiv}}
""")
    findings = audit_entries(entries)
    broken = {f["code"] for f in findings if f["key"] == "broken"}
    assert {"missing_author", "missing_journal", "missing_year",
            "malformed_doi"} <= broken
    bad = {f["code"] for f in findings if f["key"] == "badarxiv"}
    assert "malformed_year" in bad
    assert "malformed_arxiv_id" in bad


def test_clean_bibliography_has_no_findings():
    assert audit_entries(parse_bibtex(BIB)) == []


def test_extract_cited_keys_from_tex():
    tex = r"""
We build on \cite{smith2020} and \citep[see][p.~2]{lee2021, doe2019}.
\citet{smith2020} again. % \cite{ghost1999} is commented out
100\% of \citeauthor{lee2021}'s method.
"""
    assert extract_cited_keys(tex) == {"smith2020", "lee2021", "doe2019"}


def test_nocite_star_cites_everything():
    assert extract_cited_keys(r"\nocite{*}") is None


def test_to_retrieved_articles_prefers_doi_then_arxiv_then_url():
    entries = parse_bibtex(BIB + r"""
@misc{web, title={A Page}, year={2022}, url={https://example.org/p}}
@misc{bare, title={No Link}, year={2023}}
""")
    articles = to_retrieved_articles(entries)
    by_id = {a["id"]: a for a in articles}
    assert by_id["smith2020"]["url"] == "https://doi.org/10.1000/xyz123"
    assert by_id["smith2020"]["title"] == "A Nested Title with Braces"
    assert by_id["lee2021"]["url"] == "https://arxiv.org/abs/2101.01234"
    assert by_id["web"]["url"] == "https://example.org/p"
    assert "url" not in by_id["bare"]


def test_cli_json_cross_check_and_exit_codes(tmp_path, capsys):
    bib = tmp_path / "refs.bib"
    bib.write_text(BIB, encoding="utf-8")
    tex = tmp_path / "paper.tex"
    tex.write_text(r"\cite{smith2020, missing2024}", encoding="utf-8")

    assert main([str(bib), "--tex", str(tex), "--json"]) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["entries"] == 2
    codes = {f["code"] for f in report["findings"]}
    assert "cited_but_missing" in codes
    assert "present_but_uncited" in codes

    tex.write_text(r"\cite{smith2020, lee2021}", encoding="utf-8")
    assert main([str(bib), "--tex", str(tex), "--json"]) == 0


def test_cli_export_articles(tmp_path, capsys):
    bib = tmp_path / "refs.bib"
    bib.write_text(BIB, encoding="utf-8")
    assert main([str(bib), "--export-articles"]) == 0
    articles = json.loads(capsys.readouterr().out)
    assert [a["id"] for a in articles] == ["smith2020", "lee2021"]
