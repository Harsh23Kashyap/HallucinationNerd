"""Audit a BibTeX bibliography before it reaches the verifier.

The verifier checks whether cited sources support their claims, but a
bibliography can be broken before any claim is checked: the same paper
entered twice under two keys, a DOI with a typo, an arXiv id that cannot
exist, a key the paper cites that the .bib never defines. Those defects
surface downstream as UNVERIFIABLE verdicts that look like the source's
fault. This tool finds them first, offline, with the standard library:

    python bibtex_audit.py refs.bib                  # audit, plain text
    python bibtex_audit.py refs.bib --tex paper.tex  # + cited/uncited keys
    python bibtex_audit.py refs.bib --json           # machine-readable
    python bibtex_audit.py refs.bib --export-articles > articles.json

``--export-articles`` prints the entries in the ``retrieved_articles``
shape verify_hallucinations.py already accepts (id = citation key,
title, and a DOI/arXiv/URL link when the entry carries one), so a .bib
file can seed a verification run without hand-copying references.

Exit code is 1 when any finding is reported, 0 when the bibliography
is clean, 2 when the input cannot be read. Nothing is fetched: a DOI
is checked for shape, never resolved.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass, field


@dataclass
class BibEntry:
    entry_type: str
    key: str
    fields: dict = field(default_factory=dict)


# ---------------------------------------------------------------- parsing

def _read_braced(text, i):
    """text[i] is '{'; return (inner text, index just past matching '}')."""
    depth, start = 0, i
    while i < len(text):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[start + 1:i], i + 1
        i += 1
    return text[start + 1:], len(text)  # unbalanced: take the rest


def _read_quoted(text, i):
    """text[i] is '"'; a quote inside braces does not end the value."""
    depth, start = 0, i
    i += 1
    while i < len(text):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth = max(0, depth - 1)
        elif text[i] == '"' and depth == 0:
            return text[start + 1:i], i + 1
        i += 1
    return text[start + 1:], len(text)


def _read_value(text, i, strings):
    """One field value: braced/quoted/bare parts joined by '#'."""
    parts = []
    while True:
        while i < len(text) and text[i] in " \t\r\n":
            i += 1
        if i >= len(text):
            break
        if text[i] == "{":
            value, i = _read_braced(text, i)
            parts.append(value)
        elif text[i] == '"':
            value, i = _read_quoted(text, i)
            parts.append(value)
        else:
            m = re.match(r"[^,}\)#\s]+", text[i:])
            if not m:
                break
            token = m.group(0)
            i += len(token)
            parts.append(strings.get(token.lower(), token))
        while i < len(text) and text[i] in " \t\r\n":
            i += 1
        if i < len(text) and text[i] == "#":
            i += 1
            continue
        break
    return "".join(parts).strip(), i


def parse_bibtex(text):
    """Parse .bib text into BibEntry objects, in file order.

    Handles nested braces, quoted values, @string expansion and '#'
    concatenation. @comment/@preamble blocks are skipped. Duplicate
    keys are kept (both entries) so the audit can flag them instead of
    one silently shadowing the other, as BibTeX itself would do.
    """
    strings, entries = {}, []
    i = 0
    while True:
        at = text.find("@", i)
        if at == -1:
            break
        m = re.match(r"@([A-Za-z]+)\s*([({])", text[at:])
        if not m:
            i = at + 1
            continue
        entry_type = m.group(1).lower()
        open_ch = m.group(2)
        close_ch = "}" if open_ch == "{" else ")"
        j = at + m.end()
        if entry_type in ("comment", "preamble"):
            if open_ch == "{":
                _, i = _read_braced(text, j - 1)
            else:
                depth, i = 1, j
                while i < len(text) and depth:
                    depth += (text[i] == "(") - (text[i] == ")")
                    i += 1
            continue
        if entry_type == "string":
            name = re.match(r"\s*([^=\s]+)\s*=", text[j:])
            if name:
                value, i = _read_value(text, j + name.end(), strings)
                strings[name.group(1).lower()] = value
            else:
                i = j
            continue
        key_m = re.match(r"\s*([^,\s" + re.escape(close_ch) + r"]+)\s*,?", text[j:])
        if not key_m:
            i = j
            continue
        entry = BibEntry(entry_type=entry_type, key=key_m.group(1))
        i = j + key_m.end()
        while i < len(text):
            while i < len(text) and text[i] in " \t\r\n,":
                i += 1
            if i >= len(text) or text[i] == close_ch:
                i += 1
                break
            name_m = re.match(r"([A-Za-z][A-Za-z0-9_-]*)\s*=", text[i:])
            if not name_m:  # unparseable fragment: skip to next comma
                nxt = text.find(",", i)
                if nxt == -1:
                    i = len(text)
                    break
                i = nxt + 1
                continue
            value, i = _read_value(text, i + name_m.end(), strings)
            entry.fields[name_m.group(1).lower()] = value
        entries.append(entry)
    return entries


# ---------------------------------------------------------------- auditing

# Fields a reader needs to find the source again, per entry type.
# Deliberately the minimum: this flags entries that cannot be checked,
# not entries that merely lack optional metadata.
_REQUIRED = {
    "article": ("author", "title", "journal", "year"),
    "inproceedings": ("author", "title", "booktitle", "year"),
    "conference": ("author", "title", "booktitle", "year"),
    "book": ("title", "publisher", "year"),
    "incollection": ("author", "title", "booktitle", "publisher", "year"),
    "phdthesis": ("author", "title", "school", "year"),
    "mastersthesis": ("author", "title", "school", "year"),
    "techreport": ("author", "title", "institution", "year"),
}
_DEFAULT_REQUIRED = ("title", "year")

_DOI_RE = re.compile(r"^10\.\d{4,9}/\S+$")
# New-style arXiv ids: YYMM.NNNNN, month 01-12. Old-style: archive/YYMMNNN.
_ARXIV_NEW = re.compile(r"^(\d{2})(\d{2})\.(\d{4,5})(v\d+)?$")
_ARXIV_OLD = re.compile(r"^[a-z-]+(\.[A-Z]{2})?/\d{7}(v\d+)?$")


def normalize_doi(raw):
    doi = raw.strip().strip("{}").lower()
    doi = re.sub(r"^(https?://)?(dx\.)?doi\.org/", "", doi)
    doi = re.sub(r"^doi:\s*", "", doi)
    return doi.rstrip(".")


def _normalize_title(raw):
    title = re.sub(r"[{}\\]", "", raw).lower()
    return re.sub(r"[^a-z0-9]+", " ", title).strip()


def _arxiv_id(entry):
    eprint = entry.fields.get("eprint", "").strip()
    if not eprint:
        return None
    prefix = entry.fields.get("archiveprefix", "").lower()
    if prefix and prefix != "arxiv":
        return None
    return re.sub(r"^arxiv:\s*", "", eprint, flags=re.I)


def _valid_arxiv_id(value):
    m = _ARXIV_NEW.match(value)
    if m:
        return 1 <= int(m.group(2)) <= 12
    return bool(_ARXIV_OLD.match(value))


def audit_entries(entries):
    """Return a list of findings: {code, key|keys, detail}."""
    findings = []

    def add(code, detail, key=None, keys=None):
        finding = {"code": code, "detail": detail}
        if keys is not None:
            finding["keys"] = keys
        else:
            finding["key"] = key
        findings.append(finding)

    by_key = {}
    for entry in entries:
        by_key.setdefault(entry.key, []).append(entry)
    for key, group in by_key.items():
        if len(group) > 1:
            add("duplicate_key",
                f"key {key!r} is defined {len(group)} times; BibTeX "
                "keeps only one, so citations may resolve to the wrong "
                "paper", keys=[key] * len(group))

    for field_name, code, normalize in (
            ("doi", "duplicate_doi", normalize_doi),
            ("title", "duplicate_title", _normalize_title)):
        seen = {}
        for entry in entries:
            raw = entry.fields.get(field_name, "")
            if raw.strip():
                seen.setdefault(normalize(raw), []).append(entry.key)
        for value, keys in seen.items():
            if len(keys) > 1 and len(set(keys)) > 1:
                add(code, f"{field_name} {value!r} appears under "
                          f"{len(keys)} keys", keys=keys)

    for entry in entries:
        required = _REQUIRED.get(entry.entry_type, _DEFAULT_REQUIRED)
        for name in required:
            if not entry.fields.get(name, "").strip():
                add(f"missing_{name}",
                    f"@{entry.entry_type} entry has no {name}, so the "
                    "source cannot be identified from this entry alone",
                    key=entry.key)
        doi = entry.fields.get("doi", "").strip()
        if doi and not _DOI_RE.match(normalize_doi(doi)):
            add("malformed_doi", f"doi {doi!r} is not of the form "
                                 "10.<registrant>/<suffix>", key=entry.key)
        arxiv = _arxiv_id(entry)
        if arxiv and not _valid_arxiv_id(arxiv):
            add("malformed_arxiv_id",
                f"eprint {arxiv!r} is not a valid arXiv identifier",
                key=entry.key)
        year = entry.fields.get("year", "").strip()
        if year and not re.fullmatch(r"(1[5-9]|20)\d{2}", year):
            add("malformed_year", f"year {year!r} is not a four-digit "
                                  "year", key=entry.key)
    return findings


# ------------------------------------------------------------ tex cross-check

_CITE_RE = re.compile(
    r"\\(?:cite|citep|citet|citeauthor|citeyear|citeyearpar|citealp|"
    r"citealt|parencite|textcite|autocite|footcite|nocite)\*?"
    r"(?:\s*\[[^\]]*\]){0,2}\s*\{([^}]*)\}")


def extract_cited_keys(tex):
    """Keys a .tex source cites, ignoring commented-out lines.

    Returns None for \\nocite{*}, which cites every entry.
    """
    uncommented = []
    for line in tex.splitlines():
        # A % starts a comment unless escaped as \%.
        uncommented.append(re.sub(r"(?<!\\)%.*", "", line))
    keys = set()
    for group in _CITE_RE.findall("\n".join(uncommented)):
        for key in group.split(","):
            key = key.strip()
            if key == "*":
                return None
            if key:
                keys.add(key)
    return keys


def cross_check(entries, cited):
    """Findings for keys cited but undefined, and defined but uncited."""
    if cited is None:  # \nocite{*}
        return []
    defined = {e.key for e in entries}
    findings = []
    for key in sorted(cited - defined):
        findings.append({
            "code": "cited_but_missing", "key": key,
            "detail": "cited in the .tex file but not defined in the "
                      ".bib file; the citation resolves to nothing"})
    for key in sorted(defined - cited):
        findings.append({
            "code": "present_but_uncited", "key": key,
            "detail": "defined in the .bib file but never cited; "
                      "either cite it or drop it"})
    return findings


# ------------------------------------------------------------------ export

def to_retrieved_articles(entries):
    """Entries in verify_hallucinations.py's retrieved_articles shape."""
    articles = []
    for entry in entries:
        article = {
            "id": entry.key,
            "title": re.sub(r"[{}\\]", "",
                            entry.fields.get("title", "")).strip(),
        }
        doi = entry.fields.get("doi", "").strip()
        arxiv = _arxiv_id(entry)
        url = entry.fields.get("url", "").strip()
        if doi and _DOI_RE.match(normalize_doi(doi)):
            article["url"] = "https://doi.org/" + normalize_doi(doi)
        elif arxiv and _valid_arxiv_id(arxiv):
            article["url"] = "https://arxiv.org/abs/" + arxiv
        elif url:
            article["url"] = url
        articles.append(article)
    return articles


# --------------------------------------------------------------------- CLI

def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="bibtex_audit",
        description="Audit a BibTeX bibliography for duplicate, missing "
                    "and malformed references (offline).")
    ap.add_argument("bib", help="Path to the .bib file")
    ap.add_argument("--tex", help="Also cross-check against the keys "
                                  "this .tex file cites")
    ap.add_argument("--json", action="store_true",
                    help="Emit the report as JSON")
    ap.add_argument("--export-articles", action="store_true",
                    help="Print entries as retrieved_articles JSON for "
                         "verify_hallucinations.py instead of auditing")
    args = ap.parse_args(argv)
    try:
        with open(args.bib, encoding="utf-8") as f:
            entries = parse_bibtex(f.read())
        cited = None
        if args.tex:
            with open(args.tex, encoding="utf-8") as f:
                cited = extract_cited_keys(f.read())
    except OSError as exc:
        print(f"Error: cannot read input: {exc}", file=sys.stderr)
        return 2

    if args.export_articles:
        print(json.dumps(to_retrieved_articles(entries), indent=2))
        return 0

    findings = audit_entries(entries)
    if args.tex:
        findings += cross_check(entries, cited)
    if args.json:
        print(json.dumps({"entries": len(entries),
                          "findings": findings}, indent=2))
    elif findings:
        print(f"{len(entries)} entries, {len(findings)} finding(s):")
        for finding in findings:
            where = finding.get("key") or ", ".join(finding["keys"])
            print(f"  [{finding['code']}] {where}: {finding['detail']}")
    else:
        print(f"{len(entries)} entries, no findings.")
    return 1 if findings else 0


if __name__ == "__main__":
    raise SystemExit(main())
