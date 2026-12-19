"""
PDF Claim Extractor — deterministic, regex-based extraction of cited claims from PDFs.

Unlike decompose_claims (LLM-based, strips markers) or arxiv_extractor (requires arXiv IDs),
this module simply extracts every sentence that contains a [N] citation marker, preserving
the marker and its reference number. This is what feeds into the verification pipeline
on the website.

Produces the same format as decompose_claims: [{"claim_text": "...", "cited_refs": [N, M]}]
"""

import re
from typing import List


# --- Author-year citation support -----------------------------------------
# Real papers cite "(Vaswani et al., 2017)", "(Devlin and Chang, 2018)",
# "(Peters et al., 2018a; Radford et al., 2018)", or narratively
# "Vaswani et al. (2017)". These map to resolver keys "surnameYEAR".
_AY_CHARS = r"A-Za-z\u00c0-\u017f\u00a8\u00b4'\u2019\-"
_AY_PAREN = re.compile(r"\(([^()]*(?:19|20)\d{2}[a-z]?[^()]*)\)")
_AY_PART = re.compile(
    r"([A-Z][" + _AY_CHARS + r"]+)"
    r"(?:\s+et\s+al\.?|\s+(?:and|&)\s+[A-Z][" + _AY_CHARS + r"]+)?"
    r"\s*,?\s*((?:19|20)\d{2}[a-z]?)"
)
_AY_NARRATIVE = re.compile(
    r"\b([A-Z][" + _AY_CHARS + r"]+(?:\s+et\s+al\.?)?)\s+\(((?:19|20)\d{2}[a-z]?)\)"
)
# Words that look like surnames in "(Word, 2019)" but are not citations.
_AY_STOPWORDS = {
    "table", "figure", "fig", "section", "sec", "appendix", "equation", "eq",
    "see", "e.g", "i.e", "cf", "aka", "in", "from", "published", "circa",
    # venues / non-citation parentheticals: "(NIPS 2017)", "(ICML, 2019)"
    "nips", "neurips", "icml", "iclr", "acl", "emnlp", "naacl", "eacl",
    "cvpr", "iccv", "eccv", "aaai", "ijcai", "kdd", "www", "sigir",
    "coling", "interspeech", "corr", "arxiv", "usa", "inc", "press",
}


def _author_year_refs(sentence: str) -> List[str]:
    """Extract author-year citation keys ("vaswani2017") from a sentence."""
    keys = []

    def _add(surname: str, year: str):
        surname = surname.strip()
        if surname.lower() in _AY_STOPWORDS:
            return
        keys.append(f"{surname.lower()}{year}")

    # PDF wraps hyphen-split surnames across lines ("Rad- ford"); rejoin for
    # key extraction only (claim text is left untouched).
    sentence = re.sub(r"([A-Za-z])- ([a-z])", r"\1\2", sentence)
    for paren in _AY_PAREN.findall(sentence):
        for part in paren.split(";"):
            m = _AY_PART.search(part)
            if m:
                _add(m.group(1), m.group(2))
    for m in _AY_NARRATIVE.finditer(sentence):
        surname = m.group(1).replace(" et al.", "").replace(" et al", "")
        _add(surname, m.group(2))
    return keys


def _strip_leading_heading(text: str) -> str:
    """Remove a leading section number like '3 ' or '3.1 ' that PDF extraction
    sometimes glues onto the start of a claim (e.g. '3 Model Architecture ...')."""
    return re.sub(r'^\s*\d+(?:\.\d+)*\s+', '', text).strip()


def extract_uncited_claims_from_text(text: str, max_claims: int = 25) -> List[dict]:
    """Extract substantive sentences that carry NO citation marker.

    The main extractor is citation-only, so uncited claims never enter the
    pipeline — which means the advertised "backup search for uncited claims"
    feature silently drops them. When the user enables backup databases, we call
    this so those claims are actually checked. Filtered + capped to avoid
    flooding results with every sentence of a long document.
    """
    ref_start = _find_references_start(text)
    body = text[:ref_start] if ref_start else text

    sentence_splitter = re.compile(r'(?<=[.!?])\s+(?=[A-Z])')
    sentences = sentence_splitter.split(body)

    claims = []
    seen = set()
    for sent in sentences:
        clean = re.sub(r'\s+', ' ', sent).strip()
        clean = _strip_leading_heading(clean)
        if not (40 <= len(clean) <= 400):
            continue
        if re.search(r'\[\d', clean):          # has a citation -> not uncited
            continue
        if _author_year_refs(clean):             # author-year citation -> not uncited
            continue
        if not re.search(r'[a-z]', clean):      # skip ALL-CAPS headings
            continue
        if not clean.rstrip().endswith(('.', '!', '?')):  # skip fragments/headings
            continue
        key = clean[:100]
        if key in seen:
            continue
        seen.add(key)
        claims.append({"claim_text": clean, "cited_refs": []})
        if len(claims) >= max_claims:
            break
    return claims


_SPLIT_BLOCKERS = re.compile(
    r"\b(but|unlike|while|whereas|however|although|though|which|that|who|whose|not|no|nor|"
    r"neither|except|despite|versus|vs|whereby|because|since|if|than|both)\b", re.I)
_SPLIT_PREPS = re.compile(
    r"\b(in|for|on|to|with|of|by|from|at|as|over|under|after|before|between|through|"
    r"into|about|against|during|via|using|across)\b", re.I)


def _split_per_item_citations(clean: str):
    """Split a sentence that gives a SEPARATE single reference to each list item into one
    claim per (item, citation) pair: "<lead-in> <item> [n]."

    Deliberately conservative. The sentence is split only when it is exactly
        <lead-in> [introducer] <item> [n] (, | and | or | , and ...) <item> [n] ... [.]
    with nothing after the last citation, no contrast/negation/relative-clause words, and
    short noun-phrase-like items. Anything else (trailing predicate, contrast, negation,
    clauses, joint "[1, 2]" or range "[1-3]" markers) is returned unchanged (None) so the
    claim text and citation association are never altered. The list introducer ("such as",
    "including", ...) stays in the lead-in.

    Returns a list of (claim_text, [ref_num]) pairs, or None.
    """
    single = re.compile(r'\[\s*(\d{1,3})\s*\]')
    if len(single.findall(clean)) < 2:
        return None
    # any other bracketed citation form (joint, range, mixed, adjacent "[1], [2]") -> keep whole
    if re.search(r'\[[^\]]*\]', single.sub('', clean)):
        return None
    if re.search(r'\[\s*\d{1,3}\s*\]\s*,?\s*\[', clean):
        return None
    last_end = [m.end() for m in single.finditer(clean)][-1]
    if clean[last_end:].strip(' .;!?') != '':
        return None  # text after the last citation: shared predicate/other meaning, keep whole
    first = single.search(clean).start()
    head = clean[:first]
    intro = re.search(r'\b(such as|including|namely|like)\b|:', head, flags=re.I)
    if intro:
        lead_in = clean[:intro.end()].strip().rstrip(',;')
        list_region = clean[intro.end():]
        if _SPLIT_BLOCKERS.search(lead_in):
            return None
        first_item_ok_preps = True
    else:
        prep = None
        for m in re.finditer(r'\b(in|for|on|to|with)\b', head, flags=re.I):
            prep = m
        if not prep:
            return None
        lead_in = clean[:prep.end()].strip().rstrip(',;:')
        list_region = clean[prep.end():]
        if _SPLIT_BLOCKERS.search(lead_in) or ',' in lead_in:
            return None
        first_item_ok_preps = False
    if len(lead_in) < 3 or len(lead_in.split()) < 2:
        return None

    pieces, prev = [], 0
    for m in single.finditer(list_region):
        pieces.append((list_region[prev:m.start()], int(m.group(1))))
        prev = m.end()
    if len(pieces) < 2:
        return None

    out = []
    for i, (txt, num) in enumerate(pieces):
        item = re.sub(r'^[\s,;]*(?:(?:and|or)\b)?\s*', '', txt, flags=re.I).strip(' ,;.')
        if not item or len(item.split()) > 7:
            return None
        if _SPLIT_BLOCKERS.search(item) or re.search(r'[;:()]', item):
            return None
        if (i > 0 or not intro or not first_item_ok_preps) and _SPLIT_PREPS.search(item):
            return None
        if i > 0 and ',' in item.strip():
            return None
        out.append((f"{lead_in} {item} [{num}].", num))
    return out


def extract_cited_claims_from_text(text: str, max_claims: int = 200) -> List[dict]:
    """
    Extract sentences/clauses containing citation markers [N] from document text.
    Returns claims in the same format as decompose_claims.
    
    Works with all numbered citation formats: [1], [1,2], [1, 2, 3], [1-3]
    """
    # Find the main body (skip references section at the end)
    ref_start = _find_references_start(text)
    body = text[:ref_start] if ref_start else text

    # Reunite sentences fragmented across newlines. HTML extraction with
    # strip=True puts every text node on its own line, and PDF extraction wraps
    # lines mid-sentence; both shatter the sentence splitter. Collapse single
    # newlines to spaces so full sentences survive (paragraph breaks become one
    # space too, which is fine for sentence-boundary splitting on .!?).
    body = re.sub(r'[ \t]*\n+[ \t]*', ' ', body)

    # Citation pattern: [1] or [1, 2] or [1,2,3] or [1-3]
    cite_pattern = re.compile(r'\[\s*(\d+(?:[\s,\-]+\d+)*)\s*\]')  # tolerate '[ 13 ]' (ar5iv HTML)

    # H2 fix: protect common academic abbreviations from being treated as
    # sentence boundaries. The naive `(?<=[.!?])\s+(?=[A-Z\[])` would
    # incorrectly split at "et al.", "Fig.", "i.e.", "e.g.", etc.
    _ABBREVIATIONS = (
        "et al", "Fig", "Eq", "i.e", "e.g", "cf", "vs", "approx",
        "Dr", "Mr", "Mrs", "Ms", "Prof", "St", "No", "Inc", "Ltd",
        "Co", "Corp", "al", "pp", "Vol",
    )
    # Use a placeholder that contains a non-period char so the splitter
    # doesn't see "<placeholder>." as a sentence boundary either.
    _ABBREV_PLACEHOLDER = "\x00ABBR\x00"

    body_protected = body
    for abbr in _ABBREVIATIONS:
        # Replace `<abbr>.` with `<abbr><placeholder>` (the period is
        # removed, not kept), so the splitter skips this as a boundary.
        body_protected = re.sub(
            r"(\b" + re.escape(abbr) + r")\.",
            r"\1" + _ABBREV_PLACEHOLDER,
            body_protected,
        )

    sentence_splitter = re.compile(r'(?<=[.!?])\s+(?=[A-Z\[])')
    sentences = sentence_splitter.split(body_protected)
    # Restore the period for each abbreviation occurrence
    sentences = [s.replace(_ABBREV_PLACEHOLDER, ".") for s in sentences]

    claims = []
    seen = set()  # Avoid duplicate claims

    for sent in sentences:
        sent = sent.strip()
        if not sent or len(sent) < 30:
            continue

        # Find all citation markers in this sentence ([n] numeric and/or
        # author-year "(Vaswani et al., 2017)")
        matches = cite_pattern.findall(sent)
        ay_refs = _author_year_refs(sent)
        if not matches and not ay_refs:
            continue

        # Parse citation numbers
        cited_refs = []
        for match in matches:
            # Each comma-separated part is a number or a range, so mixed
            # markers like "1, 3-5" keep every reference.
            for part in match.split(','):
                part = part.strip()
                if '-' in part:
                    bounds = part.split('-')
                    if len(bounds) != 2:
                        continue
                    try:
                        start, end = int(bounds[0].strip()), int(bounds[1].strip())
                    except ValueError:
                        continue
                    # Cap at a plausible citation number, as below, and
                    # never materialise the part of a range past the cap:
                    # "[1-10000]" must not expand to ten thousand refs.
                    cited_refs.extend(range(start, min(end, 300) + 1))
                elif part.isdigit() and int(part) <= 300:
                    # Cap at a plausible citation number: brackets like
                    # "656 s [648, 661]" are statistics (IQRs), not citations.
                    cited_refs.append(int(part))

        cited_refs.extend(ay_refs)
        if not cited_refs:
            continue

        # Clean the sentence (remove line breaks from PDF extraction)
        clean = re.sub(r'\s+', ' ', sent).strip()
        clean = _strip_leading_heading(clean)
        # Remove very long sentences (likely parsing errors)
        if len(clean) > 500:
            # Try to extract just the clause around the citation
            clean = _extract_clause_around_citation(clean, cite_pattern)
            if not clean:
                continue

        # Deduplicate
        key = clean[:100]
        if key in seen:
            continue
        seen.add(key)

        # If this sentence attributes a separate reference to each list item
        # ("X [1], Y [2], and Z [3]"), split it into one claim per (item, citation) pair so
        # each reference is checked only against its own item -- not the whole list. A single
        # citation or a joint "[1, 2]" is left as one claim.
        split = _split_per_item_citations(clean)
        if split:
            for clause_text, num in split:
                k2 = ("split", clause_text)
                if k2 in seen:
                    continue
                seen.add(k2)
                claims.append({"claim_text": clause_text, "cited_refs": [num]})
                if len(claims) >= max_claims:
                    break
            if len(claims) >= max_claims:
                break
            continue

        claims.append({
            "claim_text": clean,
            "cited_refs": sorted(set(cited_refs), key=str),
        })

        if len(claims) >= max_claims:
            # H3: log a warning so silent truncation is visible in dev.
            import sys
            print(
                f"  [WARN] claim extraction truncated at {max_claims} claims; "
                f"raise max_claims parameter if you need more.",
                file=sys.stderr,
            )
            break

    return claims


def _extract_clause_around_citation(text: str, cite_pattern) -> str:
    """Extract the clause containing the citation from a long sentence."""
    match = cite_pattern.search(text)
    if not match:
        return ""

    # Take ~200 chars around the citation
    start = max(0, match.start() - 150)
    end = min(len(text), match.end() + 50)

    # Extend to sentence boundaries
    while start > 0 and text[start] not in '.!?;':
        start -= 1
    if start > 0:
        start += 2  # skip the period and space

    clause = text[start:end].strip()
    return clause if len(clause) > 30 else ""


def _find_references_start(text: str) -> int:
    """Find where the References/Bibliography section starts."""
    patterns = [
        r'\n\s*References?\s*\n',
        r'\n\s*REFERENCES?\s*\n',
        r'\n\s*Bibliography\s*\n',
    ]
    for p in patterns:
        match = re.search(p, text)
        if match:
            return match.start()

    # Fallback: find last occurrence of [1] at start of line (typical bib entry)
    matches = list(re.finditer(r'\n\s*\[1\]\s+[A-Z]', text))
    if matches:
        return matches[-1].start()

    return len(text)


def split_multi_ref_claims(claims: List[dict], max_refs_per_claim: int = 3) -> List[dict]:
    """
    Split claims with many citations into smaller per-citation-group claims.
    
    A claim like "methods use attention [62,68], adapters [14,23], noise [26,27]"
    becomes 3 claims, each with the clause relevant to its citation group.
    
    Claims with <= max_refs_per_claim citations are left unchanged.
    """
    import re
    
    result = []
    cite_pattern = re.compile(r'\[\s*(\d+(?:[\s,]+\d+)*)\s*\]')  # tolerate '[ 13 ]' (ar5iv HTML)
    
    for claim in claims:
        refs = claim.get("cited_refs", [])
        text = claim.get("claim_text", "")
        
        # If few refs, keep as-is
        if len(refs) <= max_refs_per_claim:
            result.append(claim)
            continue
        
        # Find all citation positions in the text
        matches = list(cite_pattern.finditer(text))
        if len(matches) <= 1:
            # Only one citation bracket (just many numbers in it) — keep as-is
            result.append(claim)
            continue
        
        # Try to split into per-bracket clauses. If ANY resulting clause is too
        # short (a coherent phrase like "long short-term memory [13]" being torn
        # at a comma), abandon the split and keep the whole sentence — per-ref
        # verification still checks each ref, but against full-context text
        # instead of a meaningless fragment.
        pieces = []
        fragmented = False
        for match in matches:
            pos = match.start()
            clause_start = max(0, pos - 200)
            for i in range(pos - 1, max(0, pos - 200), -1):
                if text[i] in ',;.':
                    clause_start = i + 1
                    break

            clause = text[clause_start:match.end()].strip()

            bracket_refs = []
            for num in match.group(1).split(','):
                num = num.strip()
                if num.isdigit():
                    bracket_refs.append(int(num))

            if len(clause) < 40 or not bracket_refs:
                fragmented = True
                break
            pieces.append({"claim_text": clause, "cited_refs": bracket_refs})

        if pieces and not fragmented:
            result.extend(pieces)
        else:
            result.append(claim)  # keep whole rather than emit fragments

    return result
