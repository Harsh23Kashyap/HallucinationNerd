"""Summarise a file of per-claim verdicts into a report.

The verifier emits one verdict per claim; reading a long JSON list to
answer "how much of this answer held up, and which reference let it
down" is manual work. This aggregates verdicts offline (standard
library only): counts and rates per verdict, mean confidence, a
per-reference breakdown, and the flagged claims worth re-checking
first. Accepts a JSON list of verdict objects, or an object with a
``results``/``claims``/``verdicts`` list, in the shape
verify_hallucinations.py produces (claim_text, verdict, confidence,
cited_refs).

    python verdict_report.py verdicts.json            # Markdown
    python verdict_report.py verdicts.json --json     # structured

Exit code 1 when any claim is flagged (NOT_SUPPORTED / CONTRADICTED /
FABRICATED / NO_BACKUP_FOUND), 0 otherwise, 2 on unreadable input, so
it can gate an answer pipeline in CI.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from typing import Any

FLAGGED = {"NOT_SUPPORTED", "CONTRADICTED", "FABRICATED", "NO_BACKUP_FOUND"}
_ORDER = ["SUPPORTED", "BACKUP_FOUND", "PARTIALLY_SUPPORTED", "BACKUP_PARTIAL",
          "UNVERIFIABLE", "NOT_SUPPORTED", "NO_BACKUP_FOUND", "CONTRADICTED", "FABRICATED"]


def _rows(data: Any) -> list[dict]:
    if isinstance(data, dict):
        for key in ("results", "claims", "verdicts"):
            if isinstance(data.get(key), list):
                data = data[key]
                break
    if not isinstance(data, list):
        return []
    return [r for r in data if isinstance(r, dict) and str(r.get("verdict", "")).strip()]


def summarize_verdicts(data: Any) -> dict:
    rows = _rows(data)
    total = len(rows)
    counts = Counter(str(r["verdict"]).strip().upper() for r in rows)
    confidences = [float(r["confidence"]) for r in rows
                   if isinstance(r.get("confidence"), (int, float))]
    per_ref: dict[Any, Counter] = defaultdict(Counter)
    for row in rows:
        verdict = str(row["verdict"]).strip().upper()
        for ref in row.get("cited_refs") or []:
            per_ref[ref]["claims"] += 1
            if verdict in ("SUPPORTED", "BACKUP_FOUND"):
                per_ref[ref]["supported"] += 1
            if verdict in FLAGGED:
                per_ref[ref]["flagged"] += 1
    worst = [
        {"claim_text": str(r.get("claim_text", "")), "verdict": str(r["verdict"]).upper(),
         "confidence": r.get("confidence"), "cited_refs": r.get("cited_refs") or []}
        for r in rows if str(r["verdict"]).strip().upper() in FLAGGED
    ]
    worst.sort(key=lambda w: -(w["confidence"] or 0))
    supported = counts.get("SUPPORTED", 0) + counts.get("BACKUP_FOUND", 0)
    return {
        "total": total,
        "by_verdict": {k: counts[k] for k in _ORDER if k in counts} |
                      {k: v for k, v in counts.items() if k not in _ORDER},
        "supported_rate": round(supported / total, 4) if total else None,
        "flagged": sum(counts.get(k, 0) for k in FLAGGED),
        "mean_confidence": round(sum(confidences) / len(confidences), 4) if confidences else None,
        "by_reference": [
            {"ref": ref, "claims": c["claims"], "supported": c["supported"], "flagged": c["flagged"]}
            for ref, c in sorted(per_ref.items(), key=lambda kv: str(kv[0]))
        ],
        "worst_claims": worst,
    }


def render_markdown(summary: dict) -> str:
    lines = ["# Verdict report", "",
             f"Claims: {summary['total']}  |  Supported rate: {summary['supported_rate']}  |  "
             f"Flagged: {summary['flagged']}  |  Mean confidence: {summary['mean_confidence']}",
             "", "| Verdict | Count |", "| --- | --- |"]
    lines += [f"| {k} | {v} |" for k, v in summary["by_verdict"].items()]
    if summary["by_reference"]:
        lines += ["", "| Reference | Claims | Supported | Flagged |", "| --- | --- | --- | --- |"]
        lines += [f"| {r['ref']} | {r['claims']} | {r['supported']} | {r['flagged']} |"
                  for r in summary["by_reference"]]
    if summary["worst_claims"]:
        lines += ["", "## Flagged claims", ""]
        lines += [f"- [{w['verdict']}] {w['claim_text']}" for w in summary["worst_claims"]]
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("path", help="JSON file of per-claim verdicts")
    parser.add_argument("--json", action="store_true", help="print structured JSON")
    args = parser.parse_args(argv)
    try:
        with open(args.path, encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError) as exc:
        print(f"error: cannot read {args.path}: {exc}", file=sys.stderr)
        return 2
    summary = summarize_verdicts(data)
    print(json.dumps(summary, indent=2) if args.json else render_markdown(summary), end="" if not args.json else "\n")
    return 1 if summary["flagged"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
