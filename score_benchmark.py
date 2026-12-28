"""
Score verdicts against the shipped benchmark ground truth.

The README reports accuracy / precision / recall on the two benchmarks in
`datasets/` (crosscat, samefield), and `benchmark_template.py` shows how a
new tool was evaluated by editing a copy of that script. This scorer closes
the loop without editing anything: point it at a verdict file and it reports
the same numbers, for HallucinationNerd's own output or for any other tool.

    # HallucinationNerd's own run, scored on the cross-category benchmark
    python verify_hallucinations.py --input datasets/crosscat_input.json \
        --output-dir results/ --task citation --single-claim
    python score_benchmark.py results/citation_verification.jsonl --benchmark crosscat

    # Any other tool: one JSON object per line (or a JSON array) with
    # question_id plus either verdict or is_hallucination
    python score_benchmark.py my_tool_preds.jsonl --benchmark samefield --json

Scoring follows the paper: a citation whose source could not be accessed
(UNVERIFIABLE) is excluded from scoring, not counted as a hallucination.
Which verdicts count as "flagged" follows the same strictness dial as the
verifier: lenient flags NOT_SUPPORTED / CONTRADICTED / FABRICATED, strict
also flags PARTIALLY_SUPPORTED. Predictions with no ground-truth entry,
duplicated question_ids (first one wins) and ground-truth entries with no
prediction are all reported, never silently dropped, so a partial run cannot
masquerade as a full-benchmark score.

No network, no API key, standard library only.
"""

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

# Same mapping as verify_hallucinations.STRICTNESS_FLAGS, restated so this
# scorer stays importable without the verifier's OpenAI dependency.
STRICTNESS_FLAGS = {
    "lenient": {"NOT_SUPPORTED", "CONTRADICTED", "FABRICATED"},
    "strict": {"PARTIALLY_SUPPORTED", "NOT_SUPPORTED", "CONTRADICTED", "FABRICATED"},
}

BENCHMARKS = {
    "crosscat": "datasets/crosscat_gt.json",
    "samefield": "datasets/samefield_gt.json",
}

KNOWN_VERDICTS = {
    "SUPPORTED", "PARTIALLY_SUPPORTED", "NOT_SUPPORTED", "CONTRADICTED",
    "FABRICATED", "UNVERIFIABLE", "BACKUP_FOUND", "NO_BACKUP_FOUND",
}


class ScoreError(Exception):
    """An input the scorer cannot use, in words a user can act on."""


@dataclass
class ScoreResult:
    tp: int = 0
    tn: int = 0
    fp: int = 0
    fn: int = 0
    excluded_unverifiable: int = 0
    missing: int = 0  # ground-truth entries with no prediction
    false_positives: list = field(default_factory=list)
    false_negatives: list = field(default_factory=list)
    unknown_ids: list = field(default_factory=list)
    duplicate_ids: list = field(default_factory=list)

    @property
    def scored(self) -> int:
        return self.tp + self.tn + self.fp + self.fn

    @property
    def accuracy(self) -> float:
        return (self.tp + self.tn) / self.scored if self.scored else 0.0

    @property
    def precision(self) -> float:
        return self.tp / (self.tp + self.fp) if (self.tp + self.fp) else 0.0

    @property
    def recall(self) -> float:
        return self.tp / (self.tp + self.fn) if (self.tp + self.fn) else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if (p + r) else 0.0

    def to_dict(self) -> dict:
        return {
            "scored": self.scored,
            "tp": self.tp, "tn": self.tn, "fp": self.fp, "fn": self.fn,
            "accuracy": round(self.accuracy, 4),
            "precision": round(self.precision, 4),
            "recall": round(self.recall, 4),
            "f1": round(self.f1, 4),
            "excluded_unverifiable": self.excluded_unverifiable,
            "missing_predictions": self.missing,
            "false_positives": self.false_positives,
            "false_negatives": self.false_negatives,
            "unknown_ids": self.unknown_ids,
            "duplicate_ids": self.duplicate_ids,
        }


def _read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except OSError as e:
        raise ScoreError(f"cannot read {path}: {e.strerror or e}") from e
    except json.JSONDecodeError as e:
        raise ScoreError(f"{path} is not valid JSON: {e}") from e


def load_ground_truth(path) -> dict:
    """{question_id: CORRECT|INCORRECT} from a datasets/*_gt.json file."""
    data = _read_json(Path(path))
    if not isinstance(data, list):
        raise ScoreError(f"{path}: ground truth must be a JSON array")
    gt = {}
    for entry in data:
        qid, status = entry.get("question_id"), entry.get("status")
        if qid is None or status not in ("CORRECT", "INCORRECT"):
            raise ScoreError(f"{path}: bad ground-truth entry {entry!r}")
        gt[qid] = status
    return gt


def load_predictions(path) -> list:
    """Prediction rows from a .jsonl file (one object per line) or .json array."""
    path = Path(path)
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as e:
        raise ScoreError(f"cannot read {path}: {e.strerror or e}") from e
    stripped = text.strip()
    if stripped.startswith("["):
        try:
            data = json.loads(stripped)
        except json.JSONDecodeError as e:
            raise ScoreError(f"{path} is not valid JSON: {e}") from e
        if not isinstance(data, list):
            raise ScoreError(f"{path}: predictions must be a JSON array or JSONL")
        return data
    rows = []
    for lineno, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as e:
            raise ScoreError(f"{path}:{lineno} is not valid JSON: {e}") from e
    return rows


def _flagged(pred: dict, strictness: str) -> bool | None:
    """True/False for flagged-as-hallucination, None when excluded (UNVERIFIABLE)."""
    if "is_hallucination" in pred:
        return bool(pred["is_hallucination"])
    verdict = str(pred.get("verdict", "")).upper()
    if verdict == "UNVERIFIABLE":
        return None
    if verdict not in KNOWN_VERDICTS:
        raise ScoreError(
            f"prediction for {pred.get('question_id')!r} has no usable verdict "
            f"({pred.get('verdict')!r}); expected one of {sorted(KNOWN_VERDICTS)} "
            "or an is_hallucination boolean"
        )
    if verdict == "NO_BACKUP_FOUND":
        return True
    return verdict in STRICTNESS_FLAGS[strictness]


def score(predictions: list, ground_truth, strictness: str = "lenient") -> ScoreResult:
    """Confusion counts and metrics; ground_truth is a gt list or {id: status}."""
    if strictness not in STRICTNESS_FLAGS:
        raise ScoreError(f"strictness must be one of {sorted(STRICTNESS_FLAGS)}")
    gt = ({g["question_id"]: g["status"] for g in ground_truth}
          if isinstance(ground_truth, list) else dict(ground_truth))
    result = ScoreResult()
    seen = set()
    for pred in predictions:
        qid = pred.get("question_id")
        if qid is None:
            raise ScoreError(f"prediction without question_id: {pred!r}")
        if qid in seen:
            result.duplicate_ids.append(qid)
            continue
        seen.add(qid)
        if qid not in gt:
            result.unknown_ids.append(qid)
            continue
        flagged = _flagged(pred, strictness)
        if flagged is None:
            result.excluded_unverifiable += 1
            continue
        incorrect = gt[qid] == "INCORRECT"
        if incorrect and flagged:
            result.tp += 1
        elif incorrect:
            result.fn += 1
            result.false_negatives.append(qid)
        elif flagged:
            result.fp += 1
            result.false_positives.append(qid)
        else:
            result.tn += 1
    result.missing = len(gt) - len(seen & set(gt))
    return result


def render(result: ScoreResult, *, total_gt: int, strictness: str) -> str:
    lines = [
        f"scored {result.scored} of {total_gt} ground-truth pairs "
        f"({result.excluded_unverifiable} excluded as UNVERIFIABLE, "
        f"{result.missing} with no prediction; strictness={strictness})",
        f"Accuracy:  {result.accuracy:.1%}",
        f"Precision: {result.precision:.1%}",
        f"Recall:    {result.recall:.1%}",
        f"F1:        {result.f1:.1%}",
        f"TP={result.tp} TN={result.tn} FP={result.fp} FN={result.fn}",
    ]
    if result.false_positives:
        lines.append(f"False positives (correct citation flagged): {', '.join(result.false_positives)}")
    if result.false_negatives:
        lines.append(f"False negatives (incorrect citation missed): {', '.join(result.false_negatives)}")
    if result.unknown_ids:
        lines.append(f"Ignored, no ground truth: {', '.join(result.unknown_ids)}")
    if result.duplicate_ids:
        lines.append(f"Duplicates ignored (first prediction wins): {', '.join(result.duplicate_ids)}")
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Score citation verdicts against benchmark ground truth "
                    "(accuracy / precision / recall / F1, UNVERIFIABLE excluded).")
    parser.add_argument("predictions",
                        help="citation_verification.jsonl from a run, or JSON/JSONL rows "
                             "with question_id and verdict (or is_hallucination)")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--benchmark", choices=sorted(BENCHMARKS),
                       help="score against datasets/<name>_gt.json")
    group.add_argument("--gt", help="path to a ground-truth JSON file")
    parser.add_argument("--strictness", choices=sorted(STRICTNESS_FLAGS), default="lenient",
                        help="lenient (default) or strict, as in verify_hallucinations.py")
    parser.add_argument("--json", action="store_true", help="print the result as JSON")
    args = parser.parse_args(argv)

    gt_path = Path(args.gt) if args.gt else Path(__file__).parent / BENCHMARKS[args.benchmark]
    try:
        gt = load_ground_truth(gt_path)
        predictions = load_predictions(args.predictions)
        result = score(predictions, gt, strictness=args.strictness)
    except ScoreError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps({"strictness": args.strictness, "ground_truth_pairs": len(gt),
                          **result.to_dict()}, indent=2))
    else:
        print(render(result, total_gt=len(gt), strictness=args.strictness))
    return 0


if __name__ == "__main__":
    sys.exit(main())
