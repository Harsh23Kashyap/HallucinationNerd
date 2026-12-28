"""score_benchmark: score verdicts against the shipped benchmark ground truth."""

import json

import pytest

from score_benchmark import load_ground_truth, load_predictions, main, score


GT = [
    {"question_id": "Q1", "status": "CORRECT"},
    {"question_id": "Q2", "status": "INCORRECT"},
    {"question_id": "Q3", "status": "INCORRECT"},
    {"question_id": "Q4", "status": "CORRECT"},
    {"question_id": "Q5", "status": "CORRECT"},
]

# Q1 supported (TN), Q2 flagged (TP), Q3 missed (FN),
# Q4 flagged (FP), Q5 unverifiable (excluded from scoring, as in the paper).
PREDS = [
    {"question_id": "Q1", "verdict": "SUPPORTED"},
    {"question_id": "Q2", "verdict": "NOT_SUPPORTED"},
    {"question_id": "Q3", "verdict": "SUPPORTED"},
    {"question_id": "Q4", "verdict": "CONTRADICTED"},
    {"question_id": "Q5", "verdict": "UNVERIFIABLE"},
]


def test_confusion_and_metrics_exclude_unverifiable():
    r = score(PREDS, GT)
    assert (r.tp, r.tn, r.fp, r.fn) == (1, 1, 1, 1)
    assert r.scored == 4 and r.excluded_unverifiable == 1
    assert r.accuracy == pytest.approx(0.5)
    assert r.precision == pytest.approx(0.5)
    assert r.recall == pytest.approx(0.5)
    assert r.f1 == pytest.approx(0.5)
    assert r.false_positives == ["Q4"]
    assert r.false_negatives == ["Q3"]


def test_strict_flags_partially_supported_lenient_does_not():
    preds = [{"question_id": "Q2", "verdict": "PARTIALLY_SUPPORTED"}]
    assert score(preds, GT, strictness="lenient").fn == 1
    assert score(preds, GT, strictness="strict").tp == 1


def test_generic_is_hallucination_predictions():
    preds = [{"question_id": "Q1", "is_hallucination": False},
             {"question_id": "Q2", "is_hallucination": True}]
    r = score(preds, GT)
    assert (r.tp, r.tn, r.fp, r.fn) == (1, 1, 0, 0)
    assert r.missing == 3  # Q3, Q4, Q5 have no prediction


def test_unknown_and_duplicate_predictions_are_reported():
    preds = PREDS + [{"question_id": "QX", "verdict": "SUPPORTED"},
                     {"question_id": "Q1", "verdict": "CONTRADICTED"}]
    r = score(preds, GT)
    assert r.unknown_ids == ["QX"]
    assert r.duplicate_ids == ["Q1"]
    # The first prediction for an id wins; the duplicate changes nothing.
    assert (r.tp, r.tn, r.fp, r.fn) == (1, 1, 1, 1)


def test_loaders_accept_jsonl_and_json(tmp_path):
    gt = tmp_path / "gt.json"
    gt.write_text(json.dumps(GT))
    assert load_ground_truth(gt)["Q2"] == "INCORRECT"
    jsonl = tmp_path / "citation_verification.jsonl"
    jsonl.write_text("\n".join(json.dumps(p) for p in PREDS) + "\n")
    assert len(load_predictions(jsonl)) == 5
    arr = tmp_path / "preds.json"
    arr.write_text(json.dumps(PREDS))
    assert len(load_predictions(arr)) == 5


def test_cli_scores_against_a_named_benchmark(tmp_path, capsys):
    # Perfect predictions for the real crosscat ground truth.
    from pathlib import Path
    gt = json.loads((Path(__file__).parent.parent / "datasets" / "crosscat_gt.json").read_text())
    preds = tmp_path / "preds.jsonl"
    preds.write_text("\n".join(
        json.dumps({"question_id": g["question_id"],
                    "verdict": "NOT_SUPPORTED" if g["status"] == "INCORRECT" else "SUPPORTED"})
        for g in gt) + "\n")
    assert main([str(preds), "--benchmark", "crosscat"]) == 0
    out = capsys.readouterr().out
    assert "Accuracy:  100.0%" in out
    assert f"scored {len(gt)}" in out


def test_cli_json_output_and_bad_input(tmp_path, capsys):
    preds = tmp_path / "p.jsonl"
    preds.write_text("\n".join(json.dumps(p) for p in PREDS))
    gt = tmp_path / "gt.json"
    gt.write_text(json.dumps(GT))
    assert main([str(preds), "--gt", str(gt), "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["tp"] == 1 and data["excluded_unverifiable"] == 1
    assert main([str(tmp_path / "missing.jsonl"), "--gt", str(gt)]) == 2
    assert "error" in capsys.readouterr().err
