import json, os, subprocess, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from verdict_report import summarize_verdicts, render_markdown

V = [
 {"claim_text":"A","verdict":"SUPPORTED","confidence":0.9,"cited_refs":[1]},
 {"claim_text":"B","verdict":"NOT_SUPPORTED","confidence":0.8,"cited_refs":[2]},
 {"claim_text":"C","verdict":"PARTIALLY_SUPPORTED","confidence":0.6,"cited_refs":[1]},
 {"claim_text":"D","verdict":"UNVERIFIABLE","confidence":0.5,"cited_refs":[]},
 {"claim_text":"E","verdict":"supported","confidence":1.0,"cited_refs":[2]},
 "junk",
]

def test_counts_and_rates():
    r = summarize_verdicts(V)
    assert r["total"] == 5 and r["by_verdict"]["SUPPORTED"] == 2
    assert r["supported_rate"] == 0.4 and r["flagged"] == 1

def test_per_reference_breakdown():
    r = summarize_verdicts(V)
    ref1 = [x for x in r["by_reference"] if x["ref"] == 1][0]
    assert ref1["claims"] == 2 and ref1["supported"] == 1

def test_worst_claims_listed():
    r = summarize_verdicts(V)
    assert r["worst_claims"][0]["claim_text"] == "B"

def test_confidence_mean():
    assert summarize_verdicts(V)["mean_confidence"] == round((0.9+0.8+0.6+0.5+1.0)/5, 4)

def test_markdown_render():
    md = render_markdown(summarize_verdicts(V))
    assert "SUPPORTED" in md and "| Verdict |" in md

def test_cli_json_and_exit_code(tmp_path):
    p = tmp_path / "v.json"; p.write_text(json.dumps(V[:5]))
    root = os.path.join(os.path.dirname(__file__), "..")
    out = subprocess.run([sys.executable, os.path.join(root,"verdict_report.py"), str(p), "--json"], capture_output=True, text=True)
    assert out.returncode == 1  # flagged claim present
    assert json.loads(out.stdout)["total"] == 5
