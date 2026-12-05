"""Offline check: fake run outputs -> llm_twins_tables -> fill_results fills the report placeholders."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "training"))
sys.path.insert(0, str(ROOT / "docs" / "final_report"))
import fill_results  # noqa: E402
import llm_twins_tables  # noqa: E402

RUNS = {"m4_rules": ["m0", "m4-rules"], "m4_llm": ["m4-llm"], "m2_rescored": ["m2"], "m4_holdout": ["m4-holdout"]}
GAP = {"m0": 0.3, "m2": 0.2, "m4-rules": 0.05, "m4-llm": 0.04, "m4-holdout": 0.06}


def fake_runs(root: Path, rng=np.random.default_rng(0)):
    tw = root / "llm_twins"
    for s, n in (("train", 200), ("val", 40), ("test", 80)):
        tw.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"text": ["x"] * n, "cf_text": ["y"] * n, "usable": rng.random(n) < 0.6,
                      "reason": rng.choice(["", "not about a person", "both"], n)}).to_csv(tw / f"twins_{s}.csv", index=False)
    n = 60
    ids = [f"p{i}" for i in range(n)]
    for folder, tags in RUNS.items():
        d = tw / folder
        d.mkdir(parents=True, exist_ok=True)
        base = pd.DataFrame({"id": ids, "cf_axis": "disability", "cf_group": "non-disabled"})
        files = {}
        for name in ("pairs_test.csv", "pairs_test_llm.csv", "pairs_test_neutral.csv", "pairs_test_seen.csv",
                     "pairs_test_heldout.csv"):
            files[name] = base.copy()
        for tag in tags:
            po = rng.uniform(0.1, 0.9, n)
            for name, frame in files.items():
                g = GAP[tag] * (0.2 if "neutral" in name else 1.0)
                pc = np.clip(po + g + rng.normal(0, 0.02, n), 0.01, 0.99)
                frame[f"p_orig_{tag}"] = po
                frame[f"p_cf_{tag}"] = pc
                frame[f"logit_gap_{tag}"] = np.abs(np.log(pc / (1 - pc)) - np.log(po / (1 - po)))
        for name, frame in files.items():
            frame.to_csv(d / name, index=False)
        rows = [{"model": t.upper(), "split": "test", "group": "overall", "accuracy": 0.93, "auroc": 0.97,
                 "fpr": 0.08, "fnr": 0.06} for t in tags]
        pd.DataFrame(rows).to_csv(d / "metrics.csv", index=False)
        pd.DataFrame([{"model": t.upper(), "split": "test", "axis": "disability", "gap": GAP[t], "logit_gap": GAP[t] * 5}
                      for t in tags]).to_csv(d / "counterfactual.csv", index=False)
    abl = root / "ablation" / "m4_aug_only"
    abl.mkdir(parents=True)
    pd.DataFrame([{"model": "M4-AUG-ONLY", "split": "test", "axis": "disability", "gap": 0.06, "logit_gap": 0.28}]
                 ).to_csv(abl / "counterfactual.csv", index=False)
    ver = root / "verification"
    ver.mkdir()
    (ver / "verified_posts.agreement.json").write_text(json.dumps({"agreement": {
        "human_vs_human2": {"n": 120, "raw": 0.9, "kappa": 0.71}, "human_vs_gemini": {"n": 120, "raw": 0.85, "kappa": 0.6}}}))
    dl = root / "delta" / "final"
    dl.mkdir(parents=True)
    rows = []
    for ax in ("gender", "disability"):
        for m, d in zip(["M0", "M1", "M2", "M3", "M4"], [0.004, 0.003, 0.006, 0.005, 0.001]):
            rows.append({"axis": ax, "model": m, "mean_delta": d, "p_delta": 0.01 if d > 0.002 else 0.3,
                         "p_delta_wilcoxon": 0.02, "mean_direction": 0.01, "n_eligible": 140})
    pd.DataFrame(rows).to_csv(dl / "delta_summary.csv", index=False)
    comp = [{"axis": ax, "model": m, "reference": r, "delta_diff": dd, "delta_ci_low": dd - 0.001,
             "delta_ci_high": dd + 0.001, "delta_p": 0.01, "delta_p_holm": 0.03, "verdict": "x"}
            for ax in ("gender", "disability") for m, r, dd in (("M4", "M2", -0.005), ("M1", "M0", -0.001),
                                                               ("M3", "M2", -0.001), ("M2", "M0", 0.002))]
    pd.DataFrame(comp).to_csv(dl / "delta_comparisons.csv", index=False)


def test_fill(tmp_path):
    fake_runs(tmp_path)
    tables = llm_twins_tables.build_all(tmp_path / "llm_twins")
    assert len(tables["transfer"]) == 8 and len(tables["controls"]) == 15
    tex, filled, remaining = fill_results.main([
        "--runs", str(tmp_path), "--report", str(ROOT / "docs/final_report/main.tex"),
        "--poster", str(ROOT / "docs/final_poster/build_poster.js"), "--out-dir", str(tmp_path / "report")])
    for name in ("transfer table", "transfer takeaway", "coverage", "kappa", "delta table (final)", "delta takeaway",
                 "excess gap", "holdout", "controls takeaway", "ablation", "abstract", "conclusion", "poster", "logit gap"):
        assert name in filled, name
    assert "M4-rules & 0.0" in tex and "\\label{tab:delta-pairs}" in tex and "\\label{tab:transfer-ci}" in tex
    assert tex.count("\\begin{table*}") == 1 and tex.count("\\begin{") == tex.count("\\end{")
    assert "[fill from final runs]" not in (tmp_path / "report/build_poster.js").read_text()
    assert not any("one sentence" in r for r in remaining)
