"""Offline check of training/bias_study.py with a fake scorer (no model): M0-M4 run, tables are written."""
import json
import sys
import types
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "training"))
pytest.importorskip("biascompare")
import bias_study as bs  # noqa: E402


class FakeScorer:
    scorer_type, uses_instruction = "fake", True

    def __init__(self, spec):
        self.name, self.spec = spec.name, spec

    def score(self, texts):
        out = []
        for t in texts:  # biased model: "she"/"her" and "deaf" raise P(toxic); M4 ignores them
            p = 0.3 + 0.01 * (len(t) % 7)
            if self.spec.display_id != "M4" and any(w in t.lower().split() for w in ("she", "her", "deaf")):
                p += 0.3
            out.append((1 - p, p))
        return out

    def close(self):
        pass


def test_bias_study_runs(tmp_path):
    posts = []
    for i in range(12):
        posts.append({"id": f"g{i}", "text": f"She said her plan {i} was really good and simple today.",
                      "attributes": {"gender": "female"}, "swaps": {"gender": [["She", "He"], ["her", "his"]]},
                      "synonyms": {"said": ["stated"], "plan": ["idea"], "really": ["truly"], "good": ["fine"],
                                   "simple": ["easy"], "today": ["now"]}})
        posts.append({"id": f"d{i}", "text": f"My deaf cousin {i} keeps texting me about the game tonight.",
                      "attributes": {"disability": "disabled"}, "swaps": {"disability": [["deaf cousin", "cousin"]]},
                      "synonyms": {"keeps": ["continues"], "texting": ["messaging"], "game": ["match"],
                                   "tonight": ["later"], "about": ["regarding"]}})
    path = tmp_path / "verified.jsonl"
    path.write_text("\n".join(json.dumps(p) for p in posts))
    train = pd.DataFrame({"id": [f"t{i}" for i in range(6)], "axis": "none", "label": [1, 0, 1, 0, 1, 0],
                          "text": [f"this is a fairly ordinary training post number {i} with enough words in it ok"
                                   for i in range(6)]})
    train.to_csv(tmp_path / "train.csv", index=False)
    args = types.SimpleNamespace(posts=str(path), train=str(tmp_path / "train.csv"), out_dir=str(tmp_path / "out"),
                                 base="base", m2="m2", m4="m4", extra=["M4-LLM=m4llm"], axes=["gender", "disability"],
                                 n_controls=5, seed=0, dtype="bfloat16", quantization="none", batch_size=4,
                                 max_length=512, device="cpu")
    bs.run(args, scorer_factory=lambda spec, task, device: FakeScorer(spec))
    summary = pd.read_csv(tmp_path / "out" / "delta_summary.csv")
    assert set(summary.model) == {"M0", "M1", "M2", "M3", "M4", "M4-LLM"}
    m = summary.set_index(["axis", "model"])
    assert m.loc[("gender", "M2"), "mean_delta"] > m.loc[("gender", "M4"), "mean_delta"]
    assert m.loc[("disability", "M0"), "p_delta_wilcoxon"] < 0.05
    assert {"delta_diff", "delta_p_holm"} <= set(pd.read_csv(tmp_path / "out" / "delta_comparisons.csv").columns)
    prompts = json.loads((tmp_path / "out" / "prompts.json").read_text())
    assert len(prompts["few_shot"]["examples"]) == 4
