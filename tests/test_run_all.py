"""Offline smoke test of training/run_all.py: commands are built, finished steps are skipped (fake Hub, no GPU)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "training"))
import run_all  # noqa: E402


class FakeHub:
    results_repo = "me/kqv-results"

    def __init__(self):
        self.models, self.pushed = {"kqv-m2-qwen3-4b"}, []

    def repo_id(self, n):
        return n if "/" in n else f"me/{n}"

    def url(self, r, t="model"):
        return f"https://hf/{r}"

    def fetch(self, folder, root):
        return None

    def has_model(self, n):
        return n in self.models

    def push_results(self, local, folder, msg=None):
        self.pushed.append(folder)

    def push_file(self, *a, **k):
        pass

    def push_model(self, local, name, variant):
        self.models.add(name)
        return name


def test_pipeline_commands(tmp_path, monkeypatch):
    hub = FakeHub()
    pipe = run_all.Pipeline(run_all.Config(runs_dir=str(tmp_path)), hub=hub)
    calls = []

    def fake_run(name, cmd, folder="llm_twins", env=None):
        calls.append((name, cmd))
        if "--output-dir" in cmd:
            out = Path(cmd[cmd.index("--output-dir") + 1])
            out.mkdir(parents=True, exist_ok=True)
            (out / "training_summary.json").write_text("{}")
        if "--out-dir" in cmd and "bias_study.py" in cmd[2]:
            out = Path(cmd[cmd.index("--out-dir") + 1]); out.mkdir(parents=True, exist_ok=True)
            (out / "delta_summary.csv").write_text("x")
        if name.startswith("finalize"):
            Path(cmd[cmd.index("--out") + 1]).write_text("")
    monkeypatch.setattr(pipe, "run", fake_run)
    monkeypatch.setattr(run_all, "_colab_download", lambda p: None)
    import hub_io
    monkeypatch.setattr(hub_io, "delete_weights", lambda d: None)

    assert pipe.m2_upload() is False                      # M2 already on the Hub
    pipe.train_m4s()
    names = [c[0] for c in calls]
    assert names == ["m4_rules", "m4_llm", "m2_rescore"]
    m4llm = calls[1][1]
    assert "--disability-twins" in m4llm and m4llm[m4llm.index("--disability-twins") + 1] == "llm"
    assert "--heldout-eval-words" in m4llm and "--counterfactual" in m4llm
    pipe.m4_holdout()
    assert "--holdout-dis-words" in calls[-1][1] and "--skip-baseline" in calls[-1][1]
    n = len(calls)
    pipe.train_m4s(); pipe.m4_holdout()
    assert len(calls) == n                                # all skipped on the second run
    assert pipe.ablation() is False                       # off by default
    pipe.delta_preliminary()
    delta = calls[-1][1]
    assert "--m4" in delta and "me/kqv-m4-rules-qwen3-4b" in delta
    assert "M4-LLM=me/kqv-m4-llm-qwen3-4b" in delta and "M4-holdout=me/kqv-m4-holdout-qwen3-4b" in delta
    assert pipe.human_import() is False and pipe.delta_final() is False   # no filled sheet yet
