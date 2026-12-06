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


def test_smoke_config_is_separate(tmp_path, monkeypatch):
    cfg = run_all.Config(runs_dir=str(tmp_path / "runs"), smoke=True)
    assert cfg.runs_dir.endswith("runs_smoke") and cfg.results_repo == "kqv-results-smoke"
    assert all(v.endswith("-smoke") for v in cfg.m4_repos.values()) and cfg.m2_repo == "kqv-m2-qwen3-4b"
    pipe = run_all.Pipeline(cfg, hub=FakeHub())
    assert "320" in pipe.data_args
    calls = []
    monkeypatch.setattr(pipe, "run", lambda name, cmd, folder="x", env=None: calls.append((name, cmd)))
    import pandas as pd
    pd.DataFrame({"id": ["a", "b"], "axis": ["gender", "gender"], "reviewer_1_verdict": "", "reviewer_2_verdict": ""}
                 ).to_csv(pipe.ver / "human_sheet.csv", index=False)
    pd.DataFrame({"id": ["a", "b"], "axis": ["gender", "gender"]}).to_csv(pipe.ver / "tagging_review.csv", index=False)
    monkeypatch.setattr(run_all.Path, "exists", lambda self, _orig=run_all.Path.exists: False
                        if str(self) == "/content/human_sheet_filled.csv" else _orig(self))
    pipe.human_import()
    filled = pd.read_csv(pipe.ver / "human_sheet_filled.csv")
    assert list(filled.reviewer_1_verdict) == ["accept", "accept"] and filled.reviewer_2_verdict.iloc[-1] == "reject"
    assert [c[0] for c in calls][:1] == ["human_import"]
    (pipe.ver / "tagging_review.csv").unlink()
    pipe.tag_verification()
    sub = pd.read_csv(pipe.ver / "verification_smoke.csv")
    assert len(sub) == 24 and set(sub.verify_axis) == {"gender", "disability"}


def test_gemini_failure_does_not_block(tmp_path, monkeypatch):
    import pandas as pd
    pipe = run_all.Pipeline(run_all.Config(runs_dir=str(tmp_path)), hub=FakeHub())
    pd.DataFrame({"id": ["a"], "axis": ["gender"], "gemini_verdict": [""]}).to_csv(pipe.ver / "tagging_review.csv", index=False)

    def fail(name, cmd, folder="x", env=None):
        raise RuntimeError("gemini_review failed (exit 1)")
    monkeypatch.setattr(pipe, "run", fail)
    assert pipe.gemini_review() is False
    assert (pipe.ver / "review_gemini.csv").exists()

    calls = []

    def fake_run(name, cmd, folder="x", env=None):
        calls.append(cmd)
        if name.startswith("finalize"):
            Path(cmd[cmd.index("--out") + 1]).write_text("")
    monkeypatch.setattr(pipe, "run", fake_run)
    (pipe.ver / "tagged_posts_autopass.jsonl").write_text("{}\n")
    pipe.delta_preliminary()
    assert str(pipe.ver / "tagged_posts_autopass.jsonl") in calls[-1]


def test_local_reviewer_command(tmp_path, monkeypatch):
    pipe = run_all.Pipeline(run_all.Config(runs_dir=str(tmp_path)), hub=FakeHub())
    calls = []
    monkeypatch.setattr(pipe, "run", lambda name, cmd, folder="x", env=None: calls.append(cmd))
    assert pipe.gemini_review(background=True) is True      # local: runs now (GPU), not in the background
    cmd = calls[-1]
    assert cmd[cmd.index("--backend") + 1] == "local" and cmd[cmd.index("--local-model") + 1] == "google/gemma-3-27b-it"
    assert (pipe.ver / "reviewer.txt").read_text() == "google/gemma-3-27b-it"
    assert getattr(pipe, "_gemini_proc", None) is None
