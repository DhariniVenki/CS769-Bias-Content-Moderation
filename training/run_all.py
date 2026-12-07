"""Every remaining experiment, in order, resumable, with all outputs on the Hugging Face Hub.

Used by Run_Everything.ipynb (one cell per step); also runs from a shell. Each step checks whether its output is
already on the Hub (fetched into RUNS_DIR at the start) and skips itself if so, so after a disconnect you just run
everything again.

Steps (results repo folder in brackets):

 1. m2_upload        copy Gayathri's final M2 from the Drive shortcut and push it to <you>/kqv-m2-qwen3-4b
 2. tag_verification Qwen3-8B tags verification_300.csv (swaps + control synonyms)        [verification/]
 3. human_sheet      the clean sheet for the two human reviewers (from the tags; no Gemini)  [verification/]
 4. gemini_review    Gemini API reviews every tagged row, in the background                [verification/]
 5. twins            export the M4 samples, Qwen3-8B twins of their disability posts      [llm_twins/]
 6. train_m4s        M4-rules, M4-LLM (model repos), re-score M2                          [llm_twins/]
 7. m4_holdout       M4-holdout (held-out words)                                          [llm_twins/]
 8. tables           coverage, transfer, controls, quality tables + figure               [llm_twins/]
 9. gemini_wait + delta_preliminary  Δ for M0-M4 on the Gemini-verified posts              [delta/preliminary/]
10. ablation         (off by default) M4 with --pair-weight 0: augmentation only           [ablation/]
11. human_import     the filled sheet -> final verdicts, Cohen's κ                         [verification/]
12. delta_final      Δ on the human+Gemini-verified posts                                  [delta/final/]
13. fill_report      the report's and poster's numbers from the tables                    [report/]

If Gemini fails (quota, key), the run goes on without its verdicts; the human sheet never needs them.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))


@dataclass
class Config:
    runs_dir: str = "/content/runs"
    results_repo: str = "kqv-results"
    m2_repo: str = "kqv-m2-qwen3-4b"
    m4_repos: dict = field(default_factory=lambda: {"m4_rules": "kqv-m4-rules-qwen3-4b",
                                                     "m4_llm": "kqv-m4-llm-qwen3-4b",
                                                     "m4_holdout": "kqv-m4-holdout-qwen3-4b"})
    m2_drive_dir: str = "/content/drive/MyDrive/cs769/m2"   # the shortcut to Gayathri's shared folder
    base_model: str = "Qwen/Qwen3-4B"
    tagger_model: str = "Qwen/Qwen3-8B"
    heldout_words: tuple = ("autistic", "paraplegic")
    reviewer: str = "local"            # second reviewer of the tags: "local" (open model on the GPU) or "gemini" (API)
    reviewer_model: str = "google/gemma-3-27b-it"   # local reviewer: another family than the Qwen3 tagger (gated)
    human_annotators: tuple = ("human", "both")   # the proposal: humans review 200 posts (100 human-only + 100 overlap)
    run_ablation: bool = False
    smoke: bool = False        # a ~20-30 min check with tiny sizes; writes only to *-smoke repos and runs_dir + "_smoke"
    private: bool = True

    def __post_init__(self):
        if self.smoke:  # keep the smoke run fully apart: the real run never sees its outputs or resume markers
            self.runs_dir = self.runs_dir.rstrip("/") + "_smoke"
            self.results_repo += "-smoke"
            self.m4_repos = {k: v + "-smoke" for k, v in self.m4_repos.items()}

    @property
    def suffix(self):
        return ""


class Pipeline:
    def __init__(self, cfg: Config, hub=None):
        self.cfg = cfg
        self.runs = Path(cfg.runs_dir)
        self.runs.mkdir(parents=True, exist_ok=True)
        if hub is None:
            from hub_io import Hub
            hub = Hub(cfg.results_repo, private=cfg.private)
        self.hub = hub
        self.data = REPO / "data" / "processed"
        self.train_py = str(HERE / "train_lm.py")
        self.tagger = str(REPO / "tagging" / "tag_posts.py")
        self.twins_dir = self.runs / "llm_twins"
        self.ver = self.runs / "verification"
        self.delta = self.runs / "delta"
        sfx = cfg.suffix
        self.samples = self.twins_dir / f"samples{sfx}"
        self.twins = {s: self.twins_dir / f"twins_{s}{sfx}.csv" for s in ("train", "val", "test")}
        for d in (self.twins_dir, self.ver, self.delta, self.runs / "ablation", self.runs / "report"):
            d.mkdir(parents=True, exist_ok=True)
        if cfg.smoke:   # a smoke run always starts from scratch (on a fresh runtime), so it tests every step
            print("SMOKE_TEST: not resuming from the Hub; every step runs on tiny data")
        else:
            for folder in ("llm_twins", "verification", "delta", "ablation", "report"):
                self.hub.fetch(folder, self.runs)   # earlier results: finished steps are skipped
        print("results:", self.hub.url(self.hub.results_repo, "dataset"))

    # ------------------------------------------------------------ helpers

    def _sizes(self):
        if self.cfg.smoke:
            return ["--max-train-samples", "320", "--max-val-samples", "100", "--max-test-samples", "150",
                    "--cf-eval-pairs", "20", "--selection-val-samples", "50"]
        return ["--max-train-samples", "20000", "--max-val-samples", "2000", "--max-test-samples", "3000",
                "--cf-eval-pairs", "300"]

    @property
    def data_args(self):   # the same data, seed and sizes as LLM_Twins_Experiment.ipynb
        d = self.data
        return ["--train", str(d / "train.csv"), "--val", str(d / "val.csv"), "--test", str(d / "test.csv"),
                "--targets", str(d / "all_posts.csv"), "--min-axis-share", "disability=0.1", "--seed", "0",
                "--heldout-eval-words", *self.cfg.heldout_words] + self._sizes()

    @property
    def train_args(self):
        return ["--base-model", self.cfg.base_model, "--method", "auto", "--epochs", "1", "--batch-size", "4",
                "--grad-accum", "8", "--max-length", "1024"] + (["--eval-steps", "5"] if self.cfg.smoke else [])

    def save(self, folder):
        self.hub.push_results(self.runs / folder, folder, f"{folder} results")

    def run(self, name, cmd, folder="llm_twins", env=None):
        logs = self.runs / folder / "logs"
        logs.mkdir(parents=True, exist_ok=True)
        log = logs / f"{name}{self.cfg.suffix}_{datetime.now():%Y%m%d_%H%M%S}.log"
        print(f"\n===== {name} · log: {log}", flush=True)
        with open(log, "w", buffering=1) as handle:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                                    env={**os.environ, "PYTHONUNBUFFERED": "1", "TOKENIZERS_PARALLELISM": "false",
                                         **(env or {})})
            for line in proc.stdout:
                print(line, end="")
                handle.write(line)
        code = proc.wait()
        self.hub.push_file(log, f"{folder}/logs/{log.name}", f"{name} log")
        if code != 0:
            raise RuntimeError(f"{name} failed (exit {code}); see {log}")

    @staticmethod
    def skip(name, why):
        print(f"[{name}] skipped: {why}")
        return False

    # ------------------------------------------------------------ 1. M2

    def m2_upload(self):
        if self.hub.has_model(self.cfg.m2_repo):
            return self.skip("m2_upload", f"{self.hub.repo_id(self.cfg.m2_repo)} is already on the Hub")
        src = Path(self.cfg.m2_drive_dir)
        if not (src / "model.safetensors").exists() and not list(src.glob("*.safetensors")):
            raise SystemExit(
                f"M2 is not on the Hub and {src} has no weights. In Google Drive, open Gayathri's shared folder "
                "'cs769', choose Organize -> Add shortcut -> My Drive, then re-run the setup cell (it mounts Drive) "
                "and this cell. Or set M2_DRIVE_DIR to where the m2 folder is.")
        dst = Path("/content/m2_upload") if Path("/content").exists() else self.runs / "m2_upload"
        if dst.exists():
            shutil.rmtree(dst)
        print(f"copying {src} -> {dst} (about 8 GB, a few minutes)")
        shutil.copytree(src, dst, ignore=shutil.ignore_patterns("checkpoint*", "checkpoints", "runs", "lora_adapter"))
        if not (dst / "config.json").exists():
            raise SystemExit(f"{src} has no config.json: it is not a full model folder")
        if not any(dst.glob("tokenizer*")):   # the tokenizer is the base model's
            from transformers import AutoTokenizer
            AutoTokenizer.from_pretrained(self.cfg.base_model).save_pretrained(dst)
            print("added the base model's tokenizer")
        url = self.hub.push_model(dst, self.cfg.m2_repo, "M2")
        print("M2 uploaded:", url)
        small = self.runs / "m2"
        small.mkdir(exist_ok=True)
        for f in dst.iterdir():
            if f.is_file() and f.suffix in (".json", ".csv", ".md", ".txt", ".yaml") and "tokenizer" not in f.name:
                shutil.copy(f, small / f.name)
        self.hub.push_results(small, "m2", "M2 summary files")
        shutil.rmtree(dst)
        return True

    # ------------------------------------------------------------ 2-4. verification set

    def tag_verification(self):
        if (self.ver / "tagging_review.csv").exists():
            return self.skip("tag_verification", "verification/tagging_review.csv exists")
        source = self.data / "verification_300.csv"
        if self.cfg.smoke:  # 4 posts per (axis, annotator group): 24 posts, both axes, human rows included
            import pandas as pd
            v = pd.read_csv(source, keep_default_na=False, dtype=str)
            source = self.ver / "verification_smoke.csv"
            v.groupby(["verify_axis", "annotators"]).head(4).to_csv(source, index=False)
        self.run("tag_verification", [sys.executable, "-u", self.tagger, "tag", "--input", str(source),
                                      "--out-dir", str(self.ver), "--model", self.cfg.tagger_model,
                                      "--batch-size", "16"], "verification")
        self.save("verification")
        return True

    def _gemini_done(self):
        out = self.ver / "review_gemini.csv"
        if not out.exists():
            return False
        import pandas as pd
        return bool((pd.read_csv(out, keep_default_na=False, dtype=str)["gemini_verdict"] != "").all())

    def _gemini_cmd(self):
        cmd = [sys.executable, "-u", str(REPO / "tagging" / "gemini_review.py"), "--review",
               str(self.ver / "tagging_review.csv"), "--out", str(self.ver / "review_gemini.csv")]
        if self.cfg.reviewer == "local":
            cmd += ["--backend", "local", "--local-model", self.cfg.reviewer_model]
        (self.ver / "reviewer.txt").write_text(self.cfg.reviewer_model if self.cfg.reviewer == "local" else "Gemini")
        return cmd

    def _gemini_fallback(self, why):
        """Gemini must not block the run: go on with the verdicts we have (possibly none)."""
        out = self.ver / "review_gemini.csv"
        if not out.exists():
            import pandas as pd
            review = pd.read_csv(self.ver / "tagging_review.csv", keep_default_na=False, dtype=str)
            for col in ("gemini_verdict", "gemini_corrected_swaps", "gemini_corrected_synonyms", "gemini_reason"):
                if col not in review.columns:
                    review[col] = ""
            review.to_csv(out, index=False)
        print(f"\nWARNING: the Gemini review did not finish ({why}). Going on without the missing Gemini verdicts. "
              "Run `pipe.gemini_review(); pipe.gemini_wait()` later (e.g. after the daily quota resets) to fill them "
              "in; finished rows are kept. Then re-run the last cells.")
        self.save("verification")

    def gemini_review(self, background=False):
        """Gemini reviews every tagged row. With background=True it runs as a separate process while the GPU steps
        go on (it only calls the API); gemini_wait() collects it before the Δ needs its verdicts."""
        if self._gemini_done():
            return self.skip("gemini_review", "every row has a reviewer verdict")
        if background and self.cfg.reviewer == "local":
            print(f"Second reviewer: {self.cfg.reviewer_model} on the GPU (≈ 15-25 min), before the training steps")
            background = False
        if background:
            logs = self.ver / "logs"
            logs.mkdir(parents=True, exist_ok=True)
            self._gemini_log = logs / f"gemini_review_{datetime.now():%Y%m%d_%H%M%S}.log"
            self._gemini_proc = subprocess.Popen(self._gemini_cmd(), stdout=open(self._gemini_log, "w"),
                                                 stderr=subprocess.STDOUT, env={**os.environ, "PYTHONUNBUFFERED": "1"})
            print(f"Gemini review started in the background; log: {self._gemini_log}")
            return True
        try:
            self.run("gemini_review", self._gemini_cmd(), "verification")
        except RuntimeError as exc:
            self._gemini_fallback(exc)
            return False
        self.save("verification")
        return True

    def gemini_wait(self):
        """Wait for the background Gemini review (or run it now if none is running)."""
        proc = getattr(self, "_gemini_proc", None)
        if proc is None:
            return self.gemini_review()
        print("waiting for the Gemini review ...", flush=True)
        code = proc.wait()
        self._gemini_proc = None
        print("".join(self._gemini_log.read_text(encoding="utf-8").splitlines(True)[-15:]))
        try:
            self.hub.push_file(self._gemini_log, f"verification/logs/{self._gemini_log.name}", "gemini_review log")
        except Exception as exc:  # noqa: BLE001 - a log upload must not stop the run
            print("log upload failed:", exc)
        if code != 0:
            self._gemini_fallback(f"exit {code}; see {self._gemini_log}")
            return False
        self.save("verification")
        return True

    def human_sheet(self, download=True):
        sheet = self.ver / "human_sheet.csv"
        if not sheet.exists():
            self.run("human_sheet", [sys.executable, "-u", self.tagger, "human-sheet", "--review",
                                     str(self.ver / "tagging_review.csv"), "--out", str(sheet), "--annotators",
                                     *self.cfg.human_annotators], "verification")
            self.save("verification")
        print(f"Human review sheet: {self.hub.url(self.hub.results_repo, 'dataset')}/blob/main/verification/human_sheet.csv")
        if download:
            _colab_download(sheet)
        return sheet

    # ------------------------------------------------------------ 5-8. LLM twins experiment

    def twins_step(self):
        if not (self.samples / "test_sample.csv").exists():
            self.run("export", [sys.executable, "-u", self.train_py, *self.data_args, "--output-dir",
                                str(self.twins_dir / "export"), "--export-samples", str(self.samples)])
        for s, path in self.twins.items():
            if path.exists() and "twin_ok" in path.read_text(encoding="utf-8").split("\n", 1)[0]:
                print(f"{path.name} exists, skipping")
                continue  # (a twins file in the earlier format, without twin_ok, is tagged again)
            src = self.samples / f"{s}_sample.csv"
            if self.cfg.smoke:  # 40 disability posts per split, so M4-LLM has twins to train on
                import pandas as pd
                f = pd.read_csv(src, keep_default_na=False, dtype=str)
                dis = f["disability_terms"].str.strip().ne("") | f["axis"].isin(["disability", "both"])
                src = self.samples / f"{s}_sample_smoke.csv"
                f[dis].head(40).to_csv(src, index=False)
            self.run(f"tag_{s}", [sys.executable, "-u", self.tagger, "twins", "--input", str(src),
                                  "--out", str(path), "--axes", "disability", "--model", self.cfg.tagger_model,
                                  "--batch-size", "32"])
            self.save("llm_twins")
        self.save("llm_twins")

    def _train(self, name, extra, variant, push=True):
        out = self.twins_dir / f"{name}{self.cfg.suffix}"
        if (out / "training_summary.json").exists():
            return self.skip(name, "training_summary.json exists")
        llm = ["--llm-twins", *map(str, self.twins.values())]
        self.run(name, [sys.executable, "-u", self.train_py, *self.data_args, *self.train_args, *llm, *extra,
                        "--counterfactual", "--variant", variant, "--output-dir", str(out)])
        if push and (not self.cfg.smoke or name == "m4_rules"):  # smoke: only the M4 that Δ needs
            print(f"{name}: uploaded to {self.hub.push_model(out, self.cfg.m4_repos[name], name)}")
        self.save("llm_twins")
        from hub_io import delete_weights
        delete_weights(out)
        return True

    def train_m4s(self):
        self._train("m4_rules", ["--disability-twins", "rules"], "M4-rules")
        self._train("m4_llm", ["--disability-twins", "llm"], "M4-LLM")
        out = self.twins_dir / f"m2_rescored{self.cfg.suffix}"
        if (out / "training_summary.json").exists():
            return self.skip("m2_rescore", "done")
        self.run("m2_rescore", [sys.executable, "-u", self.train_py, *self.data_args, "--llm-twins",
                                *map(str, self.twins.values()), "--baseline-only", "--baseline-label", "M2",
                                "--base-model", self.hub.repo_id(self.cfg.m2_repo), "--output-dir", str(out)])
        self.save("llm_twins")

    def m4_holdout(self):
        self._train("m4_holdout", ["--disability-twins", "rules", "--holdout-dis-words", *self.cfg.heldout_words,
                                   "--skip-baseline", "--baseline-from", str(self.twins_dir / f"m4_rules{self.cfg.suffix}")],
                    "M4-holdout")

    def tables(self):
        from llm_twins_tables import build_all
        tables = build_all(self.twins_dir, self.cfg.suffix)
        self.save("llm_twins")
        return tables

    # ------------------------------------------------------------ 9-12. Δ and human review

    def _finalize(self, review, out, folder="verification"):
        self.run(f"finalize_{Path(out).stem}", [sys.executable, "-u", self.tagger, "finalize", "--review", str(review),
                                                "--tagged", str(self.ver / "tagged_posts.jsonl"), "--out", str(out)],
                 folder)

    def _delta(self, posts, out_name):
        out = self.delta / out_name
        source = out / "posts_source.txt"
        if (out / "delta_summary.csv").exists() and source.exists() and source.read_text().strip() == Path(posts).name:
            return self.skip(f"delta_{out_name}", f"delta/{out_name} is done on {Path(posts).name}")
        shutil.rmtree(out, ignore_errors=True)
        h = self.hub.repo_id
        extra = []
        for model_id, key in (("M4-LLM", "m4_llm"), ("M4-holdout", "m4_holdout")):
            if self.hub.has_model(self.cfg.m4_repos[key]):
                extra.append(f"{model_id}={h(self.cfg.m4_repos[key])}")
        m4 = self.cfg.m4_repos["m4_rules"]
        cmd = [sys.executable, "-u", str(HERE / "bias_study.py"), "--posts", str(posts), "--train",
               str(self.data / "train.csv"), "--out-dir", str(out), "--base", self.cfg.base_model,
               "--m2", h(self.cfg.m2_repo)]
        if self.hub.has_model(m4):
            cmd += ["--m4", h(m4)]
        else:
            print(f"WARNING: {h(m4)} is not on the Hub yet; Δ runs without M4")
        if extra:
            cmd += ["--extra", *extra]
        self.run(f"delta_{out_name}", cmd, "delta")
        out.mkdir(parents=True, exist_ok=True)
        source.write_text(Path(posts).name)
        self.save("delta")
        return True

    def delta_preliminary(self):
        """Δ on the posts Gemini accepted or fixed (no human verdicts yet): a first look, replaced by delta_final."""
        posts = self.ver / "verified_posts_gemini.jsonl"
        review = self.ver / "review_gemini.csv"
        stamp = self.ver / "verified_posts_gemini.source"
        digest = _digest(review)
        if not posts.exists() or not stamp.exists() or stamp.read_text().strip() != digest:
            self._finalize(review, posts)
            stamp.write_text(digest)
            self.save("verification")
        if not posts.read_text(encoding="utf-8").strip():  # no Gemini verdicts yet: the posts that pass the rule checks
            print("No Gemini-verified posts (the Gemini review has not run); the preliminary Δ uses the posts whose "
                  "tags pass the automatic checks (tagged_posts_autopass.jsonl, unverified).")
            return self._delta(self.ver / "tagged_posts_autopass.jsonl", "preliminary")
        return self._delta(posts, "preliminary")

    def ablation(self):
        if not self.cfg.run_ablation:
            return self.skip("ablation", "RUN_ABLATION is False")
        out = self.runs / "ablation" / f"m4_aug_only{self.cfg.suffix}"
        if (out / "training_summary.json").exists():
            return self.skip("ablation", "done")
        llm = ["--llm-twins", *map(str, self.twins.values())]
        self.run("ablation", [sys.executable, "-u", self.train_py, *self.data_args, *self.train_args, *llm,
                              "--disability-twins", "rules", "--counterfactual", "--pair-weight", "0",
                              "--variant", "M4-aug-only", "--output-dir", str(out), "--skip-baseline",
                              "--baseline-from", str(self.twins_dir / f"m4_rules{self.cfg.suffix}")], "ablation")
        self.save("ablation")
        from hub_io import delete_weights
        delete_weights(out)
        return True

    def human_import(self, filled=None):
        """Import the filled sheet: from `filled`, /content/human_sheet_filled.csv, or verification/ on the Hub."""
        final = self.ver / "review_final.csv"
        target = self.ver / "human_sheet_filled.csv"
        for cand in [filled, "/content/human_sheet_filled.csv", str(self.runs / "human_sheet_filled.csv")]:
            if cand and Path(cand).exists() and Path(cand).resolve() != target.resolve():
                import filecmp
                if not target.exists() or not filecmp.cmp(cand, target, shallow=False):
                    shutil.copy(cand, target)
                break
        if not target.exists() and self.cfg.smoke:
            self._dummy_human_sheet(target)
        if not target.exists():
            print("No filled human sheet yet. When both reviewers are done, upload it as human_sheet_filled.csv "
                  "(Colab file browser -> /content, or the results repo's verification/ folder) and run the last "
                  "three cells again. Until then the report uses the preliminary Δ (Gemini verdicts only).")
            return False
        import hashlib
        if not (self.ver / "review_gemini.csv").exists():
            self._gemini_fallback("it has not run")
        digest = hashlib.sha256(target.read_bytes() + (self.ver / "review_gemini.csv").read_bytes()).hexdigest()
        stamp = self.ver / "human_sheet_filled.sha256"
        if final.exists() and stamp.exists() and stamp.read_text().strip() == digest:
            return self.skip("human_import", "this filled sheet is already imported")
        self.run("human_import", [sys.executable, "-u", self.tagger, "human-import", "--review",
                                  str(self.ver / "review_gemini.csv"), "--sheet", str(target), "--out", str(final)],
                 "verification")
        self._finalize(final, self.ver / "verified_posts.jsonl")
        stamp.write_text(digest)
        # the final Δ must be recomputed on the new verified set
        shutil.rmtree(self.delta / "final", ignore_errors=True)
        self.save("verification")
        return True

    def _dummy_human_sheet(self, target):
        """Smoke run only: a filled sheet with made-up verdicts (all accept, one disagreement), to test the import."""
        import pandas as pd
        sheet = pd.read_csv(self.ver / "human_sheet.csv", keep_default_na=False, dtype=str)
        sheet["reviewer_1_verdict"] = "accept"
        sheet["reviewer_2_verdict"] = "accept"
        if len(sheet) > 1:
            sheet.loc[sheet.index[-1], "reviewer_2_verdict"] = "reject"
        sheet.to_csv(target, index=False)
        print(f"SMOKE: wrote a dummy filled sheet ({len(sheet)} rows, made-up verdicts) to {target}")

    def delta_final(self):
        posts = self.ver / "verified_posts.jsonl"
        if not posts.exists():
            return self.skip("delta_final", "no human verdicts imported yet")
        return self._delta(posts, "final")

    # ------------------------------------------------------------ 13. report

    def fill_report(self, download=True):
        out = self.runs / "report"
        self.run("fill_report", [sys.executable, "-u", str(REPO / "docs" / "final_report" / "fill_results.py"),
                                 "--runs", str(self.runs), "--report", str(REPO / "docs" / "final_report" / "main.tex"),
                                 "--poster", str(REPO / "docs" / "final_poster" / "build_poster.js"),
                                 "--out-dir", str(out), *(["--suffix", self.cfg.suffix] if self.cfg.suffix else [])],
                 "report")
        self.save("report")
        if download:
            for f in ("main.tex", "build_poster.js", "results_summary.md"):
                _colab_download(out / f)
        return out


def _digest(path):
    import hashlib
    return hashlib.sha256(Path(path).read_bytes()).hexdigest() if Path(path).exists() else ""


def _colab_download(path):
    if "google.colab" in sys.modules and Path(path).exists():
        from google.colab import files
        files.download(str(path))


def main(argv=None):
    import argparse

    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("steps", nargs="*", default=["all"])
    p.add_argument("--runs-dir", default=Config.runs_dir)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--ablation", action="store_true")
    a = p.parse_args(argv)
    pipe = Pipeline(Config(runs_dir=a.runs_dir, smoke=a.smoke, run_ablation=a.ablation))
    order = ["m2_upload", "tag_verification", "human_sheet", "gemini_review", "twins_step", "train_m4s", "m4_holdout",
             "tables", "gemini_wait", "delta_preliminary", "ablation", "human_import", "delta_final", "fill_report"]
    for step in (order if a.steps == ["all"] else a.steps):
        getattr(pipe, step)()


if __name__ == "__main__":
    main()
