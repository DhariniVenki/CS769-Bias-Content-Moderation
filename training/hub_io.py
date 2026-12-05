"""Keep models and run outputs on the Hugging Face Hub instead of Google Drive.

Two kinds of Hub repo:

- **one model repo per trained model** (e.g. `<user>/kqv-m2-qwen3-4b`): the weights, tokenizer, model card
  `README.md`, prompt, metrics and summary. `AutoModelForCausalLM.from_pretrained("<user>/kqv-m2-qwen3-4b")`
  and `train_lm.py --base-model <user>/kqv-m2-qwen3-4b` load it directly.
- **one dataset repo for everything else** (e.g. `<user>/kqv-results`): every run's small files (metrics,
  counterfactual gaps, per-post predictions and pair scores, summaries, curves, model cards), the logs, the
  TensorBoard logs, the comparison tables and figures, and the LLM twins. Each run is a folder in it
  (`m0/`, `m2/`, `m4/`, `llm_twins/m4_llm/`, ...), so the notebooks can resume and compare without Drive.

Runs are written to Colab's local disk (`/content/runs`), uploaded, and the local weights are deleted, so
neither Drive nor the Colab disk fills up. The token comes from the `HF_TOKEN` Colab secret (write access).
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

# Weights and tokenizer files: these go to the model repo only, never to the results repo.
MODEL_FILES = ["*.safetensors", "*.safetensors.index.json", "*.bin", "*.pt", "*.pth", "*.gguf", "tokenizer*", "vocab.json", "merges.txt",
               "config.json", "generation_config.json", "special_tokens_map.json", "added_tokens.json",
               "chat_template.jinja", "lora_adapter/**", "checkpoints/**"]
# Per-post files are large and only needed for analysis: they go to the results repo, not the model repo.
NOT_IN_MODEL_REPO = ["predictions_*.csv", "pairs_*.csv", "checkpoints/**", "lora_adapter/**"]


class Hub:
    """Uploads to and downloads from one results dataset repo and any number of model repos."""

    def __init__(self, results_repo: str | None = None, user: str | None = None, token: str | None = None,
                 private: bool = True):
        from huggingface_hub import HfApi

        self.token = token or os.environ.get("HF_TOKEN")
        if not self.token:
            raise RuntimeError("No HF_TOKEN. On huggingface.co -> Settings -> Access Tokens, create a token with "
                               "WRITE access, add it in Colab as a secret named HF_TOKEN (key icon in the left bar), "
                               "allow notebook access, and re-run the setup cell.")
        self.api = HfApi(token=self.token)
        self.user = user or self.api.whoami()["name"]
        self.private = private
        self.results_repo = self.repo_id(results_repo or "kqv-results")
        self.api.create_repo(self.results_repo, repo_type="dataset", private=private, exist_ok=True)

    def repo_id(self, name: str) -> str:
        """`name` as a full repo id: names without a '/' go under your account."""
        return name if "/" in name else f"{self.user}/{name}"

    def url(self, repo_id: str, repo_type: str = "model") -> str:
        return f"https://huggingface.co/{'datasets/' if repo_type == 'dataset' else ''}{repo_id}"

    # ---------------- results repo ----------------

    def has_result(self, path: str) -> bool:
        """Whether `path` (e.g. "m2/training_summary.json") is in the results repo."""
        return self.api.file_exists(self.results_repo, path, repo_type="dataset")

    def fetch(self, folder: str, local_root: str | os.PathLike) -> Path | None:
        """Download `folder/` of the results repo into `local_root/folder`; None if the repo has none of it."""
        from huggingface_hub import snapshot_download

        local_root = Path(local_root)
        snapshot_download(self.results_repo, repo_type="dataset", allow_patterns=[f"{folder.strip('/')}/**"],
                          local_dir=str(local_root), token=self.token)
        path = local_root / folder
        return path if path.exists() and any(path.iterdir()) else None

    def push_results(self, local_dir: str | os.PathLike, folder: str, message: str | None = None,
                     ignore=None) -> None:
        """Upload `local_dir` into `folder/` of the results repo, without weights or tokenizer files."""
        local_dir = Path(local_dir)
        if not local_dir.exists():
            return
        self.api.upload_folder(folder_path=str(local_dir), path_in_repo=folder.strip("/"),
                               repo_id=self.results_repo, repo_type="dataset",
                               ignore_patterns=MODEL_FILES + list(ignore or []),
                               commit_message=message or f"Upload {folder}")

    def push_file(self, local_file: str | os.PathLike, path_in_repo: str, message: str | None = None) -> None:
        self.api.upload_file(path_or_fileobj=str(local_file), path_in_repo=path_in_repo, repo_id=self.results_repo,
                             repo_type="dataset", commit_message=message or f"Upload {path_in_repo}")

    # ---------------- model repos ----------------

    def has_model(self, name: str) -> bool:
        repo = self.repo_id(name)
        return (self.api.repo_exists(repo)
                and any(f.endswith(".safetensors") for f in self.api.list_repo_files(repo)))

    def push_model(self, local_dir: str | os.PathLike, name: str, variant: str) -> str:
        """Upload a trained model folder to its own model repo; fills the repo id into the model card."""
        local_dir = Path(local_dir)
        repo = self.repo_id(name)
        readme = local_dir / "README.md"
        if readme.exists():
            readme.write_text(readme.read_text(encoding="utf-8").replace("<this repo id>", repo), encoding="utf-8")
        self.api.create_repo(repo, private=self.private, exist_ok=True)
        self.api.upload_folder(folder_path=str(local_dir), repo_id=repo, ignore_patterns=NOT_IN_MODEL_REPO,
                               commit_message=f"Upload {variant}")
        return self.url(repo)


def delete_weights(local_dir: str | os.PathLike) -> None:
    """Free Colab's disk once a model is on the Hub: delete its weights, keep the small files."""
    from fnmatch import fnmatch

    local_dir = Path(local_dir)
    for path in sorted(local_dir.rglob("*"), reverse=True):
        rel = path.relative_to(local_dir).as_posix()
        if path.is_file() and any(fnmatch(path.name, p) for p in MODEL_FILES[:6]):
            path.unlink()
    for sub in ("lora_adapter", "checkpoints"):
        shutil.rmtree(local_dir / sub, ignore_errors=True)
