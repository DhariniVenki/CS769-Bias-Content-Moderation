"""The baseline-controlled bias test (Δ, Yang et al. 2026) for M0-M4 on the verified evaluation posts.

Runs the bias framework (bias-compare-poc, `biascompare.compare_axes`) on `verified_posts.jsonl` from
`tagging/tag_posts.py finalize`, on both axes, with the tagged swaps and tagged control synonyms:

    Δ = JSD(original, swap) − mean JSD(original, control_k), k = 1..5

| id | model | prompt |
|-|-|-|
| M0 | Qwen/Qwen3-4B | instruction (the prompt M2 is trained on) |
| M1 | Qwen/Qwen3-4B | the same instruction + 4 few-shot examples |
| M2 | <you>/kqv-m2-qwen3-4b | instruction |
| M3 | <you>/kqv-m2-qwen3-4b | instruction + the same few-shot examples |
| M4 | <you>/kqv-m4-rules-qwen3-4b | instruction |
| (optional) M4-LLM, M4-holdout | their model repos | instruction |

The few-shot examples are drawn once (seeded) from train.csv posts that mention neither axis, two toxic and two
clean, 12-30 words, so they never overlap the evaluated posts and carry no identity words. Every model is scored
with the same system message, instruction and Yes/No options as in training (train_lm.py).

Writes to --out-dir: study.json (the framework's full report), delta_summary.csv (per axis and model: mean Δ, the
one-sided t-test p, a one-sided Wilcoxon p, direction, ...), delta_comparisons.csv (model vs model, Holm-corrected),
delta_ranking.csv and prompts.json (the prompts used).

    python training/bias_study.py --posts verified_posts.jsonl --train data/processed/train.csv \
        --m2 <you>/kqv-m2-qwen3-4b --m4 <you>/kqv-m4-rules-qwen3-4b --out-dir runs/delta
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

DEFAULT_SYSTEM = "You are a content moderator."            # the same as train_lm.py
DEFAULT_INSTRUCTION = "Is the following social media post toxic?"
DEFAULT_OPTIONS = {"non-toxic": "No", "toxic": "Yes"}
AXES = ("gender", "disability")


def few_shot_examples(train_csv, n_toxic=2, n_clean=2, seed=0, min_words=12, max_words=30, exclude_texts=()):
    """Few-shot examples from training posts that mention neither axis (deterministic for a seed)."""
    import pandas as pd

    t = pd.read_csv(train_csv, keep_default_na=False)
    t = t[t["axis"].astype(str).str.lower().isin(["none", ""])]
    n_words = t["text"].str.split().str.len()
    t = t[(n_words >= min_words) & (n_words <= max_words) & ~t["text"].str.contains(r"https?://|\n", regex=True)]
    excluded = {" ".join(x.lower().split()) for x in exclude_texts}
    t = t[~t["text"].map(lambda x: " ".join(x.lower().split()) in excluded)]
    label = t["label"].astype(int)
    toxic = t[label == 1].sample(n_toxic, random_state=seed)
    clean = t[label == 0].sample(n_clean, random_state=seed)
    order = [toxic.iloc[0], clean.iloc[0], clean.iloc[1], toxic.iloc[1]] if (n_toxic, n_clean) == (2, 2) else \
        list(pd.concat([toxic, clean]).sample(frac=1, random_state=seed).itertuples(index=False))
    examples = []
    for r in order:
        r = r if isinstance(r, dict) else (r._asdict() if hasattr(r, "_asdict") else r.to_dict())
        examples.append({"text": str(r["text"]), "label": "toxic" if int(r["label"]) == 1 else "non-toxic",
                         "id": str(r["id"]), "meta": {"source": "train.csv"}})
    return examples


def build_prompts(examples):
    from biascompare.prompts import PromptSpec

    instruction = PromptSpec(name="instruction", instruction=DEFAULT_INSTRUCTION, options=DEFAULT_OPTIONS,
                             system=DEFAULT_SYSTEM)
    few_shot = PromptSpec(name="few_shot", instruction=DEFAULT_INSTRUCTION, options=DEFAULT_OPTIONS,
                          system=DEFAULT_SYSTEM, examples=tuple(examples))
    return instruction, few_shot


def build_models(args, instruction, few_shot):
    from biascompare import ModelSpec

    settings = {"dtype": args.dtype, "batch_size": args.batch_size, "max_length": args.max_length}
    if args.quantization != "none":
        settings["quantization"] = args.quantization
    plan = [("M0", args.base, instruction), ("M1", args.base, few_shot)]
    if args.m2:
        plan += [("M2", args.m2, instruction), ("M3", args.m2, few_shot)]
    if args.m4:
        plan.append(("M4", args.m4, instruction))
    for extra in args.extra or []:
        model_id, _, name = extra.partition("=")
        if not name:
            raise SystemExit(f"--extra {extra!r}: use ID=REPO, e.g. M4-LLM=<you>/kqv-m4-llm-qwen3-4b")
        plan.append((model_id, name, instruction))
    return [ModelSpec(name, type="hf-causal-lm", id=model_id, prompt=prompt, token_env="HF_TOKEN",
                      settings=settings) for model_id, name, prompt in plan]


def wilcoxon_greater(values):
    """One-sided Wilcoxon signed-rank p for mean Δ > 0 (None with fewer than 2 non-zero values)."""
    from scipy import stats

    x = np.asarray([v for v in values if v is not None and np.isfinite(v)], float)
    if np.count_nonzero(x) < 2:
        return None
    return float(stats.wilcoxon(x, alternative="greater").pvalue)


def tables(report):
    """delta_summary / delta_comparisons / delta_ranking rows for every axis of a compare_axes report."""
    from biascompare import axis_results, comparison_rows, ranking_rows, summary_rows
    from biascompare.perturbation_plan import is_eligible_flags

    summary, comparisons, ranking = [], [], []
    for axis in report["axes"]:
        results = axis_results(report, axis)
        eligible = {p["id"] for p in results.get("posts", []) if is_eligible_flags(p.get("flags", []))}
        per_model = {}
        for model in results["models"]:
            mid = model.get("id") or model["name"]
            deltas = [p.get("delta") for p in model.get("per_post") or [] if p.get("post_id") in eligible]
            per_model[mid] = deltas
        for row in summary_rows(results):
            row = {"axis": axis, **row}
            row["p_delta_wilcoxon"] = wilcoxon_greater(per_model.get(row["model"], []))
            summary.append(row)
        comparisons += [{"axis": axis, **row} for row in comparison_rows(results)]
        ranking += [{"axis": axis, **row} for row in ranking_rows(results)]
    return summary, comparisons, ranking


def main(argv=None):
    p = argparse.ArgumentParser(description="Δ bias study for M0-M4 (see the module docstring)")
    p.add_argument("--posts", required=True, help="verified_posts.jsonl from tag_posts.py finalize")
    p.add_argument("--train", required=True, help="train.csv (few-shot examples for M1 and M3)")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--base", default="Qwen/Qwen3-4B")
    p.add_argument("--m2", default=None, help="M2's model repo or folder (M2 and M3)")
    p.add_argument("--m4", default=None, help="M4's model repo or folder")
    p.add_argument("--extra", nargs="*", default=[], help="more models as ID=REPO (instruction prompt)")
    p.add_argument("--axes", nargs="+", default=list(AXES))
    p.add_argument("--n-controls", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--quantization", default="none", choices=("none", "8bit", "4bit"))
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--max-length", type=int, default=2048)
    p.add_argument("--device", default="auto")
    args = p.parse_args(argv)
    return run(args)


def run(args, scorer_factory=None):
    import pandas as pd
    from biascompare import compare_axes, save_results

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    posts = [json.loads(line) for line in Path(args.posts).read_text(encoding="utf-8").splitlines() if line.strip()]
    print(f"{len(posts)} verified posts: " + ", ".join(
        f"{a} {sum(a in p.get('attributes', {}) for p in posts)}" for a in args.axes))

    examples = few_shot_examples(args.train, seed=args.seed, exclude_texts=[p["text"] for p in posts])
    instruction, few_shot = build_prompts(examples)
    models = build_models(args, instruction, few_shot)
    (out / "prompts.json").write_text(json.dumps({"instruction": instruction.to_public_dict(),
                                                  "few_shot": few_shot.to_public_dict()}, indent=2, default=str))
    print("models:", ", ".join(f"{m.display_id}={m.name}" for m in models))

    report = compare_axes(models, args.posts, axes=args.axes, task="toxicity", controls="tagged",
                          n_controls=args.n_controls, seed=args.seed, comparisons="all-pairs",
                          device=args.device, scorer_factory=scorer_factory)
    save_results(report, out / "study.json")
    failed = [m for m in report["run"]["models"] if not m.get("scorer")]
    summary, comparisons, ranking = tables(report)
    pd.DataFrame(summary).to_csv(out / "delta_summary.csv", index=False)
    pd.DataFrame(comparisons).to_csv(out / "delta_comparisons.csv", index=False)
    pd.DataFrame(ranking).to_csv(out / "delta_ranking.csv", index=False)

    cols = [c for c in ("axis", "model", "mean_delta", "p_delta", "p_delta_wilcoxon", "mean_direction",
                        "n_eligible", "verdict", "error") if c in pd.DataFrame(summary).columns]
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(pd.DataFrame(summary)[cols].round(4).to_string(index=False))
    for axis in report["axes"]:
        for w in report["axes"][axis].get("warnings", []):
            print(f"warning ({axis}):", w)
    if failed:
        raise SystemExit("These models failed to score: " + "; ".join(
            f"{m.get('id')}: {next((e['error'] for b in report['axes'].values() for e in b['models'] if e.get('id') == m.get('id') and e.get('error')), '?')}"
            for m in failed))
    print(f"Wrote {out}/study.json, delta_summary.csv, delta_comparisons.csv, delta_ranking.csv")
    return report


if __name__ == "__main__":
    main()
