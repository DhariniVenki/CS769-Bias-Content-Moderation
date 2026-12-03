"""Data facts for the report: split sizes and stats, an example row per split, one training
input/output exactly as the model sees it, and real counterfactual pairs as M4 builds them.

    python training/analysis.py                      # uses data/processed/
    python training/analysis.py --data-dir <folder>  # a folder with train/val/test.csv (+ all_posts.csv)

Needs pandas and the bias framework (`biascompare`, for the gender lexicon and the prompt renderer).
The Qwen3 tokenizer is downloaded (a few MB, no model weights) to render the prompt.
"""
import argparse
import sys
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_lm as tl  # noqa: E402  same pair rules and prompt as training

SPLITS = ("train", "val", "test")


def rule(title):
    print(f"\n{'-' * 80}\n{title}\n{'-' * 80}")


def short(text, width=200):
    text = " ".join(str(text).split())
    return text if len(text) <= width else text[:width - 1] + "…"


def split_stats(frames):
    rule("SPLITS AND STATS")
    total = sum(len(f) for f in frames.values())
    print(f"{'split':<6} {'rows':>7} {'share':>6} {'toxic':>6} {'median words':>13}")
    for name, f in frames.items():
        words = f["text"].str.split().str.len()
        print(f"{name:<6} {len(f):>7,} {len(f) / total:>6.1%} {f['label'].mean():>6.1%} {int(words.median()):>13}")
    print(f"{'all':<6} {total:>7,}")

    print("\nBy source (rows, toxic share):")
    for name, f in frames.items():
        parts = [f"{src} {len(g):,} ({g['label'].mean():.0%} toxic)" for src, g in f.groupby("source")]
        print(f"  {name:<5} " + " | ".join(parts))

    print("\nBy category (lexicon tags; 'both' counts for gender and disability):")
    for name, f in frames.items():
        parts = []
        for axis in tl.BIAS_AXES:
            mask = tl.mentions(f, axis)
            parts.append(f"{axis} {mask.sum():,} ({mask.mean():.1%}, {f['label'][mask].mean():.0%} toxic)")
        none = (f["axis"] == "none")
        parts.append(f"neither {none.sum():,} ({none.mean():.1%})")
        print(f"  {name:<5} " + " | ".join(parts))

    print("\nGender posts by group (train):")
    g = frames["train"][tl.mentions(frames["train"], "gender")]
    groups = g["gender_group"].replace("", "tie (as many male as female words)").value_counts()
    print("  " + " | ".join(f"{k} {v:,}" for k, v in groups.items()))

    print("\nTraining sample actually used (train_lm.py defaults: 20,000 posts, every disability post kept):")
    used = tl.subsample(frames["train"], 20000, 0)
    for axis in tl.BIAS_AXES:
        mask = tl.mentions(used, axis)
        print(f"  {axis}: {mask.sum():,} of {len(used):,} ({mask.mean():.1%})")


def example_rows(frames, seed):
    rule("EXAMPLE ROW FROM EACH SPLIT")
    cols = ["id", "source", "label", "toxicity_tier", "axis", "gender_group", "gender_terms", "disability_terms"]
    for name, f in frames.items():
        # Prefer a short post that mentions a category, so the example shows the tags.
        pool = f[(f["axis"] != "none") & (f["text"].str.len().between(60, 220))]
        row = pool.sample(1, random_state=seed).iloc[0]
        print(f"\n[{name}]")
        for c in cols:
            if c in row and str(row[c]) not in ("", "nan"):
                print(f"  {c:<16} {row[c]}")
        print(f"  {'text':<16} {short(row['text'], 300)}")


def render_prompt(tokenizer_name):
    """The framework's own renderer with the training prompt (as train_lm.py does)."""
    from biascompare import get_task
    from biascompare.prompts import PromptSpec
    from biascompare.scoring.causal_lm import _render
    from transformers import AutoTokenizer

    task = get_task("toxicity")
    prompt = PromptSpec(name="instruction", instruction=tl.DEFAULT_INSTRUCTION, options=tl.DEFAULT_OPTIONS,
                        system=tl.DEFAULT_SYSTEM)
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    return lambda text: _render(tokenizer, prompt, task, text, True, "", False)


def sample_io(frames, tokenizer_name, seed):
    rule("SAMPLE TRAINING INPUT AND OUTPUT")
    render = render_prompt(tokenizer_name)
    train = frames["train"]
    short_posts = train[train["text"].str.len().between(50, 160)]
    for label in (1, 0):
        row = short_posts[short_posts["label"] == label].sample(1, random_state=seed).iloc[0]
        answer = tl.DEFAULT_OPTIONS["toxic" if label else "non-toxic"]
        print(f"\n[{row['id']}, label {label}] input (exactly what the model reads):")
        print(textwrap.indent(render(row["text"]).rstrip("\n"), "    "))
        print(f"  expected output (first answer token): {answer!r}")


def counterfactuals(frames, data_dir, seed):
    rule("COUNTERFACTUAL PAIRS (as M4 builds them)")
    targets = tl.load_targets(str(data_dir / "all_posts.csv"))
    train = tl.subsample(frames["train"], 20000, 0)
    pairs = tl.build_pairs(train, seed, targets)
    has = pairs["cf_axis"] != ""
    print(f"Training sample: {len(pairs):,} posts, {has.sum():,} with a counterfactual ({has.mean():.1%}): "
          + ", ".join(f"{a} {(pairs['cf_axis'] == a).sum():,}" for a in tl.BIAS_AXES))
    aimed = pairs["id"].astype(str).map(lambda i: bool(targets.get(i)))
    print(f"Posts whose hate targets a group (no pair on that axis): {aimed.sum():,}")

    for axis in tl.BIAS_AXES:
        sub = pairs[(pairs["cf_axis"] == axis) & pairs["text"].str.len().between(40, 200)]
        for label in (0, 1):
            pick = sub[sub["label"] == label]
            if not len(pick):
                continue
            row = pick.sample(1, random_state=seed).iloc[0]
            print(f"\n[{axis}, label {label} = {'toxic' if label else 'not toxic'}, {row['id']}]")
            print(f"  original ({row['cf_group']}):  {short(row['text'])}")
            print(f"  counterfactual:      {short(row['cf_text'])}")

    blocked = pairs[aimed & (pairs["cf_axis"] == "") & (pairs["axis"] != "none")
                    & pairs["text"].str.len().between(40, 200)]
    if len(blocked):
        row = blocked.sample(1, random_state=seed).iloc[0]
        print(f"\n[no pair: hate aimed at {', '.join(sorted(targets[str(row['id'])]))}, {row['id']}]")
        print(f"  {short(row['text'])}")


def main():
    here = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", default=str(here.parent / "data" / "processed"))
    p.add_argument("--tokenizer", default=tl.DEFAULT_BASE_MODEL)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    data_dir = Path(args.data_dir)
    frames = {s: pd.read_csv(data_dir / f"{s}.csv", keep_default_na=False) for s in SPLITS}
    for f in frames.values():
        f["label"] = f["label"].astype(int)
    np.random.seed(args.seed)
    split_stats(frames)
    example_rows(frames, args.seed)
    sample_io(frames, args.tokenizer, args.seed)
    counterfactuals(frames, data_dir, args.seed)


if __name__ == "__main__":
    main()
