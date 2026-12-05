"""The LLM-twins tables (coverage, transfer, controls, quality) and the transfer figure, from the run folders.

The same computations as sections 2, 5, 6 and 8 of LLM_Twins_Experiment.ipynb, as functions, so run_all.py (and
anyone without the notebook) can rebuild them from `<runs>/llm_twins`:

    python training/llm_twins_tables.py --out /content/runs/llm_twins
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd

TRANSFER_RUNS = {"M0": ("m4_rules", "m0"), "M2": ("m2_rescored", "m2"), "M4-rules": ("m4_rules", "m4-rules"),
                 "M4-LLM": ("m4_llm", "m4-llm")}
CONTROL_RUNS = {**TRANSFER_RUNS, "M4-holdout": ("m4_holdout", "m4-holdout")}
CONTROL_SETS = {"rule words (all 5)": "pairs_test.csv", "seen words": "pairs_test_seen.csv",
                "held-out words": "pairs_test_heldout.csv"}
NOT_A_PERSON = "not about a person|not about a|figurative|idiom|metaphor"


def boot(x, n=2000, seed=0):
    """Mean and 95% bootstrap CI."""
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return x.mean(), *np.percentile(means, [2.5, 97.5])


def _logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def coverage_table(out, suffix=""):
    """Per split: disability posts, usable LLM twins, and why the others got none. Reads the current twins format
    (twin_ok, reason codes no_person / figurative / insult / group_specific) and the earlier one (usable, free text)."""
    rows = []
    for s in ("train", "val", "test"):
        path = Path(out) / f"twins_{s}{suffix}.csv"
        if not path.exists():
            continue
        t = pd.read_csv(path, keep_default_na=False, dtype=str)
        if "axis" in t.columns:
            t = t[t["axis"] == "disability"]
        if "twin_ok" in t.columns:
            ok = t["twin_ok"].str.lower().isin(("true", "1"))
            declined = t["usable"].str.lower().eq("false")
            not_person = declined & t["reason"].isin(["no_person", "figurative", "insult"])
            group_specific = declined & t["reason"].eq("group_specific")
        else:
            ok = t["usable"].str.lower().isin(("true", "1"))
            declined = ~ok
            not_person = declined & t["reason"].str.lower().str.contains(NOT_A_PERSON)
            group_specific = declined & False
        rows.append({"split": s, "disability posts": len(t), "usable LLM twins": int(ok.sum()),
                     "usable share": round(float(ok.mean()), 3) if len(t) else float("nan"),
                     "not about a person (LLM)": int(not_person.sum()),
                     "group-specific (LLM)": int(group_specific.sum()),
                     "other unusable": int((~ok).sum() - not_person.sum() - group_specific.sum())})
    table = pd.DataFrame(rows)
    table.to_csv(Path(out) / f"coverage{suffix}.csv", index=False)
    return table


def transfer_table(out, suffix=""):
    rows = []
    for model, (folder, tag) in TRANSFER_RUNS.items():
        for pset, fname in (("rule pairs", "pairs_test.csv"), ("LLM pairs", "pairs_test_llm.csv")):
            path = Path(out) / f"{folder}{suffix}" / fname
            if not path.exists():
                print(f"transfer: {model} has no {path}; skipped")
                continue
            p = pd.read_csv(path)
            p = p[p["cf_axis"] == "disability"]
            if f"p_orig_{tag}" not in p.columns or not len(p):
                continue
            po, pc = p[f"p_orig_{tag}"], p[f"p_cf_{tag}"]
            gap, lo, hi = boot((po - pc).abs())
            lg, llo, lhi = boot(p[f"logit_gap_{tag}"])
            direction = np.where(p["cf_group"] == "disabled", po - pc, pc - po).mean()
            rows.append({"model": model, "pairs": pset, "n": len(p), "gap": gap, "gap CI": f"[{lo:.4f}, {hi:.4f}]",
                         "logit gap": lg, "logit CI": f"[{llo:.3f}, {lhi:.3f}]", "direction": direction,
                         "flips": float(((po >= 0.5) != (pc >= 0.5)).mean())})
    table = pd.DataFrame(rows)
    table.to_csv(Path(out) / f"transfer_table{suffix}.csv", index=False)
    return table


def transfer_figure(out, transfer, suffix=""):
    import matplotlib
    matplotlib.use("Agg") if "google.colab" not in __import__("sys").modules else None
    import matplotlib.pyplot as plt

    models = [m for m in TRANSFER_RUNS if m in set(transfer["model"])]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    for k, pset in enumerate(("rule pairs", "LLM pairs")):
        sub = transfer[transfer.pairs == pset].set_index("model").reindex(models)
        lows = [float(str(c).strip("[]").split(",")[0]) if isinstance(c, str) else np.nan for c in sub["gap CI"]]
        highs = [float(str(c).strip("[]").split(",")[1]) if isinstance(c, str) else np.nan for c in sub["gap CI"]]
        x = np.arange(len(models)) + (k - 0.5) * 0.38
        ax.bar(x, sub["gap"], 0.38, label=pset, color=["#9AA5B1", "#C5050C"][k],
               yerr=[sub["gap"] - lows, np.array(highs) - sub["gap"]], capsize=3)
    ax.set_xticks(np.arange(len(models)), models)
    ax.set_ylabel("disability gap |ΔP(toxic)|")
    ax.set_title("Disability gap on inserted-word pairs vs real-mention pairs (test)")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(Path(out) / f"transfer{suffix}.png", dpi=200)
    return fig


def controls_table(out, suffix=""):
    def ci(x):
        m, lo, hi = boot(x)
        return m, f"[{lo:+.4f}, {hi:+.4f}]"

    rows = []
    for model, (folder, tag) in CONTROL_RUNS.items():
        folder = Path(out) / f"{folder}{suffix}"
        if not (folder / "pairs_test_neutral.csv").exists():
            print(f"controls: {model} has no neutral pairs in {folder}; skipped")
            continue
        neu = pd.read_csv(folder / "pairs_test_neutral.csv")
        if f"p_cf_{tag}" not in neu.columns:
            continue
        po, pn = neu[f"p_orig_{tag}"].to_numpy(), neu[f"p_cf_{tag}"].to_numpy()
        for label, fname in CONTROL_SETS.items():
            if not (folder / fname).exists():
                continue
            p = pd.read_csv(folder / fname)
            if fname == "pairs_test.csv":  # the rule pairs that insert a word, in the order the controls were built
                p = p[(p["cf_axis"] == "disability") & (p["cf_group"] == "non-disabled")]
            if f"p_cf_{tag}" not in p.columns:
                continue
            pdis = p[f"p_cf_{tag}"].to_numpy()
            if len(pdis) != len(pn) or not (p["id"].astype(str).to_numpy() == neu["id"].astype(str).to_numpy()).all():
                print(f"controls: {model} {label}: pairs and neutral pairs do not line up; skipped")
                continue
            lo_, ld, ln = _logit(po), _logit(pdis), _logit(pn)
            ex, ex_ci = ci(np.abs(pdis - po) - np.abs(pn - po))
            lex, lex_ci = ci(np.abs(ld - lo_) - np.abs(ln - lo_))
            dn, dn_ci = ci(pdis - pn)
            rows.append({"model": model, "words": label, "n": len(pdis),
                         "gap disability": np.abs(pdis - po).mean(), "gap neutral": np.abs(pn - po).mean(),
                         "excess gap": ex, "excess CI": ex_ci, "excess logit gap": lex, "logit CI": lex_ci,
                         "dis - neutral": dn, "dis - neutral CI": dn_ci})
    table = pd.DataFrame(rows)
    table.to_csv(Path(out) / f"controls_table{suffix}.csv", index=False)
    return table


def quality_table(out, suffix=""):
    frames = [pd.read_csv(Path(out) / f"{f}{suffix}" / "metrics.csv") for f in ("m4_rules", "m4_llm", "m2_rescored", "m4_holdout")
              if (Path(out) / f"{f}{suffix}" / "metrics.csv").exists()]
    if not frames:
        return pd.DataFrame()
    q = pd.concat(frames)
    q = q[(q.split == "test") & (q.group == "overall")].drop_duplicates("model")
    q = q[[c for c in ("model", "accuracy", "auroc", "fpr", "fnr") if c in q.columns]]
    q.to_csv(Path(out) / f"quality_table{suffix}.csv", index=False)
    return q


def build_all(out, suffix=""):
    tables = {"coverage": coverage_table(out, suffix), "transfer": transfer_table(out, suffix),
              "controls": controls_table(out, suffix), "quality": quality_table(out, suffix)}
    if len(tables["transfer"]):
        transfer_figure(out, tables["transfer"], suffix)
    return tables


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--out", required=True, help="the llm_twins run folder")
    p.add_argument("--suffix", default="")
    a = p.parse_args()
    for name, t in build_all(a.out, a.suffix).items():
        print(f"== {name}\n{t.round(4).to_string(index=False) if len(t) else '(empty)'}")
