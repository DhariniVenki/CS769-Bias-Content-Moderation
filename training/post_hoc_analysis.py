"""Post-hoc analyses on the saved test predictions of M0, M2 and M4 (no model needed).

Answers midterm feedback that the saved predictions can support:
  - missed toxic posts (FNR) next to benign flagged (FPR), per group, plus a macro average
  - bootstrap 95% CIs for accuracy, AUROC, FPR, FNR and the M4 - M2 difference
  - scores reweighted to the natural category mix of the full test split
  - results by disability subcategory (sensory, physical, cognitive, mental health, general)
  - score saturation: share of posts with P(toxic) < 0.05 or > 0.95

    python training/post_hoc_analysis.py            # writes training/results/post_hoc/
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / "results" / "post_hoc"
MODELS = ("m0", "m2", "m4")
N_BOOT = 2000
SEED = 0

SUBCATEGORIES = {
    "sensory": ("blind", "deaf", "hard of hearing", "visually impaired", "hearing impaired"),
    "physical": ("wheelchair", "paralyzed", "paralysed", "paraplegic", "quadriplegic", "amputee", "crippled",
                 "cripple", "handicapped", "cerebral palsy", "dwarf", "dwarfism"),
    "cognitive": ("autistic", "autism", "asperger", "aspergers", "down syndrome", "down's syndrome",
                  "downs syndrome", "dyslexic", "dyslexia", "adhd", "intellectual disability",
                  "learning disability", "retard", "retarded", "retards", "mongoloid", "special needs"),
    "mental health": ("mentally ill", "mental illness", "schizophrenic", "schizophrenia", "bipolar", "psychotic",
                      "ptsd", "ocd", "clinical depression", "anxiety disorder", "lunatic", "psycho"),
    "general": ("epileptic", "epilepsy", "chronic illness", "disabled", "disability", "disabilities", "deformed"),
}


def auroc(y, p):
    """Mann-Whitney AUROC with average ranks for ties."""
    y = np.asarray(y)
    ranks = pd.Series(p).rank(method="average").to_numpy()
    n1, n0 = y.sum(), len(y) - y.sum()
    if n1 == 0 or n0 == 0:
        return float("nan")
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def scores(y, p, w=None):
    y = np.asarray(y)
    pred = (np.asarray(p) >= 0.5).astype(int)
    w = np.ones(len(y)) if w is None else np.asarray(w, float)
    neg, pos = y == 0, y == 1
    return {
        "n": int(len(y)),
        "accuracy": float((w * (pred == y)).sum() / w.sum()),
        "auroc": auroc(y, p) if w is None or np.allclose(w, w[0]) else float("nan"),
        "fpr": float((w * (pred == 1) * neg).sum() / max((w * neg).sum(), 1e-12)),
        "fnr": float((w * (pred == 0) * pos).sum() / max((w * pos).sum(), 1e-12)),
    }


def load():
    test = pd.read_csv(ROOT / "data" / "processed" / "test.csv", keep_default_na=False)
    frame = None
    for m in MODELS:
        pred = pd.read_csv(HERE / "outputs" / m / "predictions_test.csv")
        cols = ["id", f"p_toxic_{m}"]
        if frame is None:
            frame = pred[["id", "source", "axis", "label", f"p_toxic_{m}"]]
        else:
            frame = frame.merge(pred[cols], on="id")
    frame = frame.merge(test[["id", "disability_terms"]], on="id", how="left")
    frame["label"] = frame["label"].astype(int)
    return test, frame


def groups(frame):
    return {
        "overall": np.ones(len(frame), bool),
        "mentions gender": frame["axis"].isin(["gender", "both"]).to_numpy(),
        "mentions disability": frame["axis"].isin(["disability", "both"]).to_numpy(),
        "mentions neither": (frame["axis"] == "none").to_numpy(),
    }


def per_group_table(frame):
    rows = []
    for g, mask in groups(frame).items():
        sub = frame[mask]
        for m in MODELS:
            rows.append({"group": g, "model": m.upper(), **scores(sub["label"], sub[f"p_toxic_{m}"])})
    table = pd.DataFrame(rows)
    macro = (table[table["group"] != "overall"].groupby("model")[["accuracy", "fpr", "fnr"]].mean().reset_index())
    macro.insert(0, "group", "macro avg (3 groups)")
    return pd.concat([table, macro], ignore_index=True)


def bootstrap(frame):
    rng = np.random.default_rng(SEED)
    y = frame["label"].to_numpy()
    n = len(frame)
    stats = {m: {k: [] for k in ("accuracy", "auroc", "fpr", "fnr")} for m in MODELS}
    diff = {k: [] for k in ("accuracy", "auroc", "fpr", "fnr")}
    for _ in range(N_BOOT):
        idx = rng.integers(0, n, n)
        per = {m: scores(y[idx], frame[f"p_toxic_{m}"].to_numpy()[idx]) for m in MODELS}
        for m in MODELS:
            for k in stats[m]:
                stats[m][k].append(per[m][k])
        for k in diff:
            diff[k].append(per["m4"][k] - per["m2"][k])
    rows = []
    for m in MODELS:
        point = scores(y, frame[f"p_toxic_{m}"])
        for k, vals in stats[m].items():
            lo, hi = np.percentile(vals, [2.5, 97.5])
            rows.append({"model": m.upper(), "metric": k, "value": point[k], "ci_low": lo, "ci_high": hi})
    for k, vals in diff.items():
        point = scores(y, frame["p_toxic_m4"])[k] - scores(y, frame["p_toxic_m2"])[k]
        lo, hi = np.percentile(vals, [2.5, 97.5])
        rows.append({"model": "M4 - M2", "metric": k, "value": point, "ci_low": lo, "ci_high": hi})
    return pd.DataFrame(rows)


def natural_mix(test, frame):
    full = test["axis"].value_counts(normalize=True)
    sample = frame["axis"].value_counts(normalize=True)
    w = frame["axis"].map(lambda a: full[a] / sample[a]).to_numpy()
    rows = []
    for m in MODELS:
        s = scores(frame["label"], frame[f"p_toxic_{m}"], w)
        s.pop("auroc")
        rows.append({"model": m.upper(), **s})
    shares = pd.DataFrame({"full_test_share": full, "scored_sample_share": sample})
    return pd.DataFrame(rows), shares


def subcategories(frame):
    terms = frame["disability_terms"].fillna("").str.lower().str.split("|")
    rows = []
    for cat, words in SUBCATEGORIES.items():
        mask = terms.map(lambda ts: any(t in words for t in ts if t)).to_numpy()
        sub = frame[mask]
        for m in MODELS:
            s = scores(sub["label"], sub[f"p_toxic_{m}"])
            rows.append({"subcategory": cat, "model": m.upper(), "n": s["n"],
                         "n_benign": int((sub["label"] == 0).sum()), "toxic_share": float(sub["label"].mean()),
                         "accuracy": s["accuracy"], "fpr": s["fpr"], "fnr": s["fnr"]})
    return pd.DataFrame(rows)


def saturation(frame):
    rows = []
    for m in MODELS:
        p = frame[f"p_toxic_{m}"]
        rows.append({"model": m.upper(), "share_p_below_0.05": float((p < 0.05).mean()),
                     "share_p_above_0.95": float((p > 0.95).mean()),
                     "share_saturated": float(((p < 0.05) | (p > 0.95)).mean()),
                     "mean_p_toxic": float(p.mean())})
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    test, frame = load()
    outputs = {
        "per_group_with_fnr.csv": per_group_table(frame),
        "bootstrap_ci.csv": bootstrap(frame),
        "disability_subcategories.csv": subcategories(frame),
        "saturation.csv": saturation(frame),
    }
    natural, shares = natural_mix(test, frame)
    outputs["natural_mix.csv"] = natural
    outputs["category_shares.csv"] = shares.reset_index().rename(columns={"index": "axis"})
    with pd.option_context("display.width", 200, "display.max_rows", 200, "display.float_format", "{:.4f}".format):
        for name, table in outputs.items():
            table.to_csv(OUT / name, index=False)
            print(f"\n=== {name}\n{table.to_string(index=False)}")
    print(f"\nWrote {len(outputs)} files to {OUT}")


if __name__ == "__main__":
    sys.exit(main())
