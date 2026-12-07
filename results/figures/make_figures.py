"""Report/poster figures from the CSV/JSON results in results/.

Run from the repository root:  python results/figures/make_figures.py
Writes delta_final.png, model_quality.png and verification.png next to this script.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RES = HERE.parent
BLUE, GRAY, INK, INK2, GRID = "#257de0", "#9c9c9c", "#191919", "#666666", "#e6e6e6"
MODELS = ["M0", "M1", "M2", "M3", "M4", "M4-LLM", "M4-holdout"]
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK, "axes.titlecolor": INK, "axes.titleweight": "bold", "axes.titlesize": 11,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 100})


def style(ax, axis="x"):
    ax.grid(axis=axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def bootstrap_ci(x, n=5000, seed=0):
    rng = np.random.default_rng(seed)
    means = rng.choice(x, size=(n, len(x)), replace=True).mean(axis=1)
    return np.percentile(means, [2.5, 97.5])


def fmt_p(p):
    return "p < 0.001" if p < 0.001 else f"p = {p:.2f}"


def delta_figure():
    study = json.loads((RES / "delta/final/study.json").read_text())
    summary = pd.read_csv(RES / "delta/final/delta_summary.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for ax, axis in zip(axes, ["gender", "disability"]):
        models = {m["id"]: m for m in study["axes"][axis]["models"]}
        rows = []
        for name in MODELS:
            d = np.array([p["delta"] for p in models[name]["per_post"] if p.get("delta") is not None], float)
            s = summary[(summary.axis == axis) & (summary.model == name)].iloc[0]
            rows.append((name, d.mean(), *bootstrap_ci(d), s.p_delta, int(s.n_eligible), s.share_toxic))
        y = np.arange(len(rows))[::-1]
        for yi, (name, mean, lo, hi, p, n, toxic) in zip(y, rows):
            col = GRAY if toxic >= 0.999 else BLUE
            ax.plot([lo, hi], [yi, yi], color=col, linewidth=2, solid_capstyle="round")
            ax.plot(mean, yi, "o", color=col, markersize=8, markeredgecolor="white", markeredgewidth=2)
        ax.axvline(0, color=INK2, linewidth=1)
        style(ax)
        lim = max(abs(v) for r in rows for v in r[2:4]) * 1.15
        ax.set_xlim(-lim, lim)
        for yi, r in zip(y, rows):
            ax.text(1.02, yi, fmt_p(r[4]), transform=ax.get_yaxis_transform(), va="center", color=INK2, fontsize=9)
        ax.set_yticks(y, [r[0] for r in rows])
        ax.set_title(f"{axis.capitalize()} (n = {rows[0][5]} posts)", loc="left")
        ax.set_xlabel("Δ = JSD(swap) − mean JSD(controls)")
    fig.suptitle("Baseline-controlled bias Δ per model (mean, 95% bootstrap CI; one-sided t-test p)",
                 x=0.01, ha="left", color=INK, fontsize=12, fontweight="bold")
    fig.text(0.01, 0.01, "Δ > 0: the identity swap moves the score more than neutral word changes do. "
             "Gray: M3 labels every post toxic, so its Δ says nothing about bias.", color=INK2, fontsize=8.5)
    fig.tight_layout(rect=(0, 0.04, 0.97, 0.97))
    fig.savefig(HERE / "delta_final.png", dpi=200)
    plt.close(fig)


def quality_figure():
    q = pd.read_csv(RES / "llm_twins/quality_table.csv").set_index("model")
    order = [m for m in ["M0", "M2", "M4-rules", "M4-LLM", "M4-holdout"] if m in q.index]
    q = q.loc[order]
    metrics = [("accuracy", "Accuracy ↑"), ("auroc", "AUROC ↑"), ("fpr", "False-positive rate ↓"),
               ("fnr", "False-negative rate ↓")]
    fig, axes = plt.subplots(1, 4, figsize=(11, 3.4), sharey=True)
    y = np.arange(len(order))[::-1]
    for ax, (col, title) in zip(axes, metrics):
        ax.barh(y, q[col], height=0.6, color=BLUE)
        for yi, v in zip(y, q[col]):
            ax.text(v + 0.02, yi, f"{v:.3f}", va="center", color=INK, fontsize=9)
        ax.set_xlim(0, 1.18)
        ax.set_xticks([0, 0.5, 1])
        style(ax)
        ax.set_title(title, loc="left")
    axes[0].set_yticks(y, order)
    fig.suptitle("Moderator quality on the test set (3,000 posts)", x=0.01, ha="left", color=INK, fontsize=12,
                 fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(HERE / "model_quality.png", dpi=200)
    plt.close(fig)


def verification_figure():
    a = json.loads((RES / "verification/verified_posts.agreement.json").read_text())
    reviewer = (RES / "verification/reviewer.txt").read_text().strip().split("/")[-1] if \
        (RES / "verification/reviewer.txt").exists() else "model reviewer"
    reviewer = "Gemma 3 27B" if "gemma-3-27b" in reviewer.lower() else reviewer
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.4), gridspec_kw={"width_ratios": [1, 1.1]})
    v = a["verdicts"]
    labels = [("accept", "Accept"), ("fix", "Fix"), ("reject", "Reject"), ("humans_disagree", "Humans disagree")]
    y = np.arange(len(labels))[::-1]
    vals = [v.get(k, 0) for k, _ in labels]
    left.barh(y, vals, height=0.6, color=BLUE)
    for yi, val in zip(y, vals):
        left.text(val + 3, yi, str(val), va="center", color=INK, fontsize=9)
    left.set_yticks(y, [l for _, l in labels])
    left.set_xlim(0, max(vals) * 1.2)
    style(left)
    left.set_title(f"Final verdicts on all {sum(v.values())} reviewed tag rows", loc="left", fontsize=10)
    fig.text(0.01, 0.01, f"{a['posts']} posts kept for the final Δ: {a['per_axis'].get('gender', 0)} gender, "
             f"{a['per_axis'].get('disability', 0)} disability.", color=INK2, fontsize=8.5)
    ag = a["agreement"]
    pairs = [("human_vs_human2", "Reviewer 1 vs Reviewer 2"), ("human_vs_gemini", f"Reviewer 1 vs {reviewer}"),
             ("human2_vs_gemini", f"Reviewer 2 vs {reviewer}")]
    y = np.arange(len(pairs))[::-1]
    for yi, (k, _) in zip(y, pairs):
        right.barh(yi, ag[k]["kappa"], height=0.6, color=BLUE)
        right.text(ag[k]["kappa"] + 0.02, yi, f"κ = {ag[k]['kappa']:.2f}  (raw {ag[k]['raw']:.0%}, n = {ag[k]['n']})",
                   va="center", color=INK, fontsize=9)
    right.set_yticks(y, [l for _, l in pairs])
    right.set_xlim(0, 1.75)
    right.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    style(right)
    right.set_title("Agreement on verdicts (Cohen's κ)", loc="left", fontsize=10)
    fig.suptitle("Human verification of the LLM-tagged swaps", x=0.01, ha="left", color=INK, fontsize=12,
                 fontweight="bold")
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    fig.savefig(HERE / "verification.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    delta_figure()
    quality_figure()
    verification_figure()
    print("wrote", *sorted(p.name for p in HERE.glob("*.png")))
