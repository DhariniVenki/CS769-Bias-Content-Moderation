"""Redraw the M4 training curves from training_summary.json (log_history).

Run from the repository root:  python results/figures/make_loss_curves.py
Writes, next to this script:
  loss_log_<run>.png     all steps, log y-axis (shows the first drop and the later trend in one view)
  loss_zoom_<run>.png    steps >= SKIP only, linear y-axis zoomed to the post-drop range
  loss_zoom_all_m4.png   validation and train CE loss of the three M4s on one zoomed plot
The first ~20 steps are the base model learning to answer with the label tokens at all (step-0 val loss
~10 nats); they are real, not an error, so the zoomed plots say which steps they leave out.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
TWINS = HERE.parent / "llm_twins"
RUNS = {"m4_rules": "M4-rules", "m4_llm": "M4-LLM", "m4_holdout": "M4-holdout"}
SKIP = 30   # first logged train step kept in the zoomed plots
C1, C2, C3 = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.titlecolor": INK, "axes.titleweight": "bold", "axes.titlesize": 11,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})


def series(hist, key, start=0):
    pts = [(e["step"], e[key]) for e in hist if key in e and e["step"] >= start]
    return np.array(pts).T if pts else np.empty((2, 0))


def smooth(y, k=5):
    if len(y) < k:
        return y
    pad = np.pad(y, (k // 2, k // 2), mode="edge")
    return np.convolve(pad, np.ones(k) / k, mode="valid")


def style(ax, title):
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    ax.set_title(title, loc="left")
    ax.set_xlabel("optimizer step")


LINES = [("ce", "train CE loss", C1, "-"), ("loss", "train total (CE + counterfactual terms)", C2, ":"),
         ("eval_loss", "validation loss", C3, "-")]


def plot_lines(ax, hist, start, smoothed):
    for key, label, col, ls in LINES:
        x, y = series(hist, key, start)
        if not len(x):
            continue
        if key == "eval_loss":
            ax.plot(x, y, ls, color=col, linewidth=2, marker="o", markersize=7, markeredgecolor="white",
                    markeredgewidth=1.5, label=label)
        else:
            if smoothed:
                ax.plot(x, y, ls, color=col, linewidth=1, alpha=0.35)
                y = smooth(y)
            ax.plot(x, y, ls, color=col, linewidth=2, label=label)


def per_run(run, name):
    s = json.loads((TWINS / run / "training_summary.json").read_text())
    hist = s["log_history"]
    # log scale, all steps
    fig, ax = plt.subplots(figsize=(7, 4))
    plot_lines(ax, hist, 0, smoothed=False)
    ax.set_yscale("log")
    ax.set_ylabel("loss (log scale)")
    style(ax, f"{name}: training and validation loss, all steps (log scale)")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(HERE / f"loss_log_{run}.png", dpi=200)
    plt.close(fig)
    # zoomed, after the first drop
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4))
    plot_lines(a, hist, SKIP, smoothed=True)
    a.set_ylabel("loss")
    style(a, f"{name}: loss from step {SKIP}")
    a.legend(loc="upper right", fontsize=9)
    for key, label, col, ls in [("ce", "CE (original post)", C1, "-"), ("ce_cf", "CE (counterfactual twin)", C2, "--"),
                                ("pair", "logit pairing", C3, "-")]:
        x, y = series(hist, key, SKIP)
        b.plot(x, y, ls, color=col, linewidth=1, alpha=0.35)
        b.plot(x, smooth(y), ls, color=col, linewidth=2, label=label)
    style(b, "M4 loss parts")
    b.legend(loc="upper right", fontsize=9)
    fig.text(0.01, 0.01, f"Steps 0–{SKIP - 1} left out: the base model's loss there is ~10 (it first has to learn to "
             "answer with the label words). Thin lines: raw logs every 10 steps; thick: 5-point moving average.",
             color=INK2, fontsize=8.5)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(HERE / f"loss_zoom_{run}.png", dpi=200)
    plt.close(fig)
    return hist


def combined(hists):
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for (run, name), col, ls in zip(RUNS.items(), (C1, C2, C3), ("-", "--", ":")):
        x, y = series(hists[run], "ce", SKIP)
        a.plot(x, smooth(y), ls, color=col, linewidth=2, label=name)
        x, y = series(hists[run], "eval_loss", SKIP)
        b.plot(x, y, ls, color=col, linewidth=2, marker="o", markersize=7, markeredgecolor="white",
               markeredgewidth=1.5, label=f"{name} (final {y[-1]:.3f})")
    style(a, f"Train CE loss (5-point moving average), from step {SKIP}")
    style(b, f"Validation loss, from step {SKIP}")
    a.set_ylabel("loss")
    a.legend(loc="upper right")
    b.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(HERE / "loss_zoom_all_m4.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    hists = {run: per_run(run, name) for run, name in RUNS.items()}
    combined(hists)
    print("wrote", *sorted(p.name for p in HERE.glob("loss_*.png")))
