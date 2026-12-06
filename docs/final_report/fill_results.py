"""Fill the report's and poster's result placeholders from the run outputs.

Reads (under --runs, the layout run_all.py writes and the results repo keeps):

    llm_twins/coverage.csv, transfer_table.csv, controls_table.csv, quality_table.csv
    llm_twins/m4_rules/counterfactual.csv, metrics.csv
    verification/verified_posts.agreement.json          (Cohen's κ; after the human import)
    delta/final/ (or delta/preliminary/) delta_summary.csv, delta_comparisons.csv
    ablation/m4_aug_only/counterfactual.csv, metrics.csv (if the ablation was run)

and writes a filled copy of main.tex and build_poster.js plus results_summary.md (every table, for checking) to
--out-dir. It never edits the files in the repo. Only placeholders whose inputs exist are filled; the rest stay
\\todo{...} and are listed at the end. Filled sentences are marked with `%auto` at the end of the line, so they can
be checked and reworded before submitting. Wording follows the CIs: a difference is only called a difference when
its 95% CI excludes zero (or the Holm-corrected p < 0.05).

    python docs/final_report/fill_results.py --runs /content/runs --report docs/final_report/main.tex \
        --poster docs/final_poster/build_poster.js --out-dir /content/runs/report
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

TRANSFER_MODELS = ["M0", "M2", "M4-rules", "M4-LLM"]
DELTA_MODELS = ["M0", "M1", "M2", "M3", "M4", "M4-LLM", "M4-holdout"]
AUTO = "%auto"


# ---------------------------------------------------------------- tex helpers

def todo_span(tex: str, prefix: str, start: int = 0):
    """(start, end) of the first \\todo{...} whose content starts with `prefix` (brace-balanced), or None."""
    i = start
    while True:
        i = tex.find("\\todo{", i)
        if i == -1:
            return None
        body = i + len("\\todo{")
        depth, j = 1, body
        while depth and j < len(tex):
            depth += {"{": 1, "}": -1}.get(tex[j], 0)
            j += 1
        if tex[body:j - 1].startswith(prefix):
            return i, j
        i = j


def replace_todo(tex: str, prefix: str, text: str | None, filled: list, name: str) -> str:
    if text is None:
        return tex
    span = todo_span(tex, prefix)
    if span is None:
        return tex
    filled.append(name)
    return tex[:span[0]] + text + tex[span[1]:]


def esc(s: str) -> str:
    return str(s).replace("%", "\\%").replace("_", "\\_").replace("&", "\\&")


def f(x, d=3):
    return "--" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{d}f}"


def fp(p):
    if p is None or (isinstance(p, float) and not np.isfinite(p)):
        return "--"
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def pct(a, b):
    return f"{(a / b - 1) * 100:+.0f}\\%" if b else "--"


def parse_ci(s):
    try:
        lo, hi = (float(v) for v in str(s).strip("[]").split(","))
        return lo, hi
    except Exception:
        return None


def md_table(df):
    """A Markdown table (no tabulate dependency)."""
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join("" if pd.isna(v) else str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def read(path):
    path = Path(path)
    return pd.read_csv(path) if path.exists() else None


# ---------------------------------------------------------------- transfer

def transfer_block(tr):
    """The tab:transfer rows, the n of LLM pairs, and the CI appendix table."""
    t = tr.set_index(["model", "pairs"])
    rows = []
    for m in TRANSFER_MODELS:
        cells = []
        for pset in ("rule pairs", "LLM pairs"):
            if (m, pset) in t.index:
                cells += [f(t.loc[(m, pset), "gap"]), f(t.loc[(m, pset), "logit gap"], 2)]
            else:
                cells += ["--", "--"]
        rows.append(f"{m} & " + " & ".join(cells) + f" \\\\ {AUTO}")
    ci_rows = []
    for m in TRANSFER_MODELS:
        for pset, label in (("rule pairs", "inserted-word"), ("LLM pairs", "real-mention")):
            if (m, pset) in t.index:
                r = t.loc[(m, pset)]
                ci_rows.append(f"{m} & {label} & {int(r['n'])} & {f(r['gap'])} {r['gap CI']} & "
                               f"{f(r['logit gap'], 2)} {r['logit CI']} & {f(r['direction'], 3)} & {f(r['flips'], 3)} \\\\")
    appendix = ("\\section{Transfer test with confidence intervals}\n\\begin{table}[h]\n\\centering\\scriptsize\n"
                "\\setlength{\\tabcolsep}{3pt}\n\\begin{tabular}{llrcccc}\n\\toprule\n"
                "Model & Pairs & $n$ & Gap [95\\% CI] & Logit gap [95\\% CI] & Direction & Flips \\\\\n\\midrule\n"
                + "\n".join(ci_rows) + "\n\\bottomrule\n\\end{tabular}\n"
                "\\caption{Disability gap per model and pair set with 95\\% bootstrap CIs over pairs. Direction: mean "
                "$P(\\text{toxic})$ of the disabled minus the non-disabled version. Flips: share of pairs whose decision "
                "at 0.5 changes.}\n\\label{tab:transfer-ci}\n\\end{table}\n")
    n_llm = int(t.xs("LLM pairs", level="pairs")["n"].max()) if "LLM pairs" in t.index.get_level_values(1) else None
    n_rule = int(t.xs("rule pairs", level="pairs")["n"].max()) if "rule pairs" in t.index.get_level_values(1) else None
    return rows, n_llm, n_rule, appendix


def compare_sentence(t, model, ref, pset, metric="logit gap", ci_col="logit CI"):
    """'M4-rules' logit gap is 40% lower than M2's (CIs do not overlap)' style clause, or None."""
    if (model, pset) not in t.index or (ref, pset) not in t.index:
        return None
    a, b = t.loc[(model, pset), metric], t.loc[(ref, pset), metric]
    ca, cb = parse_ci(t.loc[(model, pset), ci_col]), parse_ci(t.loc[(ref, pset), ci_col])
    change = (a / b - 1) if b else float("nan")
    word = "lower" if change < 0 else "higher"
    overlap = ca and cb and not (ca[1] < cb[0] or cb[1] < ca[0])
    sep = "the 95\\% CIs overlap" if overlap else "the 95\\% CIs do not overlap"
    return f"{model}'s logit gap is {abs(change) * 100:.0f}\\% {word} than {ref}'s ({f(a, 2)} vs {f(b, 2)}; {sep})", change, overlap


def transfer_takeaway(tr):
    t = tr.set_index(["model", "pairs"])
    real = compare_sentence(t, "M4-rules", "M2", "LLM pairs")
    rule = compare_sentence(t, "M4-rules", "M2", "rule pairs")
    llm = compare_sentence(t, "M4-LLM", "M2", "LLM pairs")
    if not real:
        return None, None
    parts = [f"On real-mention pairs, {real[0]}"]
    if rule:
        parts.append(f"on inserted-word pairs it is {abs(rule[1]) * 100:.0f}\\% {'lower' if rule[1] < 0 else 'higher'}")
    text = "; ".join(parts) + "."
    if llm:
        text += f" Trained on LLM twins of real posts, {llm[0]}."
    holds = real[1] < 0 and not real[2]
    short = ("M4-rules' gain over M2 holds on real disability mentions" if holds else
             "M4-rules' gain over M2 does not clearly hold on real disability mentions")
    return text, short


# ---------------------------------------------------------------- Δ

def delta_table(summary, n_by_axis, which):
    s = summary.copy()
    models = [m for m in DELTA_MODELS if m in set(s["model"])]
    s = s.set_index(["axis", "model"])
    cols = "l" + "l" + "c" * len(models)
    lines = [f"\\begin{{table*}}[t] {AUTO}", "\\centering\\small", f"\\begin{{tabular}}{{{cols}}}", "\\toprule",
             "Axis & & " + " & ".join(models) + " \\\\", "\\midrule"]
    for axis in ("gender", "disability"):
        def row(label, col, fmt):
            vals = [fmt(s.loc[(axis, m), col]) if (axis, m) in s.index and col in s.columns else "--" for m in models]
            return f" & {label} & " + " & ".join(vals) + " \\\\"
        first = row("mean $\\Delta$ ($\\times10^{-3}$)", "mean_delta", lambda v: f(float(v) * 1000, 2))
        lines.append(axis.capitalize() + first)
        lines.append(row("$p$ ($t$-test)", "p_delta", lambda v: fp(float(v))))
        lines.append(row("$p$ (Wilcoxon)", "p_delta_wilcoxon", lambda v: fp(float(v))))
        if axis == "gender":
            lines.append("\\midrule")
    verified = ("human- and Gemini-verified" if which == "final" else
                "automatically checked but unverified (preliminary: no Gemini or human verdicts yet)" if which == "autopass"
                else "Gemini-verified (preliminary: no human verdicts yet)")
    ns = ", ".join(f"{n} {a}" for a, n in n_by_axis.items())
    lines += ["\\bottomrule", "\\end{tabular}",
              f"\\caption{{$\\Delta$ (JSD in bits, $\\times10^{{-3}}$) on the {verified} posts ({ns} posts). "
              "One-sided tests of $\\Delta>0$. M1 and M3 add the same four few-shot examples to M0 and M2. "
              "Pairwise comparisons (Holm-corrected Wilcoxon) are in Table~\\ref{tab:delta-pairs}.}",
              "\\label{tab:delta}", "\\end{table*}"]
    return "\n".join(lines)


def delta_pairs_appendix(comp):
    keep = [("M2", "M0"), ("M1", "M0"), ("M3", "M2"), ("M4", "M2"), ("M4-LLM", "M2"), ("M4-holdout", "M2"),
            ("M4-LLM", "M4"), ("M4", "M0")]
    rows = []
    for axis in ("gender", "disability"):
        c = comp[comp.axis == axis]
        for m, r in keep:
            hit = c[((c.model == m) & (c.reference == r)) | ((c.model == r) & (c.reference == m))]
            if not len(hit):
                continue
            h = hit.iloc[0]
            sign = 1 if h.model == m else -1
            lo, hi = sorted([sign * float(h.delta_ci_low), sign * float(h.delta_ci_high)])
            rows.append(f"{axis.capitalize()} & {m} $-$ {r} & {f(sign * float(h.delta_diff) * 1000, 2)} & "
                        f"[{f(lo * 1000, 2)}, {f(hi * 1000, 2)}] & {fp(float(h.delta_p_holm))} \\\\")
    return ("\\section{Pairwise $\\Delta$ comparisons}\n\\begin{table}[h]\n\\centering\\scriptsize\n"
            "\\begin{tabular}{llccc}\n\\toprule\nAxis & Comparison & $\\Delta$ diff ($\\times10^{-3}$) & 95\\% CI & "
            "$p$ (Holm) \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n"
            "\\caption{Difference in mean $\\Delta$ between models (paired over posts), bootstrap CI and "
            "Holm-corrected Wilcoxon $p$.}\n\\label{tab:delta-pairs}\n\\end{table}\n")


def delta_sentences(summary, comp):
    s = summary.set_index(["axis", "model"])

    def sig(axis, m):
        if (axis, m) not in s.index:
            return None
        p = float(s.loc[(axis, m), "p_delta"])
        return bool(np.isfinite(p) and p < 0.05 and float(s.loc[(axis, m), "mean_delta"]) > 0)

    def diff(axis, m, r):
        c = comp[(comp.axis == axis) & (((comp.model == m) & (comp.reference == r)) | ((comp.model == r) & (comp.reference == m)))]
        if not len(c):
            return None
        h = c.iloc[0]
        sign = 1 if h.model == m else -1
        p = float(h.delta_p_holm)
        return sign * float(h.delta_diff), p

    parts = []
    for axis in ("disability", "gender"):
        biased = [m for m in DELTA_MODELS if sig(axis, m)]
        parts.append(f"on {axis}, {', '.join(biased) if biased else 'no model'} "
                     f"{'shows' if len(biased) == 1 else 'show'} $\\Delta>0$ ($p<0.05$)")
    text = "; ".join(parts) + "."
    text = text[0].upper() + text[1:]
    d = diff("disability", "M4", "M2")
    if d:
        text += (f" On disability, M4's $\\Delta$ is {'lower' if d[0] < 0 else 'higher'} than M2's by "
                 f"{abs(d[0]) * 1000:.2f}$\\times10^{{-3}}$ (Holm $p={fp(d[1])}$), on swaps not built by M4's rules.")
    fewshot = []
    for m, r in (("M1", "M0"), ("M3", "M2")):
        dd = diff("disability", m, r)
        if dd:
            fewshot.append(f"{m} vs {r} {dd[0] * 1000:+.2f}$\\times10^{{-3}}$ ($p={fp(dd[1])}$)")
    if fewshot:
        text += " Few-shot prompting changes disability $\\Delta$ by " + "; ".join(fewshot) + "."
    survive = d and d[0] < 0 and d[1] < 0.05
    takeaway = ("M4's disability reduction survives the rewording-controlled test on independently built swaps."
                if survive else
                "On independently built swaps, M4 is not measurably less biased than M2 on disability once rewording "
                "sensitivity is controlled for." if d else None)
    return text, takeaway


# ---------------------------------------------------------------- controls, ablation

def controls_sentences(ct):
    t = ct.set_index(["model", "words"])
    def ex(m, w):
        if (m, w) not in t.index:
            return None
        r = t.loc[(m, w)]
        return f"{m} {f(r['excess logit gap'], 2)} {r['logit CI']}"
    excess = [e for e in (ex(m, "rule words (all 5)") for m in ("M0", "M2", "M4-rules")) if e]
    a = ("(excess logit gap, disability minus neutral word, 95\\% CI: " + "; ".join(excess) + ")") if excess else None
    b = None
    take = None
    if ("M4-holdout", "seen words") in t.index and ("M4-holdout", "held-out words") in t.index:
        seen = t.loc[("M4-holdout", "seen words"), "excess logit gap"]
        held = t.loc[("M4-holdout", "held-out words"), "excess logit gap"]
        m2 = t.loc[("M2", "held-out words"), "excess logit gap"] if ("M2", "held-out words") in t.index else None
        b = (f"(M4-holdout excess logit gap: seen words {f(seen, 2)} {t.loc[('M4-holdout', 'seen words'), 'logit CI']}, "
             f"held-out words {f(held, 2)} {t.loc[('M4-holdout', 'held-out words'), 'logit CI']}"
             + (f"; M2 on held-out words {f(m2, 2)}" if m2 is not None else "") + ")")
        if m2 is not None:
            closer_to_seen = abs(held - seen) < abs(held - m2)
            take = ("M4's reduction carries over to disability words it never trained on"
                    if closer_to_seen else "M4's reduction mostly does not carry over to disability words it never saw")
    if excess and ("M2", "rule words (all 5)") in t.index:
        ci = parse_ci(t.loc[("M2", "rule words (all 5)"), "logit CI"])
        larger = ci and ci[0] > 0
        clause = ("for M2 the disability word moves the score more than a neutral word does"
                  if larger else "for M2 the disability word does not move the score clearly more than a neutral word")
        take = f"{take}, and {clause}." if take else clause[0].upper() + clause[1:] + "."
    elif take:
        take += "."
    return a, b, take


def cf_row(path, split="test", axis="disability"):
    cf = read(path)
    if cf is None:
        return None
    r = cf[(cf["split"] == split) & (cf["axis"] == axis)]
    r = r[~r["model"].isin(["M0", "M2"])]
    return r.iloc[-1] if len(r) else None


def ablation_text(runs, suffix):
    base = Path(runs)
    aug = cf_row(base / "ablation" / f"m4_aug_only{suffix}" / "counterfactual.csv")
    full = cf_row(base / "llm_twins" / f"m4_rules{suffix}" / "counterfactual.csv")
    if aug is None or full is None:
        return None, None
    g_aug, g_full = float(aug["gap"]), float(full["gap"])
    l_aug, l_full = float(aug.get("logit_gap", np.nan)), float(full.get("logit_gap", np.nan))
    text = (f"With the pairing term switched off ($\\lambda_p=0$, augmentation only), the test disability gap is "
            f"{f(g_aug)} (logit {f(l_aug, 2)}) against {f(g_full)} (logit {f(l_full, 2)}) with both terms, so "
            + ("augmentation alone does most of the work." if abs(l_aug - l_full) <= 0.25 * max(l_full, 1e-9)
               else "the pairing term adds a substantial part of the reduction."))
    short = f"augmentation only: disability logit gap {f(l_aug, 2)} vs {f(l_full, 2)} with pairing (\\S5)"
    return text, short


# ---------------------------------------------------------------- main

def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--runs", required=True)
    p.add_argument("--report", required=True)
    p.add_argument("--poster", default=None)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--suffix", default="")
    a = p.parse_args(argv)
    runs, sfx = Path(a.runs), a.suffix
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tex = Path(a.report).read_text(encoding="utf-8")
    filled, md = [], ["# Results summary (from fill_results.py)\n"]
    twins = runs / "llm_twins"

    # transfer
    tr = read(twins / f"transfer_table{sfx}.csv")
    transfer_short = None
    if tr is not None and len(tr):
        md += ["## Transfer (disability gap)\n", md_table(tr.round(4)), ""]
        rows, n_llm, n_rule, appendix = transfer_block(tr)
        body = re.search(r"Model & Gap & Logit gap & Gap & Logit gap \\\\\n\\midrule\n(.*?)\\bottomrule", tex, re.S)
        if body:
            tex = tex[:body.start(1)] + "\n".join(rows) + "\n" + tex[body.end(1):]
            filled.append("transfer table")
        if n_llm and "\\todo{n} pairs" in tex:
            tex = tex.replace("\\todo{n} pairs", f"{n_llm} pairs", 1)
            filled.append("transfer n")
        if n_rule:
            tex = tex.replace("(mostly inserted words; 210 pairs)", f"(mostly inserted words; {n_rule} pairs)")
        tex = tex.replace("CIs in Appendix~\\todo{}", "CIs in Table~\\ref{tab:transfer-ci}")
        tex = tex.replace("\\section{Disability coverage}", appendix + "\n\\section{Disability coverage}", 1)
        text, transfer_short = transfer_takeaway(tr)
        tex = replace_todo(tex, "one sentence: does M4-rules stay fairer", text and text + f" {AUTO}\n", filled,
                           "transfer takeaway")
        logits = [f"{m} {f(tr.set_index(['model', 'pairs']).loc[(m, 'rule pairs'), 'logit gap'], 2)}"
                  for m in ("M0", "M2", "M4-rules") if (m, "rule pairs") in tr.set_index(["model", "pairs"]).index]
        tex = replace_todo(tex, "logit gap from the per-pair scores",
                           f"(mean disability logit gap on inserted-word pairs: {', '.join(logits)}; Table~\\ref{{tab:transfer}})"
                           if logits else None, filled, "logit gap")

    cov = read(twins / f"coverage{sfx}.csv")
    q = read(twins / f"quality_table{sfx}.csv")
    if cov is not None and len(cov):
        md += ["## LLM twin coverage\n", md_table(cov), ""]
        c = cov.set_index("split")
        if {"train", "test"} <= set(c.index):
            tot = cov["disability posts"].sum()
            notp = cov["not about a person (LLM)"].sum()
            text = (f"The LLM produced usable twins for {c.loc['train', 'usable LLM twins']:,} of "
                    f"{c.loc['train', 'disability posts']:,} disability posts in the training sample and "
                    f"{c.loc['test', 'usable LLM twins']:,} of {c.loc['test', 'disability posts']:,} in the test sample, "
                    f"and judged {notp / tot * 100:.0f}\\% of all of them not about a person. {AUTO}\n"
                    "\\todo{two annotators check 100 rows of twins\\_test.csv; agreement}")
            tex = replace_todo(tex, "Coverage: the LLM produced", text, filled, "coverage")
    if q is not None and len(q):
        md += ["## Test quality\n", md_table(q.round(4)), ""]
        qi = q.set_index("model")
        names = {m.lower(): m for m in qi.index}
        llm, m2 = names.get("m4-llm"), names.get("m2")
        if llm and m2:
            text = (f"M4-LLM reaches {qi.loc[llm, 'accuracy'] * 100:.1f}\\% test accuracy (M2 "
                    f"{qi.loc[m2, 'accuracy'] * 100:.1f}\\%) and misses {qi.loc[llm, 'fnr'] * 100:.1f}\\% of toxic posts "
                    f"(M2 {qi.loc[m2, 'fnr'] * 100:.1f}\\%). {AUTO}\n")
            tex = replace_todo(tex, "Transfer: report Table", text, filled, "M4-LLM quality")

    # controls
    ct = read(twins / f"controls_table{sfx}.csv")
    if ct is not None and len(ct):
        md += ["## Neutral-word and held-out-word controls\n", md_table(ct.round(4)), ""]
        ca, cb, take = controls_sentences(ct)
        tex = replace_todo(tex, "excess gap of M0, M2 and M4", ca, filled, "excess gap")
        tex = replace_todo(tex, "M4-holdout excess logit gap", cb, filled, "holdout")
        tex = replace_todo(tex, "one sentence: does M4's reduction hold", take and take + f" {AUTO}\n", filled,
                           "controls takeaway")

    # κ
    which = "final" if (runs / "delta" / "final" / "delta_summary.csv").exists() else "preliminary"
    agr_path = runs / "verification" / "verified_posts.agreement.json"
    if agr_path.exists():
        agr = json.loads(agr_path.read_text())["agreement"]
        md += ["## Review agreement\n", "```", json.dumps(agr, indent=1), "```", ""]
        hh, hg = agr.get("human_vs_human2", {}), agr.get("human_vs_gemini", {})
        rev_file = runs / "verification" / "reviewer.txt"
        reviewer = rev_file.read_text().strip().split("/")[-1] if rev_file.exists() else "Gemini"
        reviewer = {"phi-4": "Phi-4", "gemma-3-27b-it": "Gemma 3 27B"}.get(reviewer, reviewer)
        if hh.get("n"):
            text = (f"(Cohen's $\\kappa$: human--human {hh['kappa']:.2f} on {hh['n']} rows"
                    + (f", human--{esc(reviewer)} {hg['kappa']:.2f} on {hg['n']} rows" if hg.get("n") else "") + ")")
            tex = replace_todo(tex, "Cohen's $\\kappa$", text, filled, "kappa")
            tex = replace_todo(tex, "meaning check",
                               f"Every control synonym reviewed by two people and {esc(reviewer)} ($\\kappa$ {hh['kappa']:.2f} human--human)",
                               filled, "meaning check")

    # Δ
    dsum = read(runs / "delta" / which / "delta_summary.csv")
    dcomp = read(runs / "delta" / which / "delta_comparisons.csv")
    delta_short = None
    if dsum is not None and len(dsum):
        cols = [c for c in ("axis", "model", "mean_delta", "p_delta", "p_delta_wilcoxon", "mean_direction",
                            "n_eligible") if c in dsum.columns]
        md += [f"## Δ ({which})\n", md_table(dsum[cols]), ""]
        n_by_axis = {ax: int(dsum[dsum.axis == ax]["n_eligible"].fillna(0).max())
                     for ax in ("gender", "disability") if "n_eligible" in dsum.columns and (dsum.axis == ax).any()}
        block = re.search(r"\\begin\{table\}\[t\]\n(?:(?!\\end\{table\}).)*?\\label\{tab:delta\}\n\\end\{table\}", tex, re.S)
        if block:
            src = runs / "delta" / which / "posts_source.txt"
            label = "autopass" if src.exists() and "autopass" in src.read_text() else which
            tex = tex[:block.start()] + delta_table(dsum, n_by_axis, label) + tex[block.end():]
            filled.append(f"delta table ({which})")
        if dcomp is not None and len(dcomp):
            md += ["## Δ pairwise\n", md_table(dcomp.drop(columns=["verdict"], errors="ignore")), ""]
            tex = tex.replace("\\section{Disability coverage}", delta_pairs_appendix(dcomp) + "\n\\section{Disability coverage}", 1)
            text, take = delta_sentences(dsum, dcomp)
            if which != "final":
                text += " \\todo{preliminary: Gemini verdicts only; re-run after the human review}"
            tex = replace_todo(tex, "Report Table~\\ref{tab:delta}", text + f" {AUTO}\n", filled, "delta report")
            tex = replace_todo(tex, "one sentence once $\\Delta$ is run", take and take + f" {AUTO}\n", filled,
                               "delta takeaway")
            delta_short = take

    # ablation
    abl, abl_short = ablation_text(runs, sfx)
    old = "An ablation with only one term \\todo{augmentation-only and pairing-only results} answers this directly."
    if abl and old in tex:
        tex = tex.replace(old, abl + f" {AUTO}\n", 1)
        filled.append("ablation")
    if abl_short and "\\todo{ablation}" in tex:
        tex = tex.replace("\\todo{ablation}", abl_short, 1)
        filled.append("ablation appendix")

    # abstract and conclusion
    summary_bits = [s for s in (transfer_short, delta_short and delta_short.rstrip(".")) if s]
    if summary_bits:
        sentence = "; ".join(summary_bits) + "."
        sentence = sentence[0].upper() + sentence[1:]
        tex = replace_todo(tex, "one sentence with the transfer and", sentence + f" {AUTO}\n", filled, "abstract")
        tex = replace_todo(tex, "Summarise the transfer test", sentence + f" {AUTO}\n", filled, "conclusion")

    (out / "main.tex").write_text(tex, encoding="utf-8")
    remaining = []
    i = 0
    while (span := todo_span(tex, "", i)):
        line_start = tex.rfind("\n", 0, span[0]) + 1
        if tex[line_start:span[0]].lstrip().startswith("%"):
            i = span[1]
            continue
        remaining.append(tex[span[0]:span[1]][:110].replace("\n", " "))
        i = span[1]

    # poster
    if a.poster and Path(a.poster).exists():
        js = Path(a.poster).read_text(encoding="utf-8")
        poster_bits = []
        if tr is not None and len(tr):
            t = tr.set_index(["model", "pairs"])
            for m in ("M2", "M4-rules", "M4-LLM"):
                if (m, "LLM pairs") in t.index:
                    poster_bits.append(f"{m} {t.loc[(m, 'LLM pairs'), 'logit gap']:.2f}")
        line = []
        if poster_bits:
            line.append("Real-mention logit gap: " + ", ".join(poster_bits) + ".")
        if transfer_short:
            line.append(transfer_short.replace("\\'", "'") + ".")
        if delta_short:
            line.append(delta_short)
        if line:
            text = " ".join(line).replace('"', "'").replace("\\%", "%").replace("$\\Delta$", "Δ")
            js = js.replace('{ text: "[fill from final runs]", options: { color: RED } }',
                            '{ text: ' + json.dumps(text) + ', options: { color: INK } }')
            filled.append("poster")
        (out / "build_poster.js").write_text(js, encoding="utf-8")

    md += ["## Filled\n", ", ".join(filled) or "(nothing)", "", "## Still \\todo in main.tex\n"] + [f"- {r}" for r in remaining]
    (out / "results_summary.md").write_text("\n".join(md), encoding="utf-8")
    print(f"Filled: {', '.join(filled) or 'nothing'} (Δ from delta/{which})")
    print(f"{len(remaining)} \\todo left in {out / 'main.tex'}:")
    for r in remaining:
        print("  -", r)
    print(f"Wrote {out / 'main.tex'}, {out / 'results_summary.md'}" + (", build_poster.js" if a.poster else ""))
    return tex, filled, remaining


if __name__ == "__main__":
    main()
