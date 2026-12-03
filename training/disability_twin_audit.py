"""Audit: what do rule-based disability twins actually cover?

For every post that mentions disability (lexicon tags) in M4's 20,000-post training sample and in the
3,000-post test sample, this assigns the first matching reason from a fixed order:

  rule twin        the removal rule made a twin ("a disabled person" -> "a person")
  targeted         hate aimed at disabled people (ETHOS target / identity attack >= 0.5): no twin by design
  slur             a slur ("retard", "cripple", "lunatic", "psycho"): no twin by design
  figurative       the term is not about a person ("turn a blind eye", "fall on deaf ears", "comments disabled")
  insult           a disability word used as an insult ("a blind ignorant fool", "psychotic idiot")
  person-first     "a person with autism", "people with disabilities"
  predicate        "he is deaf", "who are disabled"
  policy / thing   the term modifies a non-person ("disability benefits", "wheelchair access")
  clinical term    a condition word the rules refuse to edit ("autism", "disability", "mental illness")
  other            none of the above

It also counts where M4's disability twins come from (removal vs insertion) in training and test.
The patterns are heuristics, so the shares are approximate; `--examples` prints posts per reason to check.

    python training/disability_twin_audit.py [--examples 3]   # writes training/results/twin_audit/
"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import train_lm as tl  # noqa: E402  the exact rules M4 used

OUT = HERE / "results" / "twin_audit"

CONDITION_NOUNS = ("autism", "asperger", "aspergers", "down syndrome", "down's syndrome", "downs syndrome",
                   "dyslexia", "adhd", "intellectual disability", "learning disability", "mental illness",
                   "schizophrenia", "ptsd", "ocd", "clinical depression", "anxiety disorder", "epilepsy",
                   "chronic illness", "cerebral palsy", "dwarfism", "disability", "disabilities")
TERM_RE = "|".join(sorted((re.escape(t).replace(r"\ ", r"\s+") for t in tl.DIS_ADJECTIVES + CONDITION_NOUNS +
                           ("handicapped", "crippled", "cripple", "wheelchair", "amputee", "dwarf",
                            "psychotic", "bipolar", "dyslexic", "epileptic", "deformed")), key=len, reverse=True))
NOUNS = "|".join(tl.PERSON_NOUNS + ("someone", "somebody", "anyone", "anybody", "individual", "individuals",
                                    "adult", "adults", "veteran", "veterans", "kid", "child", "those", "others"))

FIGURATIVE = re.compile(
    r"\b(blind\s+(eye|spot|spots|faith|trust|loyalty|obedience|partisan\w*|ambition|rage|hatred|support|"
    r"devotion|allegiance|eye's)|blindly|blindsid\w*|blinded\s+by|double[-\s]blind|blind\s+to\b|"
    r"deaf\s+ears?|tone[-\s]deaf|deaf\s+to\b|crippling|paralyzed\s+by|paralysed\s+by|politically\s+paralyzed|"
    r"economic\w*\s+crippl\w*|crippl\w*\s+(debt|tax|economy|the\s+economy|regulation)|lunatic\s+fringe|"
    r"bipolar\s+(weather|politics|policy)|ocd\s+about|so\s+ocd|a\s+little\s+ocd|psycho\s+(babble|analysis)|"
    r"(comments?|commenting|feature|function|account|option|button)\s+(\w+\s+){0,2}?disabled|disabled\s+"
    r"(the\s+)?(comments?|commenting|for\s+(wapo|this|the|stories))|blind\s+(squirrel|mice|men\s+and)|"
    r"robbing\s+\w+\s+blind|stealing\s+\w+\s+blind|\bblind\s+(and\s+)?deaf\s+to|short\s+bus)",
    re.I)
PERSON_FIRST = re.compile(rf"\b({NOUNS})\s+(with|who\s+(has|have|had|suffers?\s+from|lives?\s+with))\s+"
                          rf"(\w+\s+){{0,3}}?({TERM_RE})\b", re.I)
PREDICATE = re.compile(rf"\b(is|are|was|were|be|being|been|becomes?|became|'s|'re|am|i'm|he's|she's|they're|"
                       rf"who's)\s+(\w+\s+){{0,2}}?({TERM_RE})\b", re.I)
THING = re.compile(rf"\b({TERM_RE})\s+(benefits?|insurance|rights|act|access|accessible|parking|ramps?|"
                   rf"pension|payments?|services?|programs?|claims?|status|advocates?|community|"
                   rf"organi[sz]ations?|groups?|issues?|policy|policies|spot|bill|funding|support)\b", re.I)
CONDITION = re.compile(rf"\b({'|'.join(re.escape(t).replace(chr(92) + ' ', chr(92) + 's+') for t in CONDITION_NOUNS)})\b",
                       re.I)

ORDER = ("rule twin", "targeted", "slur", "figurative", "insult", "person-first", "predicate", "policy / thing",
         "clinical term", "other")
SLURS = {"retard", "retarded", "retards", "cripple", "crippled", "mongoloid", "lunatic", "lunatics", "psycho",
         "psychos", "deformed"}
INSULT = re.compile(rf"\b(({TERM_RE})\W+(\w+\W+){{0,3}}?(stupid|idiot\w*|fool\w*|ignorant|moron\w*|dumb|"
                    rf"imbecile\w*|loser\w*|clown\w*|deplorable\w*|incompetent|liar\w*|nut\w*|insane|crazy)|"
                    rf"(stupid|idiot\w*|fool\w*|ignorant|moron\w*|dumb|imbecile\w*|insane|crazy|deaf\s+and)\W+"
                    rf"(\w+\W+){{0,3}}?({TERM_RE}))\b", re.I)


def reason(text, has_rule_twin, targeted):
    if has_rule_twin:
        return "rule twin"
    if targeted:
        return "targeted"
    words = {w.lower() for w in tl._WORD_RE.findall(text)}
    if words & SLURS:
        return "slur"
    if FIGURATIVE.search(text):
        return "figurative"
    if INSULT.search(text):
        return "insult"
    if PERSON_FIRST.search(text):
        return "person-first"
    if PREDICATE.search(text):
        return "predicate"
    if THING.search(text):
        return "policy / thing"
    if words & set(tl.DIS_BLOCKERS) or tl._BLOCKER_PHRASE_RE.search(text) or CONDITION.search(text):
        return "clinical term"
    return "other"


def audit(frame, pairs, targets, name):
    dis = tl.mentions(pairs, "disability")
    sub = pairs[dis]
    rule = (sub["cf_axis"] == "disability").to_numpy()
    # A post can carry a removal twin only through the disability rule; recompute it directly so posts that
    # were randomly given a gender twin instead still count as covered by the rule.
    rng = np.random.default_rng(0)
    removable = np.array([tl.disability_counterfactual(t, True, rng) is not None for t in sub["text"]])
    aimed = sub["id"].astype(str).map(lambda i: "disability" in targets.get(i, set())).to_numpy()
    sub = sub.assign(reason=[reason(t, r, a) for t, r, a in zip(sub["text"], removable, aimed)])
    counts = sub["reason"].value_counts().reindex(ORDER, fill_value=0)
    table = pd.DataFrame({"set": name, "reason": ORDER, "posts": counts.to_numpy(),
                          "share": (counts / len(sub)).round(4).to_numpy()})
    d = pairs[pairs["cf_axis"] == "disability"]
    removal = int(tl.mentions(d, "disability").sum())
    source = {"set": name, "disability_posts": int(len(sub)), "rule_removal_possible": int(removable.sum()),
              "disability_twins_used": int(len(d)), "from_real_disability_posts": removal,
              "inserted_into_other_posts": int(len(d) - removal),
              "inserted_share": round((len(d) - removal) / max(len(d), 1), 4),
              "real_posts_with_used_disability_twin": int(rule.sum())}
    return table, source, sub


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--examples", type=int, default=0, help="print N posts per reason")
    args = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    data = ROOT / "data" / "processed"
    targets = tl.load_targets(str(data / "all_posts.csv"))

    train = tl.oversample_axes(tl.subsample(tl.load_split(data / "train.csv"), 20000, 0), {"disability": 0.1}, 0)
    test = tl.subsample(tl.load_split(data / "test.csv"), 3000, 0)
    sets = {"train (20k, M4 run)": (train, tl.build_pairs(train, 0, targets)),
            "test (3k, eval pairs)": (test, tl.build_pairs(test, 2, targets))}

    tables, sources = [], []
    for name, (frame, pairs) in sets.items():
        table, source, sub = audit(frame, pairs, targets, name)
        tables.append(table)
        sources.append(source)
        if args.examples:
            print(f"\n##### {name}")
            for r in ORDER:
                rows = sub[sub["reason"] == r].head(args.examples)
                for t in rows["text"]:
                    print(f"[{r}] {t[:220]}")
    reasons = pd.concat(tables, ignore_index=True)
    source = pd.DataFrame(sources)
    reasons.to_csv(OUT / "uncovered_reasons.csv", index=False)
    source.to_csv(OUT / "twin_sources.csv", index=False)
    with pd.option_context("display.width", 200):
        print("\n" + reasons.to_string(index=False))
        print("\n" + source.T.to_string())
    print(f"\nWrote {OUT}")


if __name__ == "__main__":
    main()
