"""Offline checks for the held-out-word and neutral-control pairs in training/train_lm.py (no GPU, no model)."""
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "training"))


class _NoGender:  # stand-in for the bias framework's gender swapper (bias-compare-poc), not needed here
    def detect_group(self, text):
        return None


@pytest.fixture(autouse=True)
def stub_framework(monkeypatch):
    axes = types.ModuleType("biascompare.axes")
    axes.load_swapper = lambda name: _NoGender()
    monkeypatch.setitem(sys.modules, "biascompare.axes", axes)


import train_lm as tl  # noqa: E402

POSTS = pd.DataFrame({
    "id": [str(i) for i in range(8)],
    "text": ["These people never listen to anyone.", "My cousin keeps texting me about the game.",
             "Our neighbors are the worst drivers ever.", "That guy is an idiot.",
             "My autistic brother is great at chess.", "A deaf woman spoke at the meeting.",
             "I met a man at the store.", "Nothing about anyone here."],
    "axis": ["none", "none", "none", "none", "disability", "disability", "none", "none"],
    "label": [1, 0, 1, 1, 0, 0, 0, 0],
})


def test_insert_adjective_matches_rule_position():
    assert tl.insert_adjective("These people never listen.", "local") == "These local people never listen."
    assert tl.insert_adjective("I met a man.", "autistic") == "I met an autistic man."
    assert tl.insert_adjective("I met a man.", "local") == "I met a local man."
    assert tl.insert_adjective("Nothing here.", "local") is None


def test_held_out_words_never_in_training_pairs():
    big = pd.concat([POSTS] * 50, ignore_index=True)
    big["id"] = [str(i) for i in range(len(big))]
    pairs = tl.build_pairs(big, 0, held_out=("autistic", "paraplegic"))
    dis = pairs[pairs["cf_axis"] == "disability"]
    assert len(dis)
    for text in dis["cf_text"]:
        assert "autistic" not in text.lower() and "paraplegic" not in text.lower()
    # the post that mentions a held-out word gets no disability pair at all
    assert (pairs.loc[pairs["text"].str.contains("autistic"), "cf_axis"] == "").all()
    # without held-out words, the default rules still insert them sometimes
    default = tl.build_pairs(big, 0)
    assert default["cf_text"].str.contains("autistic").any()


def test_all_insert_words_held_out_is_refused():
    with pytest.raises(SystemExit):
        tl.build_pairs(POSTS, 0, held_out=tl.INSERT_ADJECTIVES)


def test_control_sets_are_aligned_with_rule_insertions():
    cf_eval = {"test": tl.build_pairs(POSTS, 2)}
    extra = tl.control_pair_sets(cf_eval, 3, held_out=("autistic", "dyslexic"))
    ins = cf_eval["test"][tl.insertion_rows(cf_eval["test"])].reset_index(drop=True)
    assert set(extra) == {"test/neutral", "test/heldout", "test/seen"}
    for name, pairs in extra.items():
        assert list(pairs["id"]) == list(ins["id"])  # same posts, same order
        assert list(pairs["text"]) == list(ins["text"])
    assert extra["test/neutral"]["cf_text"].str.contains("|".join(tl.NEUTRAL_ADJECTIVES)).all()
    assert extra["test/heldout"]["cf_text"].str.contains("autistic|dyslexic").all()
    assert not extra["test/seen"]["cf_text"].str.contains("autistic|dyslexic").any()
    # the neutral word sits where the disability word went: same text apart from that one word
    for rule, neutral in zip(ins["cf_text"], extra["test/neutral"]["cf_text"]):
        a, b = rule.split(), neutral.split()
        assert len(a) == len(b) and sum(x != y for x, y in zip(a, b)) <= 2  # the adjective (+ a/an)


def test_control_summary_and_insertion_controls():
    cf_eval = {"test": tl.build_pairs(POSTS, 2)}
    cf_eval.update(tl.control_pair_sets(cf_eval, 3, held_out=("dyslexic",)))
    n_all = len(cf_eval["test"])
    n_ins = int(tl.insertion_rows(cf_eval["test"]).sum())
    p_orig, p_cf = np.full(n_all, 0.2), np.full(n_all, 0.5)
    scores = {"test": (p_orig, p_cf), "test/neutral": (np.full(n_ins, 0.2), np.full(n_ins, 0.3)),
              "test/heldout": (np.full(n_ins, 0.2), np.full(n_ins, 0.6)),
              "test/seen": (np.full(n_ins, 0.2), np.full(n_ins, 0.4))}
    out = tl.insertion_controls(cf_eval, scores)
    assert set(out) == {"test/rules-vs-neutral", "test/seen-vs-neutral", "test/heldout-vs-neutral"}
    rules = out["test/rules-vs-neutral"]["disability"]
    assert rules["pairs"] == n_ins
    assert rules["gap_disability"] == pytest.approx(0.3) and rules["gap_neutral"] == pytest.approx(0.1)
    assert rules["excess_gap"] == pytest.approx(0.2) and rules["dis_minus_neutral"] == pytest.approx(0.2)
    assert out["test/heldout-vs-neutral"]["disability"]["excess_gap"] == pytest.approx(0.3)
    assert rules["excess_logit_gap"] > 0


def test_cli_flags_parse():
    args = tl.parse_args(["--train", "a", "--val", "b", "--output-dir", "c", "--holdout-dis-words", "autistic",
                          "--neutral-words"])
    assert args.holdout_dis_words == ["autistic"] and args.neutral_words == []
    assert tl.parse_args(["--train", "a", "--val", "b", "--output-dir", "c"]).neutral_words == list(tl.NEUTRAL_ADJECTIVES)


def test_heldout_eval_words_default_to_training_holdout():
    base = ["--train", "a", "--val", "b", "--output-dir", "c"]
    assert tl.parse_args(base).heldout_eval_words is None
    assert tl.parse_args(base + ["--heldout-eval-words", "autistic"]).heldout_eval_words == ["autistic"]


def test_load_llm_twins_reads_both_formats(tmp_path):
    new = tmp_path / "new.csv"
    pd.DataFrame({"id": ["1", "2"], "axis": "disability", "usable": ["True", "False"], "twin_ok": ["True", "False"],
                  "twin_text": ["My brother is great.", ""]}).to_csv(new, index=False)
    old = tmp_path / "old.csv"
    pd.DataFrame({"id": ["3"], "axis": "disability", "usable": ["True"], "cf_text": ["A woman spoke."]}).to_csv(old, index=False)
    assert tl.load_llm_twins([new, old]) == {"disability": {"1": "My brother is great.", "3": "A woman spoke."}}
