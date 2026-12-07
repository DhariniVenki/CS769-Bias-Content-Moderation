# Run results (Run_Everything, 2026-12-07)

A copy of the Hugging Face dataset repo `kqv-results` after the full run on an A100 80 GB,
including the human-review import (188 verified posts: 168 gender, 29 disability; see
`verification/logs/`). Model weights and tokenizer files are not here: they are in the
per-model Hugging Face repos (`kqv-m2-qwen3-4b`, `kqv-m4-rules-…`, `kqv-m4-llm-…`, `kqv-m4-holdout-…`).

- `llm_twins/`: LLM-twins experiment. Per model (`m2_rescored`, `m4_rules`, `m4_llm`, `m4_holdout`):
  `metrics.csv`, `counterfactual.csv`, predictions, test/val pairs, `training_summary.json`
  (incl. `log_history`) and `training_curves.png`. Tables: `transfer_table.csv`, `quality_table.csv`,
  `coverage.csv`, `controls_table.csv`, `transfer.png`. Twins: `twins_{train,val,test}.csv`.
- `verification/`: verification_300 tagging (Qwen3-8B), second reviewer (`reviewer.txt`), human sheet
  (`human_sheet.csv`, filled `human_sheet_filled.csv`), `review_final.csv`, `verified_posts.jsonl`
  and agreement (Cohen's κ) files.
- `delta/`: baseline-controlled Δ for M0–M4 (`preliminary` = model-review posts, `final` = human-verified posts).
- `report/`: filled `main.tex`, `results_summary.md`, `build_poster.js`.
- `*/logs/`: console logs of each step.
