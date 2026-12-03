# Final report and poster (drafts)

**Report** (`main.tex`, `custom.bib`, `figures/`), written for the ACL template:

1. In Overleaf, create a project from the official **ACL Conference** template.
2. Replace its `main.tex` with this one; upload `custom.bib` and the `figures/` folder.
3. Fill every red `\todo{...}` (results still to run: Δ, M1/M3, the LLM-twin transfer test, ablations,
   Cohen's κ, links, contributions), then remove the `\todo` macro and run aclpubcheck.

**Poster** (`../final_poster/`): `KQV_poster.pdf` and an editable `KQV_poster.pptx` (48 × 36 in). The red
"[fill from final runs]" box waits on the transfer test and Δ. To rebuild it from the script:

```bash
npm install pptxgenjs@3.12.0
```

```bash
FIG=docs/final_report/figures OUT=KQV_poster.pptx node docs/final_poster/build_poster.js
```

Numbers come from `training/outputs/`, `training/results/post_hoc/` and `training/results/twin_audit/`
(produced by `training/post_hoc_analysis.py` and `training/disability_twin_audit.py`).
