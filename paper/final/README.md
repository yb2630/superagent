# Final COMS 4705 report

This directory contains the final 8-page COMS 4705 report, *What Does a Wish Leave
Out? Requirement Recovery in Wish-Driven Code Agents*. The body ends on page 8,
Team contributions begins on page 9, and references run from page 9 through page 11
(11 pages total). There is no appendix. It is distinct from the repository's extended
measured report (`../main.pdf`), which is untouched.

## Build

Run from this directory:

```bash
pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
```

The build produces `main.pdf` and the usual LaTeX by-products (`.aux`, `.bbl`,
`.blg`, `.log`, `.out`), which are gitignored and not committed.

## Files

- `main.tex` — report source
- `main.pdf` — compiled 11-page report
- `tables_conditions.tex` — condition results table included by `main.tex`
- `tables_arch.tex` — detector architecture table included by `main.tex`
- `tables_value.tex` — question-value table included by `main.tex`
- `references.bib` — bibliography
- `neurips_2019.sty` — NeurIPS 2019 style file
- `PROVENANCE.md` — where every report number comes from. Paths are relative to the
  distributed report bundle; repository equivalents are mapped in `REPO_REPORT_CROSSWALK.md`.
- `REPO_REPORT_CROSSWALK.md` — report-to-repository verification map (updated for the A100
  robustness revision).

## E5 evidence and A100 robustness runs

The recovered E5 LoRA audit is [`notebooks/e5_lora_audit.ipynb`](../../notebooks/e5_lora_audit.ipynb).
Sections 1–2 recompute the architecture rows and locate the gain offline: E5+LoRA flags 7 of 85
error-behaviour requirements against 2 for frozen E5, with 13 false positives against 0; all of
the net macro-F1 gain (+0.029) is error behaviour; the exploratory paired task bootstrap is
[-0.009, +0.066]. The original E5 LoRA fits ran locally. The notebook's section 3 matched A100
rerun (identical CLS pooling/head training; 25 fits per arm) gives 0.668 without adapters and
0.669 with them (bootstrap [-0.039, +0.044]); outputs are under
`results/analysis/e5-matched/`.

The v2-detector LoRA and neural value run is
[`notebooks/07_v2_lora_neural_value_a100.ipynb`](../../notebooks/07_v2_lora_neural_value_a100.ipynb):
v2 LoRA reaches 0.787 (0.644 varying) against 0.819 (0.699) for the frozen linear head; the
neural value regressor reaches 0.613 pairwise (73/119) against 0.647 (77/119) for the 12-d PCA
logistic (top-1 80.7% for both). Outputs are under `results/analysis/v2-lora-value/`. The exact uploaded archives (both result
ZIPs, the A100 notebook ZIP and the E5 notebook) are retained under
`results/analysis/a100-results/` with `SHA256SUMS.txt`.

Repository artifacts behind the report are committed under `results/` (including
`results/analysis/arch-study/`, `results/analysis/value-study/`, `results/analysis/critic-h5/`,
`results/analysis/e5-matched/` and `results/analysis/v2-lora-value/`) and `notebooks/`; the full
report bundle (extra run traces, unit records and provenance) is distributed separately and is
not committed here.
