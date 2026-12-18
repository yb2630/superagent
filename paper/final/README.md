# Final COMS 4705 report

This directory contains the final 8-page COMS 4705 report, *What Does a Wish Leave
Out? Requirement Recovery in Wish-Driven Code Agents*. The body ends on page 8,
Team contributions begins on page 9, and references run from page 9 through page 11
(11 pages total). There is no appendix.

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

## E5 evidence and artifact bundle

The E5 LoRA audit is [`notebooks/e5_lora_audit.ipynb`](../../notebooks/e5_lora_audit.ipynb).
Sections 1–2 recompute the architecture table and error analysis offline from
embedded R2b predictions; section 3 is optional training on an A100. The archived
E5 LoRA fits were run locally, not on an A100.

The full artifact bundle (predictions, run traces, model checkpoints and other
generated files) is distributed separately and is not committed to this
repository.
