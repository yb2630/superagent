# A100 result archives (returned 2026-12-17)

These are the exact archives returned from the A100 Colab sessions, kept alongside the
extracted and validated files in `../e5-matched/` and `../v2-lora-value/`.

| File | SHA-256 | Size | Contents |
| --- | --- | --- | --- |
| `e5_lora_full_A100_results.zip` | see `SHA256SUMS.txt` | 202 KB | E5 audit + matched frozen-vs-LoRA rerun: 25 fits per arm on A100-SXM4-80GB, 5 folds × (4 inner + 1 final); `audit.json`, `matched_metrics.json`, `matched_oof.npz`, per-fold JSON/NPZ, `settings.json` |
| `v2_lora_neural_value_A100_results.zip` | see `SHA256SUMS.txt` | 27 KB | v2 detector LoRA + neural value regressor: `v2_lora_value_results.json`, `v2_lora_value_predictions.npz` |
| `COMS4705_A100_notebooks.zip` | see `SHA256SUMS.txt` | 143 KB | Notebooks used for the runs (01 verify, 02 architecture, 03 value/policy, 06 E5 audit, 07 v2 LoRA + neural value, `README_A100.md`, `arch_inputs.json`, `arch_study_colab_lib.py`) |
| `COMS4705_E5_Colab.ipynb` | see `SHA256SUMS.txt` | 171 KB | E5 audit notebook as run (identical SHA to `notebooks/e5_lora_audit.ipynb`) |

## Validated results

- **Matched E5 rerun** (A100-SXM4-80GB; identical CLS pooling and head training; 25 fits/arm):
  head-only 0.6678 vs LoRA 0.6691 macro-F1; paired 3-label bootstrap [−0.0393, +0.0440];
  error-behaviour TP/FP 7/20 vs 6/11. The original E5+LoRA 0.678 vs 0.649 comparison is
  confounded by pooling/head training.
- **v2 detector LoRA** (rank 8, 5,046,272 adapters, 30 nested fits): 0.7865 (0.6442 varying)
  vs frozen linear 0.8192 (0.6986); paired difference −0.054 [−0.093, −0.019]; error F1
  0.000 (0/71) vs 0.154 (6/71).
- **Neural value regressor** (rank-8 LoRA on wish+stub+category question; 5 folds):
  0.6134 pairwise (73/119), top-1 80.7%, mean selected 78.6% vs logistic 0.6471 (77/119),
  80.7%, 78.3%.
- The archived v2 bootstrap CI is [−0.0931, −0.0195]; an axis-corrected recomputation gives
  [−0.0935, −0.0194] (notebook 07 fixed in the current copy). Both exclude zero.
- Extracted copies: `../e5-matched/` and `../v2-lora-value/`. Verification: bundle
  `scripts/check_report.py` recomputes all three runs from the extracted arrays.
