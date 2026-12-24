---
quick_id: 261224-u0o
issue: 156
status: complete
---
# Summary: GH #156, sampled SHAP values, VIF, generic saliency, checks

## Items

| Item | Before | Now |
|---|---|---|
| `generic_shap_values`, `fpc_shap_values_logistic` | regression without the sum constraint, coalition weights wrong from 4 components (C(M,s) counted twice) | exact if `n_samples >= 2^ncomp`, otherwise mean over random orders |
| `fpc_vif`, `fpc_vif_logistic`, `generic_vif` | not centred | `1 / (1 - R²)` with an intercept; error for a constant predictor |
| `generic_saliency`, `generic_domain_selection` | absolute SHAP values | signed |
| NaN label in the permutation importances of classifiers | wrong prediction | error |
| `prediction_intervals` | any `train_data` | error unless the data of the fit |
| `regression_depth`, `regression_depth_logistic` | coefficients of refits for their own components | for the components of the fit |
| `calibration_diagnostics`, `expected_calibration_error` | any `y` | error unless the labels of the fit |

## Decisions

- **Orders instead of constrained Kernel SHAP.** Both add up and converge. Orders have no bias, need no matrix that can be singular, and are
  exact for linear models with any number of samples. The error was up to about 1.5 times that of paired constrained Kernel SHAP
  for 400 to 1000 samples (Python simulation, 4 to 15 components), and smaller for 10 samples. Up to 9 components, 1000 samples are exact anyway.
- **VIF:** a mean below 1e-12 of the largest value stays, so results for the training curves without covariates keep their bits.
- **Saliency of a curve** is `sum_k shap[i,k] * rotation[j,k]`, which needs no definition of a sign. **Domain selection** needs one weight per
  component: size as before, sign of the association between SHAP values and scores. A least-squares slope would give a
  quadratic effect the weight 0.
- **Regression depth of other curves** stays valid: with the same components the comparison has a meaning.
- **Calibration:** the fit stores its log-likelihood, which detects other labels.

## Evidence

- `tests/explain_shap_vif_saliency.rs`: 15 tests. 14 were run on 33dc3698 and all failed; `vif_agrees_with_r` was added after the fix.
  References: all orders of the components, regressions with an intercept, car 3.1.5, refits, the linear functions.
- Bit dump, 6 data sets, 5025 results: only the functions in the table differ. Training curves without covariates: VIF has the same bits.
  `generic_shap_values` of linear models changes by at most 2.4e-10.

## Not fixed

- `explanation_stability(_logistic)` and `generic_stability`: `coefficient_std` compares coefficients of different components as well: 0.75
  instead of 0.11 for one component (measured). `importance_stability` ranks them in the same way (read).
- Labels -1 and 1 in the permutation importances of classifiers count as wrong (accuracy 0.25 instead of 0.73, measured).

## Commit and gates

Commit 1c1e177d. On the final code: fmt, clippy (all targets, `linalg,parallel`), all lib and integration tests (`linalg`: 4692, default: 4677,
0 failed), doc tests (554 default, 555 `linalg`), rustdoc with `-D warnings`, `serde` check, Rust 1.81 check, pmat (no finding in
`fdars-core`; the 36 others are in `benchmarks/` and `validation/`).
