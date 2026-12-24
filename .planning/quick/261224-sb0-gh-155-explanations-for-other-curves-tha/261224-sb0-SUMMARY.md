---
quick_id: 261224-sb0
issue: 155
status: complete
---
# Summary: GH #155, explanations of curves other than the training curves

## Items

| Function | Before, for other curves | Now |
|---|---|---|
| `friedman_h_statistic`, `friedman_h_statistic_logistic` | H² centred with the mean training prediction (0.005 instead of 0; logistic 0.48 instead of 0.018) | mean prediction of the given curves |
| `functional_pdp` | ICE curves of the training curves; error for another number of curves | any curves |
| `conditional_permutation_importance` | baseline R² from the training residuals (0.45 instead of 0.65) | R² of the given curves |
| `counterfactual_regression`, `counterfactual_logistic` | original prediction of the training curve with the same index; panic for a larger index | prediction of the curve |
| `anchor_explanation`, `anchor_explanation_logistic` | same | same |
| `sobol_indices` (not in the issue) | variances of the first n training scores; panic with more curves | variances of the scores of the given curves |
| `influence_diagnostics`, `dfbetas_dffits`, `loo_cv_press` | leverages of the given curves with the training residuals; panic with more curves | error |

`counterfactual_regression` already takes the covariates (the task said it does not), so there is no new public function.

## Decisions

- **Training curves are recognised by their scores**, row by row: stored and projected scores agree within 1e-10 of the largest
  score, and the covariates, if given, reproduce the stored prediction. This works for `None` too. Stored values are used
  only for these rows, so results for the training curves, and for a prefix of them, keep their bits.
- **`None` for a model with covariates** in `functional_pdp` and `counterfactual_regression`: valid for the training curves, whose
  fitted values contain the covariates; otherwise an error.
- **Diagnostics: error, not a recomputation.** Leverages and leave-one-out residuals belong to the data of the fit. Recomputing the
  residuals would give numbers for other curves that are no leave-one-out errors. The tolerance is 1e-6, so
  that data that passed through single precision are accepted.
- **False alarms:** the rounding was at most 5.3e-15 of the largest score. 2385 calls with the training data (n 12 to 400,
  curves scaled by 1e-6 to 1e6, offset up to 1e6, rank 3 and full rank, covariates up to 1.7e9): none refused. Refused although the values
  are nearly the same: curves rounded to fewer than about 6 digits, single precision with an offset far larger than the variation, and
  a shifted `y` in `loo_cv_press`. Not detected: changes outside the components of the fit, and covariates with the same prediction.

## Other uses of stored training values, all right

- No `data` argument, describe the fit: `calibration_diagnostics`, `expected_calibration_error`, `functional_saliency_logistic`,
  `pointwise_importance(_logistic)`, `prototype_criticism`, `elastic_pcr_attribution`, `flm_f_test`.
- `explain_generic/` computes everything from `data`; `training_scores` is only used by the kNN classifier, whose neighbours they are.
- `residual_se` in `anchor_explanation` is a property of the model.

## Evidence

- `tests/explain_other_curves.rs`: 13 tests, 11 failed on 769db828. The other 2 check that the diagnostics accept the training curves in
  single precision and agree with refits without each curve. References: public predict functions, refits, the generic functions.
- Bit dump of all explanation functions, 4 data sets, 2405 results: all 371 for the fits and the training curves are the same, with and
  without covariates. Other curves: only the functions in the table differ. A permutation of the training curves changes
  `friedman_h_statistic(_logistic)`, `sobol_indices` and the baseline of `conditional_permutation_importance` by at most 8e-16 (order of the sums).

## Not fixed

- `prediction_intervals`: leverages from `train_data`, which is not checked. Other curves give standard errors of 0.47 to 1.12
  instead of 0.14 to 0.15 in one example (measured). Now documented.
- `regression_depth(_logistic)`: for other curves the depth compares the coefficients of the fit with bootstrap refits on the given curves,
  whose components are estimated anew (read).
- `calibration_diagnostics`, `expected_calibration_error`: `y` in another order than the training data cannot be noticed (read).
- `fregre_lm` refuses curves in small units: 12 curves scaled by 1e-6 with 5 components give a singular Cholesky factorization, the
  same curves scaled by 1e-3 or more do not (measured).

## Commit and gates

Commit 6acba59a. On the final code: fmt, clippy (all targets, `linalg,parallel`), all lib and integration tests (`linalg`: 4677,
default: 4662, 0 failed), doc tests (553 default, 554 `linalg`), rustdoc with `-D warnings`, `serde` check, Rust 1.81 check, pmat (no
finding in `fdars-core`; the 36 others are in `benchmarks/` and `validation/`).
