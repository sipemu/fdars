---
quick_id: 261224-pvs
issue: 124
status: complete
---
# Summary: GH #124, explanations with scalar covariates

## Items

| # | Real? | Before | Now |
|---|---|---|---|
| 1 permutation importance | yes | covariates left out; importance 0.70 instead of 0.41, R² 0.57 instead of 0.95 (one example) | error for a model with covariates; `*_with_covariates` versions |
| 2 logistic | yes | baseline with, permuted accuracy without covariates; NaN counted as class 0; baseline of the training curves for any data | one prediction function for both; NaN is an error |
| 3 `friedman_h_statistic` | yes | H² 0.13 to 1.08 for a linear model | below 1e-20 |
| 4 `generic_shap_values` | yes, and more | see below | values unchanged, docs corrected, new `generic_exact_shap_values` |
| 5 siblings | yes | stored fit (with covariates) mixed with a recomputation without them if `None` was given | error if the model has covariates |

## Decisions

- **Importance as R² difference:** the covariate terms do not cancel. The difference contains `-2 sum(gamma z_i d_i)`, with `d_i` the
  change of the prediction by the permutation. Its mean is 0 only if the covariates are uncorrelated with the scores.
- **SHAP:** the property is "base value + sum of the values = prediction" for every curve. One base value cannot do it with covariates.
  The sampled values do not have it even with the right base value per curve, also without covariates: the
  regression has no constraint for the sum. Changing them would change results without covariates, so exact values
  over all `2^ncomp` coalitions are a new function, with one base value per curve.
- **`None` for a model with covariates** stays valid where the covariates are left out of everything (PDP, ALE, LIME, Sobol, SHAP,
  generic Friedman, anchors, counterfactuals) or are contained in the fitted values (`functional_pdp`, `counterfactual_regression`).

## Evidence

- `tests/explain_covariates.rs`: 11 tests. The 6 for existing functions all failed on 2511bacc. The other 5 test new functions.
  References: the public predict functions with curves rebuilt from permuted scores, Shapley values over all orders,
  games with known values, H² = 0.
- Bit dump of all explanation functions, 8 data sets, 2451 results: all 817 without covariates are the same. With covariates only
  the results in the table differ. In `friedman_h_statistic` only `h_squared` differs.

## Not fixed

- `generic_shap_values`, `fpc_shap_values_logistic`: for logistic models without covariates the values miss the prediction by up to 0.41
  (2 components) and single values are off by up to 0.20, for any number of samples (measured). For 4 and more components the
  weights of the coalition sizes are wrong as well (read).
- `friedman_h_statistic(_logistic)`, `functional_pdp`, `conditional_permutation_importance`, `counterfactual_*`, `anchor_explanation*`,
  `influence_diagnostics`, `dfbetas_dffits`, `loo_cv_press` use stored values of the training curves. Other curves give wrong results
  (H² 0.09 instead of 0, original prediction 1.59 instead of 1.09) or a panic if there are more of them (measured
  for the linear functions; the logistic ones, `dfbetas_dffits` and `loo_cv_press` read).
- `fpc_vif`, `generic_vif`: not centred. Two independent covariates with mean 10 have VIF 561 instead of about 1 (measured).
- `generic_saliency`, `generic_domain_selection`: use absolute SHAP values, so coefficients lose their sign. They differ from
  `functional_saliency` and `domain_selection` for the same linear model (measured).
- A NaN label counts as a wrong prediction in the accuracy metrics (read).

## Commit and gates

Commit 5bdd9d24. On the final code: fmt, clippy (all targets, `linalg,parallel`), all lib and integration tests (`linalg`: 4654,
default: 4639, 0 failed), doc tests (552 default, 553 `linalg`), rustdoc with `-D warnings`, `serde` check, Rust 1.81 check, pmat (no
finding in `fdars-core`; the 36 others are in `benchmarks/` and `validation/`).
