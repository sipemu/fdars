---
quick_id: 261223-gn2
issue: 116
status: complete
---
# Summary: GH #116, FPC-based fits on the caller's grid

## Measured before the change

Hidden unit grid against the true grid. Data: 60 curves (narrow bump at 0.05, wide bump at 0.7,
small sine) on `t_j = (j/50)^2`, m = 51; reference is the same fit on a uniform grid with
m = 2501. Differences are maxima relative to the largest reference value. The uniform [0, L]
column is the scaling law, checked by the tests in `tests/argvals_grid.rs` unless marked "derived".

| Function | Uniform [0, L] | Non-uniform, ncomp 1 | Non-uniform, ncomp 2 | Verdict |
|---|---|---|---|---|
| `fregre_lm` | beta and SE L times too large; fit, AIC, GCV right | beta off 1.01, SE 4.75; R² 0.001 instead of 0.884 | beta off 0.63, SE 0.58; fitted 0.016 | wrong, API added |
| `fregre_cv` | right | CV error 0.386 instead of 0.043 at k = 1; same k chosen (3) | | wrong, API added |
| `fregre_huber`, `fregre_l1` | beta as above | 1.01, 0.99 | 0.63, 0.67 | wrong, API added |
| `functional_logistic` | beta as above | beta 0.95; accuracy 0.58 instead of 0.75 | beta 0.67; prob. 0.007 | wrong, API added |
| `functional_glm` | beta as above | beta 0.95 | beta 0.67 | wrong, API added |
| `fmm` | curves right; eigenvalues and score variances off by L | beta 0.95; eigenvalue 0.030 instead of 0.040; variance 5 times too large | beta 0.001; eigenvalues 0.030, 0.024 instead of 0.040, 0.013 | wrong, API added |
| `dense_flmm`, `multi_famm`, `fmm_test_fixed` | as `fmm` (derived) | not measured separately, same FPCA | | wrong, API added |
| `fosr_fpc` | curves right; `beta_scores` off by sqrt(L) | beta 0.95; R² 0.02 instead of 0.45 | beta 0.001; R² 0.27 instead of 0.45 | wrong, API added |
| `fclassif_lda`, `_qda` | scaling only (derived; ridge effect about 1e-6) | accuracy 0.58, 0.57 instead of 0.75 | 0.77 against 0.75 | wrong off uniform, API added |
| `fclassif_knn` | scores against covariates reweighted by sqrt(L) (derived) | 0.43 instead of 0.67 | 0.70 against 0.67 | wrong, API added |
| `fclassif_cv` | as the classifier | LDA error 0.50 instead of 0.27 | 0.27 both | ignored its `argvals`: bug, fixed |
| `fpca_tolerance_band` | right, L cancels | half-width off 1.15 (pointwise), 0.017 (simultaneous) | 0.049, 0.011 | wrong off uniform, API added |
| `elastic_tolerance_band` (both) | right | as `fpca_tolerance_band` on the aligned curves | | ignored its `argvals`: bug, fixed |
| `profile_phase1` | right, T² has no scale | not measured; components depend on the grid | | ignored its `argvals`: bug, fixed |
| `fdata_to_pc` | right | error: Simpson weights not positive | | fixed, trapezoidal weights there |

Checked, no change needed: `wavelet/regression.rs` (coefficient index, no grid), `density_fda.rs`
(own quantile grid on [0, 1]), shapelet classifier (features, not curves), phase bands (tangent
space on [0, 1], intended). `spm_amewma_monitor`, `profile_monitor` and the partial-observation
helpers do not need `argvals`, since the chart holds the weights. `stl_fdata` works on indices.

## API

`<name>_with_argvals`, `argvals` after the response (before the curves' other arguments if there
is no response). 28 new functions:
- `fregre_lm`, `fregre_cv`, `model_selection_ncomp`, `fregre_l1`, `fregre_huber`,
  `functional_logistic`, `functional_glm`, `bootstrap_ci_fregre_lm`,
  `bootstrap_ci_functional_logistic`
- `explanation_stability`, `explanation_stability_logistic`, `generic_stability`,
  `conformal_fregre_lm`, `conformal_logistic`, `conformal_classif`
- `fmm`, `fmm_test_fixed`, `dense_flmm`, `multi_famm`, `fosr_fpc`
- `fclassif_lda`, `_qda`, `_knn` and `fclassif_{lda,qda,knn}_fit`
- `fpca_tolerance_band`, `exponential_family_tolerance_band`

New: field `argvals` on
`FregreLmResult`, `FunctionalLogisticResult`, `ClassifFit`; `FpcPredictor::argvals()`, default
`None`. Existing functions are wrappers that pass the unit grid.

## Tests

- `tests/argvals_grid.rs`, 14 tests: analytic truth on [0, 10] and `(j/200)^2`, scaling laws for
  standard errors and bootstrap bands, all 28 pairs equal on the unit grid, six kinds of invalid
  grid rejected by each.
- Unit tests in `src/grid.rs` and `src/spm/profile.rs`.
- Temporary fingerprint (not committed): `Debug` output of 49 calls to existing functions at m = 24
  and m = 31, before and after the change. Identical with `--features
  linalg`, ignoring the new `argvals` field.

## Deviations

- `conformal_prediction_residuals`, `regression_depth`, `regression_depth_logistic` return
  `InvalidDimension` if the data have another number of columns than the fit.
- `domain_selection*` weights points by cell width on non-uniform grids.
- `fdata_to_pc` changed on grids with a non-positive Simpson weight (see table).

## Noticed, not fixed

- #117: `predict_fregre_lm`, `predict_fregre_robust`, `predict_functional_logistic` and
  `project_scores` do not check the grid length.
- `fclassif_cv` counts a failing fold as error rate 1.0, so "kernel" and "dd" always give 1.0.
- `fmm`/`dense_flmm` variances and `fosr_fpc` `beta_scores` carry a factor 1/(m-1) or its root, so
  they depend on the number of grid points.
- `fosr` penalties use index spacing, so `profile_phase1` coefficients do too.
- Robust, logistic and GLM fits have no up-front finite check on `y` and covariates.
- `domain_selection` counts overlapping windows twice when it merges them.

## Gates

- fmt, `clippy --all-targets --features linalg,parallel -D warnings`, `check --features serde`: clean
- lib tests of the touched modules: 1144 passed; doc tests: 91 passed
- `argvals_grid` 14, `nonfinite_decompositions` 37, `integration_explain_*` 301,
  `validate_new_modules` 56, `validate_spm_math` 34, `serde_feature_roundtrip` 1: all passed
- pmat: no findings in `fdars-core`; 36 in `benchmarks/` and `validation/`, which CI does not see
- No full-suite run (runbook)

## Commits

- `5aaea9d0` feat(quick-261223-gn2): pass argvals to the FPC-based fits (closes #116)
