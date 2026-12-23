---
quick_id: 261223-jqr
issue: 117
status: complete
---
# Summary: GH #117, grid and covariate checks for new data

## Behaviour of the infallible functions: NaN

- The crate already does this: `elastic_align_pair` and its variants return a NaN result of the usual
  shape for mismatched curves (`mismatched_pair_result`), and their `try_*` versions the error.
- NaN keeps the signature and the output length, cannot be read as a prediction, and does not
  abort a program as a panic would. Zeros or a partial prediction would look plausible.
- Gradients are NaN too. A constant NaN would have derivative 0, so NaN is multiplied into every
  value of the curve (`nan_scalar`).
- Class labels (`predict_elastic_multinomial`) have no NaN; they are `usize::MAX`.
- Zero rows on the right grid are valid and give an empty result. On a wrong grid the `try_*`
  function returns an error and the infallible one the empty result.
- Exception, documented: `FpcPredictor::predict_from_scores` with `None` covariates leaves their
  terms out, because LIME, counterfactuals and other explanations rely on it.
  `try_predict_from_scores` returns an error there.

The checks are in the private module `src/new_data.rs`. The infallible function calls the `try_*`
one, whose computation is the old code unchanged.

## Audit

"Covariates" means missing, extra, wrong rows and wrong columns, unless listed separately.

| Function | What was missing | Done |
|---|---|---|
| `predict_fregre_lm`, `predict_fregre_robust`, `predict_functional_logistic` | grid, covariates | NaN; `try_*`, `try_predict` methods |
| `predict_curve_generic` | grid (documented panic when shorter) | NaN; `try_*` |
| `project_scores_generic`, `FpcaResult::project_generic` | length of curve, mean, rotation, weights; `ncomp` | NaN; `try_*` |
| `FpcPredictor::project` | grid | NaN; `try_project` |
| `FpcPredictor::predict_from_scores` (three models here) | number of scores, number of covariates | NaN; `try_predict_from_scores`, `n_scalar_covariates` |
| `predict_fregre_np` | grid, `argvals`, `y`, empty training set, covariates | NaN; `try_*` |
| `predict_fregre_np_from_distances` | size of the distance matrices, empty `y` | NaN; `try_*` |
| `predict_elastic_regression`, `predict_elastic_logistic` | grid, `argvals` | NaN; `try_*`, `try_predict` methods |
| `predict_elastic_multinomial` | grid, `argvals` | `usize::MAX`; `try_*`, `try_predict` method |
| `predict_fosr` | number of predictors | NaN; `try_*`, `try_predict` method |
| `fmm_predict` | missing covariates, number of columns | NaN; `try_*` |
| `predict_fregre_pls` | missing covariates, number of columns | error |
| `predict_fregre_lm_multi` | grid of each predictor, missing covariates, number of columns | error |
| `predict_gmm` | covariates, `nbasis` | error; another grid is valid (basis projection), documented |
| `predict_functional_glm` | nothing | uses the shared checks |
| `prediction_intervals`, `conformal_prediction_residuals` | covariates of both data sets | error |
| `spm_monitor_partial` | `n_observed` beyond the grid was cut off | error |
| `elastic_spm_monitor` | length of `argvals` | error |

Read, already correct: `FpcaResult::project`, `PlsResult::project`, `MfpcaResult::project`,
`predict_scalar_on_shape`, `predict_fosr_2d`, `predict_fof`, `predict_fof_re`, k-means, fuzzy
c-means, k-Shape and kernel k-means `predict`, `peer` predictions, `Wcr`/`Wnet`, joint FPCA
`transform`, elastic PCA regions, `fem_predict`, box plot `classify`, `Lfd::apply`,
`ftsm_update`, the other SPM monitors, `conformal_elastic_*`. DTW k-means and the shapelet
transform accept other lengths by design.

### Callers in the crate

| Caller | Before | Now |
|---|---|---|
| `conformal_fregre_lm`, `conformal_fregre_np`, `conformal_logistic` | covariate mismatch gave intervals or sets anyway | checked up front, `try_*` with `?` |
| `conformal_classif` | rows of `covariates_train` unchecked | checked; `try_project` |
| `conformal_generic_regression`, `_classification` | covariates left out if missing; grid unchecked | must match the model |
| `cv_conformal_regression`, `_classification`, `jackknife_plus_regression` | covariates given for only one data set were dropped; NaN from the closure hidden by argmax; missing predictions counted as 0 | shapes checked; all-NaN output or wrong length is `ComputationFailed` |
| `fregre_cv`, `fregre_lm_multi_cv`, `fclassif_cv` | covariate rows unchecked; failing folds skipped | checked before the folds |
| `generic_pdp`, `_ale`, `_shap_values`, `_sobol_indices`, `_friedman_h`, `_anchor`, `_vif`, `_saliency`, `_domain_selection` | covariate shape unchecked, would now be NaN inside averages | error; missing covariates stay valid |
| `frcc_phase1`, `frcc_monitor`, shapelet classifier | already validated | `try_*` with `?` |
| `explain/*` (not generic) | grid already checked | internal `project_scores` gives NaN on a mismatch |

## API

New functions: `try_predict_fregre_lm`, `try_predict_curve_generic`, `try_predict_fregre_robust`,
`try_predict_functional_logistic`, `try_predict_fregre_np`,
`try_predict_fregre_np_from_distances`, `try_predict_elastic_regression`,
`try_predict_elastic_logistic`, `try_predict_elastic_multinomial`, `try_predict_fosr`,
`try_fmm_predict`, `try_project_scores_generic`.

New methods: `try_predict` on `FregreLmResult`, `FregreRobustResult`,
`FunctionalLogisticResult`, `ElasticRegressionResult`, `ElasticLogisticResult`,
`ElasticMultinomialResult` and `FosrResult`; `FpcaResult::try_project_generic`;
`FpcPredictor::{try_project, try_predict_from_scores, n_scalar_covariates}` with defaults.

## Tests

- `tests/new_data_checks.rs`, 15 tests: grids of 1, 13, 24 and 35 points against 25, zero rows,
  each covariate mismatch, both versions of every function, NaN gradients (forward and reverse),
  labels, callers, closures that return NaN.
- Temporary fingerprint (not committed): `Debug` output of about 109 calls with valid input at
  m = 21 and m = 30, before and after. Identical files with default features and with
  `--features linalg`.

## Deviations

- `conformal_generic_*` now require the covariates of a model that has them; they used to leave
  them out.
- The checks in `fregre_cv`, `fclassif_cv`, `elastic_spm_monitor` and `spm_monitor_partial` go
  slightly beyond predictions, since those functions pass the data on to one.

## Noticed, not fixed (#118 or later)

- `knn_predict` returns zeros on a mismatch.
- `predict_fregre_np` returns 0.0 where all kernel weights underflow, and accepts `h <= 0`.
- The non-generic explanations (`functional_pdp`, `fpc_shap_values`, `friedman_h`,
  `sobol_indices_logistic`, `anchor_explanation`, `influence_diagnostics` and others) do not check
  the covariate shape.
- `elastic_pcr` and `conformal_elastic_pcr` do not check the length of `argvals`.
- `fclassif_cv` does not check the length of `y`.
- `project_scores` in `metric/pca.rs` has no checks.
- LIME, counterfactual and permutation importance ignore the covariates they are given.
- Only the grid length is checked. Curves on another grid of the same length are not detected,
  although fits now store `argvals`.

## Gates

Module filter: scalar_on_function, regression, explain, conformal, classification,
elastic_regression, function_on_scalar, famm, gmm, spm, autodiff, shapelet.

| Run | Default features | `--features linalg` |
|---|---|---|
| lib tests, module filter | 1084 passed, 1 failed; fixed, see below | 1092 passed |
| lib tests, classification, conformal, shapelet classifier, after the fix | 157 passed | in the row above |
| 12 integration files | 457 passed | 460 passed |
| doc tests, module filter | 95 passed | 95 passed |

- The failure was `predict_from_scores_bit_identity_pin`: its hand-built `ClassifFit` has
  `ncomp = 2` but classifier parameters for 3 scores. The check now uses the size of the classifier
  parameters, which equals `ncomp` in every fit. The test is unchanged. The fingerprint was taken
  before this fix, which only replaces the number compared with.
- Integration files: `new_data_checks`, `argvals_grid`, `autodiff_reexports`,
  `differentiable_composition`, `integration_explain_*` (5), `validate_new_modules`,
  `validate_spm_math`, `nonfinite_decompositions`.
- fmt, `clippy --all-targets --features linalg,parallel -D warnings`, `check --features serde` and
  `cargo doc --features linalg` with `-D warnings`: clean.
- pmat: no findings in `fdars-core`; 36 in `benchmarks/`, `validation/` and `scripts/`.
- No full-suite run (runbook).

## Commits

- `32955eea` fix(quick-261223-jqr): check grid and covariates of new data against the fit (closes #117)
