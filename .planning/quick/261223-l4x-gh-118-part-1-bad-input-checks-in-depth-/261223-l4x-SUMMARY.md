---
quick_id: 261223-l4x
issue: 118
part: 1
status: complete
---
# Summary: GH #118 part 1, bad-input checks

The convention is that of #117: a function without `Result` returns NaN of the usual shape on
invalid input, and a `try_*` version returns `FdarError`. Functions that return `Result` give the
error directly.

## B. Depth, clustering, outliers, utility, metric

47 new `try_*` functions: 14 depths, 18 distances, 4 cluster-validity scores, 3 outlier functions,
8 utility functions. The checks are in `depth/checks.rs`, `metric/checks.rs`, `clustering.rs`,
`outliers.rs` and `utility.rs`; the computations are the old code. What each function returned
before and returns now is in the table in section A.

Choices:

- **Which NaN is rejected.** Depths that only rank values reject NaN; those that compute with values
  reject infinite values too. A distance matrix has NaN only for the curves that have NaN,
  including the diagonal.
- **`detect_outliers_lrt`** returns `Vec<bool>`, which has no NaN. Invalid input flags every curve:
  the user notices, whereas "no outliers" looks like a result.
- **`knn_loocv`** keeps infinity as its signal for invalid input, now also for NaN and fewer than two
  curves.
- **Metric grids** may repeat points, as before; they must not decrease (except `lp`, see below).
- **`try_lp_self`/`try_lp_cross`** still accept curves with NaN, as documented, and give NaN for them.

Results pinned by existing tests. The tests were not changed; the infallible function keeps the
result, the `try_*` version gives an error:

| Function | Pinned result |
|---|---|
| depths | empty for no data, too few reference curves, no grid points or no projections |
| `rpd_depth` with `m <= nderiv` | zeros (`test_rpd_m_leq_nderiv`) |
| `modal_depth_generic`, no reference curves | 0 (documented) |
| `silhouette_score`, number of labels differs from curves | empty |
| `calinski_harabasz`, no data or one cluster; `pcvm_statistic`, no data | 0 |
| `outliers_threshold_lrt`, fewer than 3 curves or no bootstrap | 0; trim 1.0 and -0.5 accepted |
| `detect_outliers_lrt`, fewer than 3 curves | all false |
| `compute_adot`, no data or wrong length; `rp_stat`, no projections | empty |

## C. Reported by reading: all confirmed

| Report | Before | Now |
|---|---|---|
| `fclassif_cv` "kernel", "dd" | error rate 1 | implemented on held-out curves with the existing classifiers; "kernel" selects bandwidths on the training folds |
| `fclassif_cv`, `y` | wrong length panicked or was accepted | `InvalidDimension`; covariates with NaN are also an error |
| `predict_fregre_np`, `_from_distances` | 0 if all weights underflow or `h <= 0` | mean from shifted log weights, as the leave-one-out fit does since #112; `h <= 0` or NaN gives NaN or an error; a NaN curve gives NaN. `h_scalar` is checked only if covariates are used |
| `domain_selection` (3 functions) | beta² = (1, 4, 4, 1), window 2: importance 18 of a total of 10 | 10; intervals that are not merged keep their value bit for bit |
| generic LIME, counterfactual, conditional permutation | covariates ignored | used and checked; `None` as before |
| `counterfactual_logistic`, `conditional_permutation_importance`, `_logistic` | covariates ignored, although the baseline or original prediction had them | used and checked |
| covariate shape in the non-generic functions | not checked | 21 functions with a fit check rows and columns; the 2 `explanation_stability` functions, which have no fit, check rows |

Found on the way and fixed: **`conformal_fregre_np` with bandwidth 0** (automatic) predicted 0
everywhere, because it passed the 0 to `predict_fregre_np`. It now uses the bandwidths of its fit.

An unknown method name in `fclassif_cv` still gives an error rate of 1:
`test_fclassif_cv_invalid_method` pins that. It is documented now; an error would be better and
needs a decision to change the test.

**Left, API design:** `generic_permutation_importance`, `fpc_permutation_importance` and
`fpc_permutation_importance_logistic` have no covariate parameter, so for a model with covariates
their predictions cannot include them. This needs a new parameter or function. The
generic one now documents it and points to `unconditional_importance` of
`generic_conditional_permutation_importance`.

## Verification

- **Tests first.** `tests/bad_input_checks.rs` (15, B) did not compile before the change for lack of
  the `try_*` functions. `tests/covariates_and_cv_checks.rs` (17, C) has values computed by hand;
  all 17 failed before their fix.
- **Valid input is bit-identical.** A temporary probe hashed the output of 316 calls before and after,
  with default features and with `linalg`. Only six changed, all intended: `fclassif_cv`
  with "kernel" and "dd" (4) and `domain_selection` with merged windows (2). The probe calls LIME and
  the logistic counterfactual and permutation functions without covariates, so it shows that this
  case is unchanged. After the probe only `conformal_fregre_np` changed; for positive
  bandwidths it passes on the same values.
- All runs below are on the final code.

| Run | default features | `--features linalg` |
|---|---|---|
| lib: depth metric clustering outliers utility new_data grid classification alignment::phase dtw kernel_kmeans gmm fdata scalar_on_function | 1012 passed | 1012 passed |
| lib: explain conformal | 355 passed | 355 passed |
| doc: depth metric clustering outliers utility new_data classification explain nonparametric conformal | 211 passed | 211 passed |
| 19 integration files | 1 failed, others passed | 1 failed, others passed |

**The failure is not from this task:** `validate_conformal_jackknife_plus` in
`validate_against_r.rs` fails in the same way on d37a9090 without these changes. Since 32955eea
(#117) `jackknife_plus_regression` checks the number of predictions. The closure in the test returns
`(train_pred, test_pred)`, but the documentation asks for the predictions on the new data first, so
the test used a training fit as leave-one-out prediction. The likely fix is to swap the two in the
test. Not done here: it belongs to #117.

`cargo fmt`, `clippy --all-targets --features linalg,parallel -D warnings`, `cargo check --features
serde` and `cargo doc --features linalg` with `-D warnings` are clean. `pmat` has no finding in
`fdars-core`.

## Noticed, not fixed

- `ClassifFit::predict_from_scores` ignores covariates, so explanations of classifiers do too.
- `fclassif_cv` "lda" and "qda" predict class 0 for a fold whose covariance is singular.
- `fclassif_kernel` and `kernel_classify_from_distances` choose the last class if all weights
  underflow; the new cross-validation does not.
- `gkam` returns a curve's own response as its smooth if all weights underflow.
- `friedman_h_statistic_logistic` compares partial dependences without covariates with fitted values
  that include them.
- `calinski_harabasz` counts unused label numbers as clusters. `silhouette_score` gives a cluster of
  one curve 1; scikit-learn gives 0.
- `lp_self` and `lp_cross` accept a decreasing grid.
- `functional_spatial` skips terms with negative Simpson weights on strongly non-uniform grids.
- `fdata::depth_based_median` and `trim_mean` return `Ok` with a plausible curve for data with NaN.
- `extremal_depth`, `extreme_rank_length_depth` and `total_variation_depth` use the first data set
  only for its shape.
- `landmark_register` and `detect_and_register` have a `try_*` version, but themselves still return
  finite curves on a grid mismatch.

## Left for later parts

173 functions in the table are "needs one", and the two landmark functions return a plausible result despite their `try_*`
version. As agreed, seasonal, detrend, basis, smoothing, alignment and warping are not touched, nor
are the grid-size-dependent variances in `fmm` and `dense_flmm`.

## A. Triage

All 291 public functions and methods that take data and do not return `Result`:

| Status | Functions |
|---|---|
| has `try_*` | 78 (47 new) |
| cannot fail | 40 |
| needs one, prio 1 | 85 |
| needs one, prio 2 | 30 |
| needs one, prio 3 | 58 |

- **Status**: "cannot fail" also covers functions of one input that pass NaN on, constructors that
  store their arguments, and row and column accessors that panic on a wrong index like a slice.
- **Prio** for "needs one": 1 = a plausible result for mismatched lengths or NaN, 2 = a panic,
  3 = only NaN, `None`, empty, infinite or a zero for empty input.
- **Results** were observed with the probe (default features) unless the note says "read".
  "2 of 40 NaN" counts the numbers in the output; "finite" and numbers without NaN are plausible;
  "n/a" means there is no such input or it was not tried. One call per case, so "finite" for NaN
  means for one NaN in one curve.

| Function | Status | Prio | Mismatched lengths | Empty | NaN | Note |
|---|---|---|---|---|---|---|
| **alignment/constrained.rs** | | | | | | |
| `elastic_align_pair_constrained` | has `try_*` |  | 42 of 83 NaN | 0 | 1 of 85 NaN |  |
| `elastic_align_pair_with_landmarks` | has `try_*` |  | 42 of 83 NaN | 0 | 1 of 85 NaN |  |
| **alignment/diagnostics.rs** | | | | | | |
| `diagnose_pairwise` | needs one | 2 | panic | panic | 1 of 7 NaN flags 1 true, 3 false |  |
| **alignment/differentiable.rs** | | | | | | |
| `amplitude_distance_at_warp_generic` | needs one | 2 | panic | 0 | NaN |  |
| **alignment/expfam/mod.rs** | | | | | | |
| `ExpFamRegistration::registered_data` | needs one | 1 | plausible: extra curves dropped, or panic | empty | passed on | read |
| `RegisterFpcaResult::registered_data` | needs one | 1 | plausible: extra curves dropped, or panic | empty | passed on | read |
| **alignment/karcher.rs** | | | | | | |
| `karcher_mean` | needs one | 1 | panic | panic | finite flags 0 true, 1 false |  |
| `karcher_mean_banded` | needs one | 1 | panic | panic | finite flags 0 true, 1 false |  |
| `karcher_mean_with_band` | needs one | 1 | panic | panic | finite flags 0 true, 1 false |  |
| **alignment/mod.rs** | | | | | | |
| `KarcherMeanResult::new` | cannot fail |  | - | - | - | stores its arguments |
| **alignment/nd.rs** | | | | | | |
| `srsf_transform_nd` | needs one | 1 | 0 | empty | 2 of 40 NaN |  |
| `srsf_inverse_nd` | needs one | 2 | panic | empty | 35 of 40 NaN |  |
| `elastic_align_pair_nd` | needs one | 2 | panic | 0 | 1 of 81 NaN |  |
| `elastic_distance_nd` | needs one | 2 | panic | 0 | NaN |  |
| **alignment/optim.rs** | | | | | | |
| `WarpOptimConfig::rbfgs_lambda_factor` | needs one | 1 | plausible: norms of each input | 1 | 1 | read |
| **alignment/pairwise.rs** | | | | | | |
| `elastic_align_pair` | has `try_*` |  | 42 of 83 NaN | 0 | 1 of 83 NaN |  |
| `elastic_align_pair_banded` | needs one | 3 | 41 of 81 NaN | 0 | 1 of 81 NaN |  |
| `elastic_distance` | needs one | 3 | NaN | 0 | NaN |  |
| `elastic_distance_banded` | needs one | 3 | NaN | 0 | NaN |  |
| `elastic_self_distance_matrix` | needs one | 2 | panic | empty | 18 of 144 NaN |  |
| `elastic_self_distance_matrix_banded` | needs one | 2 | panic | empty | 18 of 144 NaN |  |
| `elastic_self_distance_matrix_with_band` | needs one | 2 | panic | empty | 18 of 144 NaN |  |
| `elastic_cross_distance_matrix` | needs one | 1 | panic | empty | finite |  |
| `elastic_cross_distance_matrix_banded` | needs one | 1 | panic | empty | finite |  |
| `elastic_cross_distance_matrix_with_band` | needs one | 1 | panic | empty | finite |  |
| `amplitude_distance` | needs one | 3 | NaN | 0 | NaN |  |
| `phase_distance_pair` | needs one | 1 | 0 | 0 | finite |  |
| `phase_self_distance_matrix` | needs one | 1 | 0 | empty | finite |  |
| `amplitude_self_distance_matrix` | needs one | 2 | panic | empty | 18 of 144 NaN |  |
| `elastic_align_pair_penalized` | has `try_*` |  | 42 of 83 NaN | 0 | 1 of 83 NaN |  |
| **alignment/quality.rs** | | | | | | |
| `warp_complexity` | needs one | 1 | finite | 0 | finite |  |
| `warp_smoothness` | needs one | 1 | finite | 0 | NaN |  |
| `alignment_quality` | needs one | 1 | finite | 5 of 7 NaN | 1 of 71 NaN |  |
| `pairwise_consistency` | needs one | 1 | 0 | 0 | finite |  |
| **alignment/set.rs** | | | | | | |
| `align_to_target` | needs one | 1 | 492 of 972 NaN | empty | finite |  |
| `elastic_decomposition` | needs one | 3 | 42 of 83 NaN | 0 | 2 of 83 NaN |  |
| **alignment/sparse/mean.rs** | | | | | | |
| `SparseElasticMeanResult::srv_eval` | cannot fail |  | - | - | - | evaluates its own fit |
| **alignment/sparse/mod.rs** | | | | | | |
| `SparseCurve::new` | cannot fail |  | - | - | - | stores its arguments; checked by the fit |
| `SparseCurve::with_param` | cannot fail |  | - | - | - | stores its arguments; checked by the fit |
| **alignment/sparse/smooth.rs** | | | | | | |
| `LinSpline::eval` | needs one | 2 | panics if `out` is short | n/a | NaN | read |
| `LinSpline::pos_sq_integral` | needs one | 2 | panics if `v` is short | n/a | n/a | read |
| **alignment/srsf.rs** | | | | | | |
| `srsf_transform` | needs one | 1 | 0 | empty | 2 of 480 NaN |  |
| `srsf_inverse` | needs one | 2 | panic | empty | 35 of 40 NaN |  |
| `reparameterize_curve` | needs one | 1 | finite | empty | 3 of 40 NaN |  |
| `compose_warps` | needs one | 1 | finite | empty | 3 of 40 NaN |  |
| `warp_inverse_error` | needs one | 1 | finite | 0 | finite |  |
| **alignment/tsrvf.rs** | | | | | | |
| `tsrvf_transform` | needs one | 1 | panic | panic | finite flags 0 true, 1 false |  |
| `tsrvf_from_alignment` | needs one | 1 | finite flags 0 true, 1 false | finite flags 0 true, 1 false | n/a |  |
| `tsrvf_inverse` | needs one | 2 | panic | panic | n/a |  |
| `tsrvf_transform_with_method` | needs one | 1 | panic | panic | finite flags 0 true, 1 false |  |
| `tsrvf_from_alignment_with_method` | needs one | 1 | finite flags 0 true, 1 false | finite flags 0 true, 1 false | n/a |  |
| **autodiff/forward.rs** | | | | | | |
| `grad` | cannot fail |  | - | - | - | any input |
| `jacobian` | cannot fail |  | - | - | - | any input |
| `directional_derivative` | needs one | 2 | panics (assertion) | as `f` | as `f` | read |
| **autodiff/reverse.rs** | | | | | | |
| `vjp` | cannot fail |  | - | - | - | any input |
| **basis/auto_select.rs** | | | | | | |
| `select_basis_auto` | needs one | 2 | panic | 0 | 1 of 709 NaN flags 0 true, 12 false |  |
| **basis/bspline.rs** | | | | | | |
| `bspline_basis_from_knots` | needs one | 2 | panic | empty | 5 of 200 NaN |  |
| `bspline_basis` | needs one | 3 | n/a | empty | 10 of 400 NaN |  |
| **basis/constant.rs** | | | | | | |
| `constant_basis` | cannot fail |  | n/a | empty | finite |  |
| **basis/fourier.rs** | | | | | | |
| `fourier_basis` | needs one | 3 | n/a | empty | 4 of 200 NaN |  |
| `fourier_basis_with_period` | needs one | 3 | n/a | empty | 4 of 200 NaN |  |
| `fourier_basis_eval` | needs one | 3 | n/a | empty | 4 of 205 NaN |  |
| **basis/fourier_fit.rs** | | | | | | |
| `select_fourier_nbasis_gcv` | needs one | 1 | finite | finite | finite |  |
| **basis/projection.rs** | | | | | | |
| `fdata_to_basis` | needs one | 3 | None | None | 7 of 87 NaN |  |
| `fdata_to_basis_with_range` | needs one | 3 | None | None | 7 of 87 NaN |  |
| `fdata_to_basis_1d` | needs one | 3 | None | None | 7 of 87 NaN |  |
| `basis_to_fdata` | needs one | 1 | finite | empty | 40 of 480 NaN |  |
| `basis_to_fdata_with_range` | needs one | 1 | finite | empty | 40 of 480 NaN |  |
| `basis_to_fdata_1d` | needs one | 1 | finite | empty | 40 of 480 NaN |  |
| **basis/pspline.rs** | | | | | | |
| `pspline_fit` | needs one | 3 | None | None | 54 of 621 NaN |  |
| `pspline_evaluate` | needs one | 2 | n/a | panic | 12 of 480 NaN |  |
| `pspline_fit_gcv` | needs one | 3 | None | None | None |  |
| **clustering.rs** | | | | | | |
| `silhouette_score` | has `try_*` |  | NaN | empty | NaN | changed; was empty / empty / 3 of 12 NaN |
| `silhouette_score_from_distances` | has `try_*` |  | NaN | empty | NaN | changed; was empty / empty / 2 of 12 NaN |
| `calinski_harabasz` | has `try_*` |  | NaN | 0 | NaN | changed; was 0 / 0 / NaN |
| `calinski_harabasz_from_distances` | has `try_*` |  | NaN | 0 | NaN | changed; was 0 / 0 / 0 |
| **cv.rs** | | | | | | |
| `create_stratified_folds` | needs one | 2 | panic | empty | n/a |  |
| `fold_indices` | cannot fail |  | n/a | empty | n/a |  |
| `subset_rows` | cannot fail |  | - | - | - | index contract, panics like a slice |
| `subset_vec` | cannot fail |  | - | - | - | index contract, panics like a slice |
| `metric_rmse` | needs one | 1 | finite | NaN | NaN |  |
| `metric_mae` | needs one | 1 | finite | NaN | NaN |  |
| `metric_r_squared` | needs one | 1 | finite | NaN | NaN |  |
| `metric_accuracy` | needs one | 1 | finite | NaN | finite |  |
| `metric_precision` | needs one | 1 | finite | 0 | finite |  |
| `metric_recall` | needs one | 1 | finite | 0 | finite |  |
| `metric_f1` | needs one | 1 | finite | 0 | finite |  |
| `cv_fdata` | needs one | 2 | panic | 3 of 4 NaN | 18 of 37 NaN |  |
| `cv_fdata_with_metrics` | needs one | 2 | panic | 4 of 5 NaN | 22 of 41 NaN |  |
| `CvSelectionResult::from_search` | cannot fail |  | - | - | - | `None` on mismatched or empty input |
| **depth/band.rs** | | | | | | |
| `band` | has `try_*` |  | NaN | empty | NaN | changed; was panic / empty / finite |
| `modified_band` | has `try_*` |  | NaN | empty | NaN | changed; was panic / empty / finite |
| `modified_epigraph_index` | has `try_*` |  | NaN | empty | NaN | changed; was finite / empty / finite |
| **depth/fraiman_muniz.rs** | | | | | | |
| `fraiman_muniz` | has `try_*` |  | NaN | empty | NaN | changed; was finite / empty / finite |
| **depth/modal.rs** | | | | | | |
| `modal` | has `try_*` |  | NaN | empty | NaN | changed; was panic / empty / NaN |
| `modal_depth_generic` | has `try_*` |  | NaN | 0 | NaN | changed; was finite / 0 / NaN |
| **depth/random_projection.rs** | | | | | | |
| `random_projection_1d_seeded` | has `try_*` |  | NaN | empty | NaN | changed; was finite / empty / finite |
| `random_projection` | has `try_*` |  | NaN | empty | NaN | changed; was finite / empty / finite |
| **depth/random_tukey.rs** | | | | | | |
| `random_tukey_1d_seeded` | has `try_*` |  | NaN | empty | NaN | changed; was finite / empty / finite |
| `random_tukey` | has `try_*` |  | NaN | empty | NaN | changed; was finite / empty / finite |
| **depth/rpd.rs** | | | | | | |
| `rpd_depth` | has `try_*` |  | NaN | empty | NaN | changed; was panic / empty / finite |
| `rpd_depth_1d_seeded` | has `try_*` |  | NaN | empty | NaN | changed; was panic / empty / finite |
| **depth/spatial.rs** | | | | | | |
| `functional_spatial` | has `try_*` |  | NaN | empty | NaN | changed; was finite / empty / finite |
| `kernel_functional_spatial` | has `try_*` |  | NaN | empty | NaN | changed; was finite / empty / finite |
| **detrend/auto.rs** | | | | | | |
| `auto_detrend` | needs one | 1 | finite | 0 | 83 of 997 NaN |  |
| **detrend/decompose.rs** | | | | | | |
| `decompose_additive` | needs one | 1 | finite | finite | 120 of 1441 NaN |  |
| `decompose_multiplicative` | needs one | 1 | finite | finite | 120 of 1441 NaN |  |
| **detrend/diff.rs** | | | | | | |
| `detrend_diff` | needs one | 3 | n/a | finite | 5 of 985 NaN |  |
| **detrend/linear.rs** | | | | | | |
| `detrend_linear` | needs one | 1 | finite | finite | 83 of 997 NaN |  |
| **detrend/loess.rs** | | | | | | |
| `detrend_loess` | needs one | 1 | finite | 0 | 81 of 973 NaN |  |
| **detrend/polynomial.rs** | | | | | | |
| `detrend_polynomial` | needs one | 1 | finite | finite | 84 of 1010 NaN |  |
| **detrend/stl.rs** | | | | | | |
| `stl_decompose_with_config` | needs one | 3 | n/a | finite | 120 of 1925 NaN |  |
| `stl_decompose` | needs one | 3 | n/a | finite | 120 of 1925 NaN |  |
| `stl_fdata` | needs one | 1 | finite | finite | 120 of 1925 NaN |  |
| **distance.rs** | | | | | | |
| `l2_distance_matrix` | needs one | 2 | panic | empty | 22 of 144 NaN |  |
| `euclidean_distance_matrix` | cannot fail |  | n/a | empty | 22 of 144 NaN |  |
| **elastic_regression/logistic.rs** | | | | | | |
| `predict_elastic_logistic` | has `try_*` |  | NaN | empty | NaN | GH #117, tested in `new_data_checks.rs` |
| `ElasticLogisticResult::predict` | has `try_*` |  | NaN | empty | NaN | GH #117, tested in `new_data_checks.rs` |
| `predict_elastic_multinomial` | has `try_*` |  | NaN | empty | NaN | label `usize::MAX`, GH #117, tested in `new_data_checks.rs` |
| `ElasticMultinomialResult::predict` | has `try_*` |  | NaN | empty | NaN | label `usize::MAX`, GH #117, tested in `new_data_checks.rs` |
| **elastic_regression/regression.rs** | | | | | | |
| `predict_elastic_regression` | has `try_*` |  | NaN | empty | NaN | GH #117, tested in `new_data_checks.rs` |
| `ElasticRegressionResult::predict` | has `try_*` |  | NaN | empty | NaN | GH #117, tested in `new_data_checks.rs` |
| **famm.rs** | | | | | | |
| `fmm_predict` | has `try_*` |  | NaN | empty | NaN | GH #117, tested in `new_data_checks.rs` |
| **fdata.rs** | | | | | | |
| `mean` | cannot fail |  | n/a | empty | 1 of 40 NaN |  |
| `center` | cannot fail |  | n/a | empty | 12 of 480 NaN |  |
| `normalize` | cannot fail |  | n/a | empty | 12 of 480 NaN |  |
| `normalize_with_argvals` | needs one | 2 | panic | empty | 1 of 480 NaN |  |
| `norm_lp` | has `try_*` |  | empty | empty | 1 of 12 NaN |  |
| `deriv` | needs one | 1 | 0 | empty | 2 of 480 NaN |  |
| `geometric_median` | needs one | 3 | empty | empty | 1 of 40 NaN |  |
| **function_on_scalar.rs** | | | | | | |
| `predict_fosr` | has `try_*` |  | NaN | empty | NaN | GH #117, tested in `new_data_checks.rs` |
| `FosrResult::predict` | has `try_*` |  | NaN | empty | NaN | GH #117, tested in `new_data_checks.rs` |
| **function_on_scalar_2d.rs** | | | | | | |
| `Grid2d::new` | cannot fail |  | - | - | - | stores its arguments |
| **helpers.rs** | | | | | | |
| `extract_curves` | cannot fail |  | n/a | empty | 1 of 480 NaN |  |
| `l2_distance` | needs one | 2 | panic | 0 | NaN |  |
| `simpsons_weights` | cannot fail |  | n/a | empty | 3 of 40 NaN |  |
| `simpsons_weights_2d` | cannot fail |  | n/a | empty | 120 of 1600 NaN |  |
| `linear_interp` | needs one | 2 | panic | panic | NaN |  |
| `cumulative_trapz` | needs one | 2 | panic | empty | 35 of 40 NaN |  |
| `trapz` | needs one | 2 | panic | 0 | NaN |  |
| `bandwidth_candidates_from_dists` | needs one | 1 | panic | empty | finite |  |
| `quantile_sorted` | cannot fail |  | n/a | NaN | NaN |  |
| `r_squared` | needs one | 1 | finite | NaN | NaN |  |
| `r_squared_adj` | needs one | 1 | finite | NaN | NaN |  |
| `fdata_interpolate` | needs one | 1 | finite | 0 | 2 of 420 NaN |  |
| `gradient_uniform` | cannot fail |  | n/a | empty | 4 of 40 NaN |  |
| `gradient_nonuniform` | needs one | 2 | panic | empty | 3 of 40 NaN |  |
| `gradient` | needs one | 1 | finite | empty | 4 of 40 NaN |  |
| **irreg_fdata/kernels.rs** | | | | | | |
| `mean_irreg` | needs one | 3 | n/a | NaN | NaN |  |
| **irreg_fdata/mod.rs** | | | | | | |
| `IrregFdata::from_lists` | needs one | 2 | panic | finite, 2 inf | 1 of 84 NaN |  |
| **irreg_fdata/smoothing.rs** | | | | | | |
| `integrate_irreg` | cannot fail |  | n/a | empty | 1 of 2 NaN |  |
| `norm_lp_irreg` | has `try_*` |  | n/a | empty | NaN | invalid `p` gives NaN; read, not run |
| `cov_irreg` | needs one | 3 | n/a | 0 | NaN |  |
| `metric_lp_irreg` | has `try_*` |  | n/a | empty | NaN | invalid `p` gives NaN; read, not run |
| `to_regular_grid` | cannot fail |  | n/a | empty | 2 of 70 NaN |  |
| **landmark.rs** | | | | | | |
| `detect_landmarks` | needs one | 3 | empty | empty | empty |  |
| `landmark_register` | has `try_*` |  | finite | empty | 2 of 256 NaN |  |
| `detect_and_register` | has `try_*` |  | finite | empty | 2 of 256 NaN |  |
| **matrix.rs** | | | | | | |
| `FdMatrix::row_to_buf` | cannot fail |  | - | - | - | index contract, panics like a slice |
| `FdMatrix::row_dot` | cannot fail |  | - | - | - | index contract; number of columns only a debug assertion |
| `FdMatrix::row_l2_sq` | cannot fail |  | - | - | - | index contract; number of columns only a debug assertion |
| `FdMatrix::from_dmatrix` | cannot fail |  | - | - | - | copies the matrix |
| `FdMatrix::submatrix` | cannot fail |  | - | - | - | index contract, panics like a slice |
| `FdMatrix::select_rows` | cannot fail |  | - | - | - | index contract, panics like a slice |
| `FdMatrix::select_columns` | cannot fail |  | - | - | - | index contract, panics like a slice |
| `FdCurveSet::from_1d` | cannot fail |  | - | - | - | wraps the matrix |
| **metric/basis_coef.rs** | | | | | | |
| `basis_coef_self` | has `try_*` |  | NaN | empty | 23 of 144 NaN | changed; was empty / empty / 22 of 144 NaN |
| `basis_coef_cross` | has `try_*` |  | NaN | empty | 9 of 108 NaN | changed; was empty / empty / 9 of 108 NaN |
| **metric/deriv.rs** | | | | | | |
| `deriv_self` | has `try_*` |  | NaN | empty | 23 of 144 NaN | changed; was empty / empty / 22 of 144 NaN |
| `deriv_cross` | has `try_*` |  | NaN | empty | 9 of 108 NaN | changed; was empty / empty / 9 of 108 NaN |
| **metric/dtw.rs** | | | | | | |
| `dtw_distance` | needs one | 3 | inf | inf | inf |  |
| `dtw_self` | has `try_*` |  | n/a | empty | 23 of 144 NaN | changed; was n/a / empty / finite, 22 inf |
| `dtw_cross` | has `try_*` |  | n/a | empty | 9 of 108 NaN | changed; was n/a / empty / finite, 9 inf |
| **metric/fourier.rs** | | | | | | |
| `fourier_self` | has `try_*` |  | n/a | empty | 23 of 144 NaN | changed; was n/a / empty / 22 of 144 NaN |
| `fourier_cross` | has `try_*` |  | NaN | empty | 9 of 108 NaN | changed; was empty / empty / 9 of 108 NaN |
| **metric/gak.rs** | | | | | | |
| `gak` | needs one | 3 | n/a | 0 | NaN |  |
| `sigma_gak` | needs one | 1 | n/a | finite | finite |  |
| **metric/hausdorff.rs** | | | | | | |
| `hausdorff_self` | has `try_*` |  | NaN | empty | 23 of 144 NaN | changed; was empty / empty / finite, 22 inf |
| `hausdorff_cross` | has `try_*` |  | NaN | empty | 9 of 108 NaN | changed; was empty / empty / finite, 9 inf |
| `hausdorff_3d` | needs one | 3 | n/a | 0 | inf |  |
| **metric/hshift.rs** | | | | | | |
| `hshift_self` | has `try_*` |  | NaN | empty | 23 of 144 NaN | changed; was empty / empty / finite |
| `hshift_cross` | has `try_*` |  | NaN | empty | 9 of 108 NaN | changed; was empty / empty / finite |
| **metric/kl.rs** | | | | | | |
| `kl_self` | has `try_*` |  | NaN | empty | 23 of 144 NaN | changed; was empty / empty / finite |
| `kl_cross` | has `try_*` |  | NaN | empty | 9 of 108 NaN | changed; was empty / empty / finite |
| **metric/lp.rs** | | | | | | |
| `lp_self` | has `try_*` |  | NaN | empty | 23 of 144 NaN | changed; was empty / empty / 22 of 144 NaN |
| `lp_cross` | has `try_*` |  | NaN | empty | 9 of 108 NaN | changed; was empty / empty / 9 of 108 NaN |
| **metric/soft_dtw.rs** | | | | | | |
| `soft_dtw_distance` | needs one | 3 | n/a | 0 | NaN |  |
| `soft_dtw_distance_generic` | needs one | 3 | n/a | 0 | NaN |  |
| `soft_dtw_divergence` | needs one | 3 | n/a | finite | NaN |  |
| `soft_dtw_self` | has `try_*` |  | n/a | empty | 23 of 144 NaN |  |
| `soft_dtw_cross` | has `try_*` |  | n/a | empty | 9 of 108 NaN |  |
| `soft_dtw_div_self` | has `try_*` |  | n/a | empty | 23 of 144 NaN | changed; was n/a / empty / 22 of 144 NaN |
| `soft_dtw_div_cross` | has `try_*` |  | n/a | empty | 9 of 108 NaN |  |
| `soft_dtw_barycenter` | needs one | 3 | n/a | 0 flags 1 true, 0 false | 1 of 41 NaN flags 0 true, 1 false |  |
| `soft_dtw_barycenter_with_config` | needs one | 3 | n/a | 0 flags 1 true, 0 false | 1 of 41 NaN flags 0 true, 1 false |  |
| **outliers.rs** | | | | | | |
| `outliers_threshold_lrt` | has `try_*` |  | n/a | 0 | NaN | changed; was n/a / 0 / finite |
| `outliers_threshold_lrt_with_dist` | has `try_*` |  | n/a | 0 | NaN | changed; was n/a / 0 / finite |
| `detect_outliers_lrt` | has `try_*` |  | n/a | flags 0 true, 2 false | flags 12 true, 0 false | changed; was n/a / flags 0 true, 2 false / flags 0 true, 12 false |
| **regression.rs** | | | | | | |
| `FpcaResult::project_generic` | has `try_*` |  | NaN | empty | NaN | GH #117, tested in `new_data_checks.rs` |
| `project_scores_generic` | has `try_*` |  | NaN | empty | NaN | GH #117, tested in `new_data_checks.rs` |
| `ridge_regression_fit` | needs one | 3 | empty | empty | empty |  |
| **scalar_on_function/fregre_lm.rs** | | | | | | |
| `predict_fregre_lm` | has `try_*` |  | NaN | empty | NaN | GH #117, tested in `new_data_checks.rs` |
| `predict_curve_generic` | has `try_*` |  | NaN | empty | NaN | GH #117, tested in `new_data_checks.rs` |
| **scalar_on_function/logistic.rs** | | | | | | |
| `predict_functional_logistic` | has `try_*` |  | NaN | empty | NaN | GH #117, tested in `new_data_checks.rs` |
| **scalar_on_function/mod.rs** | | | | | | |
| `FregreLmResult::predict` | has `try_*` |  | NaN | empty | NaN | GH #117, tested in `new_data_checks.rs` |
| `FregreRobustResult::predict` | has `try_*` |  | NaN | empty | NaN | GH #117, tested in `new_data_checks.rs` |
| `FunctionalLogisticResult::predict` | has `try_*` |  | NaN | empty | NaN | GH #117, tested in `new_data_checks.rs` |
| **scalar_on_function/nonparametric.rs** | | | | | | |
| `predict_fregre_np_from_distances` | has `try_*` |  | NaN | empty | NaN | GH #117, tested in `new_data_checks.rs` |
| `predict_fregre_np` | has `try_*` |  | NaN | empty | NaN | GH #117, tested in `new_data_checks.rs` |
| **scalar_on_function/robust.rs** | | | | | | |
| `predict_fregre_robust` | has `try_*` |  | NaN | empty | NaN | GH #117, tested in `new_data_checks.rs` |
| **seasonal/autoperiod.rs** | | | | | | |
| `autoperiod` | needs one | 3 | 1 of 4 NaN | 1 of 4 NaN | 1 of 4 NaN |  |
| `autoperiod_fdata` | needs one | 3 | 1 of 4 NaN | 1 of 4 NaN | 1 of 4 NaN |  |
| `cfd_autoperiod` | needs one | 3 | 1 of 3 NaN | 1 of 3 NaN | 1 of 3 NaN |  |
| `cfd_autoperiod_fdata` | needs one | 3 | 1 of 3 NaN | 1 of 3 NaN | 1 of 3 NaN |  |
| **seasonal/change.rs** | | | | | | |
| `detect_seasonality_changes` | needs one | 1 | empty | empty | finite |  |
| `detect_amplitude_modulation` | needs one | 1 | 0 flags 0 true, 2 false | 0 flags 0 true, 2 false | 40 of 85 NaN flags 1 true, 1 false |  |
| `detect_amplitude_modulation_wavelet` | needs one | 1 | 0 flags 0 true, 2 false | 0 flags 0 true, 2 false | 40 of 84 NaN flags 1 true, 1 false |  |
| `analyze_peak_timing` | needs one | 1 | NaN | NaN | finite |  |
| `classify_seasonality` | needs one | 1 | NaN flags 0 true, 2 false | NaN flags 0 true, 2 false | finite flags 1 true, 1 false |  |
| `detect_seasonality_changes_auto` | needs one | 1 | empty | empty | finite |  |
| **seasonal/hilbert.rs** | | | | | | |
| `hilbert_transform` | cannot fail |  | n/a | empty | NaN |  |
| `instantaneous_period` | needs one | 3 | empty | empty | 80 of 120 NaN |  |
| **seasonal/lomb_scargle.rs** | | | | | | |
| `lomb_scargle` | needs one | 3 | NaN | NaN | 78 of 230 NaN |  |
| `lomb_scargle_fdata` | needs one | 3 | NaN | NaN | 78 of 230 NaN |  |
| **seasonal/matrix_profile.rs** | | | | | | |
| `matrix_profile` | needs one | 1 | n/a | 1 of 3 NaN | finite |  |
| `matrix_profile_fdata` | needs one | 1 | n/a | 1 of 3 NaN | finite |  |
| `matrix_profile_seasonality` | needs one | 1 | n/a | 1 of 2 NaN flags 0 true, 1 false | finite flags 1 true, 0 false |  |
| **seasonal/peak.rs** | | | | | | |
| `detect_peaks` | needs one | 1 | NaN | NaN | finite |  |
| **seasonal/period.rs** | | | | | | |
| `estimate_period_fft` | needs one | 1 | 2 of 4 NaN | 2 of 4 NaN | finite |  |
| `estimate_period_acf` | needs one | 3 | 2 of 4 NaN | 2 of 4 NaN | 2 of 4 NaN |  |
| `estimate_period_regression` | needs one | 3 | 2 of 4 NaN | 2 of 4 NaN | 1 of 4 NaN |  |
| `detect_multiple_periods` | needs one | 3 | empty | empty | empty |  |
| **seasonal/sazed.rs** | | | | | | |
| `sazed` | needs one | 3 | 6 of 8 NaN | 6 of 8 NaN | 4 of 8 NaN |  |
| `sazed_fdata` | needs one | 3 | 6 of 8 NaN | 6 of 8 NaN | 4 of 8 NaN |  |
| **seasonal/ssa.rs** | | | | | | |
| `ssa` | needs one | 3 | n/a | finite | 1 of 124 NaN |  |
| `ssa_fdata` | needs one | 3 | n/a | finite | 1 of 124 NaN |  |
| `ssa_seasonality` | needs one | 1 | n/a | 0 flags 0 true, 1 false | 0 flags 0 true, 1 false |  |
| **seasonal/strength.rs** | | | | | | |
| `seasonal_strength_variance` | needs one | 1 | NaN | NaN | finite |  |
| `seasonal_strength_spectral` | needs one | 1 | NaN | NaN | finite |  |
| `seasonal_strength_wavelet` | needs one | 1 | NaN | NaN | finite |  |
| `seasonal_strength_windowed` | needs one | 1 | empty | empty | finite |  |
| **shapelet/distance.rs** | | | | | | |
| `z_normalize_into` | needs one | 1 | plausible: shorter length used (debug assertion) | unchanged | NaN | read |
| `z_normalize_window` | cannot fail |  | - | - | - | one slice |
| **simulation.rs** | | | | | | |
| `fourier_eigenfunctions` | needs one | 3 | n/a | empty | 2 of 120 NaN |  |
| `legendre_eigenfunctions` | needs one | 3 | n/a | empty | 2 of 120 NaN |  |
| `wiener_eigenfunctions` | needs one | 3 | n/a | empty | 3 of 120 NaN |  |
| `eigenfunctions` | needs one | 3 | n/a | empty | 2 of 120 NaN |  |
| `sim_kl` | needs one | 2 | panic | panic | NaN |  |
| `sim_fundata` | needs one | 3 | n/a | empty | 4 of 160 NaN |  |
| `add_error_pointwise` | cannot fail |  | n/a | empty | 1 of 480 NaN |  |
| `add_error_curve` | cannot fail |  | n/a | empty | 1 of 480 NaN |  |
| **smooth_basis.rs** | | | | | | |
| `bspline_penalty_matrix` | needs one | 1 | n/a | 0 | finite |  |
| `penalty_value_generic` | needs one | 1 | finite | 0 | NaN |  |
| `smooth_basis_gcv` | needs one | 3 | None | None | None |  |
| `smooth_basis_aic` | needs one | 3 | None | None | 49 of 645 NaN |  |
| `basis_nbasis_cv` | needs one | 3 | None | None | 2 of 5 NaN |  |
| **smoothing.rs** | | | | | | |
| `cv_smoother` | needs one | 3 | inf | inf | NaN |  |
| `gcv_smoother` | needs one | 3 | inf | inf | NaN |  |
| `aic_smoother` | needs one | 1 | inf | inf | finite |  |
| `optim_bandwidth` | needs one | 3 | finite, 1 inf | finite, 1 inf | finite, 1 inf |  |
| `knn_gcv` | needs one | 1 | finite | 1 of 2 NaN | 5 of 6 NaN |  |
| `knn_lcv` | needs one | 1 | finite | empty | finite |  |
| **streaming_depth/bd.rs** | | | | | | |
| `FullReferenceState::from_reference` | needs one | 1 | panic | 0 | finite |  |
| **streaming_depth/rolling.rs** | | | | | | |
| `RollingReference::push` | needs one | 1 | panic | panic | finite |  |
| `RollingReference::mbd_one` | needs one | 1 | panic | panic | finite |  |
| **streaming_depth/sorted_ref.rs** | | | | | | |
| `SortedReferenceState::from_reference` | needs one | 1 | panic | 0 | finite |  |
| **tolerance/conformal.rs** | | | | | | |
| `conformal_prediction_band` | needs one | 3 | n/a | None | 3 of 160 NaN |  |
| **tolerance/equivalence.rs** | | | | | | |
| `equivalence_test` | needs one | 3 | None | None | 3 of 165 NaN flags 0 true, 1 false |  |
| `equivalence_test_one_sample` | needs one | 3 | None | None | 3 of 165 NaN flags 0 true, 1 false |  |
| **utility.rs** | | | | | | |
| `integrate_simpson` | has `try_*` |  | NaN | NaN | NaN | changed; was 0 / 0 / NaN |
| `inner_product` | has `try_*` |  | NaN | NaN | NaN | changed; was 0 / 0 / NaN |
| `inner_product_matrix` | has `try_*` |  | NaN | empty | 23 of 144 NaN | changed; was empty / empty / 23 of 144 NaN |
| `compute_adot` | has `try_*` |  | empty | empty | NaN | changed; was empty / empty / 1 of 67 NaN |
| `pcvm_statistic` | has `try_*` |  | NaN | 0 | NaN | changed; was finite / 0 / NaN |
| `rp_stat` | has `try_*` |  | NaN | empty | NaN | changed; was empty / empty / 2 of 4 NaN |
| `knn_predict` | has `try_*` |  | NaN | NaN | 1 of 9 NaN | changed; was 0 / 0 / finite |
| `knn_loocv` | has `try_*` |  | inf | inf | inf | changed; was inf / inf / finite |
| **warping.rs** | | | | | | |
| `normalize_warp` | needs one | 1 | finite | empty | 1 of 40 NaN |  |
| `gam_to_psi` | needs one | 1 | n/a | empty | finite |  |
| `gam_to_psi_smooth` | needs one | 1 | n/a | empty | 0 |  |
| `psi_to_gam` | needs one | 2 | panic | empty | 35 of 40 NaN |  |
| `inner_product_l2` | needs one | 1 | finite | 0 | NaN |  |
| `l2_norm_l2` | needs one | 1 | panic | 0 | 0 |  |
| `inv_exp_map_sphere` | needs one | 1 | finite | empty | NaN |  |
| `exp_map_sphere` | needs one | 1 | finite | empty | 1 of 40 NaN |  |
| `invert_gamma` | needs one | 1 | finite | panic | finite |  |
| `phase_distance` | needs one | 1 | finite | 0 | finite |  |
| **wire.rs** | | | | | | |
| `FdaData::from_curves` | cannot fail |  | - | - | - | stores its arguments |
| `FdaData::from_tabular` | cannot fail |  | - | - | - | stores its arguments |
| `FdaData::add_scalar` | cannot fail |  | - | - | - | stores its arguments |
| `FdaData::add_grouping` | cannot fail |  | - | - | - | stores its arguments |
