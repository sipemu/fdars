---
quick_id: 261223-qhd
issue: 118
part: 3
status: complete
---
# Summary: GH #118 part 3, bad-input checks

Scope: the 67 rows of the part 1 triage table (261223-l4x, section A) that part 2 left open, in
alignment, warping, the DTW family, landmarks and five single functions, plus `landmark_register` and
`detect_and_register`. Same convention: a function without `Result` returns NaN of the usual shape on
invalid input, and has a `try_*` version with an `FdarError` that names the parameter.

64 new `try_*` functions. The checks run once at the public entry, for a set of curves once per
matrix. Loops call unchecked kernels, so the dynamic program and the pairwise loops do no new work.

Beyond the table: the elastic functions that return `Result` were swept with one NaN in one curve. 47 of
53 calls answered `Ok`, most with plausible numbers; they now give an error (list in the CHANGELOG).
They also reject a grid that is not strictly increasing, and those that compute a Karcher mean
reject `max_iter = 0`.

## Examples of what changed (4 curves on 21 points, one NaN; old code run on 407f5ba7)

| Call | Before | Now |
|---|---|---|
| `elastic_distance`, NaN in one curve | 2.03 (0.24 without the NaN) | NaN |
| `phase_distance_pair`, NaN / decreasing grid | 1.33 / 0 | NaN |
| `karcher_mean`, NaN in one curve | finite mean | NaN |
| `karcher_mean`, `max_iter = 0` | starts 0.41, 7.48, 6.48; the curves stay below 1.2 | NaN |
| `soft_dtw_distance` / `_divergence`, empty series | 0 / 15.2 | NaN |
| `gak`, `sigma = 0` | 0 | NaN |
| `landmark_register`, grid one point short | finite curves | NaN |
| `karcher_median`, NaN in one curve | `Ok` | error |

## Results that change for valid input

None. Input that was accepted and is now rejected, because the result was not meaningful:

- `max_iter = 0` in `karcher_mean*`, `tsrvf_transform*` and the functions that compute a Karcher mean.
- A negative `lambda`, which meant no penalty (`elastic_align_pair` still accepts it, see below).
- `sigma_gak` of one curve gave 1. The Gram matrix of one curve still uses 1.
- `invert_gamma` of a decreasing or constant warp; `psi_to_gam` of ψ = 0.
- `ridge_regression_fit` with a negative `lambda`; where it reports an `error`, intercept and R² are NaN,
  not 0.
- `soft_dtw_barycenter` with an invalid `gamma` gave the pointwise mean.
- Grids that decrease or repeat points in the alignment and warping functions.

## Results that cannot be NaN

| Function | Value for invalid input |
|---|---|
| `karcher_mean*`, `tsrvf_*`, `soft_dtw_barycenter*` | `converged = false`, `n_iter = 0` |
| `diagnose_pairwise` | `flagged = true`, one issue with the reason |
| `detect_landmarks` | empty, as for a curve without landmarks; only `try_detect_landmarks` tells |
| `ridge_regression_fit` | `error` with the reason |
| `detect_and_register` | no landmarks |

## Conflicts with existing tests

The tests were not changed. The old function keeps the pinned result, the `try_*` version gives the error:

| Function | Pinned result |
|---|---|
| `elastic_align_pair`, negative `lambda` | the result for 0 (`negative_lambda_runs_the_unpruned_fill`) |
| `elastic_align_pair*`, curves of different lengths | identity warp, NaN curve and distance (issue #114 tests) |
| `elastic_align_pair_constrained_with_config`, NaN in a curve | `Ok` (`with_config_rejects_bad_input`), now with a NaN warp, curve and distance |
| `elastic_align_pair_constrained` on fewer than 2 points, no landmarks | not NaN |
| `pairwise_consistency`, fewer than 3 curves | 0 |
| `landmark_register`, `detect_and_register`, grid of the wrong length | identity warps, now with NaN curves |
| `landmark_register`, landmarks for another number of curves | curves unchanged, identity warps |
| `detect_landmarks`, fewer than 3 points or lengths that differ | empty |

So `landmark_register` still returns the unchanged curves in one invalid case, and `elastic_align_pair`
still answers for a negative `lambda`.

## Verification

**Bit-identity on valid input.** A temporary test printed the bits of 3319 results (3328 with `linalg`)
before (407f5ba7) and after the change, with the default alignment settings and with
`WarpOptimConfig::legacy()`, on uniform and non-uniform grids. Seven lines differ, all of them `sigma_gak`
of a single curve (1 before, NaN now). `sigma_gak` of several curves has the same bits. The fdasrvf
reference and pinned-value tests pass unchanged. The last edits after this comparison changed only doc
comments and re-exports in `prelude.rs`.

**Benchmark** (`alignment_benchmarks`, one thread, optimised build, binaries before and after). The machine
was busy (load 10 to 17), so wall times spread by a factor of 2 and more. Best of three alternating runs:

| Benchmark | Before | After | Instructions executed |
|---|---|---|---|
| `elastic_align_pair/m/100` | 4.88 ms | 5.03 ms | +0.006 % |
| `elastic_align_pair/m_band0.1/50` | 0.386 ms | 0.403 ms | +0.03 % |
| `elastic_align_pair/m_band0.1/100` | 1.45 ms | 2.14 ms | +0.01 % |
| `elastic_self_distance_matrix/n/50` | 1991 ms | 1713 ms | +0.003 % |
| `elastic_self_distance_matrix/n_band0.1/50` | 537 ms | 816 ms | +0.009 % |
| `karcher_mean/n20_m50` | not measured | not measured | +0.004 % |

The wall times are not conclusive: two of 13 benchmarks were 1.5 times slower, others up to 14 % faster.
The instruction counts do not depend on the load and repeat to 0.03 %. The new code does the same work, so
the two slow values are noise. A run on an idle machine was not possible.

**Gates**

| Gate | Result |
|---|---|
| Lib tests, default / `linalg` | 3734 / 3741 passed, 0 failed, 9 ignored (default) |
| All 29 integration files, default / `linalg` | 748 / 756 passed, 0 failed |
| Doc tests, default / `linalg` | 540 / 541 passed, 0 failed, 5 ignored |
| New file `tests/bad_input_checks_part3.rs` | 20 tests, included above |
| `cargo fmt --check`, clippy `--all-targets --features linalg,parallel -D warnings` | clean |
| `cargo doc`, warnings as errors, default / `linalg` | clean |
| `cargo check --features serde` | clean |
| `pmat quality-gate` | no finding in `fdars-core`; 36 in `benchmarks/` and `validation/`, which CI ignores |

The first full default run had one failing doc example (`soft_dtw_distance_windowed`, a slip of a rename in
this task). It was fixed and all doc tests were run again. The commits were not built one by one, only the
final state.

## Commits

- eace9c22 DTW, GAK, Hausdorff, L2 distance, ridge and autodiff functions
- ec420e78 warp and sphere functions
- 787a4b19 elastic alignment and landmark functions
- 14b37320 tests and CHANGELOG

## Triage table, rechecked

A script listed every `pub fn` that takes data, returns neither `Result` nor has a `try_*` version of the
same name. Of the 173 "needs one" rows, 171 have a `try_*` version now. The other two,
`LinSpline::eval` and `LinSpline::pos_sq_integral`, are visible only inside `alignment::sparse`; its
callers check the data. What remains are the "cannot fail" rows and accessors, with one correction:

- **`add_error_pointwise` and `add_error_curve` can fail.** They panic for a NaN or infinite `sd`, return no `Result`
  and have no `try_*` version. They are the only public data functions left in this state.
- By contract a wrong index panics as for a slice: the `FdMatrix` row and column functions,
  `subset_rows`, `subset_vec`. `FdMatrix::row_dot` and `row_l2_sq` check the number of columns only in
  debug builds. Constructors that store their arguments (`KarcherMeanResult::new`, `SparseCurve::new`,
  `Grid2d::new`, `FdaData::from_*`, `add_scalar`, `add_grouping`) check nothing.
- `RollingReference::new(0, _)` panics (documented as a minimum of 1).

## Noticed, not fixed (parts 1 to 3)

Lines in `fdars-core/src`, on the final code. **W** = wrong or misleading result on valid input.

Wrong or misleading on valid input:

- **W** warping.rs:475 `phase_distance`, `warp_complexity`: assume a uniform grid. The identity warp
  has distance 0.34 on the grid t = u², not 0.
- **W** alignment/quality.rs:105 `warp_smoothness`: same; 4.0 for the identity warp on that grid, not 0.
- **W** alignment/karcher.rs:52 `sqrt_mean_inverse`: same assumption in the centring of the Karcher mean.
  `karcher_mean` of three equal curves on
  t = u² (sin 6t, 51 points) has a mean that is off by up to 1.97 and warps off by up to 0.52; the pairwise
  alignment of the same curves is exact.
- **W** alignment/tsrvf.rs:75, 284, 507: smooths on a uniform time axis whatever `argvals` is; the largest
  tangent value goes from 0.35 on a uniform grid to 5.75 on t = u².
- **W** landmark.rs:215 `detect_zero_crossings` and landmark.rs:234 `detect_inflections`: miss a crossing
  that falls exactly on a grid point.
- **W** warping.rs:215 `psi_to_gam`: the warp can decrease for a ψ with a spike, e.g. [0, 1, 0.67, 0.67, 0.67].
- **W** landmark.rs:421 `detect_and_register`: if one curve has no landmark of the kind, no curve is
  registered, without notice.
- **W** classification/fit.rs:431 `ClassifFit::predict_from_scores`: ignores covariates, so explanations of
  classifiers do too.
- **W** classification/cv.rs:278, 306 `fclassif_cv`, "lda" and "qda": predict class 0 for a fold with a
  singular covariance.
- **W** classification/kernel.rs:11 `argmax_class`, used by `fclassif_kernel` and
  `kernel_classify_from_distances`: the last class if all weights underflow.
- **W** scalar_on_function/additive.rs:646 `gkam`: a curve's own response as its smooth if all weights
  underflow.
- **W** explain/shap.rs:335 `friedman_h_statistic` (linear): the partial dependences omit the scalar
  covariates, the mean of the fitted values includes them. H² is 0.999 instead of 0 for a model
  without interaction and one covariate. Part 1 named the logistic version;
  its code passes the covariates.
- **W** clustering.rs:1146, 1222 `calinski_harabasz`: counts unused label numbers as clusters.
- **W** clustering.rs:903, 1006 `silhouette_score`: 1 for a cluster of one curve; scikit-learn gives 0.
- **W** depth/spatial.rs:144, 270 `functional_spatial`, `kernel_functional_spatial`: skips terms with negative Simpson weights, which
  occur on strongly non-uniform grids.
- **W** detrend/decompose.rs:100, 124, 192, 216 `decompose_*`: ignore `trend_method`; line 144 raises the
  bandwidth to at least 0.3.
- **W** detrend/stl.rs:62, 209, 241: STL ignores `l_window` (documented).
- **W** famm.rs:43, 45 `fmm`, `dense_flmm`: `sigma2_eps` and `sigma2_u` depend on the number of grid points
  (documented).
- **W** smoothing.rs:132, 208 `nadaraya_watson`, `local_linear`: 0 where all kernel weights are 0.
- **W** irreg_fdata/smoothing.rs:287, pace_fpca.rs:487: PACE and `face_covariance` use a covariance of 0 where
  there are no observations.
- **W** tolerance/conformal.rs:157 `conformal_prediction_band`: uses the largest score if the calibration
  set is too small for the coverage, so the coverage is not reached.

Only for invalid or degenerate input, or by design:

- simulation.rs:573, 606 `add_error_*`: panic for a NaN or infinite `sd`.
- metric/lp.rs:84, 120 `lp_self`, `lp_cross`: accept a decreasing grid.
- fdata.rs:462 `depth_based_median`, fdata.rs:518 `trim_mean`: `Ok` with a plausible curve for data with NaN.
- depth/extremal.rs:144, depth/erl.rs:142, depth/tvd.rs:219 `extremal_depth`, `extreme_rank_length_depth`,
  `total_variation_depth`: use the first data set only for its shape.
- cv.rs:260, 288, 328: the classification metrics count a label of -1 as class 0.
- `fclassif_cv` with an unknown method: error rate 1 (pinned by a test).
- elastic_regression/scalar_on_shape.rs:211: the kernel model falls back to the response if the smoother
  gives an error; scalar_on_function/additive.rs:270 to zeros.
- helpers.rs:578 `r_squared_adj`: plain R² if n <= p + 1 (documented; `try_r_squared_adj` gives an error).
- helpers.rs:1394 `gradient`: 0 at repeated points (documented).
- streaming_depth/rolling.rs:67 `RollingReference::new`: panics for capacity 0.
- explain/importance.rs:60, 165, explain_generic/importance.rs:26: permutation importance has no
  parameter for covariates.
- warping.rs:95 `normalize_warp`: an interior value above the end of the domain moves the end point above it.
- warping.rs:323 `inv_exp_map_sphere`: zeros for antipodal points, where the map is not defined.
- alignment/nd.rs:578 `elastic_align_pair_nd`: uses only the first curve of each set (documented).
- alignment/differentiable.rs:132 `amplitude_distance_at_warp_generic`: uniform grid only (documented).
- `ridge_regression_fit` with fewer rows than parameters: integer overflow in the dependency
  (anofox-regression 0.4.0, ridge.rs:383). Panics in debug builds; in release builds only unused
  statistics are affected.

Resolved in part 3: the finite curves of `landmark_register` and `detect_and_register` on a grid mismatch.
