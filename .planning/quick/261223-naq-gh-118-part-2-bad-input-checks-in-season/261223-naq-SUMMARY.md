---
quick_id: 261223-naq
issue: 118
part: 2
status: complete
---
# Summary: GH #118 part 2, bad-input checks

Scope: every "needs one" row of the triage table in the part 1 summary (261223-l4x, section A) in
seasonal, matrix profile, detrend/STL, basis, smooth_basis, smoothing, cv, helpers, fdata,
irreg_fdata, simulation, streaming_depth and tolerance. Same convention as part 1: a function without
`Result` returns NaN of the usual shape on invalid input, a function with `Option` returns `None`,
and each has a `try_*` version with an `FdarError` that names the parameter.

106 of the 173 open rows now have a `try_*` version (108 new functions). The other 67 are part 3 (list below).

## The two reported bugs

**Uneven grids.** A sine of period 2.5 on [0, 10], 200 points `t = 10 u^1.5`, on f94499c1:

| Method | Period | Now |
|---|---|---|
| `estimate_period_fft` | 2.01 | NaN / error |
| `estimate_period_acf` | 2.11 | NaN / error |
| `autoperiod`, `cfd_autoperiod` | 2.01 | NaN / error |
| `sazed` | 2.00 | NaN / error |
| `estimate_period_regression`, `lomb_scargle` | 2.5 | unchanged |

On a grid whose step changes once, the FFT gave 5.0. All FFT, autocorrelation, Hilbert, wavelet and
moving-window functions had the assumption and now check it. A point may be up to 1/5 of a step
from its even position, so rounded times and calendar months pass. The docs point to `lomb_scargle` for
uneven grids.

**NaN data.** `smooth_basis` and `fourier_fit` returned `Ok`, `pspline_fit` `Some`, with a NaN fit for the bad
curve and NaN GCV, AIC and BIC. They now give an error or `None`.

Both known-answer tests were run on f94499c1 in a worktree and failed there
(`fft on the uneven grid: 2.01...`, `smooth_basis: ... got Ok`).

## Results that change for valid input

- **`cov_irreg`** gives NaN, not 0, at points without observations near them, as `mean_irreg` already
  did. `pace_fpca` keeps its 0 through an internal variant; `face_covariance` is not affected.

Input that was accepted and is now rejected, because the result was not meaningful:

- `basis_to_fdata*` with more or fewer coefficients than basis functions (was truncated).
- `pspline_evaluate` outside the fitted domain (B-splines fall to 0 there).
- `penalty_value_generic` with a matrix larger than the coefficients (used its corner).
- `estimate_period_acf` with `max_lag < 4`; `ssa` with `n_components = 0`; `n_harmonics = 0`.
- `detect_peaks` with an invalid `smooth_nbasis` (used the unsmoothed curve).
- `select_basis_auto` with a criterion outside 0..=2 (was BIC).
- `pspline_fit` with negative `lambda` or a penalty order of at least the number of basis functions.
- Infinite bandwidths in the kernel smoothers; negative bandwidths in `mean_irreg` and `cov_irreg`.
- Precision, recall and F1 without data: NaN, were 0.

## Results that cannot be NaN

| Function | Value for invalid input |
|---|---|
| `detect_multiple_periods`, `detect_seasonality_changes*`, `instantaneous_period`, `seasonal_strength_windowed`, `matrix_profile` | empty; period and strengths NaN |
| period estimates | NaN, confidence 0 |
| amplitude modulation, `classify_seasonality` | `is_seasonal = false`, class `NonSeasonal`, strengths NaN |
| `matrix_profile_seasonality` | `(false, NaN, 0)` |
| `ssa_seasonality` | `(false, 0, 0)` |
| `ssa` | `n_components = 0`, trend = the values (pinned) |
| `detect_peaks` | no peaks, mean period NaN |
| `select_fourier_nbasis_gcv` | `min_nbasis` (pinned) |
| `select_basis_auto` | score infinity, `edf` NaN, no coefficients |
| `basis_nbasis_cv` | infinite scores, first candidate (pinned); `None` for NaN data |
| `knn_gcv` | `optimal_k = 1` with NaN errors |
| `knn_lcv` | 0 neighbours |
| `cv_smoother`, `gcv_smoother`, `aic_smoother` | infinity, as before for other invalid input |
| `create_stratified_folds`, folds of `cv_fdata` | `usize::MAX` for every curve |

## Conflicts with existing tests

The tests were not changed. The old function keeps the pinned result, the `try_*` version gives the
error:

| Function | Pinned result |
|---|---|
| `ssa`, NaN or invalid window | trend = the values |
| `detrend_loess`, invalid bandwidth or fewer than 3 points; `detrend_polynomial`, non-finite grid | zero trend, now with `rss` NaN |
| `decompose_*`, non-finite grid or invalid period; STL, `s_window = 0` | their previous fallback |
| `bspline_penalty_matrix`, one point, `nbasis < 2` or `lfd_order >= order` | zeros |
| `fourier_basis` on one point | constant column 1 |
| `basis_to_fdata`, `geometric_median`, `deriv`, no data or, for the median, a wrong size | empty |
| `deriv`, one point (used by the elastic functions) | 0 |
| `select_fourier_nbasis_gcv`, `select_basis_auto`, `basis_nbasis_cv` | see above |
| `optim_bandwidth`, invalid range | default range |
| `nadaraya_watson`, NaN in `y` | `Ok` with NaN |
| streaming depths, fewer than 2 reference curves | 0 |
| `RollingReference::push`, `IrregFdata::from_lists`, wrong lengths | panic, documented |

## Verification

- **Valid input is bit-identical.** A temporary probe hashed the output of 366 calls on f94499c1 and on
  the final code: no difference, with default features and with `linalg`. It is not committed.
- **Tests.** `tests/bad_input_checks_part2.rs` (24). All runs are on 951645e0, no failures:

| Run | default features | `--features linalg` |
|---|---|---|
| all lib tests | 3734 passed | 3741 passed |
| doc tests of the affected modules | 242 passed | 242 passed |
| all 28 integration files | 728 passed | 736 passed |

- `cargo fmt --check`, clippy (`--all-targets --features linalg,parallel -- -D warnings`), `cargo doc`
  with `-D warnings` (default and `linalg`) and `cargo check --features serde` are clean. `pmat` has no
  finding in `fdars-core`.
- The first full run found a regression: `deriv` gave NaN for one point, which the elastic functions
  rely on (`constrained_with_landmarks_on_tiny_grid_does_not_panic`). Fixed in 951645e0.
- `deriv` now gives NaN on a grid of the wrong length, and `srsf_transform` (part 3) with it.

Commits: 115664d2, 5cfc7bb5, 207ab7a0, 72249d36, 13e4fa3f, 720e808f, a9eae205, 951645e0.

Not covered by the probe: `cov_irreg` at points without observations, the one intended change.

## Noticed, not fixed

- `decompose_*` ignore `trend_method` and raise the bandwidth to at least 0.3; STL ignores `l_window`.
- `nadaraya_watson` and `local_linear` give 0 where all kernel weights are 0.
- The kernel model in `scalar_on_shape` falls back to the response, and `additive` to zeros, if the
  smoother gives an error.
- `r_squared_adj` returns the plain R² if n <= p + 1 (`try_r_squared_adj` gives an error).
- `gradient` gives 0 at repeated points.
- PACE and `face_covariance` use a covariance of 0 where there are no observations.
- `add_error_pointwise` and `add_error_curve` panic for a NaN standard deviation.
- The classification metrics count a label of -1 as class 0.
- `conformal_prediction_band` uses the largest score if the calibration set is too small for the
  coverage.
- `RollingReference::new` with capacity 0 panics.

## Left for part 3

67 rows: `alignment/` (43, including `srsf`, `tsrvf`, `karcher_mean*`, elastic distances, quality and
`*_generic`), `warping.rs` (10), DTW, soft-DTW, GAK and Hausdorff-3D functions (9),
`detect_landmarks`, `l2_distance_matrix`, `ridge_regression_fit`, `z_normalize_into`,
`directional_derivative`. Also still open from part 1: `landmark_register` and
`detect_and_register` return finite curves on a grid mismatch.
