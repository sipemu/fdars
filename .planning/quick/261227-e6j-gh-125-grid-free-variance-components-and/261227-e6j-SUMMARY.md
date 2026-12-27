---
quick_id: 261227-e6j
issues: [125]
status: complete
commits: [17b10432]
---

# Summary: GH #125

Measured on 40c655d8 and on the change. All four items were real. Everything is additive; no default result changed.

## Variance components and FPC coefficients

New fields `FmmResult` / `DenseFlmmResult::sigma2_u_l2`, `sigma2_eps_l2` (also in `multi_famm`) and `FosrFpcResult::beta_scores_l2`. They are the old values times `m - 1`, or its root for the coefficients.

The same curves (40 subjects, 5 visits, smooth errors), first component:

| grid | `sigma2_u` | `sigma2_u_l2` | `sigma2_eps` | `sigma2_eps_l2` | `beta_scores` | `beta_scores_l2` |
|---|---|---|---|---|---|---|
| 21 points | 0.0589 | 1.1782 | 0.00464 | 0.0929 | -0.708 | -3.1658 |
| 101 points | 0.0118 | 1.1782 | 0.00093 | 0.0929 | -0.317 | -3.1658 |
| 401 points | 0.0029 | 1.1782 | 0.00023 | 0.0929 | -0.158 | -3.1658 |
| 101 points, t² spacing | 0.0118 | 1.1783 | 0.00093 | 0.0929 | -0.317 | -3.1658 |

- `sigma2_u_l2[k]`: variance between subjects of the integral of b_i(t) φ_k(t).
- `sigma2_eps_l2`: mean over the components of the variance of the integral of ε(t) φ_k(t). For independent errors at each point (variance 0.09) it is 0.0048, 0.0011 and 0.0003 with 21, 101 and 401 points: no
  integral of such errors is independent of the grid. The mean square of `residuals` is 0.084 to 0.086 on all grids. Both are documented.
- On a longer domain the values grow with its length, because they are integrals.

## `fosr_with_argvals(data, predictors, argvals, lambda)`

Minimises the integral of the squared residuals plus `lambda` times the integral of the squared second derivative. Trapezoidal rule and divided differences; private helper `curvature_penalty.rs`. The crate had
penalty matrices only for basis coefficients and for the index.

- The data term must be an integral, too. With equal weights for all points, as in `fosr`, the error on 21 points is 0.073 instead of 0.006 (prototype).
- β(0) for `lambda = 0.1` on 21, 101, 401 points and 101 uneven ones: 0.638, 0.627, 0.626, 0.627. The error decreases with the square of the step. With `fosr` and `lambda = 100`: 1.981, 2.000, 2.000, 2.002 (no
  smoothing on the finer grids).
- On an even grid with step h, a `lambda` of `fosr` corresponds to about `lambda * h^4`.
- Automatic choice: GCV, with the same candidates on every grid. The integrated squared error is about that of `fosr` on even grids (21.2 against 20.3) and lower on the uneven one (18.6 against 24.5).
- Straight lines with a very large `lambda`: `fosr` is off by 0.002 with 1001 and 0.05 with 3001 points (rounding), the new function by 5e-11.
- The time is about the same.

## `fosr_2d_argvals_penalty(data, predictors, grid, lambda_s, lambda_t)`

`fosr_2d` has the same fault and two more, all measured and now documented there:

- The axes are wrong. On 12 x 12 points, `lambda_s = 1e4` leaves a coefficient that varies only along s unchanged (1.000), and `lambda_t = 1e4` flattens it (0.088). On 12 x 9 points it mixes points that are not neighbours, and
  a coefficient can get larger (1.163).
- A negative `lambda` never smooths, because GCV does not count that smoothing uses fewer degrees of freedom.

## `profile_phase1_argvals_penalty(y_curves, predictors, argvals, config)`

**Deviation: not an option in the config.** The existing test `test_profile_effective_n_windows` builds `ProfileMonitorConfig` with a complete literal, so a new field does not compile without a change of
the test. The new function leaves the config as it is. `ProfileChart::argvals_penalty` records the penalty, and `profile_monitor` takes it and the grid from the chart.

Largest difference of T² from 401 points (T² up to 7.4):

| `fosr_lambda` | 21 | 101 | 101, t² spacing |
|---|---|---|---|
| old, 100 | 3.04 | 0.032 | 0.060 |
| old, 1e4 | 2.81 | 1.20 | 2.29 |
| old, 1e6 | 2.90 | 2.84 | 3.22 |
| new, 1e-6 | 0.010 | 0.0005 | 0.0005 |
| new, 1e-4 | 0.044 | 0.0017 | 0.0050 |
| new, 1e-2 | 0.013 | 0.0005 | 0.0087 |
| new, 1 | 0.031 | 0.0011 | 0.038 |
| new, GCV | 0.32 | 0.079 | 0.10 |

With GCV each window selects its own `lambda`, which depends on the number of points.

## Bits

1940 results on both versions are identical: `fmm`, `dense_flmm`, `fosr_fpc` (with and without `argvals`), `fosr`, `fosr_2d`, `profile_phase1`, `profile_monitor`; 2, 3, 21, 30 and 64 points; clean, constant, zero, NaN,
infinite, times 1e150 and times 1e-150. 708 of them are errors with the same text.

## Tests

`tests/grid_free_scales_and_penalties.rs` (15, and one with `serde`) and 4 unit tests. References: closed-form variances of a balanced one-way model, vibration modes of a free beam, polynomials, dense matrices
built in the test, agreement between grids. They use new functions and fields, so they do not compile on 40c655d8; the faults were measured there with a separate program. No existing test was changed.
The tolerance for T² between grids was set from the measured convergence: a first guess of 0.02 with 101 points failed (0.066), so the test uses 201 points (0.017).

## Decisions for the maintainer

1. Defaults in 1.0. Recommended: remove the factor from `sigma2_u`, `sigma2_eps` and `beta_scores`, and make the new penalties the default, with `argvals` as an argument of `fosr`. Each `lambda` must then be converted.
2. `ProfileMonitorConfig`: change the test named above and move the option into the config, or keep the function. Recommended: keep it until 1.0.
3. `fosr_2d`: correct the axes and GCV before 1.0. Recommended, because these are bugs and not a choice of scale.

## Not fixed

- Measured: `peer` with the difference penalty, its default, has the same fault. For a fixed `lambda = 100`, beta(0.25) (truth 1) is 0.870 on 51 and 0.999 on 201 points, and beta(0.75) (truth -1) is -0.842, -0.998 and -0.972 on 201 uneven points.
- Measured: `fosr` with a very large `lambda` loses the straight line to rounding on 1000 or more points (see above).
- Read: `fast_fmm` smooths with a window that is counted in points.
- Read: `DenseFlmmResult` saved by an older version gets an empty `sigma2_u_l2` and NaN for `sigma2_eps_l2` when it is read.

## Gates

- fmt, clippy (`--all-targets --features linalg,parallel`), rustdoc with `-D warnings`, serde check, Rust 1.81 check: passed.
- Lib and integration tests: `linalg` 4864, default 4848 passed, none failed. Doc tests: default 579, `linalg` 580. The `serde` test was run separately with its file: 16 passed.
- pmat: exits with 1, as before, because of 36 findings; none in `fdars-core`, all in directories that the runbook ignores.
