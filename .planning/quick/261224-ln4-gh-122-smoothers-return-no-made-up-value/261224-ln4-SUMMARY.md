---
quick_id: 261224-ln4
issue: 122
status: complete
---
# Summary: GH #122, smoothers return no made-up value

## Items

| # | Real? | Before | Now |
|---|---|---|---|
| 1 | yes | 0 where the weights sum to 1e-10 or less; `cv_smoother` predicted 0 there, so CV chose a bandwidth of 0.001 for points 0.05 apart | compact kernel: `ComputationFailed` with the point; Gaussian: the limit; CV infinite (compact) or nearest neighbour (Gaussian) |
| 2 | yes | absolute 1e-10 for the determinant and, from degree 2, for the pivots | relative limits, same result in all units of `x` |
| 3 | no | - | a curve has weight 1 for itself in `fregre_gkam`, so the weights never all underflow; test added, code unchanged |
| 4 | yes | `scalar_on_shape`: a bad bandwidth gave the response (R2 = 1). `fam`, `fregre_gsam` with `ncomp = 0`: zeros, reached only with a single curve | errors |
| 5 | yes | covariance 0 without a report | `PaceFpcaResult::uncovered_pairs`; `face_covariance`, `mface_covariance`: error |

Siblings fixed: `predict_scalar_on_shape` with the kernel link (training values or the bare score for new curves),
`optim_bandwidth` if no bandwidth has a finite score, the absolute 1e-10 in `knn_gcv`. No change needed: `knn_smoother`,
`smoothing_matrix_nw`, GCV and AIC (every point has its own weight), `weighted_loess` of STL (keeps the value, as Cleveland's code).

## Decisions

- **Error, not NaN**, from the three smoothers: they already return `Result`. Internal callers evaluate at the data points, where a
  compact kernel always has weight, so no model gets a new error.
- **Gaussian limit of local fits** is the polynomial through the nearest points, not the nearest value. It extrapolates.
- **PACE keeps 0 and reports it** (the struct is `non_exhaustive`). **FACE returns only a matrix**, so there it is an error.

## Evidence

- `tests/smoothers_without_data.rs`: 23 tests. 21 of the first 22 failed on d0ba5898, all but the one for `fregre_gkam`. The
  parabola test was added later and not run there. The FACE test was run there with a wrong expected point; the old code gave `Ok`.
- 2455 random fits against exact arithmetic: compact kernels within 6e-7, Gaussian within 3e-4 (far extrapolation of
  degree 3; degrees 0 to 2 within 8e-6).
- 2584 results before and after: 507 differ, 212 of them on grids of unit range or larger. All bandwidth selections, `fam`, `fregre_gsam`,
  `fregre_gkam`, `fregre_np_*`, `history_index`, Karcher means, PACE and FACE are identical.
- Not bit-identical although right before: 121 values in 11 local fits, by 7e-14 or less (index and day grids).
- Unit tests of `optimal_design.rs` build `PaceFpcaResult` literally and needed the new field.

## Not fixed

- PACE and FACE report a pair only if all Gaussian weights are 0, from about 38 bandwidths. In a shorter gap the covariance is that
  of the nearest observations and is not reported (measured: gap of 30 bandwidths). Results there are unchanged.
- `scalar_on_shape`: new curves are aligned to the final beta without centring, training curves are not. Predictions for the training
  curves differ from the fitted values by 0.7 to 1.4 for responses from 5 to 16 (measured, identity link).
- `concurrent_regression` (pointwise OLS) and `fregre_basis_cv` use the absolute pivot limit 1e-10 in `solve_gaussian` (read).
- `helpers::gaussian_kernel` is 0 for a bandwidth below 1e-15; `history_index` drops a lag with a sum of squares below 1e-15 (read).
- `mean_irreg` and `cov_irreg` give NaN where Gaussian weights underflow, and use sums that are almost 0 (read).

## Commit and gates

Commit 5a28f4c5. On the final code: fmt, clippy (all targets, `linalg,parallel`), all lib and integration tests (`linalg`: 4634,
default: 4619, 0 failed), doc tests (547 and 548), rustdoc with `-D warnings`, `serde` check, Rust 1.81 check, pmat (no finding in
`fdars-core`; the 36 others are in `benchmarks/` and `validation/`).
