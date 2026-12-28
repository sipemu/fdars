---
quick_id: 261227-wzj
issues: [146, 148, 149]
status: complete, one item of GH #146 open for a decision
commits: [d85ccf0b, 50901db4, 9546b5f2, 102a3866]
---

# Summary: GH #146, #148 and #149

Baseline fa016b12. New tests: `density_round_trip` (6), `wcr_weighting` (5, 6 with serde), `input_checks_grids_and_weights` (13), 4 unit tests. No existing test changed.

## #146

Real. Three causes for the lost steep density: Simpson's rule on `exp(ψ)` with values up to 1e20 in the outer intervals; a distribution function that ends beside 1 on coarse grids; one that reaches 1 by rounding before the last point.

| round trip, largest error | before | after |
|---|---|---|
| normal sd 0.05, 201 points, 201 quantiles | 6.65 | 0.67 |
| same, 2001 / 20001 | 6.98 | 0.008 |
| half normal sd 0.2, 201 / 201 | 77.8 | 0.044 |
| exponential rate 20, 201 / 201 | 199 | 0.61 |
| beta(2, 2) + 0.01, 201 / 201 | 0.70 | 0.065 |
| normal sd 0.05 + 0.01, 201 / 201 (worse) | 2.05 | 3.65 |

What is left is resolution: ψ does not show the shape between two quantiles. Documented at `inverse_lqd`.

Monotone distribution function in `lqd_transform`: a running minimum from the end, not the suggested running maximum. The total stays; the dip comes from the trapezoidal value in the middle of a pair, which is lowered to the Simpson value at its end.

Bit comparison: `lqd_transform` changes in about half of the cases, in most only the last value; `inverse_lqd` only where ψ changes by more than ln 2 in an interval.

### Open: quantile functions (`wasserstein2_distance`, `wasserstein_barycenter`, Fréchet functions)

d85ccf0b also changed these; 9546b5f2 takes that back, they have the bits of fa016b12. Three existing tests pin `frechet_anova` on 20 points at the statistic 1173.21 (`golden_frechet_anova_parallel`, `golden_frechet_anova_below_threshold`, `frechet_anova_permutation_scaffold_bit_identical`).
The value from exact quantile functions is 16331.9.

| version | statistic, 20 points | golden tests |
|---|---|---|
| now: may decrease, last quantile before the end of the grid | 1173.21 | pass |
| running maximum | 1173.21 | pass |
| running minimum | 1175.08 | fail |
| running minimum, last quantile at the end of the grid, total 1 | 14439.09 | fail |

The running maximum passes but makes the barycenter of normal densities with sd 0.05 worse: distance of the distribution functions from the truth 0.197 instead of 0.068 on 41 points (running minimum 0.053). So it is not used.
The last version also reduces the error of the barycenter of a normal density with sd 0.05 on 2001 points from 4.6 to 0.03.

## #148

`WcrConfig::weighting`, default `Simpson`, bits unchanged. `Equal` gives the PLS and PCR of the curves themselves for an orthonormal transform (checked against Krylov space and eigenvectors, 1e-9). Squared prediction error Simpson / equal, 24 settings with 100 data sets each, geometric mean (range):

| components | 1 | 2 | 3 | 5 | 8 | best |
|---|---|---|---|---|---|---|
| PCR | 1.04 (0.67-1.56) | 1.21 (0.77-2.87) | 1.37 (0.83-3.68) | 1.38 (1.00-3.77) | 1.30 (1.00-3.29) | 1.34 (1.00-3.29) |
| PLS | 1.07 (0.58-1.97) | 1.32 (0.91-2.94) | 1.17 (0.85-1.63) | 1.03 (0.89-1.22) | 0.99 (0.92-1.02) | 1.24 (0.89-2.28) |

Prediction uses the stored coefficient weights and does not need the choice, so the result does not record it.

## #149

1. `gradient`: real below steps of 1e-12, relative limit added. Same limit in `iterative_shift_registration`, the exponential-family template check and `sobolev_least_squares_score`.
2. `user_weights` and negative distances: real, errors now (NaN without `Result`).
3. Repeated points: real for clustering, L2, hshift, `CurveLp`, geometric median, `deriv` of order 0 and of order 2 and above. `deriv` of order 1 converges (error 0.004 with 801 points, as without the repeat) and stays.
4. Anomaly: calibration part solved by ea756b4e (#169, #170). Test curve with NaN: not flagged with 5 calibration curves, flagged with 30; now an error.
5. `RollingReference::push` unchanged.

## Found, not fixed

- `kernel_classify_from_distances` accepts negative distances (measured; the sign has no effect because they are squared).
- `lomb_scargle` for a time span below 1e-10: period 100 times the span instead of 0.2 times for a span of 1e-12 (measured; absolute limit on the span).
- `landmark_register` for a time span of about 1e-15 differs from other units (measured; absolute limit 1e-15).
- `gradient` on uneven grids with steps below about 1e-154 gives NaN, because products of steps underflow (measured at 1e-300; was a wrong number).
- Absolute limits of 1e-15 in the WhiteNoise covariance and in seasonal slopes, `psi_to_warp` in `conformal/partial.rs` without a guard for decreasing sums, unclear SVD message of `funfem_cluster` for repeated points (the last measured, others only read).

## Gates (on the final code)

Lib and integration tests: linalg 4937, default 4921, none failed. Doc tests: 580 and 579. fmt, clippy, rustdoc, serde, Rust 1.81: clean. pmat: 36 known findings, none in fdars-core.
