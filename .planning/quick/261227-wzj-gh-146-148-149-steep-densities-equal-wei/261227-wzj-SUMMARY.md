---
quick_id: 261227-wzj
issues: [146, 148, 149]
status: complete
commits: [d85ccf0b, 50901db4, 9546b5f2, 102a3866, 2a07f018, 268eec1f]
---

# Summary: GH #146, #148 and #149

Baseline fa016b12. New tests: `density_round_trip` (9), `wcr_weighting` (5, 6 with serde), `input_checks_grids_and_weights` (13), `limits_in_units_of_time` (8), 4 unit tests. Existing tests: only the pinned values of three golden tests of `frechet_anova`, as allowed in the second brief.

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

### Quantile functions (`wasserstein2_distance`, `wasserstein_barycenter`, Fréchet functions)

First taken back (9546b5f2), because three golden tests pin `frechet_anova` on 20 points at 1173.21; applied in 2a07f018 after the second brief allowed new pinned values. The value from exact quantile functions is 16331.9.

| version | statistic, 20 points |
|---|---|
| before: may decrease, last quantile before the end of the grid | 1173.21 |
| running maximum (barycenters of steep densities 3 times worse, not used) | 1173.21 |
| running minimum | 1175.08 |
| now: running minimum, last quantile at the end of the grid, total 1 | 14439.09 |

101 points: 10567 before, 16068 now. 1001 points: 16376 and 16366. The new pinned values are from a sequential build; default, `linalg` and sequential builds with and without `linalg` have the same bits. The asymptotic p-value is now 0 (below the smallest f64), so this pin says less than before.

Comparison with exact quantile functions: 8 shapes (normal, with floors 1e-6 and 0.01, triangle, box, two bumps, exponential to both sides; five of them with zeros), 6 widths from 0.01 to 0.5, 9 grids of 20 to 1001 points, two of them uneven. 432 cases per function.

| function | changed | better | worse by more than 5 % | summed error before | after |
|---|---|---|---|---|---|
| distance | 265 | 197 | 48 | 12.6 | 2.0 |
| barycenter, mean | 280 | 273 | 1 | 30.4 | 2.6 |
| variance (relative) | 292 | 280 | 7 | 6076 | 159 |
| global regression, inside | 282 | 271 | 5 | 34.1 | 3.3 |
| global regression, extrapolation | 279 | 227 | 28 | 29.3 | 3.4 |
| local regression | 282 | 271 | 7 | 38.5 | 3.1 |

Largest losses: distance 0.033 -> 0.051 (two bumps of width 0.01, 60 points), 0.023 -> 0.041 (exponential 0.01, 21 points), 0.012 -> 0.024 (box, 20 points); variance 16 % -> 23 % (exponential 0.05, 201 points); extrapolation 0.027 -> 0.038. They are on grids that do not resolve the density or its jump; the errors before cancelled by chance.

Ending the quantiles at the support instead of the grid was tried and is much worse for barycenters (summed error 30.8).

Found on the way: extrapolation beyond the grid clamps several quantiles to its end. A slope of 0 between them gave a density of up to 1996 at the end and nearly 0 elsewhere. This existed at the start of the grid before, and the new last quantile would have added it at the end. Both fixed (`merge_end_values`).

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

## #149, second part: limits in units of time

Measured with times multiplied by powers of 2, where a right result keeps its bits.

| function | wrong for | before | now |
|---|---|---|---|
| `lomb_scargle` | span below 1e-10 | period 28147 instead of 1.25 (unit 2^-48) | 1.25 |
| `landmark_register` | landmarks closer than 1e-15 | warp 0 instead of 0.35 | 0.35 |
| white noise, Matérn | points closer than 1e-15 | variance everywhere | as in other units |
| amplitude trend | span of about 1e-6 | 0 instead of 0.20 and 0.59 | right |
| `autoperiod` | span below about 1e-8 | confidence 0.125 instead of 0.156 | right |
| ACF and regression period | period below 1e-15 | frequency 0 | right |
| FFT period, `sazed` | period above 1e15 | infinite, NaN | right |
| `gradient`, uneven | steps below 1e-154, above 1e154 | NaN | right |

- `linear_slope` in `seasonal/mod.rs` is only used with cycle numbers, so its limit is not wrong and stays.
- `psi_to_warp`: shown with `partial_conformal_predict`: 1 of 224 accepted warps decreases for moderate warps, 17 of 269 for steep ones, by up to 0.01. Not fixed, see below.
- `kernel_classify_from_distances`: a negative distance is an error. `funfem_cluster`: names `argvals`.
- Bits: 1986 comparisons (12 grids, 8 kinds of data including NaN, infinite, constant, 1e150, 1e-150): only the texts of the `funfem_cluster` errors changed.

## Open: decreasing warps in `phase_accepted`

A running minimum in `psi_to_warp` (patch of 2 lines) gives warps that never decrease. It conflicts with the existing test `default_results_bit_identical_to_pre_72_pin`, so it was taken back. Of the 9 pinned cases one changes (L2, 10 observed points): `phase_radius` 0.2051 -> 0.1985, sum of `phase_upper` 22.3116 -> 22.3136, sum of all accepted warps 752.2 -> 817.5. A running maximum breaks the same test: the pinned values themselves come from decreasing warps. So the set of accepted warps can change too, not only the warps in it.

## Found, not fixed

- `CovKernel::WhiteNoise` evaluated at 0 and 1e-17 is now 0, was the variance (measured): two such points cannot be told from points in a tiny unit. Only for two grids that round differently around 0.
- `detect_amplitude_modulation_wavelet`: modulation score 0 for a unit of 2^-100, because the size of the coefficients depends on the unit and has an absolute limit of 1e-10 (measured).
- kNN from distances shares the check that accepts negative distances (only read).

## Gates (on the final code)

- Tests: 4948 passed with `linalg`, 4932 by default, 0 failed (69 binaries each).
- Doc tests: 580 with `linalg`, 579 by default, 0 failed.
- fmt, clippy (`--all-targets`, `-D warnings`), rustdoc, serde check, Rust 1.81 check: clean.
- pmat: 0 findings in fdars-core, the 36 known ones elsewhere.
