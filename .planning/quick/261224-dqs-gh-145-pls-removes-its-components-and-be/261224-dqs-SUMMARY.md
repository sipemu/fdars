---
quick_id: 261224-dqs
issue: 145
status: complete
---
# Summary: GH #145, PLS

All three points of the issue hold, and the first component changes too.

## What was wrong

`D` = integration weights, `X` and `y` centered.

| | Before | Now |
|---|---|---|
| weight | `w = D X'y`, `Σ w² = 1` | `w = X'y`, `∫ w² = 1` |
| score | `t = X D w` | `t = X D w` |
| loading | `p = D X't / t't` | `p = X't / t't` |
| beta(t) | `Σ c_k w_k` | `Σ c_k r_k`, `R = W (P'DW)^-1` |

**First component.** The old weight maximizes the covariance under `Σ_j w_j² = 1`, a sum over grid points. That is
not a norm of functions: the optimum is proportional to the density of the grid. It is therefore not kept
bit-identical. Under the L2 norm `∫ w² = 1` the optimum is `X'y`, i.e. standard PLS on `X sqrt(D)`.

## Before and after

80 curves (8 sine and cosine functions, random coefficients), `y = 1 + ∫ x β + noise`, `β = sin(3t) + t`. Uneven grid:
`t = 0.3u + 0.7u²`. "gap" is the largest `|intercept + ∫ β(x - mean) - fitted|` / sd(y).

| | even, 41 | even, 201 | uneven, 41 | uneven, 201 |
|---|---|---|---|---|
| 1 - cos(old score 1, L2 score 1) | 1.0e-5 | 3.7e-7 | 1.66e-2 | 1.65e-2 |
| cos(old weight 1, X'y) | 0.945 | 0.948 | 0.905 | 0.909 |
| largest cosine between the first 3 scores | 0.51 → < 1e-4 | 0.53 → < 1e-4 | 0.66 → < 1e-4 | 0.71 → < 1e-4 |
| R², 1 component | 0.9006 → 0.8996 | 0.8998 → 0.8996 | 0.8545 → 0.8997 | 0.8545 → 0.8996 |
| R², 3 components | 0.9929 → 0.9931 | 0.9931 → 0.9931 | 0.9825 → 0.9931 | 0.9824 → 0.9931 |
| relative L2 error of β, 1 component | 0.468 → 0.407 | 0.469 → 0.407 | 0.474 → 0.407 | 0.475 → 0.407 |
| relative L2 error of β, 5 components | 0.294 → 0.080 | 0.292 → 0.080 | 0.293 → 0.080 | 0.289 → 0.080 |
| gap, 5 components | 1.9e-3 → 2e-15 | 4.1e-4 → 3e-15 | 2.4e-2 → 2e-15 | 6.4e-3 → 2e-15 |
| 8 components | error → fits | error → fits | gap 545 → 2e-15 | error → fits |

- The error of the first score on uneven grids does not fall with more points. On even grids Simpson's 4:2 averages out in
  the score of a smooth curve, but stays in the weight function and in β.
- `predict_fregre_pls` always agreed with the fitted values, because `project` uses the same loadings. Only β did not.

## Decisions

- **`∫ w² = 1`** instead of `Σ w² = 1`. Fit and β do not depend on it, but scores do: with the sum they shrank with
  the number of points (norm of score 1: 0.371 at 41 points, 0.166 at 201; now 2.229 on every grid). One existing test pins the
  old norm, see below.
- **Data used up:** the shape stays, missing components are zero. Existing tests and the doc example ask for 3 components of rank-1
  curves, so neither an error nor a smaller result was possible. The limit is relative to the rounding error of `X'y`.
  Zero components have the coefficient 0 and do not count as parameters.
- Scores have length 1 in the regression of `fregre_pls`: the solver's absolute limit of 1e-12 rejected valid data in small units.
- `project` is unchanged. Stored `PlsResult`s therefore still project as when they were fitted.
- No new public API: `beta_t` is the rotation times the coefficients; the rotation itself is internal.

## Tests

`tests/pls_components.rs`, 16 tests, on 5 grids (even with 11 and 12 points, years, uneven, gap). Of the first 15, 14 failed on the old
code; `project_gives_the_training_scores` passed. `invalid_grids` was added later and not run there.
Reference: `golden_pls.py`, scikit-learn 1.9.1, numpy 2.3.5, Python 3.14.10, agreement 1e-10.

**Conflict with an existing test, left red:** `regression::tests::test_fdata_to_pls_1d_weights_normalized` requires
`Σ_j w_j² = 1` within 0.1. The value is now 5.385 (30 points on [0, 1]) because `∫ w² = 1`. It should check
`Σ_j d_j w_j² = 1` with `d = pls.integration_weights`.

## Other sequential removals in the crate

Searched for deflation and for subtractions from matrices and residuals. `ssvd`, `fsvd`, `fdata_to_pc`, `mfpca`, `gfpca`, `dpca`, `face_covariance` and
`pace_fpca` take all components from one decomposition; there is no canonical correlation, robust FPCA or fmpca. Run: largest cosine between
components 3e-16 (`ssvd`), 4e-16 (`fdata_to_pc`), 5e-16 (`fsvd`), 3e-16 (`mfpca` scores). `horiz_fpns` was fixed in #141.

New findings, not fixed:

1. **seasonal/period.rs, `detect_multiple_periods`**: not the same mistake, but the first period is not fully removed either. The
   coefficients of the sinusoid (seasonal/mod.rs:745) are as good as least squares (2e-5 of the variance left at the true period); the
   period is not, it is a value of the FFT grid. A pure sinusoid with period 1.818 (5.5 cycles, 201 points) is removed at 1.675, which
   leaves 55 % of its variance (numpy check), and with thresholds 0 the function gives four periods: 1.675, 2.01, 2.51, 1.44, with
   amplitudes 0.67, 0.61, 0.22, 0.21. Fitting the period by least squares near the FFT peak would solve it.
2. **wavelet/regression.rs, `wcr`**: the wavelet coefficients get Simpson weights over their index, so neighbouring coefficients
   count 4:2. The index is not a variable of integration; equal weights would be right for an orthonormal transform. Fitted values
   differ from PLS with equal weights by 13.8 % (1 component), 1.8 % (2), 1.3 % (4). Same grid for `WcrMethod::Pcr` (not measured).
   Documented in the function, so left.

## Gates

Code commit: e3a2800e. After the test runs only the notation of the reference numbers in `tests/pls_components.rs` changed; that file
and clippy were run again.

| Gate | Result |
|---|---|
| lib and integration tests, default features, `--no-fail-fast` | 4546 passed, 1 failed (the conflict above), 12 ignored |
| the same with `--features linalg` | 4561 passed, 1 failed (the same), 9 ignored |
| doc tests, default / `linalg` | 540 / 541 passed, 0 failed, 5 ignored each |
| fmt; clippy `--all-targets --features linalg,parallel -D warnings` | clean |
| `cargo doc` as CI; `cargo check --features serde` | clean |
| pmat gate | exits 1 with 36 findings as before, none in `fdars-core` |

Not run: Rust 1.81 and 1.87, `--no-default-features`, WASM, benchmarks, the examples.
