---
quick_id: 261223-wvz
issue: 139
status: complete
---
# Summary: GH #139, uneven grids in the elastic methods

On uneven `argvals` the Karcher mean, TSRVF, phase distance and everything built on them were wrong,
because many steps took the grid as even. They now use the time points. On even grids, also those
that are even only up to rounding, every result is bit-identical.

**Resolved after review:** three existing tests pinned wrong uneven-grid results, see "Conflicts with
existing tests". Their ten rows were recorded again, and every table is now also checked with pruning
off. Afterwards all tests pass: 4514 with `linalg`, 4499 with default features (without doc tests), and Rust
1.87 with `linalg` compiles. Follow-up issues: #141, #142, #143.

## Method

Work on the true time points; no resampling. Resampling onto an even grid and back needs a finer grid
to keep the detail of dense parts, interpolates the data twice, and does not return the identity
warp or the curve itself for identical curves. On the true time points the identity warp is exact.

- `warp_grid::WarpGrid` (internal) holds the time points on [0, 1] and the derivative. Even grid: the
  formulas of fdasrvf and fdasrsf, unchanged. Uneven grid: the three-point formula in slope form,
  which gives exactly 1 for the identity.
- A grid counts as even by the rule of `relative_cell_widths` (1e-9 relative), widened by the
  rounding of the time points themselves, so that years or timestamps count as even too.
- Sums over grid points weigh each point with its cell width `w_j`, relative to the mean spacing.
- Eigenproblems: columns are scaled by `√w_j` before the SVD and eigenfunctions divided by it, so
  `Σ_j w_j φ_j² = 1`. Scores and eigenvalues are those of an even grid with as many points.
- TSRVF smoothing: local linear with the same bandwidth. The Nadaraya-Watson smoother used on even
  grids is biased where the spacing changes.
- The Karcher mean starts on every fourth point if there are more than 50. On uneven grids this start
  is now skipped: it left warps of identical curves up to 0.8 % of the domain away from
  the identity on the test grids. Uneven grids
  above 50 points therefore take longer.
- `srsf_inverse` and the elastic norms used Simpson's rule, which has negative weights where
  neighbouring steps differ by a factor of 2 or more. This is no even-grid assumption, but on such grids
  the mean of identical curves was not the curve (error 1.1 for 8 missing points of 59), and
  distances could be NaN. There they now use the trapezoidal rule. The shared helpers
  `cumulative_trapz` and `simpsons_weights` are unchanged, because other methods use them.

The dynamic program is unchanged. It walks the grid cells, but its slopes and times come from the time
points, and pair warps converge on uneven grids as fast as on even ones.

## Error before and after

`tests/uneven_grid_alignment.rs`, 8 curves, reference: same analysis on 161
even points over the same domain. Each cell: error on 81 points before → after. Grids: square `t = u²`; gap: 4 points missing; jitter: points moved by up to 0.35 steps; shifted:
[10, 14] with growing steps. "Even" is the error of an even grid with
81 points. On the old code 11 of the 12 tests fail; the twelfth checks pruning.

| Result | square | gap | jitter | shifted | even |
|---|---|---|---|---|---|
| Identical curves: warps off the identity | 0.55 → 0 | 0.05 → 0 | 0.0091 → 0 | 0.25 → 0 | 0.0016 |
| Identical curves: mean off the curve | 1.1 → 0.0053 | 0.23 → 0.011 | 0.073 → 0.0089 | 1.1 → 0.0031 | 0.013 |
| Mean of warped curves | 0.72 → 0.0052 | 0.1 → 0.023 | 0.033 → 0.0065 | 0.5 → 0.0028 | 0.0031 |
| Warps of warped curves | 0.35 → 0.0038 | 0.028 → 0.0065 | 0.0057 → 0.0053 | 0.18 → 0.0032 | 0.0021 |
| TSRVF tangent vectors | 0.23 → 0.048 | 0.049 → 0.063 | 0.046 → 0.066 | 0.26 → 0.079 | 0.029 |
| Phase distance of a pair (relative) | 0.73 → 0.051 | 0.054 → 0.019 | 0.061 → 0.021 | 0.31 → 0.044 | 0.034 |
| Phase distance, exact value | 0.078 → 9.2e-05 | 0.051 → 6.1e-05 | 0.056 → 4.3e-05 | 0.11 → 5.5e-05 | 3.4e-05 |
| Warp smoothness, exact value (relative) | 2.1 → 0 | 1350 → 0 | 1700 → 0 | 0.076 → 0 | 0 |
| Vertical FPCA, first eigenvalue (relative) | 36 → 0.0057 | 0.032 → 0.043 | 0.046 → 0.048 | 0.26 → 0.0066 | 0.00017 |
| Horizontal FPCA, first eigenvalue (relative) | 0.25 → 0.018 | 0.047 → 0.076 | 0.012 → 0.021 | 0.11 → 0.044 | 0.03 |
| Joint FPCA, first eigenvalue (relative) | 36 → 0.0046 | 0.059 → 0.061 | 0.049 → 0.05 | 0.17 → 0.018 | 0.00038 |
| Joint FPCA, scores (relative) | 5.1 → 0.013 | 0.044 → 0.058 | 0.028 → 0.041 | 0.18 → 0.11 | 0.02 |
| Vertical eigenfunction | 0.98 → 0.17 | 0.53 → 0.23 | 0.23 → 0.31 | 1 → 0.2 | 0.16 |
| Horizontal eigenfunction | 0.96 → 0.13 | 0.21 → 0.18 | 0.14 → 0.16 | 0.53 → 0.11 | 0.09 |
| Elastic tolerance band | 0.37 → 0.0093 | 0.14 → 0.026 | 0.027 → 0.015 | 0.6 → 0.011 | 0.007 |
| Phase tolerance band | 0.35 → 0.0024 | 0.026 → 0.0044 | 0.011 → 0.0022 | 0.19 → 0.0011 | 0.00092 |
| Elastic regression, fitted values (121 points) | 0.81 → 0.067 | 0.62 → 0.16 | 0.13 → 0.12 | 0.65 → 0.04 | 0.062 |
| Joint PCR, fitted values | 0.075 → 0.034 | 0.04 → 0.045 | 0.036 → 0.014 | 0.013 → 0.041 | 0.022 |
| Elastic distance of a pair (relative) | 0.035 → 0.028 | 0.36 → 0.21 | 0.056 → 0.039 | 0.02 → 0.02 | 0.0046 |

Claims of the issue: confirmed on the old code. Identical curves on `t = u²` had warps off by
0.47 to 0.55 and a mean off by 1.1 to 1.4 (curves of height 1.1); the exact value depends on
the curve and on m. The identity warp had phase distance 0.34 and smoothness 4.0, now 0.

Where the gain is small or absent:

- `square` and `shifted` have a spacing that changes over the whole domain; there the old results did not
  get better on finer grids at all. On `gap` and `jitter` the old error shrank with the grid, and at 81 points
  FPCA eigenvalues and scores and TSRVF have about the same error as before (up to 1.8 times the old
  one). Means, warps, distances and bands are better there too.
- PCR fitted values were hardly affected before, because the scale of a score cancels in the
  regression. They are no worse than on an even grid by more than 0.025.
- Elastic regression alternates between beta and warps and depends on the grid also if it is even
  (error 0.61 at 31 points, 0.06 at 121). It is tested on grids rescaled to [0, 1], see finding 5.

## Even grids: before and after

A temporary probe wrote about 120 public results in full for six even grids ([0, 1], [0, 10],
accumulated steps, linspace with an odd step, negative times, years) and three uneven ones, each with 41
and 30 points. All 1344 even-grid results are identical before and
after, bit for bit, with default features and with `linalg`; 620 of the 671 uneven ones differ. The pinned
fdasrvf and fdasrsf values and `WarpOptimConfig::legacy()` pins on even grids pass unchanged. After this run
only imports, a doc comment and the split of one function (`elastic_partial_match`, same arithmetic) changed.

## Audit

| Site | Verdict |
|---|---|
| `sqrt_mean_inverse`, `post_center_results`, `select_template` (Karcher mean) | wrong, fixed |
| coarse start of the Karcher mean | too coarse on uneven grids, skipped there |
| `smooth_aligned_srsfs`, transport, inverse (TSRVF) | wrong, fixed |
| `phase_distance`, `warp_complexity`, `warp_smoothness`, `mean_variance_reduction` | wrong, fixed |
| warp statistics, phase-amplitude test, local differences, geodesics, shape mean, elastic box plots, Gauss model, fPNS | wrong, fixed |
| Bayesian pair alignment: proposal noise per point, derivative | wrong, fixed |
| R^d: `select_template_nd`, `pca_nd` | wrong, fixed |
| RBFGS roughness penalty (`binsize`) and its gradient | wrong, fixed |
| affine registration, Pearson metric, full domain | wrong, fixed |
| partial matching: window stretched by index | wrong for uneven templates, fixed |
| `vert_fpca`, `horiz_fpca`, `joint_fpca`, choice of `balance_c`, joint model, augmentation index | wrong, fixed |
| elastic regression, logistic, PCR prediction, attribution, conformal prediction | wrong, fixed |
| phase and joint changepoint, tolerance bands and region, SPM residual | wrong, fixed |
| Simpson weights in elastic norms and `srsf_inverse` | negative weights, fixed |
| `relative_change*`, convergence tests | correct: ratio of two sums over the same points |
| SRSF of a warped curve, dynamic program, pair alignment, Bayesian likelihood, multiresolution grid | correct: uses the time points |
| `karcher_covariance_nd`, amplitude-phase decomposition, `fpca_tolerance_band_with_argvals` | correct |
| landmark warps (`landmark.rs`) | correct; index form only as fallback for mismatched lengths |
| Bayesian group, curve shape | correct: own even grid |
| B-spline penalty | correct: own even quadrature grid |
| `gam_to_psi`, `gam_to_psi_smooth`, `differentiable`, `sobolev_least_squares_score` | even grids only, documented (the last one rejects others) |
| bands (`band_frac`), closed-curve rotation by whole grid points | fraction or number of grid points, now documented |
| `wfda`, `gfpca_two_step` | per-point means by design of the reference (fdapace, registr), documented |

## References

fdasrvf (`SqrtMeanInverse`, `gam_to_psi`, `vertFPCA`) and fdasrsf (`SqrtMeanInverse`) take every grid as
even. fdasrvf's `time_warping` on three identical curves on `t = u²` returned a mean off by 1.63 and
warps off by 0.49. They are therefore no reference on uneven grids; the tests use known answers and
a fine even grid.

## Conflicts with existing tests

Not edited, **they fail now**. `alignment/prune_default_tests.rs` pins hashes of Karcher means on the
uneven grid `2 u^1.4`, recorded to show that pruning changes nothing. They contain the wrong centring:

| Test | Rows that differ |
|---|---|
| `classic_1d_paths_bit_identical_to_unpruned` | `karcher/nonuni` and `karcher_band/nonuni`, `lam=0` and `0.25` |
| `config_dp_paths_bit_identical_to_unpruned` | `karcher/{l2gam,l2psi,dp2,scl3}/nonuni` |
| `other_dp_paths_bit_identical_to_unpruned` | `nd_karcher/nonuni`, `lam=0` and `0.2` |

All other rows of these tables (even grids, uneven pairs and distances) match. What the tests are for
still holds: `pruned_mean_is_bit_identical_to_the_unpruned_one` checks it on four uneven grids. The
ten hashes need to be recorded again; the new values are:

- `karcher/nonuni/lam=0`: `0x4f72adca4b051b32`
- `karcher_band/nonuni/lam=0`: `0x20b1485b230a5b7e`
- `karcher/nonuni/lam=0.25`: `0xcc800feee5716586`
- `karcher_band/nonuni/lam=0.25`: `0x49e8a0b02334faf`
- `nd_karcher/nonuni/lam=0`: `0x3fa2fb4b43f1ae21`
- `nd_karcher/nonuni/lam=0.2`: `0x93e57077d9e6793`
- `karcher/l2gam/nonuni`: `0x97ddb38050c2ea9e`
- `karcher/l2psi/nonuni`: `0xfe0a9975a27be5e7`
- `karcher/dp2/nonuni`: `0x140c75b82193e86d`
- `karcher/scl3/nonuni`: `0x4cd764a3ddc0adb8`

## Limits

- A gap that is wide compared with the features cannot be repaired. With 20 % of the domain unobserved
  the warp of a pair did not converge (error 0.2 at 401 points): the dynamic program can cross the gap
  only from grid point to grid point.
- The mean is rebuilt from slopes, so it is the curve only up to discretisation error (0.07 at 31 and
  0.01 at 81 points on the gap grid).

## New findings, not changed

1. `simpsons_weights` and `cumulative_trapz` have negative weights where steps differ by a factor of 2
   or more. Outside the elastic code this still affects norms, SPM, density and Fréchet methods. **`elastic_spm_phase1`
   can still fail for this reason**: on a 41-point grid with a gap the control limit gives an error, as before,
   because the mean SPE is negative.
2. `horiz_fpns` returns the same component again and again, also on even grids. In a run on 101 even
   points the three components were identical (products 1.0000) with variances 2.21, 2.17 and 2.12e-5. It
   removes only about 1/(m-1) of a component before the next one: components have unit length as a sum,
   scores use the integral.
3. `fdata::deriv` weights the wider of two neighbouring steps more, so it is only first-order accurate
   on uneven grids. The SRSF uses it.
4. On even grids above 50 points the coarse start leaves the Karcher mean less accurate: warps of
   identical curves are up to 0.0016 off the identity, and the mean of warped curves on 161 points was
   0.019 from the one on 241 points, against 0.001 on `square`.
5. `elastic_regression` is unstable on [10, 14] also on an even grid: fitted values on 121 and 181 points
   differ by up to 2.4 (root mean square), on [0, 1] by 0.04. The cause was not looked into.
6. The step of the multiresolution refinement (`h = 1/(10 m)`) does not scale with the domain.

## Gates

Code commit 3cec32e9. "3 failed" are the pin tests above, nothing else fails.

| Gate | Result |
|---|---|
| `cargo test -p fdars-core --no-fail-fast` (lib, all integration files, doc tests) | 5036 passed, 3 failed, 17 ignored; lib alone 3736 passed |
| the same with `--features linalg` | 5052 passed, 3 failed, 14 ignored; lib alone 3743 passed |
| `cargo fmt --check`, clippy `--all-targets --features linalg,parallel -D warnings` | clean |
| `cargo doc` with warnings as errors, default and `linalg` | clean |
| `cargo check --features serde`; Rust 1.81 `--lib --features serde` | compile |
| pmat gate | exits 1; nothing in `fdars-core`, 36 findings in `benchmarks/` and `validation/`, which CI does not see |

Not run: Rust 1.87 with `linalg`, WASM, and a benchmark. The dynamic program was not touched; what is new on even
grids is linear in the number of points.

