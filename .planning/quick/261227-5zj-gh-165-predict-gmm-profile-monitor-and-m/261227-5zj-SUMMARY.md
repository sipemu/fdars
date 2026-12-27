---
quick_id: 261227-5zj
issues: [165]
status: complete
commits: [66f38757]
---

# Summary: GH #165, functions that ignored the grid of the curves

Measured on d51de4c8 and on the fix. All three bugs were real.

## `predict_gmm`

**Cause:** the basis was placed on the range of the new grid. `GmmFitResult::argvals_range` now stores the training range. 200 new curves, 3 clusters, training grid 0 to 1, curves in another cluster than on the training grid:

| new grid | B-spline before | now | Fourier before | now |
|---|---|---|---|---|
| same range, 201 or uneven points | 0 | 0 | 0 | 0 |
| -0.2 to 1.2 | 27 | 0 | 67 | 0 |
| -0.21 to 1.23 | 114 | 0 | 67 | 0 |
| -1 to 2 | 200 | 0 | 134 | 0 |
| 0.1 to 0.9 | 14 | error | 67 | error |
| 0 to 0.5 | 133 | error | 134 | error |
| 0.02 to 0.98 | 0 | error | 0 | error |

- A longer grid is cut at the training range, with linear interpolation at the two ends. A grid that does not cover it is an error, the rule of `fit_grid` (tolerance 1e-9 of the range).
- `GmmFitResult` has no serde, so there are no old saves. `None` (fits of `gmm_em`) keeps the old behaviour and is documented; the field can be set.

## `profile_monitor`

An empty grid, 3 points for 41 columns, and a grid of NaN gave identical results. No statistic needs `argvals`: the FPCA of the chart holds the integration weights. Now the length is checked, as in the
other monitors. Curves from another grid with as many points still give wrong T² (off by up to 2.4, largest T² 4.0): comparing the values is decision 1 of the issue. `profile_phase1` does not have the
fault: it checks the length and uses the grid in the FPCA (T² within 0.024 of a grid with 401 points, even or uneven).

## `mfpca`

|Correlation| of the scores of components 1 and 2 with those of 1001 even points per variable:

| grids of the two variables | weighted | not weighted |
|---|---|---|
| 41 even, 41 even | 0.9999, 0.9999 | 1.0000, 0.9999 |
| 41 dense at the start, 41 even | 0.998, 0.987 | 0.995, 0.992 |
| 201 even, 41 even | 0.971, 0.172 | 0.968, 0.115 |

- New `mfpca_with_argvals(variables, argvals_list, config)`. `weighted`: mean over each domain, so every variable has total variance 1 (weights of Happ & Greven); otherwise plain integrals.
- No new field in `MfpcaConfig` or `MfpcaResult`: existing tests build both with complete struct literals. `combined_rotation` holds the eigenfunctions times the weights, `reconstruct` uses `eigenfunctions`,
  and `t2_contributions_mfpca` their product. So the result does not store its grids, and there is no `project_with_argvals`; use `curves_on_fit_grid`.
- `mf_spm_phase1`, the only caller in the crate, knew the grids. It now weights points by their cells and all variables alike, scaled so that even grids of equal size keep their bits.
  Mean change of T² and SPE against 1001 points (mean T² 2.26, SPE 0.42), and SPE alarms that differ among 200:

| grids | T² before | now | SPE before | now | alarms before | now |
|---|---|---|---|---|---|---|
| 41 even, 41 even | 0.025 | 0.025 | 0.021 | 0.021 | 0 | 0 |
| 41 dense at the start, 41 even | 0.38 | 0.028 | 0.21 | 0.023 | 6 | 0 |
| 41 even, 41 dense at the start | 0.33 | 0.053 | 0.16 | 0.038 | 5 | 0 |
| 201 even, 41 even | 1.13 | 0.027 | 1.49 | 0.018 | 8 | 0 |

## Bits

2760 results on both versions (3 data sets; NaN, infinite, times 1e160, times 1e-160, constant). All 2364 of `mfpca` with projection, reconstruction and contributions, `gmm_cluster` with `predict_gmm`, `gmm_em`, and
profile charts are identical, and so are the errors. Of 396 charts of several variables, those on even grids of equal size (72) and on decreasing even grids (36, an error) are identical, as are 12 errors with a repeated point. The other 276 changed:
uneven grids and different sizes as intended, and grids with NaN, infinite or unordered points, which are now an error.

## Tests

`tests/training_grid_gmm_and_mfpca.rs`: 11 tests with analytic components, cubic curves that lie in the basis, and a dense grid; one unit test of the weights. Five of the tests need no new function; they fail on d51de4c8.

## Decisions for the maintainer

1. `predict_gmm`: an error for every grid that does not cover the range is strict: 0.02 to 0.98 gave the right clusters before.
2. Charts of several variables with different numbers of points on even grids also change. The alternative is to keep the weight by number of points.
3. Storing the grids in `MfpcaResult` (for `project_with_argvals`) needs an edit of the struct literal in `mfpca_project_bit_identity_pin`.

## Not fixed

- Measured: `predict_gmm` gives a curve with a NaN the label 0 and equal memberships (1/3) instead of an error or NaN.
- Measured: with 4 points for 5 or 8 basis functions `predict_gmm` moves 67 to 134 of 200 curves to another cluster without a sign.
- Measured: a chart of several variables gives NaN for SPE if a grid has a repeated point.
- Measured: with `fosr_lambda` = 100, T² of a profile chart depends on the spacing (0.10 instead of 0.013). Read: the penalty of `fosr` uses differences between neighbouring points, not derivatives.
- Read: the SPE of several variables is a sum of integrals, so a variable with a longer domain counts more.

## Gates

- fmt, clippy (`--all-targets --features linalg,parallel`), rustdoc, serde check, Rust 1.81 check: passed.
- Lib and integration tests: `linalg` 4822, default 4806 passed, none failed. Doc tests: default 574, `linalg` 575.
- pmat: nothing in `fdars-core`; its 36 findings are in directories that the runbook ignores.
