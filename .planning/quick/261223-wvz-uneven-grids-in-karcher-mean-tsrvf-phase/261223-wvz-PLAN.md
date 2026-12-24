---
quick_id: 261223-wvz
issue: 139
title: Uneven grids in Karcher mean, TSRVF, phase distance and elastic FPCA
---

# Plan: GH #139

**Goal:** elastic results on uneven grids are right; on even grids, also those that are even only up
to rounding, every result stays bit-identical.

**Method:** work on the true time points, no resampling. One helper (`warp_grid::WarpGrid`) decides
whether a grid is even and offers the operations that depend on it: time points, derivative, SRVF of
a warp, smoothing. Even grids keep the index formulas of fdasrvf and fdasrsf.

## Tasks

1. **Baseline.** Temporary probe test (not committed): about 120 public results on even, nearly even
   and uneven grids, written out in full from the unchanged code, with default features and `linalg`.
2. **Audit** of alignment, warping, landmark, elastic FPCA, regression, changepoint, explain,
   tolerance and SPM code; one verdict per site.
3. **Fix** the sites that are wrong: derivatives and time points (`WarpGrid`), sums over grid points
   (cell widths), eigenproblems (scale by the square root of the cell width, scale back).
4. **Measure** the dynamic program on uneven grids before touching it; it is hot and the task forbids
   slowing the even path.
5. **Tests** `tests/uneven_grid_alignment.rs`: known answers and convergence to a fine even grid, on
   four uneven grids. They have to fail on the unchanged code.
6. Compare the probe, docs, CHANGELOGs, gates, SUMMARY.

Existing tests are not changed; pins of wrong results are reported.
