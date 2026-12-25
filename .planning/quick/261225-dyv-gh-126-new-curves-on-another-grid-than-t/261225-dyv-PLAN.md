---
quick_id: 261225-dyv
issues: [126]
title: New curves on another grid than the fit
---

# Plan: GH #126

1. **Baseline.** Hashes of 519 results of existing functions on bdfec0ce (3 grids, both feature sets), also for `argvals` of the same length
   that are not the grid of the fit.
2. **List** the functions that take new curves: grid stored, `argvals` taken, compared.
3. **One rule in one place** (`src/fit_grid.rs`): same grid up to 1e-9 of the range → the curves unchanged; another grid that covers that of the
   fit → linear interpolation; else error. A fit on the unit grid accepts only the range [0, 1].
4. **API.** `*_with_argvals` methods where the existing function takes no `argvals`; the trait `FitGrid` and a free function for the rest.
5. **Fields** for the grid where the struct is `#[non_exhaustive]`; `serde(default)` where it is saved.
6. Tests against known responses, straight lines (interpolation exact) and curves on the grid of the fit; bad input; old saves. CHANGELOGs,
   gates, SUMMARY, STATE.
