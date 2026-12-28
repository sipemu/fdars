---
quick_id: 261227-wzj
issues: [146, 148, 149]
title: steep densities, equal weights in wcr, input checks
---

# Plan: GH #146, #148 and #149

Baseline fa016b12 in a worktree. Measure every item first, failing test before each fix.

1. **#146** `inverse_lqd` for steep densities: separate the integration error from the resolution of the grid, closed forms as reference. Distribution functions that never decrease, with the same total.
2. **#148** `wcr`: option for equal weights, default unchanged. Effect for PLS and PCR on data with a known β.
3. **#149** relative tolerance for even steps in `gradient` and its copies; user weights and distances that are not valid; repeated grid points in the users of `validate_weight_grid`; NaN in
   a test curve of `elastic_conformal_anomaly`.
4. Bit comparison with the baseline, CHANGELOGs, gates, SUMMARY, STATE.
