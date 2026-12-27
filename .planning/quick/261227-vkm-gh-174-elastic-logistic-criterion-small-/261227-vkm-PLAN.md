---
quick_id: 261227-vkm
issues: [174]
title: elastic logistic criterion, small curves, lambda that is not finite, prominences
---

# Plan: open bugs of GH #174

Baseline 98601781 in a worktree. Measure every item first, failing test before each fix.

1. **`elastic_logistic`**: find why the fit depends on the grid, length and unit. References: optimality conditions, a separate optimiser on the returned warps, the same curves in other units.
2. **`solve_penalized_ols`**: limit relative to the system. Bit comparison for ordinary curves; `scalar_on_shape` too.
3. **`elastic_pcr`** with `lambda > 0` on two grids: error or property of the method.
4. **`lambda` that is not finite**: sweep all public functions with a penalty.
5. **`detect_peaks`**: `min_distance`, and prominences for a range below 1e-15.
6. Bit comparison with the baseline, CHANGELOGs, gates, SUMMARY, STATE.
