---
quick_id: 261224-orr
issue: 123
title: Decompositions use trend_method, STL uses l_window
---

# Plan: GH #123

**Goal:** no option of the decompositions is silently ignored. Default results keep their bits.

1. **Baseline.** Temporary bit dump of `detrend/` on the unchanged code: even, index, uneven and small-range grids.
2. **`trend_method`.** "loess" as before; "spline", "linear", "polynomial(d)", "auto"; other names are an error.
3. **`bandwidth`.** Keep the limit 0.3, document it, show how to get a narrower trend.
4. **`l_window`.** Compare with R's `stl`. LOESS step of the low-pass filter only for `Some(w)`.
5. **Other options** in `detrend/` and `seasonal/`: look for unused ones.
6. Tests first (`tests/decomposition_options.rs`, references from R), dump again, CHANGELOGs, all gates, SUMMARY.
