---
quick_id: 261227-tlq
issues: [144, 174]
title: flat-topped peaks, false inflections, small psi, place of peaks, lambda that is not finite
---

# Plan: GH #144 and two items of GH #174

Baseline 0df6a919 in a worktree. Measure every item first, failing test before each fix.

1. **Flat tops** in `find_peaks_1d` and its relatives (`detect_landmarks`, `detect_peaks`, autocorrelation peaks). One peak in the middle; reference: brute-force definition.
2. **`detect_inflections`**: treat the second derivative as 0 below its rounding error. Reference: exact integer second differences, closed form of a sine.
3. **`psi_to_gam`** for small, large, zero, NaN and infinite ψ.
4. Simpson against trapezoid: measure only.
5. **`detect_peaks`**: which grid point is returned, and why.
6. **`fosr`, `fosr_2d`** and siblings: `lambda` that is not finite.
7. Bit comparison with the baseline, CHANGELOGs, gates, SUMMARY, STATE.
