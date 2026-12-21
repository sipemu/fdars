---
quick_id: 261221-wbc
issue: 111
type: bugfix
---
# optim_bandwidth: bracketing default grid, edge flag, AICc (GH #111)

## Goal
`optim_bandwidth` (smoothing.rs) must bracket the criterion optimum by default, report when the
optimum lands on a search-range edge, and its AIC criterion must not degenerate to the smallest h.

## Changes
1. Default range from the design: lower bound `h_lo = max_i nn_i / u*` (largest nearest-distinct-
   neighbour distance divided by the kernel radius where `K(u*)/K(0) = e^-2`; 2 for Gaussian,
   ~1.07 Epanechnikov, ~1.27 tricube) so every point has a neighbour with non-negligible weight;
   upper bound `range / 2` (at least `2·h_lo`).
2. Log-spaced grid (also for user ranges) + golden-section refinement in log h on the bracket
   `[h_{k-1}, h_{k+1}]` around an interior grid minimum.
3. `OptimBandwidthResult` gains `boundary: BandwidthBoundary {Interior, Lower, Upper}` and
   `h_range: (f64, f64)` (the range actually searched — exposes the silent invalid-range fallback).
4. `aic_smoother` → AICc (Hurvich, Simonoff & Tsai 1998): `ln(RSS/n) + 1 + 2(tr S + 1)/(n − tr S − 2)`,
   `INFINITY` when `n − tr S − 2 ≤ 0`. GCV/CV checked: both diverge/penalise as h → 0 (no change).

## Validation
- Reference: R fda.usc 2.2.0 `S.NW` + `GCV.S` / `CV.S` / hand AICc on a 4001-point log grid on the
  issue repro data (n = 50, 200); criterion values at fixed h to 1e-10 rel; argmins to 0.5 %.
- Interior optimum + ratio to true-MSE-optimal h; AIC not at smallest h; edge flags on forced ranges.
