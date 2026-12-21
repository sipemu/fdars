---
quick_id: 261221-wbc
issue: 111
status: complete
commits:
  - 9f22fc65 fix(quick-261221-wbc): optim_bandwidth brackets the optimum, flags edges, uses AICc
---
# Summary: optim_bandwidth bracketing grid, edge flag, AICc (GH #111)

## What changed (fdars-core/src/smoothing.rs)
- **Default range** (`h_range = None` or invalid): `h_lo = max_i nn_i / u*` (largest
  nearest-distinct-neighbour distance over the kernel radius with `K(u*)/K(0) = e^-2`:
  u* = 2 Gaussian, ≈1.07 Epanechnikov, ≈1.27 tricube), `h_hi = max(range/2, 2·h_lo)`.
- **Log-spaced grid** (all ranges) + **golden-section refinement** in ln h on `[h_{k-1}, h_{k+1}]`
  around an interior grid minimum (never returns worse than the grid best).
- **Edge flag**: `OptimBandwidthResult.boundary: BandwidthBoundary {Interior, Lower, Upper}`
  and `h_range` (searched range; exposes the documented fallback for invalid `h_range` — the
  signature returns no `Result`, so an error was not possible without a breaking change).
- **AIC → AICc** (Hurvich, Simonoff & Tsai 1998): `aic_smoother` = `ln(RSS/n) + 1 +
  2(trS+1)/(n−trS−2)`, `INFINITY` when `n−trS−2 ≤ 0`. GCV (diverges as trS→n) and CV (exact
  LOO; e_i/(1−S_ii) identity, same as fda.usc CV.S) checked: no degeneracy, unchanged.
- New public type `BandwidthBoundary` re-exported at crate root and prelude.

## Validation
- R fda.usc 2.2.0: `S.NW` + `GCV.S`/`CV.S`, hand-coded AICc from `S.NW`; argmins by 2001-pt
  log grid + `optimize(tol=1e-12)`. Rust matches h to 1e-3 rel, values to 1e-9 rel; criterion
  values at h = 0.02/0.05 to 1e-9 (test `test_optim_bandwidth_issue111_matches_fda_usc`).
  Note fda.usc's own `criteria="AIC"` is `(RSS/n)·exp(2 trS/n)` — the same degenerate AIC.
- Issue repro (n = 50, 200; GCV/CV/AIC): default search Interior; h/h_oracle (true-MSE argmin)
  within [1/1.6, 1.6], observed 0.89–1.53 (upper end AICc at n = 50).
- AIC on the wide grid (0.002, 0.5): Interior, h ∈ (0.01, 0.05) (was 0.002).
- Edge flags on forced ranges; invalid ranges fall back visibly; default-range formula per
  kernel checked analytically.

## Deviations
- Rewrote two existing tests that encoded the bug (old grid replicated; "AIC under-smooths
  vs GCV"); now: result ≤ log-grid best / AIC distinct from GCV.
- `additive::tests::perm_detects_true_effect`: its "null" `0.3·sin(0.37 i)` has the same
  period (~17) as the fixture's first FPC score → genuine relationship (R² = 0.80) that the
  old over-wide bandwidth could not fit. Replaced by LCG noise (p ≈ 0.45–0.62 over seeds);
  assertion unchanged.
- Downstream (`fam`, `permutation_test_fam`, `history_index`) bandwidths change by design.

## Gates
- `cargo fmt --all` ✓; `cargo test -p fdars-core --lib smoothing` 81/81 ✓; `--lib additive`
  30/30 ✓; `--doc smoothing` 9/9 ✓; clippy `--all-targets --features linalg,parallel -D warnings`
  clean (only the pre-existing manifest `redundant_homepage` warning).
