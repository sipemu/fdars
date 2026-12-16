---
quick_id: 261216-bsx
issue: 92
---
# 261216-bsx — Closed-contour sub-sample start-point refinement (#92)

## Goal
Closed-contour curve-shape alignment searches integer start points only; a fractional
start offset cannot be absorbed by an endpoint-fixed warp (#65 residual). Add an opt-in
continuous refinement of the start offset around the best integer seed.

## Public API (additive)
- `CurveShapeConfig::seed_refine: bool` (default `false`, serde default) — after the
  integer seed search, golden-section search of the start offset δ ∈ (−1, 1) samples
  around the best seed; each evaluation shifts β2 by `seed + δ` via periodic cubic-spline
  interpolation and re-runs the full rotation ↔ warp alternation; a refined candidate is
  only accepted if it strictly improves the distance.
- `CurveShapeAlignment::seed_offset: f64` (fractional part, total shift = seed + offset).
- `CurveShapeKarcherResult::seed_offsets`, `CurveShapeTsrvfResult::seed_offsets`.

## Algorithm
Single seed-search site `align_to_srvf` → pairwise align/distance, distance matrix,
Karcher mean/median, TSRVF/PCA, boxplot/CI all get it.
`geometry::shift_closed_frac` — periodic cubic spline (cyclic tridiagonal solve via
Sherman–Morrison) over the m−1 distinct samples, same sign convention as `shift_closed`.

## Validation
- Default bit-identity (existing pinned default-path test + seed_refine=false/open-curve
  equality).
- Spline shift: integer τ reproduces `shift_closed`; δ then −δ round trip; exact for
  trigonometric polynomial curves up to O(h^4).
- Known fractional start shift 0.37 samples at m = 30–60 (rigid + rotated/scaled, and
  warped with RBFGS): refined ≪ integer, refined ≤ integer always; start-point invariance,
  symmetry, d(β,β)=0; Karcher residuals shrink.

## Tasks
1. geometry helper + config field + refinement in align_to_srvf + result fields.
2. tests (new `seed_refine_tests.rs`), docs, CHANGELOG.
3. gates, commit, bookkeeping.
