---
status: complete
quick_id: 261216-bsx
issue: 92
commits: [361c49a3]
---
# 261216-bsx — Closed-contour sub-sample start-point refinement (#92)

## Public API (additive, non-breaking)
- `CurveShapeConfig::seed_refine: bool` (default `false`, `serde(default)`). With
  `closed && seed_search`: golden-section search (bracket width 1e-3 samples, ≈ 16
  evaluations) of the start offset δ ∈ (−1, 1) around the best integer seed; each
  evaluation restarts β2 at `seed + δ` (periodic cubic spline, new
  `geometry::shift_closed_frac`, cyclic tridiagonal Sherman–Morrison solve) and re-runs the
  full rotation ↔ warp alternation (exact evaluation, no proxy). Accepted only on strict
  improvement → never larger than the integer search. Ignored for open curves /
  `seed_search = false`.
- `CurveShapeAlignment::seed_offset: f64`; `CurveShapeKarcherResult::seed_offsets`,
  `CurveShapeTsrvfResult::seed_offsets` (all `#[non_exhaustive]`).

## Paths that got it
Single seed-search site `align_to_srvf` → `curve_shape_align_pair`, `curve_shape_distance`,
`curve_shape_self_distance_matrix`, Karcher mean / median, TSRVF / PCA / downstream,
boxplot and CI (everything in `curve_shape` built on `align_to_srvf`), for both the SRVF and
`(a,b)` elastic metrics and any warp optimiser.
**Not** applied: the 1-D `elastic_align_pair_closed[_with_config]` / closed Karcher in
`alignment/closed.rs` — separate code path with its own circular-shift search and a
`WarpOptimConfig` (no `CurveShapeConfig`); adding it would need a new option there.

## Validation (fdars-core/src/alignment/curve_shape/seed_refine_tests.rs, 10 tests)
- Spline shift: integer τ == `shift_closed` (< 1e-12); vs analytic 0.37-sample shift
  2.5e-5 (m=40) → 1.4e-6 (m=80) (4th order).
- Rigid (rotation 0.8 rad, scale 2.5, translation, start shift 7.37 samples):
  integer vs refined distance m=30: 4.8e-2 → 1.8e-4; m=45: 3.3e-2 → 3.3e-5; m=60:
  2.5e-2 → 1.0e-5; recovered seed+offset = 7.370 (±0.01), rotation recovered (1e-3).
- Warped (periodic warp + 7.37 shift): DP 0.099/0.038/0.040 → 0.053/0.037/0.040,
  RBFGS(align_iter 4) 0.0153/0.0170/0.0147 → 0.0134/0.0096/0.0077 (m = 30/45/60).
- Never larger: shifts {0, 3, 3.05, 3.5, 3.95, 11.37} × {rigid, warped} × {rigid, DP}.
- Start-point invariance (m=40, shifts 0…20.2): spread int 5.0e-2 vs refined 6.2e-5.
- Symmetry |d12 − d21| within 25 % (measured 0.0757/0.0757 rigid, 0.0398/0.0399 DP,
  0.0071/0.0068 RBFGS); identity d(β,β) = 3e-16, seed 0, offset 0.
- Karcher (3 rigid copies, shifts 0/5.37/12.71): residuals int max 0.034 → refined 3.1e-5;
  distance-matrix entry == pairwise distance; TSRVF carries offsets.
- Default unchanged: existing pinned default-path test (`optim_tests::
  default_warp_optim_bit_identical_to_pre_change`) passes; explicit default == default;
  open curves and `seed_search=false` with `seed_refine=true` give identical results.

## Expectation changes (justified)
- Test contour: first draft used the nearly 3-fold-symmetric `c_closed`-like contour; with
  the coarse integer stride (seed_step 4) the integer search itself landed in a competing
  start-point basin (both integer and refined ≈ 0.13), a pre-existing limitation of the
  integer search unrelated to #92. Switched to an egg-shaped contour (no near symmetry).
- Warped case: a drafted "refined < 0.5 × integer with RBFGS" failed at m=30 (0.0153 →
  0.0134). Diagnosis: at these m the RBFGS warp residual itself dominates (the same warped
  contour at an *integer* shift leaves 0.024–0.045), so the start-point share is small.
  The warped test asserts never-larger + strict improvement for RBFGS; the "markedly
  closer to 0" criterion is asserted on the rigid case (start-point offset is the only
  error source there: 100–2500× reduction) and on invariance/Karcher.

## Cost / recommendation
≈ 16 extra fixed-seed alignments per pair (+≈75 % at m=60, +≈30 % at m=200). Clearly
better on sub-sample-shifted contours; kept opt-in (default bit-identical) and documented as
worth enabling when small-m closed-contour distances matter.

## Gates
- `cargo test -p fdars-core --lib curve_shape::` 111 passed, 1 ignored (after final edit).
- `cargo test -p fdars-core --doc curve_shape` 25 passed (incl. new `seed_refine` example).
- `cargo clippy -p fdars-core --all-targets --features linalg,parallel -- -D warnings` clean.
- `cargo check -p fdars-core --features serde` clean; `cargo fmt --check` clean.
- CHANGELOG `[Unreleased]` entries in root and fdars-core.

## Remaining
- 1-D closed path (`alignment/closed.rs`) not refined (see above).
- No change to the coarse integer stride behaviour on near-symmetric contours.
