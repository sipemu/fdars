---
status: complete
quick_id: 261216-gd0
issue: 95
commits: [c6b463f7]
---
# 261216-gd0 — 1-D closed alignment sub-sample start-point refinement (#95)

## Public API (additive, non-breaking)
- `ClosedAlignConfig { warp_optim: WarpOptimConfig, seed_refine: bool }` (`#[non_exhaustive]`,
  `Default`, serde default) + `validate()`.
- `elastic_align_pair_closed_with_options`, `elastic_distance_closed_with_options`,
  `karcher_mean_closed_with_options` (re-exported from `alignment` and crate root).
- `ClosedAlignmentResult::rotation_offset: f64`, `ClosedKarcherMeanResult::rotation_offsets:
  Vec<f64>` (both structs `#[non_exhaustive]`, no external construction possible). Total shift
  = `optimal_rotation + rotation_offset`; always 0.0 on the existing paths.

## Algorithm
After the integer shift search and full alignment at `k`, offsets δ ∈ (−1, 1): grid pre-scan
δ = ±0.125, ±0.375, ±0.625, ±0.875 (δ = 0 = integer result competes without re-evaluation),
then golden section (bracket 1e-3) on ±0.25 around the best grid point; ≈ 23 full pair
alignments. Each evaluation restarts `f2` at `k + δ` by periodic cubic spline over the `m`
samples (period `m` — the convention of the existing `circular_shift`, exact for integer δ) and
runs `elastic_align_pair_with_config`. Accepted only on strict improvement → never larger.
Karcher `aligned_data` uses the fractional restart (`rotate_frac`, exact `circular_shift` when
offset = 0).

## Paths that got it
`closed.rs` has a single shift-search consumer per family; the new `_with_options` functions
cover pairwise alignment, distance and Karcher mean (every curve-to-mean alignment refined).
There is no 1-D closed distance-matrix / median function in closed.rs. The plain
`elastic_align_pair_closed`, `elastic_distance_closed`, `karcher_mean_closed` and their
`_with_config` variants are unchanged (no option there; use `_with_options`).

## Reuse of #92 helpers
`solve_cyclic_141`, the periodic spline interpolation and the golden-section loop moved from
`curve_shape/{geometry,mod}.rs` into shared `alignment/periodic_refine.rs`
(`periodic_spline_shift`, `golden_offset_search`, new `grid_golden_offset_search`).
`curve_shape::geometry::shift_closed_frac` and `refine_seed` now call them; arithmetic and
evaluation order identical (all 10 #92 seed_refine tests + curve_shape pinned probes pass).

## Validation (fdars-core/src/alignment/closed_refine_tests.rs, 7 tests)
Profile g(x)=sin 2πx + 0.6 cos 4πx + 0.3 sin(6πx+0.4), period m in the sample index.
- Spline: integer shifts == `circular_shift` (< 1e-12); 0.37-sample shift vs analytic,
  error < 5e-3 at m=40 and ≥10× smaller at m=80.
- Known 7.37-sample shift, integer → refined distance (k = 7 in all cases), recovered total
  7.370 ± 0.0002 (asserted ±0.01, refined < 0.01 × integer):
  DP λ=0: m=30 0.384 → 3.5e-4; m=45 0.307 → 1.4e-4; m=60 0.203 → 9.4e-5.
  DP λ=1: 0.436 / 0.385 / 0.249 → 3.5e-4 / 1.4e-4 / 9.4e-5.
  RBFGS: 0.178 / 0.089 / 0.068 → 2.5e-4 / 7.0e-5 / 4.1e-5.
- Never larger: shifts {0, 3, 3.05, 3.5, 3.95, 11.37} × {pure shift, perturbed curve} ×
  {DP λ0, DP λ1, RBFGS}: 36 cases, never larger, 30 strictly improved; non-accepted results
  equal the integer result exactly.
- Start-point invariance (m=40, shifts 0…20.2): spread integer 0.30 vs refined 1.5e-4.
- Identity: d(f,f) < 1e-10, rotation 0, offset 0. Symmetry (asserted |d12−d21| ≤ 10 % +1e-4):
  shifted pair DP 1.4e-4/2.5e-4 (integer 0.295/0.305), RBFGS 8.0e-5/1.9e-4; perturbed pair
  DP 0.1432/0.1411, RBFGS 0.1107/0.1144.
- Karcher (m=40, shifts 0/5.37/12.71): max aligned-curve discrepancy integer 0.141 → refined
  6.7e-5; relative shifts recovered within 0.05 (5.370, 12.71).
- Default bit-identity: `_with_options(default)` == `_with_config(default)` ==
  plain function (PartialEq on full results, λ ∈ {0, 0.3}), Karcher likewise; pinned FNV
  hashes `hygiene_tests::closed_curve_hoist_is_bit_identical_to_pre_change` and
  `prune_default_tests::*` (closed pair/Karcher and curve_shape/closed probes) pass.

## Deviation from #92 (justified)
First draft used #92's bare golden section over (−1, 1). Pairwise 7.37 cases passed, but the
Karcher test failed (refined residual 0.29 vs integer 0.14): profiling d(k+δ) for curve 1
against the iteration-1 mean showed a sharp basin (half-width ≈ 0.3 samples) at 5.37 and
secondary minima at ≈ 6.2 / 4.5 — the 1-D free warp partly absorbs a shift. The integer
search picked k = 6 (5.00: 0.3025 vs 6.00: 0.3018, a near-tie), and the golden section from 6
locked onto the 6.21 basin. Added the 8-point grid pre-scan for the 1-D path only
(`grid_golden_offset_search`); #92's curve-shape path keeps its exact algorithm. No assertion
was loosened; the Karcher test passes as written (0.141 → 6.7e-5).

## Cost
≈ 23 extra full pair alignments per pair (integer search ≈ 20–40 shift alignments + 1), so
roughly +60–100 %. Opt-in.

## Gates
- `cargo fmt --all` clean.
- `cargo test -p fdars-core --lib -- closed hygiene_tests prune_default_tests curve_shape:: periodic_refine optim_tests`: 166 passed, 2 ignored; `closed_refine_tests` 7 passed after final edit.
- `cargo test -p fdars-core --doc closed` 6 passed; `--doc seed_refine` 1 passed.
- `cargo clippy -p fdars-core --all-targets --features linalg,parallel -- -D warnings` clean.
- `cargo check -p fdars-core --features serde` clean.
- CHANGELOG `[Unreleased]` entries in root and fdars-core.

## Remaining
None for #95. (The integer search's near-tie behaviour is pre-existing; the refinement now
recovers from a ±1 wrong integer pick via the grid.)
