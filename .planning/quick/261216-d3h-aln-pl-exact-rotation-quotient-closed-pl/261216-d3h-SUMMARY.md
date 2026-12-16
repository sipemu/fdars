---
status: complete
quick_id: 261216-d3h
issue: 91
---
# Summary — exact PL (a,b) distance: rotation quotient + closed PL curves (GH #91)

## Commits
- `cc99b635` feat(quick-261216-d3h): rotation quotient + closed polygons for the exact PL (a,b) distance (body `closes #91`)
- docs commit (PLAN + SUMMARY + STATE)

## Public API added (re-exported from `alignment` and the crate root)
- `AbPlConfig { rotation (false), closed (false), rotation_grid (36), rotation_tol (1e-8), max_iter (20) }` — `#[non_exhaustive]`, `Default`, `validate()`, serde (struct-level `serde(default)`).
- `ab_elastic_match_pl_with(c1, c2, a, b, &AbPlConfig) -> AbPlMatching`, `ab_elastic_distance_pl_with(..) -> f64`.
- `AbPlMatching` gains `rotation: FdMatrix` (d×d, applied as `R·c2`; identity by default), `start1`, `start2` (input vertex indices of the optimal cut; 0 for open curves).
- Internals of `pl_exact.rs` refactored without changing arithmetic: `indexed_segments` (closing segment option), `PlGrid::from_segments` (optional rotation of c2's segments; lengths from the unrotated segments), `pl_similarity`, `pl_backtrack`, `validate_ab`. New file `curve_shape/pl_quotient.rs`.

## Algorithm
- Planar rotation: `S(φ)` evaluated exactly by the PL DP; uniform grid of `rotation_grid` angles (incl. φ = 0, whose `Rot(0)` is exactly the identity, so never worse than the non-rotated distance), golden-section refinement of the ±1-grid-step brackets of the 3 best grid angles to `rotation_tol`.
- d ≥ 3: alternation exact PL match → weighted Kabsch on matched cell pieces (masses √(ΔsΔt), unit tangents; exact for λ = 1 without clipped cells) → exact re-evaluation, improvements only; starts: identity, Kabsch `R0` of the arc-length-proportional correspondence, and (d = 3) `Q_k R0` for `rotation_grid` super-Fibonacci quasi-uniform rotations (left multiplication ⇒ search equivariant under rotating c2); 3 best then polished by a compass search over plane rotations `G_ik(±δ)R`, δ halved 0.05 → `rotation_tol`. Multi-start local — not certified global for d ≥ 3 (documented).
- Closed: polygons closed by last → first vertex (zero-length closing segment dropped, so a repeated first vertex is the same polygon). Distance = min over all N1·N2 vertex cuts (i, j) of the open exact distance of the cyclically relabelled segment lists (parallel via `iter_maybe_parallel!`, deterministic first-maximiser tie-break). With rotation, each rotation evaluation is the closed minimum.
- Theorem-6(3) slope pruning: **skipped** — it restricts the P-segment slope window of the searchlight sweep; not straightforward to add without risking exactness, and the closed/rotation variants' cost is dominated by the number of DP solves, not the sweep. Still `O(N1²N2²(N1+N2))` per solve.

## Validation (`pl_exact_quotient_tests.rs`, 13 tests, 1 slow ignored)
- Default path: ValuePin of distance/similarity/lengths/path for 15 (a,b) × pair cases recorded on 837a5bde before the change (rtol 1e-12) + `_with(default) == ab_elastic_match_pl` struct equality.
- Planar rotation: d(β, Oβ) < 1e-6 and recovered angle = −φ (1e-6) for 5 (a,b) × 2 curves × 3 angles; d(β1, Oβ2) = d(β1, β2) and symmetry d(Oβ2, O'β1) within 1e-6; d_rot ≤ d_plain; reported rotation reproduces the distance (1e-12); **independent dense scan** of 1440 angles with the plain exact distance: d_rot ≤ scan min and within 1e-3 relative.
- Space curves (d = 3): d(β, Oβ) < 1e-6 with R·O = I (1e-6), d(β1, Oβ2) = d(β1, β2) (1e-6) for 2 rotations × 5 (a,b); d_rot ≤ min over 2000 independent axis-angle rotations evaluated exactly (all 5 (a,b), incl. λ = 2 where the first, 2-start version was caught in a local optimum — fixed by the multi-start + polish before commit).
- Closed: cyclic relabelling of either curve (all c1 shifts × 2 c2 shifts) gives the same distance (1e-12), with and without rotation; repeated first vertex = same distance; symmetry (1e-12); identity (relabelled self < 1e-7); reported cut consistent with a known relabelling; closed ≤ open distance of the same explicitly closed polygons; closed+rotation ≤ closed; **vertex-cut sufficiency check**: subdividing all segments (adding interior points as candidate cuts, curves unchanged) leaves the distance unchanged within 1e-7 for 5 (a,b) × 2 subdivisions; closed + rotation invariance (rotated, relabelled copies) within 1e-6.
- Against the curve_shape F-transform DP (Elastic{a,b}, scale = false) for (a,b) ∈ {(1,½),(1,1),(3,1)}:
  - open + rotation (m = 101, 401): same expectations as the #68 test (gap shrinking, > −3% / −0.5%, < 5%).
  - closed and closed + rotation (DP with seed fixed at the exact optimal cut, m = 101, 201, 401): gap shrinks at ≥ the 1/m rate (×≤0.6 per doubling) and the Richardson extrapolation 2g(400) − g(200) lies in [−1%, 5%). Example (1,½) closed: −4.9%, −2.3%, −1.1% (extrapolated +0.05%); (1,1) closed+rot DP 0.636, 0.672, 0.686 → exact 0.7046 (the DP's own rotation converges to the PL one, −0.917 → −0.928 vs −0.923 rad).
  - Slow `#[ignore]` test with the seed-searched closed DP; release numbers (1,½): −4.9%, −2.3%, −1.1%, −0.39% at m = 101…801 (no rotation), +0.44%, −1.3%, −0.40% at m = 101…401 (rotation) — seed search picks the PL-optimal cut.
- Config validation errors.

## Expectation change (justified)
The first draft of the closed DP-comparison test reused the open-curve thresholds of #68 (gap > −0.5% at m = 401); the closed polygons gave −1.1% … −2.6%. Diagnosis (not a loosening of an established bound): the same gaps arise with the *open* DP on the same samples (so not the closure projection), they halve per doubling of m (clean O(1/m)), and the DP's rotation converges to the exact one — it is central-difference corner rounding, larger here because the closed polygons have 5–6 corners turning 0.9–1.4 rad (open test polygons ≤ 0.8 rad at 3–4). The closed assertion was therefore replaced by a rate + Richardson-extrapolation criterion (stricter in form); the open+rotation case keeps the original thresholds.

## Gates
- `cargo fmt --all` clean.
- `cargo test -p fdars-core --lib curve_shape`: 124 passed, 2 ignored (pre-existing optim diagnostic + new slow seed-search DP test); `--lib pl_exact` 22 passed.
- `cargo test -p fdars-core --doc curve_shape` 28 passed; `--doc ab_elastic` 4, `--doc AbPl` 1.
- `cargo clippy -p fdars-core --all-targets --features linalg,parallel -- -D warnings` clean.
- `cargo check -p fdars-core --features serde` and `--no-default-features` clean; `RUSTDOCFLAGS=-D warnings cargo doc --no-deps` clean.
- pmat: max cognitive in `pl_quotient.rs` = 17 (`polish`).

## Not done / notes
- Theorem-6(3) pruning (optional) not implemented — see above.
- d ≥ 3 rotation is a multi-start local search (validated against 2000 exact samples, not certified global); d ≥ 4 uses only identity + R0 starts plus polish.
- Closed exactness relies on the optimal closed matching passing through a grid vertex (Lahiri et al. structure); supported empirically by the subdivision test, not proven here.
- A release build of the test binary was made once for the slow diagnostic (`target/release`).
