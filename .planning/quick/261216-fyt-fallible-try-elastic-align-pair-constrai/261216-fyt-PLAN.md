---
quick_id: 261216-fyt
issue: 94
---
# Quick 261216-fyt: fallible constrained elastic alignment (GH #94) — PLAN

## Goal
Result-returning siblings of `elastic_align_pair_constrained` and
`elastic_align_pair_with_landmarks` (src/alignment/constrained.rs) that reject inconsistent
input with contextual `FdarError`s instead of silently falling back (dropping landmark pairs,
aligning without constraints). Pattern: `try_landmark_register` (278750a5, quick 261216-2ca).

## Public API
- `try_elastic_align_pair_constrained(f1, f2, argvals, landmark_pairs, lambda) -> Result<ConstrainedAlignmentResult, FdarError>`
- `try_elastic_align_pair_with_landmarks(f1, f2, argvals, kind, min_prominence, expected_count, lambda) -> Result<ConstrainedAlignmentResult, FdarError>`
- Re-exported from `alignment` and the crate root next to the infallible functions.

## Validation
- shared: lengths of f1/f2 vs argvals, m >= 2, argvals finite & strictly increasing, f1/f2 finite, lambda finite & >= 0.
- constrained: landmark pairs finite, inside [t0, t1], strictly increasing in both coordinates; after
  grid snapping no pair may be silently dropped (snaps onto the previous waypoint, or onto an
  endpoint in only one coordinate). Pairs snapping to (0,0)/(m-1,m-1) are trivially satisfied.
- with_landmarks: m >= 3, kind != Custom, min_prominence not NaN, expected_count > 0 requires
  that many detected landmarks in both curves.
- Then delegate to the infallible code path -> bit-identical on valid input.

## Tasks
1. Implement + docs/doctests; old docs point to new fns (1.0 replacement candidates).
2. Tests: bitwise identity on several valid cases; one test per error branch.
3. Re-exports, CHANGELOGs, gates, SUMMARY.
