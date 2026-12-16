---
quick_id: 261216-2ca
slug: fallible-try-landmark-register-gh-90
issue: 90
status: complete
---
# Quick 261216-2ca: fallible `try_landmark_register` (GH #90) — SUMMARY

## Commits
- `278750a5` feat(quick-261216-2ca): fallible try_landmark_register / try_detect_and_register (closes #90)

## Public API added (additive, non-breaking)
- `landmark::try_landmark_register(data, argvals, landmarks, target) -> Result<LandmarkResult, FdarError>`
- `landmark::try_detect_and_register(data, argvals, kind, min_prominence, expected_count) -> Result<LandmarkResult, FdarError>`
- Both re-exported at the crate root next to `landmark_register` (not in `prelude`: the landmark siblings are not there).
- Docs of `landmark_register` / `detect_and_register` point to the new functions and name them 1.0 replacement candidates. Module doc lists them.

Errors (`try_landmark_register`): `InvalidDimension` for empty data, `argvals.len() != m`,
`landmarks.len() != n`, ragged per-curve counts (names the curve), target length != K;
`InvalidParameter` for non-finite / non-strictly-increasing argvals, landmarks (per curve) and
target, and landmarks/target outside `[argvals[0], argvals[m-1]]` (closed). K = 0 is allowed
(identity warps, as before). Validation then delegates to `landmark_register`, so valid-input
output is identical by construction.
`try_detect_and_register`: data/argvals checks + NaN `min_prominence`; ragged detected counts
remain allowed (same min-count semantics as `detect_and_register`).

## Tests (fdars-core/src/landmark.rs)
- bit-identity (`to_bits`) vs `landmark_register`: K=1/2, with/without target, endpoint targets, K=0, non-uniform grid
- independent check: gamma(target) == source landmark
- one assertion per error branch (variant + parameter name), incl. "curve 1" in ragged message
- `try_detect_and_register` bit-identity over Peak/Valley/ZeroCrossing × count 1/2 + error branches
- doctests for both functions

## Gates
- `cargo fmt --all` clean
- `cargo test -p fdars-core --lib landmark`: 44 passed
- `cargo test -p fdars-core --doc landmark`: 5 passed
- `cargo clippy -p fdars-core --all-targets --features linalg,parallel -- -D warnings`: clean (only the pre-existing Cargo manifest `redundant_homepage` warning)
- No serde types added.

## Other landmark-family functions with the infallible pattern (not changed)
- `alignment::elastic_align_pair_with_landmarks` (src/alignment/constrained.rs) returns
  `ConstrainedAlignmentResult` directly and does no input validation (relies on
  `detect_landmarks`, which returns an empty Vec for m < 3 or argvals mismatch). It belongs to
  the constrained-alignment family (`elastic_align_pair_constrained`, also infallible), so a
  fallible variant should be done for that family as a whole — left for a follow-up.
- `landmark::detect_landmarks` returns `Vec<Landmark>` and silently returns empty on m < 3 or
  argvals mismatch; empty is a legitimate "nothing found" result, so no fallible variant added.
- `alignment::landmark_shift_*` already return `Result` — fine.

## Deviations
- Also validates `argvals` (finite, strictly increasing): needed to define the domain for the
  out-of-domain check. No reference library needed (pure input validation).
