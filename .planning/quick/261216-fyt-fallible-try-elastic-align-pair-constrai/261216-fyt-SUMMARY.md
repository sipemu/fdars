---
quick_id: 261216-fyt
slug: fallible-try-elastic-align-pair-constrai
issue: 94
status: complete
---
# Quick 261216-fyt: fallible constrained elastic alignment (GH #94) — SUMMARY

## Commits
- `ff7a8415` feat(quick-261216-fyt): fallible try_elastic_align_pair_constrained / try_elastic_align_pair_with_landmarks (closes #94)

## Public API added (additive, non-breaking)
- `alignment::try_elastic_align_pair_constrained(f1, f2, argvals, landmark_pairs, lambda) -> Result<ConstrainedAlignmentResult, FdarError>`
- `alignment::try_elastic_align_pair_with_landmarks(f1, f2, argvals, kind, min_prominence, expected_count, lambda) -> Result<ConstrainedAlignmentResult, FdarError>`
- Re-exported from `alignment` and the crate root next to the siblings (not in `prelude`, siblings aren't).
- Docs of the infallible functions describe their silent behaviour and point to the new functions as 1.0 replacement candidates.

Errors (both): `InvalidDimension` for `f1`/`f2` length != `argvals.len()`, `m < 2`;
`InvalidParameter` for non-finite / non-strictly-increasing `argvals`, non-finite `f1`/`f2`
(names the index), negative / non-finite `lambda`.
`try_elastic_align_pair_constrained` additionally (`parameter = "landmark_pairs"`, message names
the pair): non-finite, outside `[argvals[0], argvals[m-1]]`, not strictly after the previous pair
in both coordinates, snapping to a grid point on the boundary in only one coordinate, or
snapping onto the previous pair's grid row/column (grid too coarse). Pairs snapping to
`(t0, t0)` / `(t1, t1)` are allowed (trivially satisfied, as before not listed as enforced).
=> on accepted input every other pair is enforced (no silent drop).
`try_elastic_align_pair_with_landmarks` additionally: `m < 3` (InvalidDimension, detection
needs 3 points), `LandmarkKind::Custom` (detects nothing), NaN `min_prominence`,
`expected_count > 0` with fewer detected landmarks in `f1` or `f2` (`parameter = "expected_count"`,
names the curve). Detected matched pairs that cannot be enforced on the grid are still skipped
as in the infallible function (data-derived, reported via `enforced_landmarks`; documented).

Valid input is delegated to the unchanged infallible code path (the landmark-matching step was
factored into a private `matched_landmark_pairs` helper used by both), so outputs are
bit-identical by construction.

## Tests (fdars-core/src/alignment/constrained_try_tests.rs, 8 tests)
- bit-identity (`to_bits` of gamma, f_aligned, distance, enforced pairs) vs the infallible
  functions: 8 constrained cases (empty / 1 / 2 / 3 pairs, λ = 0 and > 0, endpoint pairs,
  off-grid pairs), non-uniform grid on [0, 2], 7 with_landmarks cases (Peak 0/1/2, Valley,
  ZeroCrossing 0/1, Inflection, λ = 0 and > 0).
- independent checks: γ passes through every snapped landmark (1e-12), monotone γ, enforced
  list equals the snapped input; true peak positions enforced for with_landmarks.
- one assertion per error branch (variant + parameter name + message content); a test showing the
  rejected inputs are exactly ones the old function silently drops (shorter enforced list).
- doctests for both functions.

## Gates
- `cargo fmt --all` clean
- `cargo test -p fdars-core --lib constrained`: 21 passed; `--lib landmark`: 47 passed
- `cargo test -p fdars-core --doc constrained`: 3 passed
- `cargo clippy -p fdars-core --all-targets --features linalg,parallel -- -D warnings`: clean (only the pre-existing manifest `redundant_homepage` warning)
- pmat complexity of constrained.rs: max cognitive 14 (new helpers ≤ 10)
- No serde types added.

## Other public alignment functions with a similar pattern (not changed)
- `elastic_align_pair_constrained_with_config` (already `Result`) only checks that landmark
  pairs are finite; out-of-order / out-of-domain / colliding pairs are still silently dropped.
  Tightening it would turn current `Ok` results into errors (behaviour change of an existing
  fallible fn) — candidate follow-up: reuse `check_pair_values` + `check_pair_snapping`.
- `elastic_align_pair_penalized` (no fallible sibling): no input validation; silently floors
  `lambda` / `second_order_weight` (`max(0.01)`, `max(1e-6)`).
- `elastic_align_pair`, `_banded`, `elastic_distance(_banded)`, `*_distance_matrix*`,
  `karcher_mean(_banded/_with_band)`, `align_to_target`, `elastic_align_pair_nd`,
  `elastic_distance_nd`: infallible and unvalidated, but each already has a `Result`
  `*_with_config` sibling that validates (`band_frac` ≤ 0 / ≥ 1 fallback is documented).
- `elastic_decomposition`, `tsrvf_transform(_with_method)`, `tsrvf_from_alignment*`,
  `alignment_quality`, `pairwise_consistency`, `diagnose_pairwise`, `amplitude/phase_*distance*`:
  infallible, unvalidated, no fallible sibling — not landmark-style silent fallbacks, left as is.

## Deviations
- `try_elastic_align_pair_with_landmarks` makes a detected count below `expected_count` an
  error (the issue's "count mismatch"); `try_detect_and_register` (#90) kept min-count semantics.
  `expected_count = 0` still means "all detected in both curves".
- No reference library needed (pure input validation).
