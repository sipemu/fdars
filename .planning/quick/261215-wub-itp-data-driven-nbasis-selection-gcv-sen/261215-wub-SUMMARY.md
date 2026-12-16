---
quick_id: 261215-wub
issue: 86
status: complete
---
# Summary — ITP nbasis default protection (GH #86)

## Commits
- `3c68042b` feat(quick-261215-wub): label-free ITP nbasis selection + nbasis ladder (closes #86)
- docs(quick-261215-wub): PLAN, SUMMARY, STATE (this commit)

## Public API added (additive, non-breaking)
- `inference::ItpNbasisSelection { Fixed (default), Auto }` (serde, `#[non_exhaustive]`).
- `inference::ITP_DEFAULT_NBASIS_CANDIDATES = [8, 10, 12, 15, 20, 25, 30, 40, 50]`.
- `ItpRegionConfig.nbasis_selection`, `ItpRegionConfig.nbasis_candidates`.
- `inference::itp_select_nbasis(data_a, data_b, argvals, candidates) -> ItpNbasisChoice`
  (`candidates, n_basis, effective_df, gcv, gcv_selected, finest_supported, selected`).
- `inference::itp_two_pop_regions_ladder(data_a, data_b, argvals, config) -> Vec<ItpRegionsResult>`.
- `ItpRegionsResult.nbasis_selection: Option<ItpNbasisChoice>`.
- `LocalDifferenceConfig.nbasis_selection / nbasis_candidates`,
  `LocalDifferenceTest.nbasis_selection`.
- All re-exported from `inference` and the crate root. CHANGELOGs (root + fdars-core) updated.
- Rustdoc of `itp_two_pop_regions`, `ItpRegionConfig`, `elastic_local_difference_test`,
  `LocalDifferenceConfig` documents both failure modes and the options.

## Rule (Auto)
`selected = max(gcv_selected, finest_supported)`: GCV (`m·RSS/(m−df)²`) of the LS B-spline
fit of the pooled (label-free) mean gives the coarsest basis that represents the mean (floor
against smearing); `finest_supported` = largest candidate with `2·df ≤ m`. Label-free ⇒
invariant under relabelling ⇒ ITP permutation null and IWER control unchanged.

## Deviation from plan (evidence-driven)
Planned pure pooled-mean GCV. A seeded study (15–20 reps/setting, m = 50/101, Gaussian bumps
width 0.05–0.25, both issue scenarios, null) showed pure GCV lands in the closure's power
dip (picks 15 for the moderate bump; hit 9/15 vs 13/15), while the finest-supported rule
with a GCV floor matched or beat fixed 15, pure GCV, 2×GCV, a Bonferroni union over the
ladder and a Markov majority vote, with no spurious regions. Limitation (documented): very
narrow bumps (width 0.05 on m = 101) are not detected reliably by any non-smearing basis on
the default ladder.

## Tests (fdars-core/src/inference/itp.rs, alignment/local_difference_tests.rs)
- `issue86_auto_recovers_two_regions` — scenario 1 (n=30, m=101, sd 0.15): fixed 15 gives
  >10 regions; Auto (selects 50) gives exactly 2 regions, Positive ⊂ (0.25,0.5), Negative ⊂
  (0.65,0.9), covering the true centres.
- `issue86_auto_detects_moderate_bump` — scenario 2 (m=50, sd 0.1): fixed 15 min adjusted
  p > 0.05; Auto (selects 25) flags a Positive region covering 0.7 within [0.5,0.9].
  (Seeded; the study puts Auto's power ≈ 80–85 % here.)
- `issue86_selection_is_label_free` — swapping curves between groups leaves the choice unchanged.
- `issue86_gcv_matches_independent_least_squares` — GCV vs nalgebra SVD LS on the non-vanishing
  columns (rel 1e-8); exact cubic → GCV ≈ 0; unsupported candidates → error.
- `issue86_fixed_default_bit_identical_and_ladder_consistent` — default config equals the
  pre-#86 pipeline bit for bit; ladder sorted/deduped/filtered and equal to fixed calls.
- `issue86_auto_null_no_regions`; `gcv_nbasis_selection_passes_through` (elastic test).
No external reference values: R fdatest has no nbasis selection; validation is via
independent LS, invariants and the issue scenarios.

## Gates
- `cargo fmt --all` ✓
- `cargo test -p fdars-core --lib itp` 24/24 ✓ (also `--no-default-features`) ;
  `--lib local_difference` 7 passed, 1 ignored (pre-existing long null study) ✓
- `cargo test -p fdars-core --doc itp` 4/4 ✓, `--doc local_difference` 1/1 ✓
- `cargo clippy -p fdars-core --all-targets --features linalg,parallel -- -D warnings` ✓
  (only the pre-existing manifest `package.homepage` warning)
- `cargo check -p fdars-core --features serde` ✓

## Not done
- No change to the default `nbasis` (kept bit-identical by design) and SCB is not made the
  default local test (would be breaking); the smearing signature is not flagged as a separate
  result field — the docs and `itp_two_pop_regions_ladder` cover it.
- pyfda / fdars-r wrappers not updated (external repos).
