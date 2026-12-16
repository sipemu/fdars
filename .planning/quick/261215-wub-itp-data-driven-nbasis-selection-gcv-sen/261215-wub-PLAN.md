---
quick_id: 261215-wub
issue: 86
---
# Quick 261215-wub — ITP nbasis default protection (GH #86)

## Goal
`itp_two_pop_regions` / `elastic_local_difference_test` (ITP path) default to
`nbasis = 15`, which can smear a strong effect into many spurious regions or
lose a moderate effect in the closure. Offer an additive, opt-in data-driven
`nbasis` and a sensitivity diagnostic; document the trade-off. Defaults stay
bit-identical; ITP numerics for an explicit `nbasis` unchanged.

## Public API (additive)
- `ItpNbasisSelection { Fixed (default), Auto }` (planned as `PooledMeanGcv`;
  renamed after the power study, see SUMMARY).
- `ItpRegionConfig.nbasis_selection`, `ItpRegionConfig.nbasis_candidates`
  (default ladder).
- `ItpNbasisChoice` diagnostic (candidates, actual n_basis, df, GCV, gcv_selected, finest_supported, selected).
- `itp_select_nbasis(data_a, data_b, argvals, candidates)`.
- `itp_two_pop_regions_ladder(data_a, data_b, argvals, config)` — per-nbasis
  results (sensitivity).
- `ItpRegionsResult.nbasis_selection: Option<ItpNbasisGcv>`.
- `LocalDifferenceConfig.nbasis_selection / nbasis_candidates`,
  `LocalDifferenceTest.nbasis_selection`.

## Algorithm
(Revised after a seeded power study: selected = max(GCV choice, finest
candidate with 2·df ≤ m).) GCV of the least-squares B-spline fit of the **pooled (label-free) mean**
curve: `GCV(p) = m·RSS(p) / (m − df(p))²`, `df` = number of basis functions
not vanishing on the grid. Label-free ⇒ the selected `nbasis` is invariant
under label permutation, so the permutation ITP stays exactly valid
conditional on the selection.

## Validation
- Issue scenario 1 (2 regions, 50 % support) and scenario 2 (moderate bump,
  m = 50) as Rust tests: GCV option recovers the true regions.
- Label-permutation invariance of the selection; GCV hand-check (exact fit
  when the mean lies in the spline space → RSS ≈ 0).
- Default config bit-identical with the explicit Fixed path.

## Tasks
1. itp.rs: selection enum, GCV helper, config/result fields, ladder fn, docs.
2. local_difference.rs: pass-through + docs.
3. Re-exports, CHANGELOGs, tests, gates, commits.
