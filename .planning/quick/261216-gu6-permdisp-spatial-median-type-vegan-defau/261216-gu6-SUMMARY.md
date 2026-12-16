---
quick_id: 261216-gu6
status: complete
issue: 96
commits:
  - c835dd19
---
# 261216-gu6 SUMMARY — GH #96: PERMDISP spatial-median type (vegan default)

## Commits
- `c835dd19` feat(quick-261216-gu6): PERMDISP spatial-median type (vegan betadisper default) (closes #96)

## Public API added (additive, non-breaking)
- `inference::PermdispType { Centroid (default), Median }` (`#[non_exhaustive]`, serde-gated), crate-root re-export.
- `inference::permdisp_with(dist, labels, strata, n_perm, seed, kind) -> PermdispResult`, crate-root re-export.
  `permdisp` unchanged (= `Centroid`).
- `PhaseAmplitudeTestConfig::dispersion_type: PermdispType` (default `Centroid`).
- Internal: `inference/permdisp_median.rs` (PCoA axes via nalgebra `symmetric_eigen`, R `vmmin` port, medians).

## Design notes (read from vegan 2.7.8 source)
- vegan's `spatialMed` calls `ordimedian()` **separately** on positive- and negative-eigenvalue axes;
  `ordimedian` is `optim(coordinate-wise median, Σ‖xᵢ−m‖, analytic gradient, method = "BFGS")` with
  defaults (maxit 100, reltol √ε, abstol −∞) — **not** Weiszfeld. Matching vegan to 1e-8 therefore
  requires reproducing its (approximate, reltol-terminated) BFGS path, so R's `vmmin` (src/appl/optim.c,
  fetched from r-source trunk) is ported line for line, incl. NaN-gradient behaviour at data points
  (start on a data point → optimizer stops there, as in R).
- Axis filter `|λ| > max(√ε, √ε·λ₁)`, `z = √max(0, ‖v⁺−m⁺‖² − ‖v⁻−m⁻‖²)` as vegan. Permutation scheme
  shared with the centroid type.
- Caveat (documented): with repeated eigenvalues the eigenbasis is arbitrary, so the BFGS start /
  path (and thus the approximate median) may differ from vegan at the reltol level.

## Validation (vegan 2.7.8)
- Script `golden_permdisp_median.R` + `golden_permdisp_median.out` in this dir; tests in
  `fdars-core/src/inference/distance_tests_golden.rs`.
- Case D (Euclidean, 3 groups), E (Manhattan, 8 pos / 9 neg axes), G (Manhattan^1.7, 8 pos / 11 neg axes):
  z per observation, group dispersions, F and parametric p to 1e-8 rel; permutation p (9999 each side)
  within 4 combined MC SEs. Medians agree with R's optim output to ~1e-15 (debug check case D).
- `permdisp_with(.., Centroid)` == `permdisp` exactly; existing centroid goldens unchanged.
- Euclidean configuration: median distances within 1e-3 of the exact (Weiszfeld-converged) spatial
  median; invariant to group relabelling. Doctest: 1-D median with an outlier.
- Elastic test: `dispersion_type = Median` equals standalone `permdisp_with` on returned matrices.

## Gates
- `cargo fmt --all` clean.
- `cargo test -p fdars-core --lib -- permdisp distance_tests_golden phase_amplitude_test permanova`: 36 passed (re-run after final edit).
- `cargo test -p fdars-core --doc -- permdisp phase_amplitude`: 3 passed.
- `cargo clippy -p fdars-core --all-targets --features linalg,parallel -- -D warnings`: clean.
- `cargo check -p fdars-core --features serde`: clean.
- pmat: max cognitive in new file 18 (`line_search`); vmmin decomposed into a state struct.

## Deviations / not done
- The issue/brief described a Weiszfeld-type iteration; vegan actually uses optim BFGS, so that was
  ported instead (required for the 1e-8 match). `bias.adjust` (vegan option) not implemented.
