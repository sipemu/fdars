---
quick_id: 261223-iaf
issue: 120
status: complete
commits:
  - 8f556305 fix(quick-261223-iaf): correct SVD and eigendecomposition of rank-deficient matrices
---
# Summary: GH #120 (wrong SVD for rank-deficient matrices)

## Cause
`compute_2x2_uptrig_svd` in nalgebra divides a cancelled difference by the smaller singular
value. For a singular 2x2 block the left vectors are rotated by an arbitrary angle, and the
singular values get a wrong scale. Bidiagonalization and QR steps are accurate. Changing only
that function in a copy of the code removed all errors above 1e-11. Still present in 0.35.0.

| Decomposition | Result on low-rank, duplicated, decaying, graded matrices |
|---|---|
| nalgebra 0.33 SVD | errors up to 1.0 (relative); orthogonality off by up to 1e-8 in rare cases |
| nalgebra 0.33 symmetric eigen | also wrong: up to 3e-2, NaN for entries spanning 1e-280. Also 3e-9 for `[1 1e-7; 1e-7 2]`; that case is correct in 0.35.0 |
| faer SVD and symmetric eigen | at most 2e-13; not guarded |
| nalgebra eigenvalues only (`tolerance/mvtol.rs`, random Wishart matrices) | at most 3e-15; not guarded |

The eigendecomposition and all SVD sites other than `fdata_to_pc` use nalgebra in the
`linalg` build too, so that build was also exposed.

## What changed
- `fdars-core/src/linalg/decomp.rs` (new): check and fallbacks. The check uses 4 fixed
  pseudo-random vectors, tolerance `16 eps max(dim, 16)` relative (1.4e-13 for 40 points).
  In 20436 random matrices the worst error that passed was 1.75 times the tolerance.
- `svd_checked`, `symmetric_eigen_checked` use it; new `svd_unordered_checked`,
  `symmetric_eigen_checked_eps`. nalgebra now runs with an iteration limit.
- `fdata_to_pc` (default build), `bayesian_align_group`, `curve_shape_pca` moved to the helpers.
- If the fallback fails the check too: `ComputationFailed`. Did not happen in any test.
- `argvals_grid`: the exact comparison with `elastic_tolerance_band` uses 51 instead of 201
  points (71 s -> 20-25 s in debug).

## The three argvals_grid failures (default features)
Each was run with no guard, SVD guard only, eigen guard only: fails, passes, fails. The SVD is
the cause of all three. Their data and tolerances are unchanged.

## Overhead on `fdata_to_pc` (release, default features, against 0.49.2; loaded machine)
| n x m | before (median) | change of median / minimum |
|---|---|---|
| 20 x 31 | 0.069 ms | +10 % / +11 % |
| 50 x 101 | 0.98 ms | +5 % / +0.4 % |
| 100 x 101 | 3.6 ms | -0.7 % / -3 % |
| 200 x 200 | 31 ms | -7 % / -1 % |
| 1000 x 500 | 754 ms | -2 % / -0.6 % |

From 100 x 101 on the overhead is below the timing noise. Results were bit-identical to 0.49.2.

## Tests
- `linalg::decomp::tests`: rank 1 to full, 12 shapes, scales 1e-300 to 1e300, duplicated rows
  and columns, decaying and graded spectra. Reconstruction, orthogonality and values against
  a two-sided Jacobi method written in the test; bit identity with nalgebra; fallbacks directly.
- `tests/low_rank_fpca.rs`: the 60 configurations of the issue.

## Gates
| Run | default | `--features linalg` |
|---|---|---|
| `argvals_grid` | 14 passed | 14 passed |
| `nonfinite_decompositions` | 36 passed | 37 passed |
| `svd_equivalence` | 0 tests (file needs `linalg`) | 1 passed |
| `low_rank_fpca` | 1 passed | 1 passed |
| lib, affected modules | 2017 passed, 5 ignored | 2024 passed, 5 ignored |
| `equivalence_*`, `validate_*`, `integration_*` | passed | passed |

No pinned value changed. The lib runs skipped the slow `pl_exact`, `dpmeans` and
`boxplot_from` tests. Doc tests of the three modules, fmt, clippy (`--all-targets --features linalg,parallel`), wasm32 check
and Rust 1.81 check pass. pmat: no finding outside `benchmarks/`, `scripts/`, `validation/`.
Clippy `--all-targets` with default features fails on an unused function in
`benches/audit_hotpaths.rs`, which this change does not touch.

## Open
- Upstream report: `nalgebra-svd-upstream-issue-draft.md` and `nalgebra-svd-repro.rs`, not posted.
