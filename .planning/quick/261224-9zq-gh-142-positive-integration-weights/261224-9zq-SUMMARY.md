---
quick_id: 261224-9zq
issue: 142
status: complete
---
# Summary: GH #142, negative Simpson weights

The finding holds. `elastic_spm_phase1` on 41 points with a gap failed with "SPE mean=-0.000091" (two-bump curves with
noise at the last point but one before the gap). Norms were negative, distances NaN, and `pace_fpca` and
`ssvd` stopped with an error.

## Callers

Lines are those of the new code. "Positive" uses `grid::fpca_weights` (#139): Simpson, or trapezoidal for the whole grid
if one Simpson weight is not positive.

| Caller | Purpose | Class |
|---|---|---|
| utility.rs:162, 225 | inner product, Gram matrix | positive |
| fdata.rs:821, 1390, 1420 | Lp norm, `CurveLp`, geometric median 1D and 2D | positive |
| distance.rs:118; metric/lp.rs:295, 341, 381, 412; metric/deriv.rs:141, 205; metric/hshift.rs:54, 74 | distances | positive |
| clustering.rs:153, 645, 748, 830, 954, 1145; clustering_advanced.rs:415 | distances to centres, reconstruction error | positive |
| classification/kernel.rs:143, 339; scalar_on_function/nonparametric.rs:18, 635 | kernel distances (also `fregre_gkam`) | positive |
| depth/spatial.rs:125, 130, 403 | norms | positive |
| regression.rs:864 | PLS inner product | positive |
| fpca_variants.rs:293, 453, 454, 921; pace_fpca.rs:175; irreg_fdata/face.rs:58; fts/spectral.rs:364 | variances, `sqrt(w)` | positive |
| fts/spectral.rs:527; fts/acf.rs:302, 564 | squared errors, Hilbert-Schmidt norms | positive |
| optimal_design.rs:546; fof_regression.rs:592; scoring.rs:68, 93, 135, 189, 227 | integrated variance and errors | positive |
| inference/permutation.rs:168; inference/anova.rs:172 | test statistics | positive |
| spm/stats.rs:239, 298; spm/contrib.rs:152 | SPE | positive |
| spm/partial.rs:476, 479 | projection; must have the weights of the chart's FPCA | positive |
| conformal/partial.rs:1464 | segment distance | positive |
| peer.rs:649, 733, 1328 | ∫xβ, a plain integral, but `lpeer` combines it with scores from `fdata_to_pc` | positive, for consistency |
| density_fda.rs:248, 357, 459; frechet/space.rs:177 | distribution and quantile functions (`cumulative_trapz`) | must not decrease |
| conformal/partial.rs:1949 | warp from ψ (`cumulative_trapz`), without a running maximum | must not decrease |
| warping.rs `psi_to_gam` | warp from ψ (`cumulative_trapz`), takes the running maximum since #140 | left, see decisions |
| utility.rs `integrate_simpson` | plain integral, Simpson by name | left |
| smooth_basis.rs:155; basis/exponential.rs, polygonal.rs, power.rs | own even quadrature grids | left |
| alignment/*, elastic_*, `fdata_to_pc`, other conformal functions | positive weights since #139 | nothing to do |

## Decisions

- **Running integrals:** `cumulative_integral_stable` (#139) alone would change results on grids where one pair
  of steps differs by a factor between 2 and about 2.7 but every weight is positive. The new internal
  `cumulative_integral_positive` therefore uses it only where a Simpson weight is not positive, and `cumulative_trapz`
  otherwise.
- **`psi_to_gam` keeps Simpson's rule.** I had switched it too. `elastic_fpca_agrees_with_a_fine_even_grid`
  (`tests/uneven_grid_alignment.rs`, #139) then failed: error of the first vertical eigenvalue 0.151 on the grid with a gap,
  bound 0.1. The function can no longer decrease since #140, and Simpson's rule is more accurate for a smooth ψ, so the
  switch was taken back.
- **Surfaces:** `grid::fpca_weights_2d`, the product of two `fpca_weights`.
- `simpsons_weights`, `simpsons_weights_2d`, `cumulative_trapz`: only their docs changed.

## Before and after

A temporary probe wrote the full `Debug` output of about 120 results on each of 10 grids. The table holds for default
features and for `--features linalg`.

| Grids | Results | Unchanged bits |
|---|---|---|
| even (4: 31 and 30 points, shifted, years) | 488 | 488 |
| uneven, all weights positive (3) | 366 | 366 |
| with a negative weight (3) | 354 | 31 |

The probe ran while `psi_to_gam` was still switched. Taking that back restored the old code of this function, so the
first two rows hold as they are; in the third, fewer results change now.

On the last three grids 12 more results exist now, where an error left nothing to continue with. No result there
is NaN or an error any more. `simpsons_weights`-based plain integrals and `cumulative_trapz` are the same on all grids.

**Cost for smooth curves:** the trapezoidal rule can be less accurate. The norm of sin(2πt) on the
grid with a gap has an error of 0.66 % instead of 0.24 %.

## Tests

`tests/positive_weights.rs`, 12 tests. On the old code 9 fail, among them `elastic_spm_phase1`.

- Three passed there and still do: accuracy of a smooth norm, `psi_to_gam` (its dips were flattened by #140), and the
  elastic distance (#139).
- `densities_with_known_answers` got its bounds from printed errors on old and new code, before (old → new): W2 error
  0.0050 → 0.0017, barycenter 3.45 → 0.52, regression 1.21 → 0.52, lqd round trip 0.385 → 0.145. Checked with
  the old integral put back temporarily: the test fails.

**Conflicts with existing tests:** none in the final code. No existing test was edited.

## New findings, not fixed

1. **regression.rs:761 `pls_deflate_x`: PLS does not remove its components, also on even grids.** The loadings contain the
   integration weight (line 747), and `t p'` is subtracted from X without dividing it out, so only a small share is removed.
   In a run with 3 components, the scores of components 1 and 3 had a cosine of 0.9999 (41 and 201 points). Same kind of error
   as #141; it affects everything built on `fdata_to_pls`.
2. density_fda.rs `lqd_transform` and `inverse_lqd`: the round trip fails for steep densities on even grids too. Error 6.6 for a
   normal density with sd 0.05 (height 8) on 41 and 201 points; 78 for half a normal density with its peak at the edge (height 4,
   201 points). Cause not examined; the quantile grid had 201 points.
3. density_fda.rs:248, 459 and frechet/space.rs:177: the distribution function can also decrease slightly on even grids
   (by 6e-5 for sd 0.01 on 41 points), because Simpson's rule for two intervals can be below the trapezoidal rule for
   the first. Changing it would change valid results.
4. spm/frcc.rs:228: the pointwise R² assumes an even grid (documented there).
5. `horiz_fpns` duplicates `horiz_fpca` (see #141); one of them could go before 1.0.

## Gates

Run once for #141 and #142, on the final code (88a17396). After the test runs only three doc-comment links
were changed; fmt and `cargo doc` were run again after that.

| Gate | Result |
|---|---|
| lib and integration tests, default features, `--no-fail-fast` | 4531 passed, 0 failed, 12 ignored |
| the same with `--features linalg` | 4546 passed, 0 failed, 9 ignored |
| doc tests, default / `linalg` | 540 / 541 passed, 0 failed, 5 ignored each |
| `cargo fmt --check`; clippy `--all-targets --features linalg,parallel -D warnings` | clean |
| `cargo doc` with warnings as errors: as CI (`linalg,parallel,serde`), and default features | clean |
| `cargo check --features serde`; Rust 1.81 `check --lib` | compile |
| `--no-default-features`: the two new test files | 18 passed |
| pmat gate | exits 1; nothing in `fdars-core`, 36 findings in `benchmarks/` and `validation/` as before |

Not run: Rust 1.87 with `linalg`, the full suite without default features, WASM, a benchmark. The new work is linear in the
number of grid points.
