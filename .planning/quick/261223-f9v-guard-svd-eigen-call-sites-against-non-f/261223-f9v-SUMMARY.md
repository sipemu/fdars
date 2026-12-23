---
quick_id: 261223-f9v
issue: 115
status: complete
commits:
  - b1762ef3 fix(quick-261223-f9v): reject non-finite values before SVD / eigendecomposition
---
# Summary: GH #115 (non-finite values and SVD / eigendecomposition)

## What changed
Crate-private helpers in `fdars-core/src/linalg.rs`; no public API added, no signature changed.
- `check_finite`, `svd_checked`, `symmetric_eigen_checked`: check the matrix right before the
  decomposition, so values that overflow inside a computation are caught too.
- `check_finite_input`, `check_finite_regression`: input checks where an intermediate step
  hides the bad value (`NaN.max(0.0)`, all-zero basis on an infinite grid) or where a caller
  skips failed refits.

Cause: nalgebra 0.33 `SVD::new` has no iteration limit. With NaN it does not return, or for
small matrices panics "Singular value was NaN". `SymmetricEigen` returned NaN in the cases
tried, so those functions gave `Ok` with NaN. nalgebra scales by the largest entry first, so a
finite matrix is safe.

## Call sites
Paths under `fdars-core/src`. "Reach" = can non-finite values reach the site.

| Site | Public functions | Reach | Done |
|---|---|---|---|
| regression.rs `fdata_to_pc` (nalgebra + faer) | `fdata_to_pc` and all FPC callers | yes | check before both backends, `Err` |
| regression.rs `ridge_regression_fit` (anofox) | same | yes (NaN `y` panicked) | input check, `error: Some` |
| kshape.rs `shape_extraction` | `kshape_fd` | yes | `Err` |
| pace_fpca.rs `eigendecompose_cov` | `pace_fpca`, `face_trajectory` | yes | `Err` |
| function_on_scalar.rs `CenteredFosrSystem::new` | `fosr` | already rejected | helper as well |
| smooth_basis.rs `invert_penalized_system` | `smooth_basis`, `basis_nbasis_cv` | yes | check before Cholesky + grid check; `Err` / infinite score |
| pda.rs `solve_pointwise_pda` | `principal_differential_analysis` | yes | `Err` |
| seasonal/ssa.rs `svd_decompose` | `ssa`, `ssa_fdata`, `ssa_seasonality` | yes | existing failure value |
| alignment/generative.rs `joint_score_mean_cov_factor` | `joint_gauss_model` | yes | `Err` |
| elastic_fpca.rs (6 sites) | `vert_`/`horiz_`/`joint_fpca`, `*_from_alignment` | yes | `Err`; input check in the horizontal ones |
| elastic_fpca.rs `BalanceCProblem` | `joint_fpca` | yes | infinite objective |
| alignment/nd.rs | `pca_nd` | yes | `Err` |
| alignment/curve_shape/geometry.rs `procrustes` | `optimal_rotation`, `curve_shape_*` | overflow | `Err` |
| alignment/curve_shape/karcher.rs | `curve_shape_pca` | yes | check before the existing `try_new` |
| alignment/curve_shape/pl_quotient.rs `kabsch` | `elastic_match_pl_with` | overflow | `None` |
| alignment/expfam/gfpca.rs `grid_svd` | generalized FPCA | overflow | `Err` |
| alignment/expfam/mgcv.rs `sym_eigen_desc` | generalized FPCA (also twostep, glmm) | overflow | `Err` |
| alignment/sparse/mean.rs `fit_coefs` | sparse means | no (rows skipped) | helper, existing zero fallback |
| alignment/bayesian_group.rs `pseudo_inverse` | `bayesian_align_group` | no (internal grid) | comment |
| detrend/polynomial.rs | `detrend_polynomial`, `auto_detrend` | grid only | failure value; a bad curve leaves the others intact |
| detrend/decompose.rs | `decompose_additive`, `decompose_multiplicative` | grid, period | failure value |
| fpca_variants.rs (2) | `fsvd`, `ssvd` | yes | `Err` |
| peer.rs `reml_setup_eigenbasis` | `peer` (REML) | yes | `Err` |
| basis/helpers.rs `svd_pseudoinverse` | `fdata_to_basis*`, `pspline_fit`, `fourier_fit`, `select_*` | grid, lambda | `None` / failure value |
| elastic_regression/regression.rs | `elastic_regression` | yes | input check + check before Cholesky, `Err` |
| elastic_regression/pcr.rs | `elastic_pcr` | yes | same |
| elastic_regression/scalar_on_shape.rs (2) | `scalar_on_shape` | yes | same |
| clustering_advanced.rs `funfem_subspace_update` | `funfem_cluster` | yes | `None`; the initial `fdata_to_pc` errors first |
| gmm/subspace.rs `per_group_svd` | `fun_hddc_cluster` | overflow | `None` |
| metric/pca.rs (2) | `pca_self`, `pca_cross` | yes | `Err` |
| spm/mfpca.rs | `mfpca` | yes | `Err` |
| tolerance/mvtol.rs | multivariate tolerance factors | no (random draws only) | comment |
| inference/permdisp_median.rs | `permdisp_with` (median), phase/amplitude test | overflow (input validated) | `Err` |
| fts/spectral.rs, fts/acf.rs | `dpca`, `functional_acf`, `functional_pacf` | yes | `Err` |
| irreg_fdata/face.rs `psd_project` | `face_covariance` | yes | `Err` |
| frechet/spaces/spd.rs `spd_power` | SPD distance and mean | yes | `Err` |
| metric/gak.rs, inference/itp.rs, expfam/tests.rs, face.rs, elastic_fpca.rs, regression.rs test modules; tests/; benches/ | none | test code | none |

Callers that skip failed refits would have turned the hang into a silently wrong `Ok`. They now
check up front: `fregre_cv`, `fregre_lm_multi_cv`, `fof_cv`, `fclassif_cv`, `kcfc_cluster`,
`generic_stability`, `explanation_stability(_logistic)`, `regression_depth(_logistic)`.

The partial/fragmented conformal and SPM code uses none of these sites and is untouched.

## Tests
`fdars-core/tests/nonfinite_decompositions.rs` (NaN, +Inf, -Inf, plus a finite control; each call
has a 30 s deadline), and unit tests in `linalg.rs` and `gmm/subspace.rs`. On the unfixed code,
default features, all but 3 of the then 34 tests failed (hang, panic, or `Ok` with NaN).
Finite results: 69 output hashes taken before and after are identical, default and `linalg`
(temporary test, not committed because hashes depend on libm).

## Gates
- `nonfinite_decompositions`: 36 passed (default), 37 (`linalg`), 34 without `parallel` (run
  before the two resampling tests were added). `svd_equivalence` (`linalg`): 1 passed.
- `cargo test --lib`, filtered to the touched modules: 1594 + 293 (8 ignored) + 62 passed.
- Doc tests, filtered: 164 passed. fmt and `clippy --all-targets --features linalg,parallel -D warnings`: clean.
- pmat: no findings in the crate; 36 existing ones in `benchmarks/` and `validation/`.
- No full-suite run (runbook).

## Deviations
- `y` is also rejected by the FPC and elastic regressions, though it does not reach an SVD.
- The `linalg` variant was not run on the unfixed code, so how faer handles NaN there is unknown.
- The two tests for the resampling functions were written after the fix; only the others were
  seen failing first.

## Not done
- Non-finite values that never reach a decomposition still pass through (GH #118), e.g. a NaN
  curve in `smooth_basis`, `pspline_fit` or `fourier_fit`.
