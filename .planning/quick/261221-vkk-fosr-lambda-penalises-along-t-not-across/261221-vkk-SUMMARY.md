---
status: complete
quick_id: 261221-vkk
issue: 108
---
# Quick 261221-vkk SUMMARY — fosr λ penalises along t (GH #108)

## Commits
- dc855e8c fix(quick-261221-vkk): fosr roughness penalty acts along t, not across coefficients (closes #108)

## What changed (fdars-core/src/function_on_scalar.rs)
- `fosr` now computes the joint penalized LS estimator
  `min Σ_iΣ_t (X_i(t) − μ(t) − Σ_j z_ij β_j(t))² + λ Σ_jΣ_t (Δ²β_j(t))²`
  (discrete second differences along t = `penalty_matrix(m)`, unscaled like `fosr_2d`).
- Chosen over the two-step (OLS then (I+λD'D)⁻¹) because it is the minimiser of the stated
  criterion and weights each direction by its information (eigenvalues of Z_c'Z_c);
  for a shared design it reduces to `(Z_c'Z_c) B + λ B D'D = Z_c'X`, solved exactly by
  rotating to eigenvectors of Z_c'Z_c + p pentadiagonal LDLᵀ solves (O(n·m·p)).
- **μ(t) unpenalised** (profiled out by centring → shift-equivariant; μ(t) = X̄(t) − z̄'β(t)).
- tr(H)/m = 1 + (1/m)Σ_k Λ_k tr((Λ_k I + λK)⁻¹) via Takahashi selected inversion; GCV uses it.
- `beta_se`: sandwich SE of the penalized estimator, σ²(t) = RSS_t/(n−p−1).
- GCV (`lambda < 0`): 0 plus log grid 10^-4 … ~100·m⁴ (half-decades) × mean eigenvalue of Z_c'Z_c.
- λ = 0 (and p = 0): legacy pointwise-OLS path, bit-identical.
- Constant predictor column → `InvalidParameter` ("fosr adds an intercept…"); rank-deficient
  design → fosr-specific `ComputationFailed`. Doc block moved from `build_fosr_design` to `fosr`,
  documents the internal intercept; doc example predictors fixed (old ones were collinear with
  the intercept and only "worked" through the bug).
- No public API added/changed (signature unchanged).

## Repro (issue data, Rust port, noise 0.3)
| p | λ | R² | Σ|Δ²β| |
|---|---|----|--------|
| 1 | 0 / 10 / 100 / 1000 / GCV(3994) | 0.468 / 0.467 / 0.466 / 0.465 / 0.463 | 4.48 / 1.75 / 0.59 / 0.41 / 0.34 |
| 2 | 0 / 10 / 100 / 1000 / GCV(150) | 0.872 / 0.870 / 0.867 / 0.866 / 0.867 | 9.00 / 3.38 / 1.01 / 0.51 / 0.87 |

## Tests (lib, function_on_scalar::tests)
- `test_fosr_lambda0_bit_identical_to_legacy` (verbatim old solver, to_bits on β, μ, SE, GCV)
- `test_fosr_roughness_decreases_with_lambda_p1_p2` (Σ(Δ²β)² and Σ|Δ²β| strictly decreasing, R² non-increasing)
- `test_fosr_large_lambda_gives_linear_beta`
- `test_fosr_moderate_lambda_improves_estimation_error` (10 replicates, λ=100 and GCV vs OLS)
- `test_fosr_matches_dense_kronecker_reference_r` — R 4.6.1 dense `kronecker` solve (independent
  implementation), β, μ, SE, GCV to 1e-10
- `test_band_ldl_matches_dense`, `test_fosr_penalized_shift_equivariant`,
  `test_fosr_intercept_column_rejected_with_clear_error`
- refund/fda installed but not used: pffr/fRegress use basis expansions + REML/user penalties, not
  the same estimator; the dense Kronecker solve checks this exact criterion.

## Callers of penalty_matrix / fosr
- `function_on_scalar_2d.rs` (`fosr_2d`): uses `penalty_matrix(m1)`/`(m2)` along the grid — correct, untouched
  (note: its GCV uses OLS trace p_total, ignoring smoothing df — separate, not in scope).
- `peer.rs`: `penalty_matrix(m)` along the grid — correct, untouched.
- `spm/frcc.rs`, `spm/profile.rs`: call `fosr(.., config.fosr_lambda)` (default 1e-4) → results change
  slightly (now a tiny along-t penalty); spm lib (167), spm doctests, validate_spm_math pass.
- FANOVA, `fosr_fpc`, `predict_fosr`: do not use the penalty — bit-identical.
- No CV/bootstrap wrapper around `fosr` exists in the crate.

## Gates
- `cargo fmt --all` ✓
- `cargo test --lib function_on_scalar` 32/32 ✓; `--lib spm` 167/167 ✓; `--test validate_new_modules` 56 ✓;
  `--test validate_spm_math` 34 ✓; `--doc function_on_scalar` 2 ✓; `--doc spm` 29 ✓
- `cargo clippy -p fdars-core --all-targets --features linalg,parallel -D warnings` clean
  (only pre-existing cargo lint warning: redundant `package.homepage` in fdars-core/Cargo.toml)
- pmat complexity: max cognitive in file 19.

## Deviations / remaining
- None. pyfda wrapper (external) needs no change (same signature).
