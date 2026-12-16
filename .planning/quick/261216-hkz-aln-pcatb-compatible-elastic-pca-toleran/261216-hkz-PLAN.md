---
quick_id: 261216-hkz
issue: 98
---
# Quick 261216-hkz: fdasrvf pcaTB-compatible elastic PCA tolerance region (GH #98)

## Goal
Port fdasrvf 2.6.0 `pcaTB` (= `time_warping` → `jointFPCA(no = m)` →
`tolerance::mvtol.region(coef, alpha, P, B)`) as a new fdars function: a
hyper-ellipsoidal tolerance region on joint (amplitude + phase) FPCA scores.

## Public API (additive, `tolerance` module + crate root)
- `mvnorm_tolerance_factor(n, p, alpha, coverage, method, n_mc, seed) -> Result<f64>`
  — tolerance 3.0.0 `mvtol.region` factor (KM Monte Carlo default; closed forms
  AM, GM, HM, MHM, V11, HM.V11). Data-independent: depends only on (n, p).
- `MvTolMethod` enum.
- `ElasticPcaToleranceConfig` (sealed; ncomp 4, alpha 0.05, coverage 0.99,
  n_mc 1e5, KM, balance_c None, max_iter 20, tol 1e-4, warp = 2.6.0 DP
  (nbhd_dim 10 + PiecewiseLinear), seed).
- `elastic_pca_tolerance_region(data, argvals, &cfg)` — full pipeline.
- `elastic_pca_tolerance_region_from_alignment(aligned, srsfs, gammas, argvals, &cfg)`.
- `ElasticPcaToleranceRegion` { factor, method, alpha, coverage, joint FPCA,
  score mean/cov, template, mean_q, mean_psi, aug index, ... } with
  `mahalanobis_sq`, `contains_scores`, `project` (new curves), `contains_curves`.

## Algorithm
1. Karcher mean with the configured DP (`karcher_mean_with_config`).
2. Joint FPCA reusing `elastic_fpca` (refactor `joint_fpca_from_alignment` into a
   pub(crate) core taking the augmentation index; public path bit-identical,
   pcaTB path uses R's `id = round(M/2)` (half-even, 1-based)).
3. Scores x (n × p): x̄, S (n−1 divisor); region (x−x̄)ᵀS⁻¹(x−x̄) ≤ k.
4. k from KM: q² ~ χ²₁/n, Wishart(n−1, p) via Bartlett (as `tolerance::rwishart`),
   eigenvalues L; c1,c2,c3, a = c2³/c3²; T = (n−1)(√(c2/a)(χ²_a⁻¹(P)−a)+c1);
   k = type-7 quantile of T at 1−α. Real-df χ² / gamma quantile, noncentral χ²
   quantile for the closed forms.

## Validation
- KM statistic exact given R's own draws (q², L) — 1e-10.
- Closed forms exact vs tolerance 3.0.0 — 1e-9 rel (R qnchisq accuracy ~1e-11).
- Joint FPCA + region on a fixed-template alignment computed by fdasrvf 2.6.0
  (optimum.reparam DP on gradient SRSFs, jointFPCA with fixed C) — tight.
- KM factor statistically: R vs fdars across 200 seeds (B = 1000): mean within
  MC error, sd ratio; plus pcaTB's own factor (B = 1e5) within its MC sd.
- Coverage simulation: MVN content ≥ P in ≈ 1−α of replicates; functional
  out-of-sample membership sanity.
- Full pipeline vs pcaTB: measured bound (Karcher algorithms differ).

## Tasks
1. mvtol factor module + tests. 2. joint-FPCA core refactor + region fn. 3. R goldens + tests. 4. docs/CHANGELOG/gates.
