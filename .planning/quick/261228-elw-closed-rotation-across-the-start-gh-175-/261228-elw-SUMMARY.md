---
quick_id: 261228-elw
issues: [175, 130]
status: complete
commits: [c77f9096, a954b186]
---

# Summary: rotation of closed curves across the start (#175), functional Cox regression (#130)

Baseline dfee59c1. New tests: `closed_rotation_across_the_start` (2), `functional_cox_regression` (10). Existing tests: only the three pinned Karcher means below.

## #175

The held-back patch is applied. In the three tests with pinned values only the closed Karcher mean with λ = 0 changes; the pairs and all entries with λ > 0 keep their bits.

| test, entry | rotations of the curves | sum of squared distances |
|---|---|---|
| `closed_curve_hoist_...`, mean, λ = 0 | 0, 44, 41, 37, 34 -> **47**, 44, 41, 37, 34 | 0.07360 -> 0.07159 |
| `other_dp_paths_...`, `closed_karcher/lam=0` | 0, 36, 34, 31 -> **39**, 36, 34, 31 | 0.07552 -> 0.07278 |
| `touched_entry_points_...`, fields 20 to 22 | 0, 36, 34, 31 -> **39**, 36, 34, 31 | 0.10138 -> 0.09719 |

The two hashes are now `ValuePin`s (relative tolerance 1e-10); all three also pass with the SSE2 kernels of glibc.

**Karcher means can also get worse.** 60 random sets of 5 curves with 45, 65 or 85 points: 48 the same bits, 7 smaller sums, 5 larger ones (by 1.4 to 4.7 %); total 22.69 -> 22.56. No single alignment is worse, but the iteration ends at another local optimum.

## #130

`fregre_cox`, `predict_fregre_cox`, `predict_fregre_cox_survival`, `FregreCoxResult`, `CoxTies`, `CoxTest`.

- 394 fits of 197 random data sets against survival 3.8.12 (12 to 400 curves, 1 to 5 coefficients, ties, units 1e-6 to 1e6): coefficients within 3e-12 standard errors, covariances 6e-13, likelihoods 6e-15, concordance 2e-16, survival curves 4e-13 (`survfit`), log cumulative hazard 2e-10 (`basehaz`). R's Wald statistic drops columns with small units; with scaled columns it agrees to 6e-13.
- Infinite coefficients: 20000 small data sets against a linear program (scipy): 12292 finite, 4860 infinite, 2668 not determined, 180 without events, no disagreement.
- `ncomp = 0`: largest cross-validated partial likelihood, 5 folds, 1 to 20 components. With 3 components in the truth, 57 to 61 of 100 simulations chose 3, 0 to 4 fewer, the others more.
- Coverage of the 95 % intervals of β(s) with 300 curves: 92 to 94 % (400 simulations).
- 100000 curves, 50 points, 12 coefficients: 0.8 s, of which 0.7 s are the FPCA.

Left out: the penalised form. `pfr` with `cox.ph` uses a spline basis for β and selects the penalty by REML; the tests need effective degrees of freedom. On a few FPC scores a fixed penalty would be another model, with nothing to compare it to.

## Open

- `beta_se` of `fregre_lm` (with covariates), `functional_logistic` and `functional_glm` ignores the covariances of the coefficients. Measured with 20 data sets: 0.75 to 2.0 times the right value for `fregre_lm` with a correlated covariate, 0.79 to 1.6 times for `functional_logistic`; `functional_glm` only read. Not changed.

## Gates

On a954b186: fmt, clippy (all targets, `linalg,parallel`), rustdoc, `serde`, Rust 1.81 (`parallel,serde`), WASM check: ok. Library and integration tests: 5073 passed with `linalg`, 5057 by default, 0 failed (90 binaries each). Doc tests: 686 by default, 687 with `linalg`, 5 ignored, 0 failed. pmat: 36 known findings, none in fdars-core.
