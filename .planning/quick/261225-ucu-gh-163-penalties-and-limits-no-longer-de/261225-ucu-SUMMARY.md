---
quick_id: 261225-ucu
issues: [163]
status: complete
commits: [5ab23f4d]
---

# Summary: GH #163, selected penalties and limits do not depend on the units

Measured on 67a1d078 and on the fix: curves (x), response (y) and grid (t) times 1e-9, 1e-6, 1e-3, 1e3 and 1e6; largest relative deviation after scaling back, 2 data sets.

## Penalties

| item | before | now | cause |
|---|---|---|---|
| `peer`, REML | x, t: 0.7 to 1 at 1e-3 and below, or an error; y: 0.3 to 0.7 at 1e-6 and below | 7e-14 | EM stopped after 100 steps, start and limits in units |
| `lpeer`, REML and GCV | y: 0.6 to 4 | 8e-13 | penalty selected for ‖y − Wβ‖², used with (y − Wβ)'Σ⁻¹(y − Wβ) |
| `lpeer`, fixed penalty | 1e-12 | 1e-12 | |

REML against mgcv 1.9-4 and a direct maximisation in R: ridge 0.00736669 (before 0.00721650), second differences 0.00941502 (before 0.01531043).

`lpeer`, integrated squared error of beta(t), 30 simulations, 90 curves, 15 subjects, sd factor of the subjects 0, 0.5 and 2, response times 0.1, 1 and 10:

| | before | λ of `peer` / σ²_e | now: λ for the criterion of the fit |
|---|---|---|---|
| GCV, ridge | 0.19 to 0.54 | 0.16 to 0.78 | 0.16 to 0.18 |
| GCV, differences | 0.14 to 0.40 | 0.10 to 0.86 | 0.10 to 0.11 |
| REML, ridge | 0.19 to 0.89 | 0.16 to 0.92 | 0.16 to 0.19 |
| REML, differences | 0.10 to 0.24 | 0.17 to 0.87 | 0.17 to 0.20 |

Dividing by σ²_e alone would have been free of units but worse, because the selection counted the differences between subjects as noise. REML with differences was better
before in some cases (0.10 for large differences between subjects, 0.16 against 0.20 for small ones); see the first decision.

## `smooth_monotone`

The penalty was in the normal matrix but not in the gradient. Before, fits with `lambda` = 1e-2 did not converge in 400 iterations, and their roughness rose with `max_iter` (74 to 211 for 12 functions; now 0.73 for both).
With 8 functions the fit is within 3e-5 of `smooth.monotone` of fda 6.3.0 (`lambda / m`), and within 3e-8 of a BFGS minimiser of the documented criterion in R; for a large penalty it is the least-squares `a + b exp(ct)`.
With 6 functions here (4 in fda, no interior knots) fda differs because its `eval.penalty` is wrong for this basis (checked by integration); the BFGS minimiser agrees with this crate.

With `lambda` = 1000 most fits have the minimum (same criterion to 5 digits) but report `converged = false`.

## R² of a constant response (levels 0.1, 0.7, 1.1e5, 1e-7)

Wrong before: `fregre_lm` (-1.28, 0.98, 0.75), `fregre_pls` (-1.25, 1), `elastic_regression` (0.05 to 0.08), `scalar_on_shape` (-3e30 to -3e44), `fof_regression` (-0.35, -0.48), the permutation importance baseline;
`sobol_indices` and `loo_cv_press` gave a result instead of the error. Not reproduced, changed to the same rule: ridge regression, elastic PCR, LIME, and by reading only `frcc_phase1` and elastic attribution.

## Absolute limits

| item | before | now |
|---|---|---|
| `funfem_cluster` | x 0.5 to 1 at 1e-3 and below, t at 1e-6 and below | 2e-13 |
| `kcfc_cluster`, `muod`, `two_sample_mean_test`, `oneway_anova_vstat` | 0.5 to 1 at x = 1e-9 | 2e-15 |
| `outliers_threshold_lrt` | 0.9 to 1 at x = 1e-6 and below | 3e-16 |
| soft-DTW barycenters | 0.06 to 0.8 at x = 1e-3 and below | 4e-14 |
| `generic_sobol_indices` | error at y = 1e-9 | 2e-15 |
| conditional expectation of partial curves | x: 1 at 1e-6 and below; t: 0.2 to 1 in all units | 7e-14 |
| `generate_gaussian_process` | sd 1e-3: up to 0.5; 1e-6: 20; Gaussian kernel, sd 1e3: error | 5e-7 (Gaussian), 3e-8 |
| `flm_gof_test` | tests rounding errors | p = 1, or an error for a constant response |

Partial curves: the SPE is an integral, so the noise variance is SPE / length, not SPE / m. RMSE of the completed curve on [0, 1], noise sd 0.05, 0.2, 0.6: before 0.0266, 0.1046, 0.2936; now 0.0266, 0.1050, 0.2766.

Harmless (same results in all units): elastic alignment clustering, `dbscan`, magnitude-shape, TVD-MSS, outliergram, depthgram, `flm_f_test`, tolerance bands (Poisson bands differ by 0.05 for counts times 1e-9; counts have no unit),
soft-DTW distances, `sobol_indices`, saliency, domain selection, projection and zero padding of partial curves, SPM charts, concurrent regression (3e-10), elastic PCR, `fof_regression`, LIME (6e-12).

## Bits

All items above, 5 data sets, 6 ordinary scales (curves times 0.4 and 12, response times 0.3 and 7, grid times 10). All fits have the same bits, except REML of `peer` and `lpeer`,
GCV of `lpeer`, conditional expectation, and `smooth_monotone` with a penalty, where every fit changed. Selections that depend on the units by design or for reasons left open
(GCV with rescaled curves or grid, elastic alignment and regression with a rescaled grid) were not run at those scales.

NaN and overflow: the same functions, and 12 explanations and fits with a clean model and a spoiled response or spoiled curves (one NaN, one infinite value, values times 1e160), 900 comparisons.
Only REML of `peer` (1e160), conditional expectation and `smooth_monotone` differ, as they do for ordinary data. A first version took NaN for a constant response (baseline metric 0
instead of NaN); an existing test found it. `is_constant` is therefore false for NaN and for sums that overflow.

## Tests

`tests/unit_free_selection_and_limits.rs`: 16 tests, 13 fail on 67a1d078. The other three guard behaviour that was right: ridge R², finite results without signal or noise, NaN and overflowing responses.

## Decisions for the maintainer

1. REML of `peer` models b ~ N(0, σ²_u I) on the range of Q, but its λ is used with Q itself. This is right for the ridge and for projections. With second differences the λ belongs to another criterion:
   in 60 simulations in R the integrated squared error was 0.192, and 0.073 with b ~ N(0, σ²_u Q⁻), which agrees with the fit. Documented behaviour, unchanged.
2. The GCV grid is absolute (#164).

## Not fixed

- Measured: `elastic_regression` depends on the units of y (0.3 at 1e-6 and below, 3e-4 at 1e-3, 3e-5 for large values); `scalar_on_shape` too (7e5 at 1e-3, 1 at 1e3 and above): its λ, ridge 1e-10 and `tol`.
- Measured: `two_sample_mean_test` with more components than the curves have, in large units: statistic off by 8e-6 at 1e6, 3e-4 at 1e9.
- Measured: `generic_conditional_permutation_importance` and `conditional_permutation_importance` panic for curves with a NaN. `elastic_pcr_attribution` with a NaN in the response gives an
  importance of 0, `functional_explained_variance` a finite score for a true curve with a NaN.
- Read: `sequential_transform` "T2" after "T1" for constant curves at a high level divides rounding errors.
