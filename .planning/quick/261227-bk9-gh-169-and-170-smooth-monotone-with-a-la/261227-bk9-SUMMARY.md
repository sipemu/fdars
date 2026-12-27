---
quick_id: 261227-bk9
issues: [169, 170]
status: complete
commits: [ea756b4e]
---

# Summary: GH #169 and #170

Measured on 18e836d1 and on the fix. All bugs were real. The sticking part of item 3 is not fixed, because an existing test requires it.

## #169, 1 to 3: `smooth_monotone`

**Cause:** the penalty is zero for a constant and a linear `w`, but its rounding errors are not. With a large `lambda` they are larger than the data term in these two directions, so the fit drifts or the matrix is singular. There was also no check that a step lowers the criterion.

**Fix:** the plain run is unchanged. New private module `monotone_fit.rs`: damped steps, with the two directions without a penalty solved separately. It is used if the plain solve fails, or if the run does not converge and the rounding errors matter. In all other cases without
convergence the best visited parameters are returned. The damped steps go on from the best parameters within `max_iter`. (A first version gave them `max_iter` extra iterations. The existing test
`smooth_monotone_reports_convergence_for_a_large_penalty` caught that.)

Trend data and noise, 41 and 25 points, 6, 8 and 12 functions, 9 values of `lambda` from 0 to 1e12, 50 and 3000 iterations. Reference: BFGS from 12 starts and a damped fit.

| | before | now |
|---|---|---|
| trend data, error "singular", 3000 iterations | 255 | 0, all within 0.05 % of the reference |
| the same, 50 iterations | 240 | 0 |
| noise, error, 3000 iterations | 118 | 0 |
| fits worse than before | | 0 |

- Trend fits that converged before (512 at 3000, 490 at 50 iterations) have the same bits, iterations and flag.
- Ten noise fits that were reported as converged changed: nine had a criterion 3 to 5 % too high, one is within 0.05 %.
- A few noise fits end in a local minimum, up to 6 % higher, with `converged = true`. This is documented.
- **Not fixed: sticking near a constant for a small `lambda`** (6.4 instead of 0.023). Damped steps for all fits that do not converge reach the minimum within 60 to 140 iterations. But `smooth_monotone_reports_no_convergence_for_a_fit_that_is_stuck` requires the bad
  fit at 100 iterations. `converged` is `false` there. See decision 1.
- Decision 3 of the issue (stop early) was not needed.

## #169, 4: NaN in sorts

The comparisons were replaced by a logging version in a copy of the crate, and 131 calls of public functions run with 60 curves, of which one, a third or most had a NaN or infinite value.

| function | before | now |
|---|---|---|
| `anchor_explanation(_logistic)`, `generic_anchor`, `fpc_ale(_logistic)`, `generic_ale` | panic | error |
| `conformal_prediction_residuals`, `conformal_generic_regression` (calibration curves) | panic | error |
| `spe_limit_robust`, `t2_limit_robust`, except `Parametric` | panic | error |
| `metric_lp_irreg`, NaN time | panic | NaN |
| `jackknife_plus_regression`, model returns some NaN | panic | wider interval or NaN |
| `itp_one_pop`, `itp_two_pop`, `itp_flm` | smallest possible p-value | error |
| `wasserstein2_distance`, `wasserstein_barycenter`, `frechet_global_reg`, `frechet_local_reg` | finite, wrong (distance 0.61 instead of 0.09) | error |
| `elastic_conformal_anomaly`, calibration curves | all curves flagged | error |

`generic_prototype_criticism`, `SortedReferenceState` and `stl_decompose` also reach a sort with NaN; their results show the NaN. They now use the order with NaN last (`nan_last`), which is `partial_cmp` for all other values, so -0.0 and 0.0 stay equal.

Not reached (sites left as they are):

- Input is checked before (error, NaN or documented value): `outliergram`, `trim_mean`, `phase_boxplot`, `functional_boxplot`, the kNN functions, the depths of `erl.rs`, `extremal.rs`, `tvd.rs` and `depth/mod.rs`, `cv_fdata`, LRT, bootstrap intervals, tolerance bands.
- Eigenvalues: `symmetric_eigen_checked` returns only finite ones (`fsvd`, `ssvd`, `pace_fpca`, `dpca`, `functional_acf`).
- Values from a fit that cannot hold NaN: calibration error and Hosmer-Lemeshow, `prototype_criticism`, MCMC draws, bootstrap means of alignment.
- `min_by`, `max_by` and `binary_search_by` do not panic. The fuzz showed no wrong finite result except in the density functions, fixed above.
- Sorts of 3 elements or of a few classes cannot panic. The rest is in test code.

"Not reached" for the first three groups rests on reading the checks and on this fuzz, not on a proof.

## #170, 5: `predict_gmm` for a curve with NaN

The label is now `usize::MAX` and the memberships are NaN; other curves are not affected. The cluster predictions of the crate (`KmeansResult::predict` and others) return an error for the whole call. But
`gmm_prediction_ignores_values_outside_the_training_range` requires `Ok` here. `usize::MAX` is the label for "no class" of the elastic logistic classifier and the conformal functions. See decision 2.

## #170, 6: `predict_gmm` with few points

**Cause:** the projection sets the coefficients that the points do not determine to the smallest norm, and these were compared with the cluster means.
**Fix:** a marginal mixture: only the determined combinations are compared. An error for every such grid was rejected, because some of these grids gave right labels. No case that worked is now an error.
New curves in another cluster than on 41 points, of 200 (training grid 41 points, full covariances; before / now):

| points | B-spline 8 | B-spline 12 | Fourier 8 | Fourier 12 |
|---|---|---|---|---|
| 3 | 108 / 55 | 73 / 0 | 133 / 93 | 133 / 93 |
| 4 | 81 / 0 | 69 / 0 | 133 / 82 | 133 / 72 |
| 6 | 0 / 0 | 59 / 0 | 133 / 1 | 133 / 1 |
| 8 | 0 / 0 | 60 / 0 | 104 / 40 | 133 / 0 |
| 41 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |

- In 5 of 108 cases (3 or 4 points) up to 9 more curves are wrong than before. The points do not separate the groups there.
- If the points determine all coefficients, the bits are the same.
- New field `GmmFitResult::coefficients_determined`. If the training grid was too coarse itself, the behaviour is unchanged; on another grid such a fit still gives wrong clusters. This is documented.

## #170, 7: SPE with a repeated point

**Cause:** Simpson's rule for uneven steps divides by the step. Now the trapezoidal rule is used if its weights are not finite. `spe_univariate` had the same fault. The SPE of a curve that jumps from 1 to 2 is exact (2.5).
`spm_phase1` still returns an error for such a grid, and `mf_spm_phase1` if the first or last point is repeated.

## #170, 8: longer domains

Confirmed: with a second variable on [0, L], the SPE limit is 0.75, 1.07, 5.3 and 49.5 for L = 0.1, 1, 10 and 100. The same fault in the first variable raises the mean SPE by 6 % for L = 1 and by 0.6 % for L = 100. It is a convention (sum of integrals), so it is
only documented. See decision 3.

## Bits

1422 results on both versions: 158 calls each for clean, constant, times 1e160, times 1e-160, zeros of both signs, one and 20 of 60 curves with NaN, and the same with infinite values. Finite data: 14 differ, all `smooth_monotone`: 10 were an error before, 4 did not converge. NaN and infinite data: only
the functions named above. Random projection depths are left out: they use an unseeded generator and differ between two runs of the same version.

## Tests

`tests/monotone_steps_nan_order_and_gmm.rs`: 15 tests; 14 fail on 18e836d1, the other one guards a case that worked (a fit of coarse curves on its own grid). No existing test was changed.

## Decisions for the maintainer

1. `smooth_monotone`: change the test named above and use the damped steps for all fits that do not converge (fixes the sticking), or leave it.
2. `predict_gmm` for a curve with NaN: `usize::MAX` as now, or an error like k-means, which needs a change of the existing test.
3. SPE of several variables: keep the sum of integrals, or offer means over the domains as an option.

## Not fixed

- Measured: Fourier bases with few points that do determine the coefficients still move curves (8 functions, 10 points: 52 of 200), because the curves are not in the basis.
- Measured: `elastic_conformal_anomaly` gives a test curve with NaN the smallest p-value and flags it; its score is NaN.
- Measured: `spm_phase1` reports a repeated point as a failed SVD.
- Read: `smooth_monotone` with `order` of 2 or less has no penalty, without a sign.

## Gates

- fmt, clippy (`--all-targets --features linalg,parallel`), rustdoc with `-D warnings`, serde check, Rust 1.81 check: passed.
- Lib and integration tests: `linalg` 4845, default 4829 passed, none failed. Doc tests: default 576, `linalg` 577.
- A first full run failed one existing test (see items 1 to 3). The numbers are from the full run after the last source change.
- pmat: nothing in `fdars-core`; its 36 findings are in directories that the runbook ignores.
