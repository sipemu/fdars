---
quick_id: 261228-uoh
issues: [172, 174, 175, 177]
status: complete
commits: [7310f03f, b27161c6, 1e23f03b, 2e87c0a4, 56c4c8ae, 5ff9b9b7, b2ed397b]
---

# Summary: changed defaults before 0.52.0, batch 2 (#172, #174, #175, #177)

Baseline cb873b93. The library before and after was compared in one program outside the repository.

| Item | Result |
|---|---|
| `detect_peaks` with `min_distance` | highest peaks first. The highest peak was lost in 837 of 6000 curves, now never. 4000 results without a distance keep their bits |
| ranks of conformal scores | 64 of 4000 bands change, exactly those with the wrong rank. `conformal_prediction_residuals`: coverage 0.911 to 0.907 for 20 calibration curves (theory 0.905) |
| bands for means in small units | relative limit. `equivalence_test_one_sample` was up to sqrt(n) times too wide below about 1e-15. 4000 data sets in ordinary units keep their bits |
| `smooth_monotone` | fits that do not converge start again with damped steps. More than 1 % above the best known fit: 871 to 258 of 6000. Fits that converged keep their bits |
| REML of `peer` and `lpeer`, `Difference` and `Decree` | agrees with mgcv. Error of `peer` with rough curves 0.30 to 0.006 and 4.8 to 0.27. GCV, fixed penalties, ridge and curvature keep their bits (150 data sets each) |
| `scalar_on_shape` with `Identity` | `beta` has the size of the effect. Error for new curves 1.18 to 0.70 sd, independent of the units of the response. Other index methods keep their bits (1000 data sets each) |

Two first versions were rejected:

- `lpeer` with the REML criterion of `peer` was worse for rough curves with little noise, because the fit is restricted to the components. The
  criterion is now that of the restricted model.
- The plain norm of the regression as the size of beta in `scalar_on_shape` gave R² = -200 for curves of one shape with `lambda = 0`
  (`scalar_on_shape_does_not_depend_on_the_unit_of_time` failed). The size is now the least-squares slope on the scores after alignment.

## Existing tests that changed

- `smooth_monotone_reports_no_convergence_for_a_fit_that_is_stuck`: the sum of squares after 100 iterations is now below 1.001 times that after
  5000 (it was more than 10 times); no convergence is checked with 10 iterations. An independent solver gives the same minimum.
- `reml_of_peer_agrees_with_mgcv`: 0.016443489 to 0.050751316 for the difference penalty. The old value came from mgcv with an identity
  penalty on eigenvectors that were not scaled; the new one from mgcv with the penalty matrix itself, and from `nlme::lme`.
- `test_scalar_on_shape_beta_unit_norm`: uses `Polynomial(1)` instead of the default, because beta has norm 1 only there.
- `shape_scores_are_the_largest_inner_products`: the bound of Cauchy-Schwarz contains the norm of beta, which was 1.

## Open

- `scalar_on_shape` with `Identity` has no intercept (error 1.15 sd for a response with mean 5, 0.77 with `Polynomial(1)`).
- REML of `lpeer` with `Curvature` and `Ridge` still selects for all functions instead of the space of the components. With `Curvature`
  the error is up to 0.57 where the difference penalty has 0.06.
- `tolerance/fpca.rs` has two absolute limits of 1e-15 (read, not measured).

## Gates

On b2ed397b: library and integration tests 5248 passed with `linalg`, 5231 by default, 0 failed (105 binaries each). On 5ff9b9b7, which
differs only in the changelogs: doc tests 697 by default, 698 with `linalg`, 5 ignored, 0 failed; fmt, clippy (all targets,
`linalg,parallel`), rustdoc, `serde`, Rust 1.81 (`parallel,serde`), WASM check (without features, `js`): ok. pmat: 36 known findings, none
in fdars-core.
