---
quick_id: 261224-wvn
issue: 151, 152
status: complete
---
# Summary: GH #151 and #152, scalar_on_shape predictions, limits that depend on units

## Items

| Item | Before | Now |
|---|---|---|
| `scalar_on_shape` fit | warps centred without `beta`, aligned to the previous `beta` | aligned to the current `beta`, not centred, before `h` and `g` |
| `predict_scalar_on_shape` | alignment penalty 0 | `fit.dp_lambda` |
| `cholesky_factor` | pivot limit 1e-12 | 1e-12 of the diagonal element |
| `concurrent_regression`, `fregre_basis_cv` | pivot limit 1e-10 | relative; ridge in the units of small predictors |
| FPC score regressions | components beyond the rank accepted in large units | singular in all units |
| `gaussian_kernel`, bandwidth candidates | 0 below 1e-15; cut at 1e-15 or 1e-10 | depend on `d / h`; relative |
| `ssvd` | no smoothing up to a bandwidth of 1e-10 | only for 0 |
| `history_index` | lags below 1e-15 dropped | relative |
| `mean_irreg`, `cov_irreg`, FACE cross-covariance | digits lost near underflow | weights relative to the largest one |
| Fréchet global and local, `fof_regression`, `boost_fofr`, `fmm`, `lpeer`, LIME, `fregre_l1` | absolute ridges, variance floors, residual floor | in the units of small data |

## Decisions

- **The fit was wrong, not the prediction.** The model needs the largest inner product with `beta`; centring the warps alone changes it.
  fdasrvf 2.6.0 has no scalar-on-shape regression. fdasrsf 2.7.5 (Python) uses one function for fit and prediction, without
  centring.
- **NaN of `cov_irreg` and `mean_irreg`** still means that all weights are 0 (about 38 bandwidths, for pairs a joint distance). Only sums
  between 0 and 1e-100 are recomputed, so PACE and FACE see the same uncovered pairs.
- **Limit 1e-12, not the rounding level.** `optimal_design::test_ridge_retry` needs a pivot of about 1e-13 to count as singular. In the lib tests
  (without alignment and elastic) and the dump, 1e-12 rejected nothing that was accepted before, except a singular design in units of 1e6.
- **Ridges change only below a mean square of 0.01** (0.1 for the standard deviation), so that results on usual scales keep their bits.

## Evidence

- `tests/scalar_on_shape_prediction.rs`: 4 tests, all failed on 347fca97. `tests/unit_scale_limits.rs`: 14 tests, 13 failed there; the other one is
  `irregular_smoothers_do_not_depend_on_the_units_of_time`.
- Simulation, 60 curves, 8 samples, RMSE for 100 new curves (old, new): identity 0.985, 0.095; quadratic 78.7, 0.113; kernel 1.05, 0.211.
- Dump on usual scales, 834 results: 787 have the same bits. The others: `scalar_on_shape` and its predictions (36); `functional_logistic` for
  separated classes (6), which has no finite solution; `lpeer` (5), by up to 3e-9 relative.

## Not fixed

- `elastic_regression`, `elastic_logistic`, `elastic_multinomial`: predictions do not align the curves. Measured on 4 samples of 30 curves:
  regression RMSE on the training curves 2.2 to 10.9 instead of 0.5 to 2.3 (sd of y 1.2 to 1.5); 0 to 14 classes of 30 differ
  for the logistic model and 12 to 17 for the multinomial one. The rule of fdasrvf, the warp of the nearest training curve, gives back
  the fitted values and 0.9 to 3.1 instead of 2.0 to 11.0 for new curves. It needs the training SRSFs in three results.
- LDA and QDA (ridge 1e-6), Huber (constant `k`), and models with a fixed penalty, prior or grid of penalties still depend on units (measured).

## Commit and gates

Commits 62808a90 (#151) and 8890d63f (#152).On the final code: fmt, clippy (all targets, `linalg,parallel`), all lib and integration tests
(`linalg`: 4710, default: 4695, 0 failed), doc tests (554 default, 555 `linalg`), rustdoc with `-D warnings`, `serde` check, Rust 1.81 check,
pmat (no finding in `fdars-core`; the 36 others are in `benchmarks/`, `scripts/` and `validation/`).
