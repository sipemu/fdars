---
quick_id: 261225-6od
issues: [158, 162]
status: complete
commits: [39401081, 7a0dac26, 25e065a6]
---

# Summary: GH #158 and #162

## #158 stability

`explanation_stability`, `explanation_stability_logistic` and `generic_stability` compared coefficient k of refits whose component k was not
the same one. The coefficients are now `∫ β(t) φ_k(t) dt` for the components φ_k of all curves.

| output | change | reason |
|---|---|---|
| `coefficient_std` | yes | belongs to a component |
| `importance_stability` | yes | ranks components by abs(γ_k) |
| `beta_t_std`, `beta_t_cv` | no, same bits | β(t) is the same function for any sign and order of the components |
| `metric_std`, `n_boot_success` | no, same bits | predictions do not depend on the components |

Checks (curves with exactly three components of nearly equal variance): least squares on fixed scores with the same resamples
(1e-8), analytic standard errors of the linear and logistic model (15 %), 300 repeated samples (10 %). Before, the values were 2 to 30 times too large
and the importance stability of three clearly different effects was 0.20 instead of 1.

`ncomp` above the number of components of the fits: index panic, or coefficients of the covariates. Now one value per component.

## #158 labels

- Classifier importances (`explain`, `explain_generic`), `regression_depth_logistic`, stability of binary models and
  `cv_conformal_classification` accepted other labels. Now an error.
- Already right: `calibration_diagnostics` and `expected_calibration_error` (error since #156; the message now names the label),
  `conformal_logistic`, `conformal_generic_classification`, `conformal_elastic_logistic` (error since #121), `conformal_classif` (any labels, on purpose).
- A custom `FpcPredictor` with `MulticlassClassification(g)` has the classes `0..g`; this is now documented.

## #162

False-alarm rate at `alpha = 0.1` for new curves of the same distribution, 31 points, two kinds of curves, combined score. 1000 repetitions with 10 new
curves (full: 3 new curves, 300 repetitions for n = 50); standard errors 0.003 to 0.006 (full, n = 50: 0.010).

| curves | n | exact | no template | true template | full conformal |
|---|---|---|---|---|---|
| two peaks, random warp | 10 | 0.091 | 0.124 | 0.090 | 0.099 |
|  | 20 | 0.095 | 0.115 | 0.100 | 0.097 |
|  | 50 | 0.098 | 0.102 | 0.095 | 0.096 |
| Fourier curves | 10 | 0.091 | 0.107 | 0.086 | 0.086 |
|  | 20 | 0.095 | 0.103 | 0.091 | 0.093 |
|  | 50 | 0.098 | 0.104 | 0.101 | 0.088 |

Real for few calibration curves, so there is a new function `elastic_conformal_anomaly_full`; the default results are unchanged. Amplitude and phase
scores behave alike (rates in the docs).

## Tests

- `tests/explanation_stability_components.rs`: 9 tests, all failed on bdd27d11.
- `tests/conformal_anomaly_exchangeable.rs`: 3 tests of the new function. In a pool of 11 curves, each as the new one once, the p-values are
  exactly 1/11 to 11/11.

## Bit comparison with bdd27d11

1026 results of explanation, conformal and anomaly functions (12 data sets): only `coefficient_std` and `importance_stability` change.

## Not changed, found on the way

- `elastic_conformal_anomaly` flags every curve if one calibration curve has NaN (measured: 60 of 60, threshold NaN).

## Gates on 25e065a6

- fmt, clippy (`--all-targets --features linalg,parallel`), rustdoc, serde check, Rust 1.81 check: passed.
- Lib and integration tests: `linalg` 4743 passed. Default: 4727 passed, 1 failed, `coefficient_std_agrees_with_the_standard_error` in a
  shortened version (150 curves), whose sampling error was too large for the 15 % tolerance. It is back at 300 curves. After that only the two new test
  files were run again, for both feature sets: all 12 tests passed. No other source changed.
- Doc tests: default 557, `linalg` 558.
- pmat: nothing in `fdars-core`; its 36 findings are in directories that the runbook ignores.
