---
quick_id: 261228-gdn
issues: [176, 133]
status: complete
commits: [3fce944c, 0f2a67e4]
---

# Summary: standard errors of β(t) with the full covariance (#176), naive Bayes and SVM classifiers (#133)

Baseline ff827c8f. New tests: `coefficient_function_standard_errors` (3), `naive_bayes_classifier` (6, 7 with `serde`), `svm_classifier` (10, 11 with `serde`). No existing test changed, no patch held back.

## #176

`beta_se` divided by `sqrt(diag(Φ V Φᵀ))` with V from `vcov` of `lm`/`glm` for the same scores, 25 data sets per model, one covariate correlated with the scores:

| model | before | after: largest relative error |
|---|---|---|
| `fregre_lm` without covariate | 1 | 9e-16 |
| `fregre_lm` | 0.72 to 2.89 | 1e-14 |
| `functional_logistic` | 0.73 to 2.76 | 6e-8 |
| `functional_glm` Gaussian | 0.71 to 2.82 | 1e-14 |
| `functional_glm` binomial | 0.71 to 2.84 | 1e-7 |
| `functional_glm` Poisson | 0.73 to 3.03 | 5e-9 |
| `functional_glm` Gamma | 0.73 to 2.89 | 2e-10 |

The errors after the change for the iterated models are those of `std_errors` (stopping rule of the iteration). One helper for these three and `fregre_cox`.

Read, no other place adds variances only: the bands of `bootstrap_ci_*` come from the replicates, `prediction_intervals` and `dfbetas_dffits` use the full matrix, `significant_regions_from_se` and `RegressionLayer` pass on `beta_se`, `fosr*` and `fast_fmm` compute standard errors per point, and `fregre_lm_multi`, PLS, robust, quantile and conformal code have no standard errors of β(t).

## #133

`fclassif_naive_bayes`, `fclassif_svm`, each with `_with_argvals`, `_fit`, `_fit_with_argvals`; `NaiveBayesDensity`, `NaiveBayesModel`, `SvmConfig`, `SvmKernel`, `SvmScaling`, `SvmModel`, `SvmMachine`; methods `"naive_bayes"` and `"svm"` of `fclassif_cv`.

- 600 random data sets (12 to 400 curves, 2 to 4 classes, 1 to 7 features, units 1e-6 to 1e6, cost 1e-3 to 1e3, repeated curves with other labels) against e1071 1.7.17 with `shrinking = FALSE`: see the table below; optimality conditions violated by at most 7.6e-7.
- With `shrinking = TRUE` and a tolerance of 1e-7, `svm` of e1071 stopped at its iteration limit in several sets with a solution that is up to 32 % worse. The solutions here had the better objective in all of them.
- 60 small problems against the enumeration of all active sets.
- Newton steps over all free multipliers between the steps of the SMO method: at most 18000 instead of 5.4 million iterations in these sets. Costs of 1e5 to 1e10 converge, which failed without them.
- Multipliers that differ from a bound only by rounding errors are set to the bound; the intercept otherwise depended on the order of the curves.
- 5000 curves, 5 components, tolerance 1e-6: naive Bayes 0.02 s (kernel 0.11 s), radial kernel 0.3 s with C = 1 and 0.9 s with C = 100, linear kernel up to 2.9 s.

| compared with e1071 | result |
|---|---|
| predictions | 109 of 77640 differ, all ties of votes, which e1071 gives to the class that comes first in the data |
| objectives | within 2.2e-7 (90 %: 8e-12) |
| decision values, relative to the largest | median 8e-7, 99 %: 5e-4, largest 2.5e-3 (without multipliers between the bounds, or with large costs) |
| support vectors | 869 of 50864 differ, in 123 sets (the multipliers are not unique with repeated curves or a linear kernel) |
| naive Bayes, normal densities | within 4e-7 in 585 sets; 15 differ, all with a density of 0, which e1071 replaces by 0.001 |
| naive Bayes, definition with `dnorm`, `sd`, `bw.nrd0` | within 1e-14, normal and kernel |

Other classifiers, `fclassif_cv`, `fregre_cox` and the other fields of the three regressions: 29712 results the same bits as the baseline.

## Open

- `conformal_classif` does not offer the two classifiers.
- No class weights and no probabilities for the support vector machine.

## Gates

On 0f2a67e4: fmt, clippy (all targets, `linalg,parallel`), rustdoc, `serde`, Rust 1.81 (`parallel,serde`), WASM check (without features, `js`): ok. Library and integration tests: 5092 passed with `linalg`, 5076 by default, 0 failed (93 binaries each). Doc tests: 697 by default, 698 with `linalg`, 5 ignored, 0 failed. pmat: 36 known findings, none in fdars-core.
