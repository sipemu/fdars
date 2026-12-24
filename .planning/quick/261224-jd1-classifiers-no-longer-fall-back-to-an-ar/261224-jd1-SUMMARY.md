---
quick_id: 261224-jd1
issue: 121
status: complete
---
# Summary: GH #121, classifiers fall back to an arbitrary class

All five items were real.

## Items

| # | Before | Now |
|---|---|---|
| 1 | `fclassif_cv`, "lda"/"qda": class 0 for a fold with a singular covariance (error rate 0.4 in the test) | `ComputationFailed` with fold and reason |
| 2 | `fclassif_*_fit` dropped the covariates, so the classifier itself, not only `predict_from_scores`, ignored them | covariates are features after the scores, as in `fclassif_lda`/`qda`/`knn`; predictions, explanations and `conformal_classif` use them, or give NaN/an error if they are missing |
| 3 | all weights 0: last class, also during the bandwidth selection | weights relative to the largest one |
| 4 | error rate 1 for an unknown method, and for `ncomp = 0` | `InvalidParameter` |
| 5 | `y as usize` in `metric_*` and `compute_metrics`: -1 counts as 0, 1.6 as 1 | NaN, or an error from `try_*`; predictions are rounded first |

Siblings fixed: elastic multinomial (underflow: first class), conformal classification (NaN, labels other than `0..G`, a class
only in the calibration subset), distance-based classifiers and DD (NaN), shapelet classifier (NaN), permutation importance,
anchors and counterfactuals (NaN counted as class 0), labels of the elastic logistic model.

## Decisions

- **A failed fold is an error**, not NaN. `fclassif_cv` returns `Result` and evaluates one model, like `try_cv_fdata` and the
  conformal CV functions, which return an error. `fregre_cv` and others skip failed candidates because they choose among
  several. The mean over the other folds would be an estimate from different curves.
- **`requires_scalar_covariates`** is a new trait method, because `None` stays valid for linear predictors (it leaves the
  covariate terms out, #117) but has no meaning for a classifier.
- **`generic_permutation_importance`** takes no covariates, so it is an error for these classifiers.
- **DD ties are unchanged.** A curve with depth 0 in all classes goes to the last class; `fclassif_cv_dd` pins it.

## Evidence

- Tests: `tests/classification_fallbacks.rs`, 24 tests; all 24 fail on 7dda2763. References: `lda`/`qda` of R MASS 7.3.66,
  k-NN of scikit-learn 1.9.1, small cases by hand.
- Bits: 1656 results before and after. 358 differ, all from classifiers fitted with covariates (`fclassif_*_fit`, their
  explanations, `conformal_classif`). Everything else is identical.
- Gates on the final code: `linalg` 4610 and default 4595 tests, doc tests 547 and 546, no failure; fmt, clippy, docs and the
  `serde` check are clean; pmat has no finding in `fdars-core`.

## Not fixed

- DD-classifier: a curve with depth 0 in every class goes to the last class (measured: 1 of 10 separated curves wrong).
- `fclassif_cv` with "lda": a class without training curves in a fold gets mean 0, so it can be predicted (measured).
