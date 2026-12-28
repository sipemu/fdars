---
quick_id: 261228-gdn
issues: [176, 133]
---

# Plan: standard errors of β(t) with the full covariance (#176), naive Bayes and SVM classifiers (#133)

Baseline ff827c8f.

1. #176
   - Measure `beta_se` of `fregre_lm`, `functional_logistic` and `functional_glm` against sqrt(diag(Φ V Φᵀ)) with `vcov` of R on
     the same scores. Failing test first.
   - One helper with the covariance matrix for the three models and `fregre_cox`. Read all other places that build a pointwise
     standard error or band from FPC coefficients.
   - Compare all other fields bit for bit with the baseline.
2. #133, naive Bayes: `fclassif_naive_bayes` with `_with_argvals`, `_fit`, `_fit_with_argvals`
   - Gaussian or kernel densities per class and feature, class shares as priors, posterior in logs, rules for zero variances.
3. #133, SVM: `fclassif_svm` with the same four forms and `SvmConfig`
   - Own SMO solver with second-order selection (Fan, Chen & Lin 2005), linear and RBF kernel, one against one.
   - Features scaled to unit variance as in e1071, or not at all. No probabilities.
4. Both: variants of `ClassifMethod`, `fclassif_cv`, `fclassif_cv_with_config`, `FpcPredictor`, serde.
5. References: e1071 (`naiveBayes`, `svm`), KKT conditions, an independent QP solution, closed forms.
6. Bit identity of the existing classifiers, documentation, all gates.
