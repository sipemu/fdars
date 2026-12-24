---
quick_id: 261224-pvs
issue: 124
title: Explanations with scalar covariates
---

# Plan: GH #124

**Goal:** no explanation leaves out or mixes up the scalar covariates of the model. Results for models without covariates
and all results that were right keep their bits.

1. **Baseline.** Temporary bit dump of all functions in `explain/` and `explain_generic/`, models with and without covariates.
2. **Permutation importance** (linear, logistic, generic): `*_with_covariates` versions; the old functions return an error for a
   model with covariates. Check first whether the R² difference is right without them.
3. **NaN predictions** in the logistic functions: error instead of class 0.
4. **`friedman_h_statistic`:** centre with the mean of the same predictions as the partial dependences.
5. **SHAP additivity:** measure it, document what holds, add exact values with one base value per curve.
6. **Other functions:** compare stored (with covariates) and recomputed (without) parts when covariates are missing.
7. Tests first (`tests/explain_covariates.rs`), dump again, CHANGELOGs, all gates, SUMMARY.
