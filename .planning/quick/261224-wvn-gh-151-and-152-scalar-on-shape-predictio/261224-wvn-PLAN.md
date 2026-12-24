---
quick_id: 261224-wvn
issue: 151, 152
title: scalar_on_shape predictions, limits that depend on the units of the data
---

# Plan: GH #151 and #152

1. **Baseline.** Temporary dump of the affected models on 347fca97: 6 data sets on usual scales, and with curves, covariates and
   responses times 1e-6 and 1e6.
2. **#151.** Compare the fit and the prediction with the model and with fdasrsf; tests first (`tests/scalar_on_shape_prediction.rs`).
   Use one function for alignment and scores in both.
3. **#152.** Tests first (`tests/unit_scale_limits.rs`): rescaled data give rescaled results, singular designs stay errors.
   Relative pivot limits; ridges in the units of small predictors; weights relative to the largest one.
4. Sibling elastic regressions: measure the difference between fit and prediction.
5. Dump again, log changed Cholesky decisions, CHANGELOGs, all gates, SUMMARY.
