---
quick_id: 261228-elw
issues: [175, 130]
---

# Plan: rotation of closed curves across the start (#175), functional Cox regression (#130)

Baseline dfee59c1.

1. #175
   - Measure every pinned entry of the three tests with the baseline and with the patch: rotations, distances, and for Karcher
     means the sum of squared distances. Stop if a pair has a larger distance or a mean a larger sum.
   - Apply the patch, record only the changed entries again, CHANGELOGs.
2. #130: `fregre_cox` on the first FPC scores and scalar covariates
   - Partial likelihood with Efron or Breslow ties, Newton-Raphson with step halving on standardized columns, one sorted pass
     per step, O(n p²).
   - Covariance matrix, standard errors, three tests, baseline cumulative hazard, concordance in O(n log n).
   - Infinite coefficients are detected and reported as an error. `ncomp` = 0 by cross-validated partial likelihood or an error.
   - Prediction: linear predictors, survival curves.
   - References: `survival` 3.8 (`coxph`, `basehaz`, `survfit`, `concordance`), brute force, closed forms.
3. Bit identity against the baseline, documentation, all gates.
