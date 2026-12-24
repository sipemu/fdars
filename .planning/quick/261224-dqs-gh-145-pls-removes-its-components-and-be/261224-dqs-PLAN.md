---
quick_id: 261224-dqs
issue: 145
title: PLS removes its components, and beta(t) uses the rotation
---

# Plan: GH #145

**Goal:** `fdata_to_pls` is PLS for the L2 inner product, i.e. standard PLS on `X * sqrt(D)` (`D` = integration
weights) mapped back, and `fregre_pls` returns the beta(t) that belongs to its fit.

1. **Baseline.** Temporary probe (not committed) on the unchanged code: first score against the L2 criterion,
   orthogonality, integral form against fitted values, error of beta(t).
2. **Failing tests** `tests/pls_components.rs`, reference values from scikit-learn (`golden_pls.py`).
3. `regression.rs`: `w = X'y` with `∫w² = 1`, `t = X D w`, `p = X't / t't`, deflation `X - t p'`. Stop with zero
   components, relative to the size of the data, when X or y is used up. `project` keeps its form.
4. `scalar_on_function/pls.rs`: beta = R c with `R = W (P'DW)^-1`; only non-zero components enter the regression.
5. `wavelet/regression.rs`: skip empty components. `fplsr` gets the fix through `fregre_pls`.
6. Audit of other sequential deflations (report only). CHANGELOGs, reference docs, gates, SUMMARY.
