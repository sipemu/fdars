---
quick_id: 261223-jqr
issue: 117
---
# Plan: GH #117, grid and covariate checks for new data

**Goal.** Every public function that applies a stored fit to new data reports a wrong grid length
or covariate shape, or marks its result as invalid. None returns plausible numbers.

**Behaviour**
- `try_*` returns `FdarError::InvalidDimension`. The existing function calls it and returns NaN of
  the usual shape on an error, the precedent of `elastic_align_pair`, `lp_self` and `norm_lp`.
  Class labels, which have no NaN, are `usize::MAX`.
- Autodiff versions return NaN with NaN gradients.
- Functions that already return `Result` get the check in place.
- Missing, extra and wrongly shaped covariates are errors, as in `predict_functional_glm`.

**Design.** Crate-private `new_data.rs` holds the checks, with the messages of
`predict_functional_glm`. `FpcPredictor` gets defaulted `try_project`, `try_predict_from_scores`
and `n_scalar_covariates` (`None` = unknown or unused).

**Validation.** Temporary fingerprint of all predictions on valid input before and after (bits);
`tests/new_data_checks.rs` for shorter and longer grids, zero rows and each covariate mismatch.

**Tasks.** 1 fingerprint; 2 checks and `try_*`; 3 callers in explain, conformal, cv, spm;
4 tests, docs, CHANGELOG, gates (default features and `linalg`).
