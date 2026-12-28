---
quick_id: 261228-3yl
issues: [146, 149, 150]
status: complete
commits: [42d601e3, 3eea7767]
---

# Summary: GH #150, and two corrections to 261227-wzj

Baseline d7913d57. New tests: `classifier_leftovers` (8), 2 unit tests, 2 in `limits_in_units_of_time`. Existing tests: only 12 pinned numbers of `default_results_bit_identical_to_pre_72_pin`, as allowed in the brief, and the
two white noise checks added in 261227-wzj.

## Corrections

- **`CovKernel::WhiteNoise`**: the absolute limit of 1e-15 is back, with the old code. A grid point can round to 2e-16 on one grid and to 0 on another. Documented and tested.
- **`CovKernel::Matern`**: not affected, the relative limit stays. The kernel is continuous and has a unit: 0 against 2e-16 gives the full variance for a length scale of 0.5.
- **Warps in `partial_conformal_predict`**: they no longer decrease. Of 360 pinned numbers 12 moved, all in one case (L2, 10 observed points): `phase_upper`, `phase_radius` and `phase_accepted`. The other 348 are the same to the last printed digit.

## #150

| item | real | before | now |
|---|---|---|---|
| class missing from a fold, "lda", "qda" | yes | predicted from a mean of 0, error rate 0 for a class with one curve | never predicted; "lda" has the right degrees of freedom |
| same, "dd" | yes | ties of depth 0 can go to it | never predicted |
| same, "kernel" | only if all squared distances overflow | last class | error, as in `fclassif_kernel` |
| same, "knn" | no | | |
| `ncomp` with covariates | yes, all three | 7 for 5 components and 2 covariates | 5 |
| `cholesky_d`, NaN | yes | factor with NaN | error. Public effect: `generate_gaussian_process` with an infinite variance is an error, and LDA/QDA with values of 1e200 have another error text |
| confusion matrix | yes | aborts for a label or prediction of 1e6 (8 TB) | empty above class 4095, the accuracy stays |
| shapelets, NaN | yes | windows skipped, or distance NaN | error |
| kNN from distances, negative | yes | nearest neighbour | error |

The documentation of `fclassif_cv` does not promise stratified folds, so the folds are the same. `create_stratified_folds` allocated a list per label up to the largest and aborted too; it now needs memory only for labels that occur, with the same folds.

Bits: 4468 comparisons (4 sets of labels, 9 kinds of data including NaN, infinite, constant, 1e150, 1e200, 1e-150; with and without covariates). Changed: only the items of the table.

## Open: ties of depths in `fclassif_dd` (held back as a patch)

A curve beside all classes has depth 0 in each and goes to the last class. Patch: for equal depths, the class with the nearest mean curve, in units of the spread of the class.

Error among tied curves, out of sample, 108 simulated settings (shifts and shapes, equal and unequal spread, t with 3 degrees of freedom, outliers, 2 or 3 classes, 8 to 100 curves per class), 7273 ties:

| rule | all | equal spread | unequal spread | heavy tails | spread changes in t | settings worse than now (10 ties or more) |
|---|---|---|---|---|---|---|
| last class (now) | 55 % | 57 % | 49 % | 56 % | 58 % | |
| nearest mean | 27 % | 17 % | 43 % | 25 % | 23 % | 7 |
| nearest median | 27 % | 17 % | 41 % | 24 % | 26 % | 7 |
| **nearest mean, spread of the class** | 28 % | 21 % | 18 % | 35 % | 33 % | 0 |
| same, at every point | 26 % | 22 % | 17 % | 35 % | 8 % | 2 |
| median and MAD | 29 % | 25 % | 22 % | 37 % | 11 % | 6 |
| spread of all classes, at every point | 26 % | 17 % | 43 % | 25 % | 8 % | 6 |

Leave-one-out error of `fclassif_cv` with the patch, 100 data sets per setting: 10.00 -> 7.88 % (shift, 8 curves per class), 7.38 -> 7.03 % (30), 15.19 -> 14.25 % (outliers, 8); worse in one of 18 settings, 26.88 -> 26.94 %.

Conflict: `fclassif_cv_dd` pins 0.2 twice, for the curves and for the covariate; both become 0, the right value for separated classes. The value 0.5 for identical curves stays. The other tests that use this classifier pass with the patch (the full test run was without it), except the new
`dd_never_predicts_a_class_without_training_curves`, whose replacement is in the patch.

## Found, not fixed

- `gmm_em` accepts NaN and infinite features: all curves in cluster 0, log-likelihood 0, `converged` (measured, not changed by `cholesky_d`).
- `ClassifCvResult::best_ncomp` is the requested number, also if fewer components exist (only read).
- `shapelet_distance` skips windows with NaN; its callers now check the input (measured through them).

## Gates (on the final code)

- Tests: 4960 passed with `linalg`, 4944 by default, 0 failed (70 binaries each).
- Doc tests: 580 with `linalg`, 579 by default, 0 failed.
- fmt, clippy (`--all-targets`, `-D warnings`), rustdoc, serde check, Rust 1.81 check: clean.
- pmat: 0 findings in fdars-core, the 36 known ones elsewhere.
