---
quick_id: 261224-gsq
issue: 127
status: complete
---
# Summary: GH #127, remaining input checks

A probe of the unchanged code (every function of the issue and its family, with 15 kinds of bad input) gave 16 panics;
the same probe on the final code gives none.

## Items

| # | Before | Now |
|---|---|---|
| 1 | `depth_based_median` with NaN: `Ok(23)` instead of 9; `trim_mean`: another mean, and a panic for 0 columns | error for `data`; infinite values stay valid (only ranks count) |
| 2 | grid already checked, by #118 part 3 (787a4b19, `try_karcher_mean`). Open: NaN in calibration or test curves gave ordinary conformal intervals | checked up front, for the regression and logistic versions too |
| 3 | decreasing grid: negative distances for `p = 1`, `Ok(NaN)` for `p = 2` | NaN, or an error that names the grid. `p = ∞` does not use the grid values and accepts them |
| 4 | negative weights already settled by #142 (88a17396). Open: repeated points with infinite Simpson weights, `kernel_functional_spatial` = 0 for all | NaN, or an error |
| 5 | 0 at a repeated point, 1e15 or infinity at the ends | NaN there; other points unchanged. `Lfd::apply` and PDA give an error |
| 6 | panics | NaN, `try_add_error_*`; capacity 0 is a window that stays empty, `RollingReference::try_new` |
| 7 | `Ok` with NaN; gamma GLM all zeros; logistic panicked for short covariates | error that names the parameter |
| 8 | NaN in `data2`: `Ok` with NaN distances. Lengths were checked by the caller; it takes no grid | `pca_self` and `pca_cross` name the data set |

Siblings of item 7 with the same gap: `fregre_pls`, `fregre_lm_multi(_cv)`, `fregre_np_mixed`, `fregre_np_from_distances`,
`fregre_np_cv`, `fregre_basis_cv`, `fam`, `fregre_gsam`, `fregre_gkam` (R² = 1 for NaN), `variable_selection`, `history_index`,
`model_selection_ncomp`. Of item 2: `elastic_regression`, `scalar_on_shape` and the elastic predictions.

## Decisions

- **Repeated grid points.** Where the weights are finite and not negative (a repeat inside the interval that the trapezoidal
  rule closes) they stay valid. Elsewhere the Simpson weight is infinite or NaN, and the grid is rejected.
  `validate_norm_grid` in `grid.rs` holds this check; `fdata_to_pls` had it before.
  `fregre_basis_cv` and `history_index` do not integrate over the grid and still accept any repeat.
- **`gradient`: NaN, not an error, and no check of the order.** It runs in inner loops, and it is right on decreasing grids.
- **Infinite distances** in `fregre_np_from_distances` stay valid (weight 0).

## Evidence

- Tests: `tests/bad_input_checks_part4.rs`, 24 tests. On the unchanged code 18 of the first 22 fail; the other 4 pass:
  `elastic_pcr_checks_the_grid` and `spatial_depth_counts_all_curves_on_a_strongly_uneven_grid` (already fixed),
  `sup_distances_depend_only_on_the_grid_length` and `trimmed_mean_still_drops_a_curve_with_an_infinite_value` (behaviour to
  keep). The last 2 test new functions and do not compile there.
- Valid input: 740 results of the touched functions on 5 grids (2 even, 3 uneven, some with negative Simpson weights) have the same
  bits before and after, with default features and with `linalg`.
- Gates on the final code: `linalg` 4586 and default 4571 tests, doc tests 544 and 543, no failure; fmt, clippy, docs and the
  `serde` check are clean; pmat has no finding in `fdars-core`.
