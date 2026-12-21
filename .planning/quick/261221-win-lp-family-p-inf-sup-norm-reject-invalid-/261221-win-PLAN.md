---
quick_id: 261221-win
issue: 113
---
# Lp family: p = ∞ is the sup norm, invalid p is rejected (GH #113)

## Goal
`lp_self` / `lp_cross` (1-D + 2-D), `norm_lp`, `norm_lp_irreg`, `metric_lp_irreg` return 1.0
for p = ∞ (`x^(1/∞) = x^0`) and garbage for p ≤ 0 / NaN. Fix both; finite p ≥ 1 (and 0 < p < 1)
results stay bit-identical.

## Decisions
- p = ∞ → sup over the grid of |f| / |f − g|. Integration weights and user weights do not enter
  (fda.usc `metric.lp(lp = 0)` routes to `metric.dist(method = "maximum")`, also unweighted).
- Irregular: piecewise-linear interpolant ⇒ sup is attained at nodes; norm = max |x_j| over the
  observations, distance = max |y1 − y2| over the union grid restricted to the common range.
- 0 < p < 1 stays allowed (quasi-norm, triangle inequality fails) — fda.usc 2.2.0 `metric.lp`
  / `norm.fdata` compute it without check. Documented.
- p ≤ 0, NaN, −∞ invalid. fda.usc uses `lp = 0` as its code for the sup metric; fdars does not
  adopt that sentinel (p = 0 is an error; use `f64::INFINITY`). Documented.
- API: infallible functions keep signatures; invalid p → NaN-filled output (shape unchanged).
  New `try_lp_self`, `try_lp_cross`, `try_norm_lp`, `try_norm_lp_irreg`, `try_metric_lp_irreg`
  return `FdarError::InvalidParameter` for invalid p and `InvalidDimension` for grid mismatch;
  bit-identical to the infallible ones on valid input (#90/#94 pattern).

## Tasks
1. Shared helpers (`helpers.rs`): `lp_order_is_valid`, `validate_lp_order`.
2. `metric/mod.rs::lp_weighted_distance`, `fdata.rs::norm_lp_1d`, irregular
   `norm_lp_irreg` / `lp_distance_pair`: sup branch + NaN branch after the existing p=2/p=1
   branches (finite paths untouched).
3. try_ variants, re-exports (metric, irreg_fdata, crate root, prelude where siblings are).
4. Tests: hand-computed sup values (1-D, 2-D, irregular), fda.usc 2.2.0 metric.lp(lp=0)
   reference, symmetric/zero diagonal, finite-p bit-identity vs a reference implementation
   of the old generic code, invalid p errors / NaN.
5. CHANGELOG (root + crate), gates, commits.
