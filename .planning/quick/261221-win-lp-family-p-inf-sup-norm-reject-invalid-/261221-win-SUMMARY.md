---
quick_id: 261221-win
issue: 113
status: complete
---
# SUMMARY — Lp family p = ∞ / invalid p (GH #113)

## Commits
- `4918deb7` fix(quick-261221-win): Lp family treats p = inf as the sup norm and rejects invalid p (closes #113)

## Lp family members (all treated consistently)
| Function | File | Change |
|---|---|---|
| `lp_weighted_distance` (internal, backs all regular-grid distances) | `metric/mod.rs` | sup branch + NaN branch after the unchanged p=2/p=1 branches |
| `lp_self` (OneD + TwoD) | `metric/lp.rs` | p=∞ sup; invalid p → all-NaN matrix (diagonal too) |
| `lp_cross` (OneD + TwoD) | `metric/lp.rs` | p=∞ sup; invalid p → all-NaN matrix |
| `norm_lp_1d` (internal) / `norm_lp` (Dim::One + Dim::Two) | `fdata.rs` | p=∞ sup; invalid p → NaN per curve |
| `norm_lp_irreg` | `irreg_fdata/smoothing.rs` | p=∞ max |x_j| over observations (defined also for 1 obs; empty → 0); invalid p → NaN |
| `lp_distance_pair` (internal) / `metric_lp_irreg` | `irreg_fdata/smoothing.rs` | p=∞ max |y1−y2| on union grid ∩ common range (exact sup of PL interpolants); invalid p → all-NaN |

Not changed: `curve_lp_normalize` (`NormalizationMethod::CurveLp`) already had its own sup branch
(`p.is_infinite()`, so it also treats −∞ as sup — pre-existing, left as is); DTW `LocalCost::Power`
and other `powf(p)` uses are not Lp norms. No other semimetric wrapper or distance-matrix
helper calls the Lp kernels (grep of `lp_weighted_distance`, `norm_lp`, `lp_self`, `lp_cross`,
`metric_lp_irreg`).

## Public API added (re-exported like siblings)
- `metric::try_lp_self`, `metric::try_lp_cross` (also crate root + prelude)
- `fdata::try_norm_lp` (also crate root)
- `irreg_fdata::try_norm_lp_irreg`, `irreg_fdata::try_metric_lp_irreg`
They return `FdarError::InvalidParameter { parameter: "p" }` for `!(p > 0)` (0, −0, negatives,
−∞, NaN) and `InvalidDimension` for grid mismatch (regular-grid ones); bit-identical to the
infallible functions on valid input (#90/#94 pattern). Infallible signatures unchanged.
Internal helpers `lp_order_is_valid`, `validate_lp_order`, `max_abs_nan` (NaN-propagating) in `helpers.rs`.

## Decisions
- p = ∞: weights (Simpson and user weights) do not enter — matches fda.usc `metric.lp(lp=0)`
  → `metric.dist(method="maximum")`, also unweighted.
- 0 < p < 1 allowed, documented as quasi-norm/metric: fda.usc 2.2.0 `metric.lp` / `norm.fdata`
  compute it without a check (verified: lp=0.5 runs). (scikit-fda rejects p < 1; task said follow fda.usc.)
- p = 0 is an error, not the sup sentinel fda.usc uses; documented with pointer to `f64::INFINITY`.
- fda.usc's own `lp = Inf` returns 1 everywhere (same bug) — verified in R.

## Validation
- Hand-computed sup values: issue repro (3, 0.5, 3.5 / norms 0, 3, 0.5), random 1-D and 2-D data
  vs explicit max |a−b| loops, cross matrices, user weights ignored, triangle inequality, symmetric/zero diagonal.
- R fda.usc 2.2.0: `metric.lp(fdata(X,t), lp=0)` = [[0,3,0.5],[3,0,3.5],[0.5,3.5,0]],
  `norm.fdata(..., lp=0)` = [0,3,0.5] — embedded as literals.
- Irregular: hand-computed (2, 3.6, 4), plus dense 7001-point evaluation of the interpolants.
- Bit identity: finite p ∈ {0.5, 1, 1.5, 2, 3, 7.3} (with/without user weights, 1-D/2-D, non-uniform
  grid) vs verbatim copies of the pre-fix code (`to_bits` equality), for regular and irregular.
- Invalid p: NaN outputs + try_ errors for 0, −0, −1/−2, −∞, NaN.

## Gates
- `cargo fmt --all` clean.
- `cargo test -p fdars-core --lib -- metric::tests fdata::tests irreg_fdata::tests`: 186 passed.
- New tests also pass with `--no-default-features` (sequential).
- `cargo test -p fdars-core --doc lp`: 11 passed.
- `cargo test -p fdars-core --test validate_against_r -- lp norm`: 5 passed.
- `cargo clippy -p fdars-core --all-targets --features linalg,parallel -- -D warnings`: clean.

## Deviations / remaining
None. Examples 02/06 already printed "L∞" results via p = ∞ and are now correct automatically.
