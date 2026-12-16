---
quick_id: 261216-8zt
status: complete
issue: 89
commits:
  - 90d8f846 feat(quick-261216-8zt): residual-standardised sup-norm partial conformal bands + fragmented-regime limits (closes #89)
---
# Summary — #89 partial conformal: sup-norm bands + fragmented/sparse regimes

## Starting point
#72 (261126-m5e) had already added `PartialAmplitudeBand::Simultaneous` (triangle-bound
full-conformal sup-norm band, σ ∈ Constant / TrainingSd / Custom) and new-curve
`PartialObservation::{Fragments, Sparse}`. #89 closes the remaining gaps.

## Public API added (conformal::partial, re-exported as before)
- `PartialBandScale::TrainingResidualSd` — σ(t) = RMS of leave-one-out Nadaraya–Watson
  residuals of the aligned training curves under the new curve's observation pattern
  (configured predictor distance, median-rule bandwidth within the set), floored at
  5 % of max. Needs `partial_conformal_fit` and ≥ 3 training curves.
- `PartialBandScale::TuningResidualSd` — same on the held-out tuning split (`tuning_fraction`).
- `PartialConformalModel::{training_data, training_aligned}` (0×m for fit_with_template).
- Non-finite values in `data` / `calibration` / `template` → `FdarError::InvalidParameter`
  (message names curve + grid point and says only the new curve may be partial).
  Previously NaN propagated silently.
- Module docs: new "Observation regimes and limits" section (new curve: prefix, grid
  fragments, sparse off-grid times, non-uniform grid; bands always for the complete
  registered curve; reference curves must be complete on the common grid — the paper's
  fragmented-*training* setting is not supported).

Validity: σ depends only on curves disjoint from calibration + new curve and on the
(curve-independent) observation pattern ⇒ the existing joint finite-sample guarantee holds.

## Validation (`conformal/partial_sup_tests.rs`, 8 tests, ~19 s)
- σ recomputed independently (own NW/median/RMS code) for TuningResidualSd (sparse on-grid
  pattern, Euclidean) and TrainingResidualSd (prefix, Simpson-weighted L²): match to 1e-9;
  modulation non-trivial (max/min > 1.5).
- Deterministic (n2+1)-rotation (n = 16, α = 0.2): whole-curve coverage ≥ k = 13 for both
  residual scales × prefix / fragments / sparse.
- Seeded MC (200 reps, α = 0.1, n2 = 20, noise-perturbed warped two-bump data, random
  prefix end), 4σ_MC bound 0.815: joint coverage simultaneous const / training-resid /
  tuning-resid (n2 = 10, separate split) = 0.93 / 0.93 / 0.93; pointwise joint 0.46
  (asserted < 0.815, strict undercoverage) while pointwise marginal = 0.904 (≥ 0.815).
  Informational: mean max half-width const 0.58 vs training-resid 0.99 (residual scaling
  widens the band where prediction is hard and narrows it elsewhere).
- Invariance: data × 2 ⇒ same warps, R unchanged (1e-9), band × 2; Constant ≡ Custom(4·1)
  up to R scaling (1e-12); pointwise band ignores the new scales bitwise.
- Rejections: NaN fragment in data (both fits), infinite template, residual scale without
  its set, < 3 curves in the set.
- Existing default bit-identity pin (`default_results_bit_identical_to_pre_72_pin`) still passes.
No test expectations were changed after seeing results.

## Gates
- `cargo fmt --all` clean; `cargo test -p fdars-core --lib conformal::` 68/68;
  `--doc conformal` 9/9.
- `cargo clippy -p fdars-core --all-targets --features linalg,parallel -- -D warnings` clean.
- `cargo check -p fdars-core --no-default-features` clean. No serde types added.
- pmat: partial.rs max cognitive 16.

## Deviations / not done
- Fragmented / sparse *reference* (training/calibration) curves are rejected, not supported
  (their complete aligned responses and their predictors under the new curve's pattern are
  undefined; documented). Scale bandwidth for residual σ is the median rule within the scale
  set (not tuned) — a choice that keeps σ a function of that set only.
