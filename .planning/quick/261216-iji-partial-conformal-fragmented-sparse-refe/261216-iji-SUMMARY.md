---
quick_id: 261216-iji
status: complete
issue: 99
commits:
  - 722f187a feat(quick-261216-iji): fragmented / sparse reference curves for partial conformal (closes #99)
---
# Summary — #99 fragmented / sparse reference curves for partial conformal

## Public API (conformal::partial, re-exported in conformal + crate root)
- `PartialReferenceMissing { Reject (default), ObservedSupport }`.
- `PartialConformalConfig::{reference_missing, min_reference_observed (0.5, in (0,1])}`.
- `PartialConformalPrediction::n_calibration_used`.
- Docs: new module section "Fragmented / sparse reference curves (GH #99)"; model field docs
  (calibration_aligned NaN off response support; training/tuning data stored completed).
New file `conformal/partial_fragmented.rs` (only reached when a reference curve has a NaN).

## Method
- Validation: only NaN = missing (±Inf rejected), each reference curve needs
  >= max(3, ceil(f·m)) observed points (error names curve, count, threshold). Template must be complete.
- Completion: linear interpolation between observed values, constant beyond ends (no PACE: the
  completion only needs to be a deterministic function of (f|M, M); `pace_fpca` / sparse elastic
  code exist but were not needed for validity).
- Template = Karcher mean of completed training curves; calibration registered via completed curve;
  response support D_i = grid points whose `linear_interp(f, γ(t))` uses only observed values
  (mirrors `linear_interp` index logic) — aligned values NaN elsewhere; warps complete.
- Prediction: compatible calibration curves = observed on the new pattern O (mask-only conditioning
  event). Pointwise: full-conformal affine interval over {compatible i : t ∈ D_i} ∪ {new},
  k_t = ceil((1-α)(n_t+1)), infinite if k_t > n_t. Simultaneous: score sup_{D_i}|Y−Ŷ_{-i}|/σ with
  fits over points having a response at t; since D_{n+1} is unknown, R_i = max(A_out, A_in/(1−b_max))
  bounds S_i whether or not the new point enters each fit ⇒ band ĉ ± R_(k)σ contains the conformal set.
  Phase: existing machinery on the compatible subset.
- Guarantee (documented): MCAR masks i.i.d. and independent of curves, O independent; target =
  new curve's response computed like a reference curve's with a mask of the same mechanism
  (conditioned on covering O). Pointwise conditional on t ∈ D_{n+1}.
- Tuning / training-sd / residual scales use completed training/tuning folds (disjoint ⇒ valid).

## Validation (`conformal/partial_frag_tests.rs`, 8 tests)
- Hand cases: completion values, response-support flags, aligned values on support invariant to
  the unobserved value.
- Masked routines on complete data == existing pointwise band (1e-12); simultaneous R ≥ existing.
- Brute force (definition-level scores, independent code): 4000 random (trial curve, random D_new)
  — every accepted trial lies inside the simultaneous band (1774 accepted, max accepted sup ratio
  0.875 → bound not vacuous); pointwise: 1001-point trial grid per t, accepted ⇒ inside [lo, hi],
  hull reaches both ends within 2 steps.
- Exact (n+1)-rotation invariant (n = 17, α = 0.25, fragmented curves): pointwise per-t counts
  ≥ ⌈(1−α)N_t⌉, simultaneous ≥ 13, phase ≥ 13.
- Seeded MC (300 reps, α = 0.2, 60 fragmented reference curves, MCAR block + dropout masks, random
  prefix 6–10): pointwise t8 0.831 (n 284), t18 0.851 (n 248); simultaneous (training-residual σ)
  0.89; phase 0.853; all ≥ 0.8 − 4σ_MC, pointwise ≤ 0.8 + E[1/(n_t+1)] + 4σ. Informative:
  simultaneous coverage of the complete-curve registration target 0.927; mean 18.4 of 30
  calibration curves used.
- Bit identity: complete data with ObservedSupport ⇒ models and predictions `==` default
  (fit / fit_with_template, tuning on/off, prefix/fragments/sparse, pointwise / simultaneous);
  existing pins (`default_results_bit_identical_to_pre_72_pin`) still pass.
- Errors: too little support (and 3-point floor), Inf, NaN template, invalid min_reference_observed,
  too few compatible calibration curves ("only 3 of 24 ..."), default Reject message now points to
  the option (existing #89 test unchanged, still passes).
- Expectation change: none after seeing results. One test-fixture fix before any assertion ran:
  the bit-identity test's `tuning_fraction` 0.3 gave only 4 tuning curves (an InvalidParameter in
  setup, valid behaviour) → 0.4.

## Gates
- `cargo fmt --all` clean; `cargo test -p fdars-core --lib conformal::` 76/76; `--doc conformal`
  9/9 + new `PartialReferenceMissing` doctest.
- `cargo clippy -p fdars-core --all-targets --features linalg,parallel -- -D warnings` clean.
- `cargo check -p fdars-core --no-default-features` clean. No serde types added.
- pmat max cognitive: partial_fragmented.rs 14, partial.rs 20.

## Limits / not done
- The guarantee targets the reference-scheme response (registration of a completed fragment), not
  the complete-curve registration; documented. Informative missingness voids it.
- Completion is linear; a PACE-based completion option could improve registration efficiency
  (not validity) — possible follow-up.
