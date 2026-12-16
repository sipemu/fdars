---
quick_id: 261216-iji
issue: 99
---
# PLAN — partial conformal with fragmented / sparse reference curves (#99)

## Goal
Opt-in support for NaN-coded unobserved values in training / calibration curves of
`partial_conformal_fit*`, keeping split/full-conformal validity; default (#89 error) unchanged and
bit-identical for complete data.

## Public API
- `PartialReferenceMissing { Reject (default), ObservedSupport }` (new enum, re-exported).
- `PartialConformalConfig::{reference_missing, min_reference_observed (0.5)}`.
- `PartialConformalPrediction::n_calibration_used`.

## Algorithm (ObservedSupport, only when some reference value is NaN)
1. Each reference curve needs >= max(3, ceil(min_reference_observed*m)) observed points, else
   InvalidParameter naming the curve. ±Inf still rejected.
2. Completion: linear interpolation between observed grid points, constant beyond the ends
   (any function of the training fold keeps validity; for calibration it only enters responses via
   a deterministic function of (f_i|M_i, M_i)).
3. Template = Karcher mean of completed training curves; training_data / tuning_data store the
   completed curves (bandwidth tuning / residual scales are functions of disjoint folds).
4. Calibration: register completed curve; response support D_i = grid points t whose
   interpolation at γ_i(t) uses only observed grid values (mirrors `linear_interp`);
   `calibration_aligned` is NaN off D_i, warps are complete.
5. Predict: compatible calibration curves = those observed on the new curve's pattern O
   (condition on the mask-only event O ⊂ M_i). NW on the compatible set.
   * Pointwise at t: full-conformal affine interval over A_t = {compatible i : t ∈ D_i} ∪ {new};
     k_t = ceil((1-α)(n_t+1)); infinite when k_t > n_t.
   * Simultaneous: score sup_{t∈D_i}|Y_i − Ŷ_{-i}|/σ with fits over points having a response at t;
     R_i = max(A_out, A_in/(1−b_max)) bound (new point in/out of A_t unknown) ⇒ band ĉ ± R_(k) σ
     covers Y_{n+1} on D_{n+1}.
   * Phase: existing machinery on the compatible subset.
   Guarantee: MCAR (masks independent of curves, test pattern independent); target = response of the
   new curve computed as for a reference curve with a mask from the same mechanism.

## Validation
- Complete data, option on ⇒ model + predictions `==` option off (bit identity), plus existing pins.
- Masked routine on complete data == existing pointwise band (1e-12); simultaneous R ≥ existing R.
- Brute-force check of the simultaneous bound (random trial (y, D) accepted ⇒ inside band).
- Seeded MC with fragmented calibration curves (random missing runs, MCAR): pointwise (conditional on
  t ∈ D_{n+1}) and simultaneous coverage within 4σ_MC of nominal (lower) and ≤ nominal + slack + 4σ.
- Errors: too little support, Inf, too few compatible curves, Reject default message.
