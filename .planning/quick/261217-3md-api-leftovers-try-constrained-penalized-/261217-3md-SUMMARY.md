---
quick_id: 261217-3md
slug: api-leftovers-try-constrained-penalized-
issue: 105
status: complete
commits:
  - c1c6d7c5
  - 1e35c707
  - 6c879c86
---
# Quick 261217-3md SUMMARY — GH #105: small API leftovers from the 0.49 gap fills

## Commits
- `c1c6d7c5` feat: fallible try_elastic_align_pair_constrained_with_config / try_elastic_align_pair_penalized (refs #105)
- `1e35c707` feat: PERMDISP bias adjustment (vegan betadisper bias.adjust = TRUE) (refs #105)
- `6c879c86` feat: exceedance-region adapters for PartialConformalPrediction and ScbTwoSampleBand (closes #105)

## Public API added (additive; nothing existing changed numerically)
1. `alignment::try_elastic_align_pair_constrained_with_config(f1, f2, argvals, pairs, &cfg)` and
   `alignment::try_elastic_align_pair_penalized(f1, f2, argvals, lambda, penalty_type)` (+ crate root).
   Validate, then delegate to the unchanged functions → bit-identical by construction. Constrained:
   the #94 checks (`check_pair_values`, `check_pair_snapping`) + finite curves/grid + `cfg.validate`.
   Penalized: lengths, m ≥ 2, finite strictly increasing grid, finite curves (index named), finite
   λ ≥ 0, finite `second_order_weight` ≥ 0; the `max(λ, 0.01)` / `max(w, 1e-6)` floors are kept and
   documented. Old functions' docs point to them as 1.0 replacements.
2. `PartialConformalPrediction::exceedance_regions(&aligned, &argvals, &cfg)` — curve = realised
   aligned curve `f ∘ γ*` (registration to the template as for calibration curves; `full_registration`
   when fully observed); band = amplitude band; non-finite (unbounded) band → `InvalidParameter`
   ("amplitude band"). `ScbTwoSampleBand::exceedance_regions(&argvals, Option<&[f64]> δ₀, &cfg)` —
   **decision:** curve = estimated difference `estimate`, band = null-centred acceptance band
   `δ₀ ± half_width`; outside ⇔ the SCB excludes δ₀ (Above ⇔ lower > δ₀ ⇔ Positive for δ₀ = 0);
   `max_deviation_bandwidths` = standardised excursion − 1. Documented in both doc blocks + module list.
3. `inference::PermdispConfig { kind, bias_adjust }` (serde-gated, `#[non_exhaustive]`, default =
   Centroid/false) and `permdisp_with_config(...)` (+ crate root). `z_i · √(n_g/(n_g−1))` before ANOVA
   and residual permutations (vegan `betadisper` source, `permutest` uses `x$distances`). Singleton
   group + bias_adjust → `InvalidParameter("bias_adjust")` (vegan gives NaN).

## Validation
- Item 1: bitwise (`to_bits`) equality vs old functions — with_config: 5 configs (DP default, λ=0.3,
  L2Psi+PiecewiseLinear+nbhd 5, RBFGS, RBFGS+Roughness) × 4 pair sets, uniform and non-uniform grids;
  penalized: 5 penalty types × 4 λ (incl. below the 0.01 floor) × 2 grids. Independent invariants
  (γ through every enforced landmark to 1e-12, monotone, boundary-preserving). Each error branch
  asserted (variant + parameter + message); inputs rejected are shown to be silently dropped by the old fn.
- Item 2: hand-computed tent injections on the simultaneous band (region c ± 2w/3, max dev 2h,
  2 half-widths, area, 1e-9); pointwise block excursion; adapter == free function; SCB with injected
  dip (t≈0.25) + bump (t≈0.7): regions’ grid extent/side identical to `regions`, flagged == rejected,
  max bandwidths + 1 == statistic; hand-computed literal band with δ₀ = 0.5 / 4 / estimate; constant-δ₀
  grid flags == `lower > δ₀ || upper < δ₀`; error cases.
- Item 3: vegan 2.7.8 `betadisper(bias.adjust = TRUE)` + `permutest(9999)` + `anova()` for cases
  D (Euclidean), E (Manhattan), G (Manhattan^1.7) × {centroid, median}: z, group dispersions, F and
  parametric p to 1e-8 rel; permutation p within 4 MC SEs. Script/output:
  `golden_permdisp_bias_adjust.R` / `.out` in this dir. Plus exact scaling and default-equivalence tests.

## Gates
- `cargo fmt --all` clean.
- `cargo test -p fdars-core --lib -- exceedance permdisp constrained penalized`: 70 passed (after final edit).
- `cargo test -p fdars-core --doc -- exceedance permdisp try_elastic_align_pair`: 14 passed.
- `cargo clippy -p fdars-core --all-targets --features linalg,parallel -- -D warnings`: clean
  (only the pre-existing manifest `redundant_homepage` warning).
- `cargo check -p fdars-core --features serde`: clean.
- No full-suite run (per runbook).

## Deviations / not done
- The issue scoped `bias.adjust` to the median type; vegan applies it to both types, so both are
  supported and validated.
- `PhaseAmplitudeTestConfig` does not get a bias-adjust field (only `dispersion_type` as before);
  `permdisp_blocked` keeps its signature (delegates to the new config core).
- `ScbTwoSampleBand::exceedance_regions` with non-zero δ₀ uses `δ₀ ± h` vs `estimate`; equivalence with
  `lower > δ₀` is exact for δ₀ = 0 and up to floating-point rounding otherwise (test found no difference).
