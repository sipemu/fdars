---
quick_id: 261221-uvi
issue: 109
status: complete
commits:
  - 01058016 fix(quick-261221-uvi): phase tolerance band formed in warp space (closes #109)
---
# SUMMARY: phase_tolerance_band fix (GH #109)

## Root cause
`phase_band_from_karcher` built the band in the tangent space of the ψ = √γ' sphere
as `center ± half_width` and pushed the two boundary *tangent vectors* through
`exp_map_sphere` + `psi_to_gam`. That map is non-linear and non-local (γ(t) = ∫₀ᵗψ²,
the exp map mixes all t through ‖v‖), so a pointwise order in tangent space is not
a γ order and `c ± h` is not the image boundary of the warp distribution.

## Fix (no public API change)
- New `tolerance/warp_envelope.rs`: draw tangent vectors from the same FPCA Gaussian
  score model (nb parametric-bootstrap replicates: re-estimate score mean/SD from n
  simulated scores, then draw ≤ n warps; total ≤ 20 000; RNG `seed ^ const` + b,
  deterministic with/without `parallel`), map each to γ, take order-statistic
  envelopes: Pointwise = per-t central `coverage` quantiles; Simultaneous =
  extreme-rank global envelope (Myllymäki et al. 2017). Order statistics of warps
  with shared endpoints are warps → lower ≤ upper, monotone, endpoints fixed by construction.
- `fpca.rs`: `fpca_tolerance_band_with_model` (pub(super)) returns band + score model;
  `fpca_tolerance_band` delegates to it (bit-identical; all tolerance tests/goldens pass).
- `tangent_band`, `gamma_center` (identity), amplitude band unchanged.
- Rustdoc of `phase_tolerance_band`, `PhaseToleranceBand`, joint band updated;
  fdasrvf note: fdasrvf 2.5.0 has no γ-space phase tolerance band; its phase boxplot
  (`phbox_data`) picks individual observed warps by geodesic distance to the median.

## Before / after (issue repro, n=40, m=101, ncomp=3, nb=200, 0.95)
| | crossing pts | train per-t mean | train whole | fresh(200) per-t mean | fresh whole |
|---|---|---|---|---|---|
| old pointwise (min/max-swapped) | 49/101 | 0.48 | 0.00 | 0.43 | 0.00 |
| old simultaneous (swapped) | 49/101 | 0.62 | 0.00 | 0.58 | 0.00 |
| new pointwise | 0 | 1.00 (min 1.00) | – | 0.995 (min 0.95) | – |
| new simultaneous | 0 | 1.00 | 1.00 | 1.00 | 0.95 (0.995 interior) |
Uniform a ⇒ lighter tails than the Gaussian model ⇒ over-coverage is expected.
Gaussian a ~ N(0, 0.4²) (model holds): pointwise fresh per-t mean **0.939** (min 0.915);
simultaneous whole-warp train 0.925, fresh (t∈[0.05,0.95]) 0.91.
Per-t/out-of-sample checks use t ∈ [0.05, 0.95]: near the ends the bump is ≤ e⁻²⁰, the
warp is unidentified and DP warps are grid artefacts (documented in tests).

## Tests (fdars-core/src/tolerance/phase_band_tests.rs, 8 tests)
hand-computed pointwise/simultaneous envelopes; tangent→warp round trip (< 0.01);
issue #109 repro port (ordering, monotone, endpoints, train + fresh coverage, MC
bounds stated: binomial SD 0.034 / 0.015); Gaussian-score near-nominal calibration
(pointwise mean in [0.90, 0.99]); simultaneous ⊇ pointwise; coverage nesting 0.90 ⊂ 0.99;
joint band phase part == `phase_band_from_karcher` == `phase_tolerance_band`, valid + covering.
Existing tests: none encoded the buggy output; all pass unchanged (no test edited).

## Gates
- cargo fmt --all: clean
- cargo test --lib tolerance:: : 113 passed; phase_band_tests 8 passed
- cargo test --test validate_phase_bands: 16 passed
- cargo test --doc tolerance: 16 passed
- cargo clippy --all-targets --features linalg,parallel -D warnings: clean
- cargo check --no-default-features --all-targets: clean

## Deviations
- Parametric-bootstrap parameter uncertainty added to the draws (plug-in model
  under-covered fresh warps in the tails); documented as predictive coverage,
  not a (content, confidence) tolerance guarantee.
- `phase_band_from_karcher` made `pub(super)` for tests.
