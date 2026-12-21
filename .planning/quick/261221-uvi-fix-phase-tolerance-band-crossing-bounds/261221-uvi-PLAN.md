---
quick_id: 261221-uvi
issue: 109
type: bugfix
---
# Fix phase_tolerance_band crossing bounds / undercoverage (GH #109)

## Goal
`phase_tolerance_band` and the phase part of `elastic_tolerance_band_with_config`
(both via `phase_band_from_karcher`) must return `gamma_lower <= gamma_upper`
everywhere, valid warp envelopes (monotone, endpoints fixed) and near-nominal
coverage of the warps (pointwise per t / whole-warp for simultaneous).

## Root cause
The band was built in the tangent space of the psi-sphere as `c +/- h` and the
two boundary *tangent vectors* were pushed through `exp_map_sphere` + `psi_to_gam`.
That map is non-linear and non-local (gamma(t) = int_0^t psi^2, exp map mixes all t
through ||v||), so the tangent pointwise order does not become a gamma order, and
`c +/- h` is not the image boundary of the warps' distribution.

## Fix (no public API change)
1. Keep the tangent-space FPCA band (`tangent_band` field unchanged, bit-identical).
2. From the same tangent FPCA Gaussian score model, draw tangent vectors in nb
   replicates (seed_for_thread(seed, b), up to n draws per replicate, total capped
   at 20 000), map each through exp_map_sphere + psi_to_gam (+ domain rescale) to a warp.
3. Pointwise: per-t empirical quantiles (1-c)/2, (1+c)/2 of the draws.
   Simultaneous: extreme-rank global envelope (Myllymaki et al. 2017): rank each
   draw pointwise (two-sided), R_i = min over interior t, choose the largest k with
   #{R_i < k} <= (1-c) N; band = k-th smallest / largest pointwise order statistics.
   Contains >= c of the draws entirely.
4. Order statistics of monotone curves with common endpoints are monotone with the
   same endpoints, so both bands are warp envelopes and lower <= upper by construction.

## Validation
- Port of issue repro (40 smooth exponential warps, bump): lower<=upper, endpoints,
  monotone; training-warp coverage (pointwise per t, whole-warp) near nominal;
  fresh warps from the same model for out-of-sample coverage; MC bound stated.
- Joint band phase part == standalone phase band; same invariants.
- Round trip: shooting vector of a training warp maps back to that warp.
- Existing tests: keep; update only those that encoded buggy output.
