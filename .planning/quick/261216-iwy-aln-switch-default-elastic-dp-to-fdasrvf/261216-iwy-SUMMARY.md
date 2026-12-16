---
quick_id: 261216-iwy
issue: 102
status: complete
type: behaviour-change (maintainer-approved)
commits:
  - b9e9b6b1 feat(quick-261216-iwy): default elastic DP = fdasrvf 2.6.0 DP (closes #102)
---
# Summary: default elastic DP = fdasrvf 2.6.0 DP (GH #102)

The default elastic DP is now fdasrvf 2.6.0's: `nbhd_dim = 10` (63 coprime moves) with
`DpEdgeCost::PiecewiseLinear`. This is an intentional behaviour change. Every default
elastic alignment changes numerically, and the release needs a MINOR bump.

## Engine / API changes
- `alignment/mod.rs`: new `COPRIME_NBHD_10` table (fdasrvf `dp_generate_nbhd` order,
  tested equal to `generate_coprime_nbhd(10)`) and `DEFAULT_NBHD_DIM = 10`.
  `DpEngineOptions::CLASSIC` was replaced by `DEFAULT` (10 / PL), and
  `dp_alignment_core{,_banded,_with_penalty}` now run it. `dp_grid_solve` (hard-wired to
  35 moves) was removed. `dp_edge_weight` is now `#[cfg(test)]`.
- `optim.rs`: `WarpOptimConfig::default()` is now 10 / PL. `DpEdgeCost::default()` is
  now `PiecewiseLinear`. New **`WarpOptimConfig::legacy()`** (7 / PiecewiseConstant,
  other fields default) has a doc example. `DpSeed::is_classic` was removed.
- The classic shortcuts were removed (each reproduced the old 7 / PC engine). Every path
  now goes through the options engine:
  - `rbfgs::coarse_dp_1d` (RBFGS seed)
  - `nd::optimal_warp_nd` and `dp_alignment_core_nd`, now built on `_opts` with the default options
  - `constrained` (`dp_segment` removed; the plain function uses `dp_segment_paths_cfg(classic_dp(λ))`)
  - `curve_shape::geometry::{dp_warp, optimal_warp}`
  - `partial_match::dp_align_partial`, which now calls `dp_alignment_core`
- `BayesianGroupConfig::init_warp: WarpOptimConfig` (new, default = default DP) makes
  the DP start of `init_dp` configurable, so legacy can be selected there too.
- Docs updated: module docs, `elastic_align_pair` (behaviour-change note),
  `CurveShapeConfig::warp_optim` (floor ≈ 0.011 default vs 0.018 legacy), the rbfgs
  deviations note, and `LocalDifferenceConfig::warp`.

## Call paths (all now reach the default DP)
The full map is in PLAN. Paths that go through `WarpOptimConfig::classic_dp(λ)`, which
is now the default:
- pair / distance / matrices (+ banded), `align_to_target`
- Karcher (+ banded, median, robust), dpmeans, elastic boxplot

Paths that go through `dp_alignment_core`, which now uses the default engine:
- closed curves
- Bayesian pair, geodesic, multires
- elastic regression / logistic / scalar-on-shape
- conformal elastic / classification
- partial match

Paths rewritten on top of the options engine: nd, constrained, curve shape, RBFGS seed.
Downstream modules call these functions and follow automatically: elastic FPCA,
tolerance, changepoint, SPM, clustering, outlier detection, phase–amplitude and
local-difference tests, partial conformal.

**Legacy is reachable** through every `*_with_config` entry point,
`CurveShapeConfig::warp_optim`, `LocalDifferenceConfig::warp`, dpmeans `warp_cfg`, and
`BayesianGroupConfig::init_warp`. **There is no legacy switch** for functions without a
warp config: plain closed `elastic_align_pair_closed` (its `_with_config` twin does
reproduce it), `elastic_align_pair_penalized`, partial matching, the geodesic, Bayesian
pair, elastic regression / conformal internals, outlier detection, the phase–amplitude
test, and partial conformal.

## Legacy bit-identity proof
- New `alignment/legacy_dp_tests.rs`. Ten FNV hashes of the plain functions were
  captured **before** any code change: pair, pair λ, self-distance matrix, Karcher,
  closed, constrained, nd, Karcher median, RBFGS, curve shape. They are now reproduced
  through `legacy()` (5 tests).
- Existing pre-change pins kept **unchanged** and now reproduced through `legacy()`:
  - optim_tests: pair / self / cross / Karcher / Karcher-band, and the RBFGS 1-D pin
  - optim_coverage_tests: the whole #67 `PRE_CHANGE_PIN` (nd, constrained,
    median / trimmed, `align_to_target`, closed Karcher, RBFGS, curve shape)
  - prune_default_tests: 24 1-D + 17 closed / nd / curve-shape / constrained hashes
  - curve_shape: `DEFAULT_PATH_PIN`
  - hygiene: closed hoist and elastic FPCA
  - bayesian_group: pCN and infHMC release pins (via `init_warp`)
  - equivalence_phase114: both tests

## Re-pinned (no config path), old → new
- `optim_tests` h_pen (`elastic_align_pair_penalized` SecondOrder): λ=0
  `0xff39…2727` → `0x1ea4…7e56`; λ=0.3 `0x5149…315e` → `0xc471…ccdb`.
- `prune_default_tests::NO_CONFIG_EXPECTED`:
  - partial λ=0: `0x015e…c294` → `0xb7f4…607b`
  - geodesic λ=0: `0x24c3…8958` → `0xdec6…a3c6`
  - geodesic λ=0.2: `0x33ed…9ac2` → `0x1bc5…22a9`
  - partial λ=0.2: unchanged

  The two negative-λ rows were replaced by a self-consistency test: λ=−0.5 runs the
  unpruned fill and gives the same result as the pruned λ=0.
- `hygiene::OUTLIER_DEFAULT_PIN`: the same outlier (curve 8) is flagged. Median and mean
  distance sums moved 8.589 → 8.227 and 10.171 → 10.200; thresholds moved 0.801 → 0.737
  and 0.868 → 0.861.
- `phase_amplitude_test` (pre-#88 pin): amplitude F 4.880 → 5.125, phase F 24.92 → 33.03,
  joint 11.17 → 12.81. The p-values (0.02 / 0.01 / 0.01) are unchanged.
- `conformal::partial_tests::PRE_72_PIN`: 84 of 90 fields changed (Karcher template and
  calibration alignment).

## Tests re-targeted: the baseline "classic default" is now `legacy()`
These tests compare an accuracy option against the classic DP. Only the baseline
argument changed, not the bounds:
- dp_options: accurate options lower the reference cost; self-distance residual;
  refined-constant → linear
- RBFGS beats DP: nd, constrained, closed 1-D, closed contour, SRVF floor
- RBFGS seed uses DP options

Plain-vs-config identity tests now use the default (10 / PL) options, with
`legacy() == explicit 7 / PC` asserted.

## Golden parity
- **fdasrvf 2.6.0 (`validate_against_r`, 172/172)**: the #93 parity checks now run at the
  **default** (plain functions) at 1e-10:
  - pair γ / f∘γ: 1e-16 / 1e-15
  - distance, 5×5 matrix, 3×3 cross matrix, decomposition amplitude: ≤ 3.4e-15

  The legacy DP is checked at the old 0.05 / 0.1 bounds. `fdasrvf26_dp()` was removed.
  Updated observed values:
  - Karcher: ρ 0.99928, L2 0.0160 (legacy 0.99919 / 0.0151)
  - tolerance centre: ρ 0.9967 (0.9940)
  - PCR SSE: vert 0.38 %, horiz 0.74 %, combined 0.22 % (legacy 0.67 / 1.6 / 0.24 %)

  VALIDATION.md is updated to match.
- **fdasrsf DP2 goldens** (`piecewise_linear_matches_fdasrsf_dp2_golden`): the default
  config now also matches the G10 cases at 1e-12. The fdasrsf `DP` / RBFGS goldens
  already used explicit configs and pass unchanged.
- **fdasrsf curve goldens**: the open / closed distances stay within 5e-3 at the default.
  `golden_closed_distances_fdasrsf` keeps its exact "moved contour = same distance"
  check (1e-9) on `legacy()`. With the default DP both distances are lower (0.36251 /
  0.36321 vs 0.36366), but the stride-4 seed search picks a neighbouring seed for the
  moved contour. That is a near-tie of the heuristic seed ranking.
- **fdasrvf `shape_CI` median golden**: kept on `legacy()`. At the default the median is
  10.8 % of the spread from fdasrvf's (9.7 % legacy; the bound is 10 %). Its Σd is lower
  than both fdasrvf's median and the legacy median. A new test
  `golden_median_default_dp_improves_objective` asserts that, plus the eigenvalue
  bounds.

## Accuracy findings (investigated, reported)
- **`tolerance::elastic_golden::alignment_stage_vs_fdasrvf_time_warping`**: with the
  default DP, rel-L2 between the band centre and the R aligned mean rises from 2.04e-2
  to 2.68e-2. The 0.025 bound is still asserted on the legacy pipeline. The default
  keeps the "closes > 90 % of the gap" check (2.68e-2 vs 0.338). Same cause as the
  Karcher 0.0151 → 0.0160 shift that #93 already predicted: SRSF estimator and Karcher
  iteration differences, not the DP.
- **PL-exact lower-bound tests**: still asserted with `legacy()`, which has the
  piecewise-constant SRVF model that matches polygons. At the default DP the gap dips
  further below exact at m = 101 (−3.4 % for a=b=1). The added check confirms the gap
  still shrinks with m (|gap(401)| < |gap(101)|, < 5 %).
- **local_difference ψ-representation** (seed 764): flags a spurious early region with
  the default DP. Over seeds 764–767 the ψ test is seed-fragile under both DPs: the
  legacy DP fails on 766, and the default finds nothing on 766 / 767. The default
  representation localises the shift on all 4 seeds with both DPs. The regression stays
  on `legacy()`.
- **Bayesian group**: from the default DP start, no infHMC chain enters the poor mode
  (seeds 3–93). The stuck-chain / parallel-tempering fixtures use
  `init_warp = legacy()` to reproduce it.

## Benchmarks (`alignment_benchmarks`, release, machine load 21–30 on 20 cores, so noisy)
Within one run, `dp_options`, per pair:

| Configuration | m = 100 | m = 200 |
|---|---|---|
| legacy, pruned | 4.5 ms | 17 ms |
| new default (nbhd10_linear), pruned | 21.8 ms (4.8×) | 83 ms (4.8×) |
| new default, unpruned | 35 ms | 145 ms |

The pre-change run gave the same 4.8–5.1× ratio. Pruning gives the new default
1.6–1.75×, so it does **not** offset the ~5× cost. Plain-function groups pre → post:
- `elastic_align_pair/m/100`: 5.4 → 40 ms
- `self_distance n/30`: 154 → 524 ms
- `karcher n20_m50`: 76 → 264 ms

These are inflated by load; trust the in-run `dp_options` ratio. A cheaper PL edge-cost
kernel would be a follow-up.

## Gates
- `cargo fmt --all --check`: clean.
- `cargo clippy -p fdars-core --all-targets --features linalg,parallel -- -D warnings`: clean.
- Full `cargo test -p fdars-core --features linalg`:
  - lib: 3611 passed, 9 ignored
  - every integration binary passes; `equivalence_phase114` was fixed and rerun, then
    each remaining binary was run individually
  - doctests: 428 passed
- `validate_against_r`: 172/172.
- Sequential mode (`--no-default-features --features linalg`): `legacy_dp_tests` 5/5,
  `prune_default_tests` 7/7.
- Not run: `--features serde` (no serde type was touched; that build is known broken
  upstream, see memory).

## Deviations / not done
- Functions without a warp config have no legacy switch (listed above).
  `BayesianGroupConfig::init_warp` is the only new public field.
- The DP runtime cost (~5× per pair) is not mitigated.
