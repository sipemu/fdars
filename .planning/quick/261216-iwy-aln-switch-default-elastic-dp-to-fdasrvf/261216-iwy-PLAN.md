---
quick_id: 261216-iwy
issue: 102
type: behaviour-change (maintainer-approved)
---
# Plan: default elastic DP = fdasrvf 2.6.0 DP (GH #102)

## Goal
Every default elastic DP alignment uses `nbhd_dim = 10` (63 coprime moves) +
`DpEdgeCost::PiecewiseLinear` — the setting #93 showed reproduces fdasrvf 2.6.0's
`optimum.reparam(method = "DP")` (`DPQ2`, `nbhd_dim = 10`) exactly. The old engine
(35 moves, piecewise-constant) stays reachable as `WarpOptimConfig::legacy()`.

## Call-path map (before → after)
Engine primitives in `alignment/mod.rs`:
- `dp_alignment_core` → `dp_alignment_core_banded` → `dp_alignment_core_with_penalty`
  ran `DpEngineOptions::CLASSIC` (7 / PC). → runs `DpEngineOptions::DEFAULT` (10 / PL).
- `dp_grid_solve(nrows, ncols, prune, cost)` hard-wired the 35 moves and every caller
  passed a piecewise-constant `dp_edge_weight` closure. → removed; callers routed to
  their options-based twins.
- `WarpOptimConfig::default()` 7 / PC → 10 / PL; `classic_dp(λ)` (= default + λ)
  follows automatically.

Entry points and how they reach the DP:
| Entry point(s) | Path | Switch mechanism |
|---|---|---|
| `elastic_align_pair`, `_banded`, `elastic_distance`, self/cross distance matrices (+banded), `karcher_mean` (+banded), `align_to_target`, karcher median / robust Karcher, dpmeans, elastic boxplot | `WarpOptimConfig::classic_dp(λ)` → `optimal_warp` → `dp_warp` (opts) | default config |
| karcher.rs:113 banded helper | `dp_alignment_core_banded` | engine default |
| `*_with_config` (pair, distance, matrices, Karcher, closed, nd, constrained, robust, set) | `cfg` → opts engine | default config; `legacy()` reproduces old |
| closed (`elastic_align_pair_closed`, `karcher_mean_closed`) | `dp_alignment_core` | engine default |
| nd (`elastic_align_pair_nd`, `karcher_mean_nd`, …) | `dp_alignment_core_nd` (7/PC, `dp_grid_solve`) | rewritten over `dp_alignment_core_nd_opts` with default opts; `optimal_warp_nd` classic shortcut removed |
| landmark constrained (`elastic_align_pair_constrained`) | `dp_segment` (7/PC, `dp_grid_solve`) | plain path routed through `dp_segment_paths_cfg(classic_dp(λ))`; classic shortcut removed |
| curve shape (`curve_shape_*`, `CurveShapeConfig::warp_optim` default) | `geometry::dp_warp` (7/PC) when `is_classic_dp` | `dp_warp` = `dp_warp_opts` with default config; shortcut removed |
| partial match | `dp_align_partial` (7/PC, `dp_grid_solve`) | now `dp_alignment_core` |
| RBFGS coarse seed | `coarse_dp_1d` classic shortcut via `dp_alignment_core_banded` | shortcut removed; always opts from `cfg.dp_seed()` (default 10/PL) |
| bayesian / bayesian_group init, geodesic, multires coarse, elastic regression / logistic / scalar-on-shape, conformal elastic + classification, tolerance (via karcher/FPCA) | `dp_alignment_core` / plain fns | engine default |
| elastic FPCA / changepoint / SPM / tolerance / clustering … | call the plain Karcher / pair functions | follow |
| `tolerance::elastic_pca_region` | already explicit 10/PL | unchanged |
| `pl_exact` (exact PL theorem-6.3 DP) | separate algorithm | unchanged |

Legacy reachability: everything that accepts a `WarpOptimConfig` (all `*_with_config`
entry points, `CurveShapeConfig::warp_optim`, dpmeans `warp_cfg`). Entry points without
a warp config (closed plain, partial match, bayesian init, regression/conformal
internals) have no legacy switch — documented.

## Tasks
1. Capture pre-change bit-exact hashes of 10 entry points (`legacy_dp_tests.rs`) — done
   before any code change; after the switch they run with `WarpOptimConfig::legacy()`.
2. Engine/config switch (above); `WarpOptimConfig::legacy()`; docs.
3. Benchmarks before/after (`alignment_benchmarks`, filtered).
4. Re-run pinned / golden tests; move #93 parity checks to the default path; pin
   fdasrsf DP goldens to the explicit matching setting; regenerate bit-identity pins
   with old→new list.
5. CHANGELOG Behaviour change (root + crate). Gates. Full suite once.
