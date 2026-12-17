---
quick_id: 261216-x4x
issue: 103
backlog_id: ALN-DPPERF
status: complete
commits:
  - 0c1c31d8 perf(quick-261216-x4x): lane-parallel piecewise-linear DP fill, bit-identical (refs #103)
  - 8124a536 perf(quick-261216-x4x): lane-parallel PL fill for R^d, curve-shape and constrained DPs (closes #103)
---
# Summary: bit-identical speedup of the default elastic DP (GH #103)

## Where the time went
`perf` is not installed; profiling was by construction plus objdump and in-process A/B
timing. The default DP (63 moves, PiecewiseLinear) runs ~630 merged sub-interval
evaluations per cell, about 5.6 ns each in the scalar walk
(`dp_edge_weight_linear_core`). The walk is a short loop with data-dependent integer
bookkeeping and unpredictable branches, all scalar. Nothing else in the pair pipeline
matters: SRSF, γ interpolation and setup are O(m).

## What changed (no public API change)
New `alignment/dp_linear.rs`:
- **Per-move segment tables.** `(i1, i2, w10, w11, w20, w21, dt)` per move, built with
  the walk's own expressions. Also per call: the q1 increments `b1 − a1`.
- **Row-constant q2 side.** All moves have `dr ≥ 1`, so `sr` is fixed per (row, move).
  The q2 interpolants, times `√(dr/dc)` on table grids, are computed once per (row,
  move) instead of once per cell.
- **Move-major rows.** A row's cells are independent, so each row is relaxed move by
  move. Per-cell move order is unchanged, and ties keep the strict `<`. Candidates are
  selected with exactly the `dp_relax_cell` conditions, incl. exact pruning, then packed
  and evaluated 4 lanes at a time. LLVM emits `divpd`/`mulpd`/`addpd` (SSE2), and each
  lane keeps the scalar FP order. Packing keeps pruning effective.
- **Generalised to more DPs.** The fill handles channels combined with `Iterator::sum`
  (R^d, curve shape), offset sub-grids (constrained segments) and both slope models.
- **Routing.** `dp_path_opts` (PiecewiseLinear, any `dp_scl`), `nd`, `curve_shape`
  `dp_warp_opts` and `constrained` `dp_segment_opts` use the new fill. The scalar
  closures are retained as the reference. `dp_linear_fast()` is const `true` outside
  tests.

Tried and rejected:
- 8 lanes: equal within noise.
- Chunked (non-packed) lanes: pruning lost most of its effect.
- Exact partial-sum early abort: its checks cost more than they saved.
- AVX: would need runtime dispatch with `unsafe` (MSRV 1.81).
- Intra-row rayon: callers already parallelise across pairs. Deferred.

## Bit-identity evidence
- `dp_linear_tests`, engine level: path, full cost grid (`to_bits`) and parent grid
  equal to the scalar reference. Covers 240 randomized cases plus m = 64/100/101 and
  self / shifted / zero / constant inputs. The randomized cases vary:
  - m 2..48, `nbhd` 1/3/7/10/12
  - prune on/off, bands, `scl` 1–3
  - uniform and non-uniform grids, l2gam/l2psi
  - λ including negative
- API level, all output bits:
  - 1-D pair (default + `dp_scl` / band / l2psi / unpruned configs), closed,
    self-distance matrix, Karcher
  - R^d d = 2/3, constrained
  - curve shape (`curve_shape::optim_tests::lane_parallel_dp_fill_bit_identical`)
- Mutation check: replacing `/3.0` by `*(1/3)` fails the engine tests, and dropping
  `dt` fails the API tests, so the reference switch is live.
- Unchanged, still green:
  - `validate_against_r` 172/172 (fdasrvf goldens at 1e-10)
  - alignment lib 735 (all FNV / legacy / prune / curve-shape pins)
  - elastic lib 211, tolerance + conformal 181
  - sequential mode (`--no-default-features`) 20/20

## Timings
Criterion `alignment_benchmarks`, release, same session vs the pre-change baseline
`pre1`. Load average 8–12 on 20 cores; each CI is criterion's 95% interval of the
mean:

| bench | before | after |
|---|---|---|
| dp_options/nbhd10_linear/100 (default, pruned) | 20.0 ms [19.8, 20.2] | 6.9 ms [6.3, 7.4] |
| dp_options/nbhd10_linear/200 | 77.8 ms [77.6, 77.9] | 19.0 ms [18.9, 19.0] |
| dp_options/nbhd10_linear_unpruned/100 | 32.6 ms | 7.5 ms |
| dp_options/nbhd10_linear_unpruned/200 | 137.5 ms | 28.5 ms |
| elastic_align_pair/m/100 | 19.8 ms | 5.0 ms |
| elastic_align_pair/m/200 | 80.9 ms | 20.4 ms |
| karcher_mean/n20_m50 | 203 ms | 81 ms |
| elastic_self_distance_matrix/n/30 | 303 ms | 115 ms |
| dp_options/legacy/100 (unchanged code) | 4.28 ms | 4.17–4.51 ms (noise ±5 %) |

Two repeat runs at load 14–24 gave the default DP at m = 100 / 200 as 5.9–7.2 ms /
20.4–24.9 ms. The legacy control drifted +9 % to +88 % in those runs, so they are
noise-dominated.

In-process interleaved A/B (release test build, median of 15, reference vs fast in the
same loop), pruned default DP: m = 50 3.9×, m = 100 4.5×, m = 200 4.8×. Unpruned:
5.0× / 5.4× / 5.6×. API medians, ratios at m = 100 and m = 200:
- pair: 3.9× / 4.3×
- R^d d = 2: 4.3× / 5.3×
- constrained: 3.5× / 3.8×

The default DP (≈5 ms per pair at m = 100) now costs about what the legacy engine did
(4.3 ms), down from the previous 4.8× gap.

## Gates
- `cargo fmt --all --check`: clean
- `cargo clippy -p fdars-core --all-targets --features linalg,parallel -- -D warnings`:
  clean
- `RUSTDOCFLAGS=-Dwarnings cargo doc --no-deps --features linalg,parallel`: clean
- pmat cognitive complexity of new and touched functions: ≤ 17
- Tests are listed above. No full-suite run (per runbook). No serde types were added.

## Deviations / not done
- The legacy PiecewiseConstant engine is untouched. It already used the fast integer
  walk, and the issue's scope is the default.
- Intra-DP row parallelism is not implemented. Callers (Karcher, distance matrices)
  already parallelise across pairs, and nested rayon on the shared machine could not be
  measured reliably.
- Per-call setup (segment tables, increments) is O(segments + m), under 0.5 % of a pair
  at m = 50, so no cross-call caching was added.
