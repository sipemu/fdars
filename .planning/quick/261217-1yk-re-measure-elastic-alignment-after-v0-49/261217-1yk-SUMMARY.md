---
quick_id: 261217-1yk
issue: 104
status: complete
commits:
  - 9044f464 docs(quick-261217-1yk): re-measure elastic alignment after v0.49.0, correct README/PERFORMANCE (closes #104)
---
# Summary: re-measure elastic alignment after v0.49.0 (GH #104)

## DP per side (from source)
| side | lock | DP |
|---|---|---|
| fdars default (main, v0.49.0 + #103) | — | nbhd 10 (63 moves), piecewise-linear |
| fdars legacy (`WarpOptimConfig::legacy()`) | — | nbhd 7 (35 moves), piecewise-constant |
| scikit-fda 0.10.1 | fdasrsf 2.7.2 (requirements.lock) | `optimum_reparam(method="DP2", grid_dim=7)`: 35 moves, PC |
| R | fdasrvf 2.5.0 (renv.lock) | `DPQ2`, nbhd_dim 7, PC (2.5.1 NEWS introduced linear + nbhd 10) |
| R supplementary | fdasrvf 2.6.0 (~/.cache/R-lib, not locked) | = fdars default |

So the locked comparators run a cheaper DP than the fdars default. This is the main
comparability caveat, and the docs now state it.

## Measurements (ms, single-threaded, all 6 `*_NUM_THREADS=1`)
- fdars run 1 (load 7-15, source of comparison.csv): all 8 cells PASS. m50 1.173
  [1.169, 1.177]; m200 16.981 [16.920, 17.040]. Legacy: m50 0.918, m200 16.114.
- fdars run 2 (load ~20): REJECTED. 7/8 FAIL-NOISY, and n500_m200 was 3x slow but PASS.
- fdars run 3 (load 5.5-7): m200 17.203 / legacy 15.282 PASS; three grid cells FAIL-NOISY.
- Harness grid (`--grid --op elastic`, all 6 cells): agreement gate PASS on every cell.
  The first pass ran under load (12-15) and was discarded; the cells were re-run in a
  quiet window. N=500, M=200: scikit-fda 38.201, R 37.229.
- Repeat rounds (30 calls each, rounds B-E at load < 8; round A at load 17.7 failed and
  was excluded). Passing-round ranges:
  - scikit-fda: m50 2.94-3.45; m200 34.80-35.66
  - R 2.5.0: m50 1.89-2.19; m200 33.48-34.39
  - R 2.6.0: m200 83.6-89.2. m50 failed the gate in every round, so no number is claimed.
- Ratios at m200: default vs scikit-fda 2.05-2.10, vs R 2.5.0 1.97-2.02 (harness 2.25 /
  2.19); legacy vs both 2.08-2.21; default vs R 2.6.0 4.9-5.3.

## Changes
- `fdars-core/benches/crosslang_grid.rs`: new `crosslang_elastic_legacy` group (m50, m200).
- `comparison.csv`: the 18 elastic rows were replaced by a scripted patch; no other row
  changed. The generated blocks were re-rendered (`render_report.py --check` and
  `--check-prose` OK). `rust.json`, `env.json` and `rerun_log.json` were left at their
  v0.47.0 state, and this run's versions are kept in `results/elastic_v0490/`.
- PERFORMANCE.md: an update banner; a new section "Elastic alignment re-measured for
  v0.49.0 (GH #104)" covering the DP table, measurements, ratios, noise status, history
  and what is and isn't supported; qualified the v0.47 elastic bullets and limitations.
- README: speed table re-rendered; the prose was rewritten with the DP-change and #103
  notes, and the outdated claim was removed.
- benchmarks/README: DP caveat. Both CHANGELOGs: a Documentation entry.
- Harness venv recreated from requirements.lock and patched with multimethod-py314.patch
  (gitignored).

## Gates
- `cargo clippy -p fdars-core --all-targets --features linalg,parallel -D warnings`: clean.
- `cargo fmt`: clean.
- benchmarks pytest: 209 passed.

## Caveats / not done
- v0.49.0 as released (without #103) was not measured. The docs cite the CHANGELOG
  `dp_options` figure (about 5x costlier per pair) instead.
- The harness gate does not check fdars' warp. For fdars-vs-fdasrvf-2.6.0 parity, the
  docs rely on `validate_against_r` (1e-10).
- The rustc version also changed (1.97 to 1.100) since v0.47.0.
- The machine was loaded throughout, and single-sample Python/R summaries drift about ±10%.
