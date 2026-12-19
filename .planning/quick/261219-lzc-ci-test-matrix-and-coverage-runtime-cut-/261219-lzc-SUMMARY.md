---
quick_id: 261219-lzc
issue: 107
status: complete
commits: [ce903001]
---
# Quick 261219-lzc SUMMARY: Test matrix + Coverage runtime cut (#107)

## Before (CI)
- Run 50374327640 (bce71b59): Test stable 2h04, beta 2h08, nightly 1h51; Coverage 3h08.
- Run 50430737077 (726bc8ec): Test stable 1h39 (50+48 min per step), beta 2h10, nightly 1h08;
  Coverage 1h02 (all in "Generate coverage"). Cache step 2 s = never a hit (path `fdars-core/target/`).

## Change (ce903001, .github/workflows/rust-ci.yml)
- **Test matrix:** `CARGO_PROFILE_TEST_OPT_LEVEL=2` (debug-assertions/overflow-checks unchanged),
  `CARGO_INCREMENTAL=0`. Both steps kept (`--features linalg,parallel,serde` and
  `--no-default-features --features linalg`), plain `cargo test` so lib, integration tests,
  example builds and doctests all still run. Doctests: rustdoc compiles the snippets without
  the profile opt-level (verified with `-v`) but links the O2 library; all 440 pass at O2.
  Cache: workspace `target/`, key `test-<toolchain>-<rustc cachekey>-o2-<Cargo.lock hash>` +
  restore-keys (beta/nightly never restore artifacts of an older compiler). timeout 200 -> 90.
  No piped output in these steps, so no pipefail needed.
- **Coverage (cargo-llvm-cov, source-based):** `CARGO_PROFILE_TEST_OPT_LEVEL=2`,
  `RAYON_NUM_THREADS=1`, `CARGO_INCREMENTAL=0`, target/ cache (llvm-cov-target), timeout 270 -> 120.
- Guardrail comment updated (no job builds at opt-level 0 any more).

## Coverage evidence (local, stable rustc, workspace-only instrumentation like cargo-llvm-cov)
cargo-llvm-cov 0.8.4 cannot find objects with cargo 1.100's new build-dir layout, so the
measurement used the same mechanism manually (RUSTC_WORKSPACE_WRAPPER adding
`-C instrument-coverage`, llvm-profdata merge, llvm-cov export) on the lib tests of
depth/seasonal/classification/smoothing/spm (558 tests):
- O0 vs O2: identical per-file counts: 14894/16300 lines (91.374 %), 20818/22123 regions,
  1933/14644 functions crate-wide; 0 files differ. Delta 0.000 pp.
- RAYON default vs 1 (O2): identical, 0 files differ. No fdars code reads the thread count.
- Speed, instrumented, sequential: spm 76 -> 36 s, smoothing 5.3 -> 0.5 s, seasonal 2.7 -> 0.7 s,
  alignment subset (23 tests) 434 -> 192 s (O0 -> O2). Instrumented build 121 -> 225 s.
- Contention: alignment subset at O2, 4 test threads: RAYON=4 998 CPU-s / 249 s wall vs
  RAYON=1 221 CPU-s / 192 s wall. (First attempt instrumented dependencies too -> 60x overhead;
  not representative, cargo-llvm-cov instruments only workspace crates.)

## Validation
- `CARGO_PROFILE_TEST_OPT_LEVEL=2 cargo test --no-default-features --features linalg` (full
  sequential-mode step incl. doctests): 23 result lines all ok, 4710 passed / 14 ignored,
  295 s wall (2.5k CPU-s). The parallel feature set at O2 was verified in #106 (+ doctests now: 440 ok).
- YAML parsed with PyYAML (actionlint not installed).

## Expected CI durations (4 vCPU)
- Test (each toolchain): ~8 min build + ~5 min lib/integration + ~2 min doctests, then ~5 min
  rebuild + ~10 min sequential mode -> ~30-45 min (was 1h08-2h10). Warm stable cache: less.
- Coverage: ~10 min instrumented build + ~15-25 min run -> ~25-40 min (was 1h02-3h08).

## To verify after push
- Job durations; Cache step shows a hit on the 2nd run; codecov project % unchanged vs last
  report (expect same number, delta 0); `cachekey` output populated in cache keys.

## Not done
- pmat job's cache still lists `fdars-core/target/` (it does not build; harmless, out of scope).
