---
quick_id: 261219-3vg
issue: 106
status: complete
commits: [726bc8ec]
---
# Quick 261219-3vg SUMMARY: Determinism Guardrail runtime cut (#106)

## Where the time went (before)
CI run 50374327640 (bce71b59): guardrail 5h30m = 3x full parallel `cargo test` 3h27m + single-threaded 2h02m.
Test jobs ~2h each (2 debug passes), Coverage 3h08m.
Locally (debug test profile): integration-test binaries total ~2 min (slowest validate_spm_math 44 s,
validate_against_r 31 s). The lib unit-test binary (3670 tests) dominates: > 8.2k CPU-s and still
< 50 % done after 10 min; slowest tests are alignment::curve_shape / closed_refine / dpmeans / affine /
expfam / bayesian_group and conformal::partial MC tests (100–270 s each under load). ~400 doctests
also compile individually.

## Change (726bc8ec, .github/workflows/rust-ci.yml)
- Guardrail job: `CARGO_PROFILE_TEST_OPT_LEVEL=2` (only opt-level; debug-assertions/overflow-checks
  still on). Build once (`--no-run`), then 3x `cargo test --features linalg,parallel,serde --lib --tests`
  + 1x with `RAYON_NUM_THREADS=1`. Full lib + integration suite kept (no filtering, nothing ignored);
  doctests dropped from the guardrail only (still run by the `test` jobs).
- Anti-silent-skip step switched to the same feature set (`+serde`) to reuse the build; grep still
  matches (`2 passed` / `1 passed`, 0 ignored) — verified locally.
- `set -euo pipefail` in guardrail steps (previously a compile failure piped through `tee` passed).
- Cache path fixed to workspace `target/` (was `fdars-core/target/`, never existed — pre-existing bug
  also present in `test` jobs, left unchanged there), key `...-determinism-o2-...`.
- `timeout-minutes`: guardrail 100, test 200, coverage 270.
- No tests moved to `#[ignore]` / nightly workflow — not needed.

## Validation
- opt-level 2: lib 3661 passed / 9 ignored (same as debug), all 22 integration binaries green
  (4275 passed via exact `--lib --tests` command, 68 s wall / 875 CPU-s locally on 20 threads).
- `RAYON_NUM_THREADS=1 --test-threads=4` lib at opt 2: green, 358 s (tail = pl_prune_tests::
  degenerate_polygons_bit_identical 276 s).
- YAML parsed with PyYAML.

## Estimate
CI (4 vCPU): build ~8–10 min cold, each parallel pass ~5–7 min, single-threaded ~8–10 min,
anti-skip <1 min → ~40–50 min (was 4.5–5.5 h).

## Not done / follow-up
- Coverage (3h08m) and Test jobs (~2h) unchanged apart from timeouts; their cache path has the same
  `fdars-core/target/` bug.
