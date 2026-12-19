---
quick_id: 261219-lzc
issue: 107
---
# Quick 261219-lzc PLAN: Test matrix + Coverage runtime cut (#107)

Goal: apply the #106 approach to the `test` (stable/beta/nightly) and `coverage` jobs of
`.github/workflows/rust-ci.yml`.

Tasks
1. Test jobs: cache path -> workspace `target/`, key per toolchain + opt level;
   `CARGO_PROFILE_TEST_OPT_LEVEL=2` (debug-assertions / overflow-checks unchanged); keep both
   feature combinations (linalg,parallel,serde and --no-default-features linalg), doctests and
   examples; `set -euo pipefail` where piped; explicit timeout-minutes.
2. Coverage (cargo-llvm-cov): measure locally opt-level 0 vs 1 vs 2 on a module subset, compare
   per-file line/region coverage, choose level with ~unchanged number; add cache + timeout.
3. Validate YAML (PyYAML), estimate durations from local timings, SUMMARY, commit (closes #107).
