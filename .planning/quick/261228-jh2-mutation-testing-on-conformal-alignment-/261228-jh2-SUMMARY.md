---
quick_id: 261228-jh2
issues: [134]
status: complete
commits: [5be196bb, 267fe221, 1a628cbe, 95c2801d, 549e46d4, f69839d8, fa6a41a9, 166d4118, 3bd65268, e7c94518, 22d6542c, 9c0e71b8]
---

# Summary: mutation testing on conformal, alignment and the FPCA path (#134)

Baseline 1ae319a2. Method, counts per module, mutants without an effect and gaps: `documentation/MUTATION_TESTING.md`.

| | caught or timeout | missed | not reached | open | unviable |
|---|---|---|---|---|---|
| before | 14206 | 1501 | 329 | 1061 | 2696 |
| after | 15711 | 1123 | 43 | 278 | 2698 |

26 random mutants and 7 more were repeated with cargo-mutants itself: the same result for all 33. Four more of the 30 drawn
were not repeated, the time limit of about 5 hours was reached.

## Errors found and fixed

- Conformal ranks `ceil((1 - alpha) (n + 1))`: 30 instead of 29 for n = 49 and a level of 42 %, 124 instead of 123 for n = 149
  and 36 %.
- `warp_statistics`: `geodesic_distances` were those from the identity. Warps t^1.5 and t^2.5: 0.20 and 0.44, now 0.13 for both.
- `amplitude_distance_at_warp_generic`: mean step on uneven points. Line 3t on 0, 0.1, 0.3, 0.7, 1.5 with itself: 1.41, now 0.
  Even points give the same bits.

## Held back

`peak_persistence` calls the height over the two neighbouring points prominence. Two Gaussian peaks of width 0.1 count as 2 with
up to 301 points and as 0 with 501 or 1001. A patch with the height over the higher saddle gives 2 on all grids, but changes
results.

## Open

- 278 mutants where the slower tests were not run, code only built without `linalg`, `expfam` and `sparse` read only in part.
- Conformal bands for tolerance and `explain::conformal_prediction_residuals` use an interpolated quantile at k/n.
- Absolute limits in `quality.rs` and `local_difference.rs`, as in #175.
- The normal quantile of `warp_statistics` is off by up to 4.5e-4.
- The workflow was not started on GitHub.

## Gates

On e7c94518: library and integration tests 5208 passed with `linalg`, 5191 by default, 0 failed (96 binaries each). Doc tests:
697 by default, 698 with `linalg`, 5 ignored, 0 failed. fmt, rustdoc, `serde`, Rust 1.81 (`parallel,serde`), WASM check (without
features, `js`): ok. pmat: 36 known findings, none in fdars-core. Clippy (all targets, `linalg,parallel`) had 13 warnings in the
new tests. 9c0e71b8 corrects them and changes only test code: clippy, fmt, pmat and the 101 `definition_tests` with and
without `linalg` ok, the full runs were not repeated.
