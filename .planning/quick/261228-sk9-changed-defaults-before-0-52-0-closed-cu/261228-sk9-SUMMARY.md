---
quick_id: 261228-sk9
issues: [174, 175, 134]
status: complete
commits: [9e9a06a6, 424a5c41, 28e3f032, 51bf116a, 8b9feebf]
---

# Summary: changed defaults before 0.52.0, batch 1 (#174, #175, #134)

Baseline 379f6642. The library before and after was compared in one program outside the repository.

| Item | Result |
|---|---|
| closed curves, `ClosedEndPoint::Detect` | default. 116 of 200 pairs with a repeated point get a smaller distance, none a larger one; 200 without it keep their bits. Means: spread 16 % smaller in total, larger for 20 of 100 sets (up to 47 %, other local optimum) |
| `scb_two_sample_*` with all curves | 20 and 200 curves: power 59 % to 83 %, level 7.9 % to 7.8 %. 600 bands of equal sizes keep their bits |
| `detect_peaks` with `min_distance` | **held back**, see below |
| `conformal_classif` with `"naive_bayes"` | coverage 0.90 to 0.92 for 0.9 and 0.80 to 0.84 for 0.8 (LAC). `"svm"` is an error with the reason. 1800 results of the others keep their bits |
| `peak_persistence` | two smooth peaks and 201 points: 24 % to 100 % of the means with 2 peaks |
| absolute limits in `quality.rs`, `local_difference.rs` | confirmed with units of 1e-9, 1e-13, 2^-100 and 1e-60 and fixed. 1500 data sets in ordinary units keep their bits |

## Existing tests that changed

- `closed_curve_hoist_is_bit_identical_to_pre_change`, `touched_entry_points_bit_identical_to_pre_change` and
  `other_dp_paths_bit_identical_to_unpruned`: their curves repeat the first point. They now ask for `ClosedEndPoint::Separate`;
  no recorded number changed, which shows that the option gives the previous results.
- `scb_test_bit_identical_to_legacy_and_band_agrees` and `scb_band_matches_mean_scb_of_paired_difference`: 36 and 36 instead of
  40 and 36 curves. They compare with the band of pairs, which is now used only for equal sizes.

## Held back: `detect_peaks`

With the rule of `find_peaks_1d` each peak is compared only with the last one kept. Rising peaks remove each other in a chain: for
two equal peaks per cycle and a trend, `analyze_peak_timing` with 41 basis functions found 1 or 2 peaks in 8 cycles instead of 8.
Patches in `~/.cache/fdars-052a/held`: `peaks-same-rule.patch` and `peaks-highest-first.patch`. The second takes the peaks
from the highest to the lowest, has no chains, and is recommended.

## Open

- `residual_sigma` in `tolerance/degras.rs` has an absolute limit of 1e-15, so confidence bands in smaller units are too wide.
- The sets of the score APS hold nearly all classes with every classifier (coverage 0.94 to 1.00 for 0.8).
- `peak_persistence` does not count a flat top of two or more equal highest points.

## Gates

On 8b9feebf: library and integration tests 5227 passed with `linalg`, 5210 by default, 0 failed (100 binaries each). Doc tests:
697 by default, 698 with `linalg`, 5 ignored, 0 failed. fmt, clippy (all targets, `linalg,parallel`), rustdoc, `serde`, Rust 1.81
(`parallel,serde`), WASM check (without features, `js`): ok. pmat: 36 known findings, none in fdars-core.
