---
quick_id: 261223-qhd
issue: 118
part: 3
title: Bad input must not look like an answer (alignment, warping, landmark, DTW family, remaining rows)
---

# Plan: GH #118 part 3

**Convention (parts 1 and 2):** infallible functions return NaN of the usual shape on invalid
input; a `try_*` counterpart returns `FdarError`; functions with `Result` check in place. Valid input
stays bit-identical. A result pinned by an existing test stays; there only `try_*` reports the error.

## Tasks

1. **Baseline.** Temporary probe test (not committed) that hashes the output of every function in
   scope on valid input, with the default and the legacy alignment settings, with default features
   and with `linalg`, and a sweep of the `Result` functions with a NaN curve. Build the alignment
   benchmark from the unchanged code.
2. **Checks**, in priority order of the part 1 table: alignment (43 rows), warping (10), DTW,
   soft-DTW, GAK and `hausdorff_3d` (9), `detect_landmarks`, `l2_distance_matrix`,
   `ridge_regression_fit`, `z_normalize_into`, `directional_derivative`; `landmark_register` and
   `detect_and_register`. Checks run once at the public entry, once per matrix, never in the dynamic
   program; loops call unchecked kernels.
3. Finite-data checks in the elastic functions with `Result` that the sweep shows to answer for NaN.
4. `tests/bad_input_checks_part3.rs`, doc examples, exports.
5. Rerun probe and benchmark, compare. CHANGELOGs (the three parts together), gates with default
   features and `linalg`, triage table recheck, one list of things noticed, bookkeeping.

## Verification

- Valid-input hashes equal before and after.
- Pairwise alignment benchmark: no measurable slowdown.
- The reported bad-input results are reproduced on 407f5ba7.
