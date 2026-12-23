---
quick_id: 261223-naq
issue: 118
part: 2
title: Bad input must not look like an answer (seasonal, detrend, basis, smoothing, cv, helpers, fdata, irregular, simulation, streaming depth, tolerance)
---

# Plan: GH #118 part 2

**Convention (parts #117 and #118/1):** infallible functions return NaN of the usual shape on
invalid input; a `try_*` counterpart returns `FdarError`. Valid input stays bit-identical. A
result pinned by an existing test stays; there only `try_*` reports the error.

## Tasks

1. **Baseline.** Temporary probe test (not committed) that hashes the output of every function in
   scope on valid input, with default features and with `linalg`, before any change.
2. **Failing tests.** `tests/bad_input_checks_part2.rs`, including `estimate_period_fft` on an
   uneven grid and NaN in `smooth_basis`, `pspline_fit`, `fourier_fit`.
3. **Checks**, priority 1, then 2, then 3 of the part 1 triage table, in: seasonal (with an
   even-grid check in `grid.rs`), detrend, basis, smooth_basis, smoothing, cv, helpers, fdata,
   irreg_fdata, simulation, streaming_depth, tolerance.
4. Rerun the probe, compare. CHANGELOGs, gates with default features and `linalg`, bookkeeping.

## Out of scope (part 3)

alignment, warping, landmark, elastic, the generic alignment functions, leftover metric/DTW rows.

## Verification

- Valid-input hashes equal before and after.
- New tests fail before and pass after, with default features and with `linalg`.
