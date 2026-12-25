---
quick_id: 261225-g3x
issues: [157]
status: complete
commits: [240a88e4]
---
# Summary: GH #157

All items are real, also the one marked "read". New API: `estimate_period_fft_refined` (returns `Result`).

Share of right periods (within 5 % or half a point), 7392 series that were not used for tuning, before 0d81dbeb:

| Method | Before | Now | Fixed | Broken | Cause | Fix |
|---|---|---|---|---|---|---|
| `autoperiod` | 59.5 | 85.9 | 1968 | 17 | FFT frequency; half a step left rounds back | joint fit of the 5 strongest candidates, detrended; ascent compares whole lags |
| `cfd_autoperiod` | 58.0 | 86.1 | 2077 | 5 | FFT frequency | same fit |
| `estimate_period_acf` | 46.4 | 89.0 | 3164 | 16 | first local maximum | first peak with 75 % of the largest prominence |
| `sazed` | 50.6 | 83.4 | 2450 | 27 | both | both; ACF confidence limited by the prominence |
| `ssa` | 31.6 | 64.9 | 2468 | 3 | few sign changes = trend; ACF without a peak | ESPRIT rotation of component pairs; peak required |
| `matrix_profile` | 43.6 | 89.0 | 3365 | 12 | exclusion zone | fraction of the distance with similar windows |
| `estimate_period_fft` | 46.5 | 46.5 | 0 | 0 | documented | unchanged |
| `estimate_period_fft_refined` | - | 66.5 | 1481 | 1 | | |

- Broken results are nearly all at noise of 1 standard deviation. Without noise none is broken.
- `sazed`, noise with trend: a period in 7 % of the series (56 % before); white noise 6 % (5 %), AR(1) 31 % (30 %), random walk 6 % (8 %).
- `ssa`: error of the trend component halved for a sine (0.48 to about 0.24).
- `detect_multiple_periods`, alternating, 21 to 201 points, noise: right amplitude in 99-100 % (35-47 %). In the grid above (even lengths) no change.
  Trade-off: a sine 0.3 cycles below the shortest period, noise 0.67 of its amplitude, 101 points: taken for the alternating wave more often, period off
  by 0.6 % (within a tolerance of 0.5 % in 64 instead of 85 %).
- `lomb_scargle`, share below 5 % in white noise, 100 random times: factor 2: 8.3 to 3.8 %, 5: 18.1 to 2.8 %, 20: 57.5 to 2.2 %.

## Evidence

- `seasonal_true_periods.rs`: 13 tests, 9 failed before; the other 4 guard results that must stay.
- Baluev (2008) formula with powers from scipy 1.17.1: false alarm probabilities within 15 % (median ratio 0.85 to 1.0). astropy is not installed.
- 105 series: 25 of the calls in the dump have the same bits, among them `estimate_period_fft` and `lomb_scargle` (also factor 2, on even times).

## Gates

linalg 4783 and default 4768 tests, doc tests 574 and 573, clippy, fmt, rustdoc, serde, MSRV 1.81: pass. pmat: 36 findings, all in `benchmarks/` and
`validation/`, as before.

## Decisions

- `estimate_period_fft` stays: documented, checked against R, and the refinement depends on a threshold.
- `ssa`: whole points where the ACF of a component shows the period, as before; unrounded for the new long periods.

## Not done

- `autoperiod`, `cfd_autoperiod`: 10 % report a harmonic (measured); one cycle is never a candidate, `find_spectral_peaks` skips the ends (read).
- `estimate_period_fft`, `lomb_scargle`, `detect_multiple_periods`: report the second harmonic of a shape with two humps (measured).
- `estimate_period_acf`: whole lags, so up to half a step off (measured).
- `sazed`: the component on the differenced signal finds short periods in noise, 25 % right (measured).
- `ssa`, `matrix_profile`, `estimate_period_acf`, `autoperiod`: a period also for white noise (measured).
- `lomb_scargle`: false alarm probability cautious for 30 values and above factor 1 for nearly even times (measured), and for many given frequencies in a narrow range (read).
