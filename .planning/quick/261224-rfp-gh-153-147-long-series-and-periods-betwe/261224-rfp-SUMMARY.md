---
quick_id: 261224-rfp
issues: [153, 147]
status: complete
---
# Summary: GH #153 and #147

Commits: 24538527 (#153), eda11ae6 (#147). No new public API.

| Item | Real? | Before | Now |
|---|---|---|---|
| #153 | yes | grid cut at 10000 frequencies; 12000 values, period 2.5: 7.62, false alarm probability 1 | whole range; 2.49994 |
| #147 | yes | sinusoid removed at the FFT period; 5.5 cycles: 4 periods | 1 period, 1.818, amplitude 1 |
| found: period of 2 steps, even length | yes | twice the amplitude, found again in every iteration | one period, right amplitude |
| found: rounding errors, thresholds 0 | yes | reported as periods | not reported |

## Decisions

- **#153:** full grid with a nonuniform FFT. A coarse grid with refinement can miss a peak (width 1 / time span). Direct sums
  up to 10000 frequencies, for the same bits. Limit 2^24 frequencies: error or NaN peak.
- **#147:** three Fourier coefficients per sinusoid, fitted jointly. They are 0 beside a sinusoid with whole cycles, whatever
  other whole cycles the series has. The FFT frequency stays unless the shift exceeds 4 standard errors and explains half
  of the neighbours. 3 standard errors moved 1-3 % of the noisy series with whole cycles.

## Evidence

- Tests: `seasonal_long_series.rs` (4, all failed before), `seasonal_period_resolution.rs` (6, 5 failed before).
- scipy 1.17.1 `lombscargle`: 10 frequencies to 1e-9. Direct sums: largest relative difference 1e-11 (1e-9 at times near 2.45e6).
- 42 calls on 105 series before and after: 38 calls identical, the other 4 are `detect_multiple_periods`.
- 300 random series per case: no noise, 1-3 sinusoids between FFT frequencies: right number 300 of 300 (before 0).

## Gates

linalg 4664 and default 4649 tests, doc tests 554 and 553, clippy, fmt, rustdoc, serde, MSRV 1.81: pass. pmat: 36 findings, all in
`benchmarks/`, `scripts/`, `validation/`.

## Not done (measured)

- `autoperiod`: the refinement on the ACF cannot go to shorter periods, because half a step rounds back to the same lag.
- `autoperiod`, `cfd_autoperiod`, `estimate_period_fft`: period of the FFT frequency (25 % off for 2.5 cycles).
- `estimate_period_acf`: with noise the first peak is often at lag 2 or 3.
- `ssa`: periods from about 20 points are reported as 2 or another short lag.
- `matrix_profile`: with the default window periods below 1/8 of the length are reported as multiples.
- `detect_multiple_periods`: an alternating series of odd length can still be split.
