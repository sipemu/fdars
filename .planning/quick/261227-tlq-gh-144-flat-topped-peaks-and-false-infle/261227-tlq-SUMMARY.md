---
quick_id: 261227-tlq
issues: [144, 174]
status: complete
commits: [17c7f2e2]
---

# Summary: GH #144 and two items of GH #174

Measured on 0df6a919 and on the change.

| Item | Real | Result |
|---|---|---|
| 1. flat tops missed | yes | fixed, also in `detect_peaks` and autocorrelations |
| 2. false inflections on straight parts | yes | fixed |
| 3. `psi_to_gam` ends below 1 | yes, and NaN for ψ above about 1e154 | fixed |
| 4. Simpson or trapezoid | - | measured only |
| 5. `detect_peaks` beside the peak | yes, an error, and worse than reported | fixed |
| 6. NaN as `lambda` | yes | fixed in `fosr`, `fosr_2d`, `variable_selection` |

## 1. Flat tops

- **Rule:** equal neighbouring samples above the samples on both sides are one peak. Position: the middle in time between the first and last one. As an index (autocorrelations): the middle, the earlier of two.
  A part that rises further, or reaches the start or end, is no peak.
- 2000 random integer curves agree with the brute-force definition.
- **Near-equal samples.** 1000 plateaus of each kind, 101 points; curves with exactly one peak of prominence 0.1:

| Plateau | before | equal samples only | now |
|---|---|---|---|
| clipped, or running mean | 0 | 1000 | 1000 |
| difference of two tanh | 327 | 1000 | 1000 |
| with a line added and subtracted | 53 | 639 | 1000 |
| times sin² + cos² | 147 | 147 | 1000 |

  Rounding errors give several maxima of the same height, each with a prominence of about 1e-16. If such a peak fails `min_prominence`, the samples within the rounding level are taken as one top. This only adds peaks. Without a
  `min_prominence`, the single maxima are still reported, and a unique highest sample stays the position (up to 0.21 off the middle of wide plateaus).
- **Autocorrelation:** exact ties occur for rounded data with a period between two steps; near ties did not occur in 24000 series. In 755 of 40000 series the period changed: relative error 1.00 (twice the period) before, now 0.0001
  refined and 0.14 for whole lags (mostly periods of 3.5). `sazed` was right there and moves by up to 2 % (7.50 to 7.36).

## 2. Inflections

- Limit: rounding error of the difference for values and times known to 2 units in the last place, relative to the three values and to the largest time multiplied by the slope. In 147000 lines (seven ways of computing, seven grids) the largest second
  derivative was 1.75 such units.
- Lines: 115 to 168 false inflections per curve on average before, now 0 in 12000 lines.
- 5000 integer curves of straight pieces: 192 completely right before, now all.
- Convex, straight, concave: one inflection, exactly in the middle, in 6000 of 6000 curves; before one inflection in 2108, up to 24 steps off the middle.
- Sines with a level added (true inflections found within one step; false ones):

| level, points | found before / now | false before / now | same bits |
|---|---|---|---|
| 0 to 1e6, 30 to 1000 | all / all | same | all |
| 1e6, 10000 | 502 / 502 of 502 | 0 / 0 | 52 of 100, others move by a part of a step |
| 1e8, 1000 | 4879 / 4879 | 1 / 0 | 890 of 1000 |
| 1e8, 10000 | 404 / 309 of 519 | 2089 / 209 | 0 |
| 1e10, 1000 | 4667 / 4578 of 5071 | 2221 / 456 | 0 |
| 1e12, 100 | 4890 / 4817 of 4891 | 19 / 60 | 538 of 1000 |
| 1e12, 1000 | 1808 / 0 of 4873 | 179764 / 0 | 0 |

  So true inflections are lost only where the second derivative itself is hidden by rounding. With 4 units instead of 2 more were lost (153 instead of 73 in the row 1e12, 100).
- Noisy curves, and curves times 1e150 and 1e-150: same bits.

## 3. `psi_to_gam`

End of the warp for constant ψ: 1e-8 gave 1e-6, 1e-6 gave 0.01, 1e-160 gave 0, 1e160 gave NaN with `Ok` from `try_psi_to_gam`. Now 1. If the integral is below 1e-10 or overflows, ψ is divided by its largest value first. All other results keep their
bits. Zero, NaN and infinite ψ give NaN, or an error, as before.

## 4. Simpson or trapezoid (not changed)

| points | smooth ψ, largest error, Simpson / trapezoid | rough ψ, warps with a flat piece |
|---|---|---|
| 21 | 4.0e-4 / 2.5e-3 | 4 to 72 % / 0 |
| 51 | 2.5e-5 / 4.0e-4 | 10 to 96 % / 0 |
| 101 | 3.1e-6 / 9.9e-5 | 19 to 99.8 % / 0 |

Rough: independent noise at each point, three sizes; with the smallest size (0.1) neither rule gives flat pieces.

## 5. `detect_peaks`

- Cause: between the two points where the derivative changes sign, the first one was always taken, also if the second is higher or its derivative is exactly 0.
- Consequence not known before: the prominence of such a point is 0, so any `min_prominence` removed the peak: 251 of 500 single bumps. With four bumps per curve 203 of 2000 curves were completely right, now all.
- Mean time error with 61 points: 0.0084 before, 0.0042 is the nearest point. Now the highest point, which is the nearest one for symmetric bumps.
- 6000 curves without flat parts: the same number of peaks; 31912 moved to the next point, which is higher; no other difference.
- `analyze_peak_timing`: error of the mean timing 0.0126 before, now 0.0025 (step 0.025).

## 6. `lambda`

| | NaN | inf | -inf |
|---|---|---|---|
| `fosr`, before | "predictors are collinear" | the same | GCV |
| `fosr_2d`, before | GCV | "matrix is singular" | GCV |
| `variable_selection`, before | selected by CV | all predictors dropped | selected by CV |

All are now `InvalidParameter`. `variable_selection` with `Ls` ignores `lambda` as before. `fosr_2d_argvals_penalty` and `fosr_with_argvals` already checked.

## Bits

6000 inputs (smooth, noisy, integer, piecewise linear, constant, NaN, infinite, times 1e150 and 1e-150; even and uneven grids), 90000 results, 17919 differ, all in the places above: peaks and valleys only for integers; inflections only for integers,
constant and piecewise linear curves; `detect_peaks` and `analyze_peak_timing`; `psi_to_gam` for ψ times 1e-7 and 1e160; one refined period. Zero crossings, `sazed`, `autoperiod`, `estimate_period_acf` and `matrix_profile` are identical there.

## Tests

`tests/flat_tops_and_rounding.rs`, 11 tests; 10 fail on 0df6a919, `inflections_of_smooth_curves_stay` guards what stays. No existing test was changed, none conflicts.

## Decisions for the maintainer

1. Simpson or trapezoid in `psi_to_gam` (item 4): for rough ψ the trapezoid is better, for smooth ψ Simpson is 6 to 30 times more accurate. Not changed.
2. A unique highest sample on a plateau with rounding errors stays the position. The middle would be better but moves peaks found today.

## Not fixed

- Measured: `fem_smooth` with a NaN `lambda` returns `Ok` with NaN values. `boost_fosr` with NaN or infinity returns an unrelated error. Read: `gamlss` has the same check as `boost_fosr`.
- Read: `detect_peaks` with `min_distance` keeps the first of two close peaks, not the higher one.
- Read: `detect_peaks` divides by at least 1e-15, so prominences of curves with a range below that are too small.

## Gates

- fmt, clippy (`--all-targets --features linalg,parallel`), rustdoc with `-D warnings`, serde check, Rust 1.81 check: passed.
- Lib and integration tests: `linalg` 4888, default 4872 passed, none failed. Doc tests: default 579, `linalg` 580.
- pmat: exits with 1, as before, because of 36 findings; none in `fdars-core`.
