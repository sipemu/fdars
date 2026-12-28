---
quick_id: 261228-5tm
issues: [149, 150, 154]
status: complete
commits: [6aef23ed, 1650a147, 5d904b43]
---

# Summary: ties in the DD classifier, STL as in R, small seasonal faults

Baseline ee615521. New tests: `gmm_input_and_ncomp` (3), `stl_as_in_r` (7). Existing tests changed: the two pinned 0.2 of `fclassif_cv_dd` are 0, as decided by the maintainer, and
`dd_never_predicts_a_class_without_training_curves` (from 261228-3yl) is replaced by `dd_uses_the_nearest_class_for_equal_depths`.

## CI

`amplitude_trends_in_any_unit` compared the wavelet trend exactly in units of 2^k. The coefficients are divided by the square root of the scale, no power of 2 for odd k, so the last bit depends on libm. Now 1e-12 relative (6aef23ed).

## #150

| item | before | now |
|---|---|---|
| equal depths in `fclassif_dd`, `fclassif_cv` "dd" | last class; error among ties 55 % | nearest mean curve in units of the spread of the class; 28 % (measurements in 261228-3yl) |
| `gmm_em`, NaN or infinite features | all curves in cluster 0, log-likelihood 0, `converged` | error |
| `gmm_cluster`, the only caller, with such data, covariates or weight | the same | error that names the input |
| `best_ncomp` of `fclassif_cv` | 50 for 5 points | 5, the largest number that a fold used |

## #154

**STL.** `StlConfig::variant = StlVariant::Cleveland` is a direct implementation of the published algorithm. Reference: R 4.6.2, `stl` with `s.degree = 1` and jumps of 1. Largest difference over all points and 5 settings without robust
weights per series (windows, periods 12 and 7, a series of 27 points): 9e-13 for `nottem`, 1.5e-11 for `co2`.

The default against the same reference, `s.window = 7`:

| | seasonal rms | seasonal max | without 3 periods at each end, rms | trend rms | trend max |
|---|---|---|---|---|---|
| nottem | 0.29 | 2.66 | 0.044 | 0.23 | 1.35 |
| nottem, `l_window = 13` | 0.29 | 2.70 | 0.020 | 0.24 | 1.34 |
| co2 | 0.087 | 0.80 | 0.011 | 0.082 | 0.78 |
| co2, `l_window = 13` | 0.084 | 0.79 | 0.005 | 0.081 | 0.77 |
| nottem, robust | 0.38 | 2.97 | 0.14 | 0.30 | 1.78 |
| co2, robust | 0.13 | 1.43 | 0.055 | 0.081 | 0.72 |

So a default of `l_window = nextodd(period)` alone would not bring the results to those of R; the ends matter most. For comparison, R's own jumps change its results for nottem by up to 0.11, and its default `s.degree = 0` by 0.31 rms.

**Robust fits in R.** With 15 outer iterations the results differ from R by up to 0.08 (nottem) and 0.12 (co2). In 2 of 15 iterations each, the weights of R do not fit its own remainder: the limit is not six times its median. In all other
iterations they do, exactly. With `outer = 6` (nottem) the results agree with R. For all 15 iterations the reference is statsmodels 0.15.0, a separate implementation: 4e-13 and 3e-12 in the seasonal part.

**`ssa` with one group.** The documentation already says that the other group is zero. No change of results; added that `noise` has the rest, and a test.

**Peak timing.** The documentation of `analyze_peak_timing` and `classify_seasonality` says since #123 that the timing is that of the first curve, so results stay. It matters: 10 curves with a stable season of which only the first has shifted
cycles are stable in 7 of 100 data sets, their mean curve in 100 of 100. The documentation of `classify_seasonality` now advises the mean curve.

**`detrend_diff`, order 2.** The trend was the curve itself. Now `2 x[j-1] - x[j-2]`, so that `trend[j] + detrended[j - order] = x[j]` holds for both orders. The differences, `rss` and order 1 keep their bits. The rule was not documented.

Bits: 4468 comparisons for classifiers and mixtures, 1785 for STL, detrending, peak timing, classification and `ssa` (NaN, infinite, constant, 1e-150, 1e150, 1e300). Changed: only ties of "dd", the errors of `gmm_em` and the trend of order 2.

## Open for the maintainer

- Default of STL for 1.0: `Truncated` or `Cleveland`.
- `classify_seasonality` and `analyze_peak_timing` with several curves: use the mean curve instead of the first one? The strength is already that of the mean curve.

## Gates

On the final code: 4970 tests with `linalg` and 4954 with default features in 72 binaries, 0 failed; doc tests 581 and 580; fmt, clippy, rustdoc, serde and Rust 1.81 without findings; pmat has none in fdars-core (36 known ones in
benchmarks and validation).
