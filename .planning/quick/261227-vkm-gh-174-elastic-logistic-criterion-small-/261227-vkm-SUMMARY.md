---
quick_id: 261227-vkm
issues: [174]
status: complete
commits: [0abf712d, 512c9174]
---

# Summary: open bugs of GH #174

Measured on 98601781 and on the change.

| Item | Real | Result |
|---|---|---|
| 1. `elastic_logistic` depends on grid and unit | yes | fixed; the penalty is now an integral |
| 2. `elastic_regression` with small curves | yes | fixed, also in `scalar_on_shape`, which had a second cause |
| 3. `elastic_pcr` on 121 and 181 points | inherent to the fdasrvf convention | documented |
| 4. `lambda` that is not finite | yes, in more functions than listed | fixed |
| 5. `detect_peaks`: prominence below a range of 1e-15 | yes | fixed |
| 5. `detect_peaks`: `min_distance` keeps the first peak | yes, but the docs did not promise otherwise | documented, decision |

## 1. `elastic_logistic`

- **Cause.** Gradient descent on the values of β at the points. The gradient had the integration weights as a factor and the step was at most 1, so with more points each step moved β less. The penalty was the sum of β². After 20 iterations
  the fit was far from the minimum.
- **Fix.** For fixed warps α and β are the exact minimum of `mean log(1 + exp(-y η)) + lambda / 2 ∫ β²`, by Newton's method. The warps are updated as before.
- 16 curves, 20 iterations:

| | 31 | 61 | 121 | 181 points |
|---|---|---|---|---|
| loss, `lambda = 0`, before | 0.408 | 0.505 | 0.589 | 0.621 |
| loss, `lambda = 0`, now | 0 | 0 | 0 | 0 |
| loss, `lambda = 0.1`, now | 0.2022 | 0.2001 | 0.1985 | 0.1976 |

  Probabilities now differ between grids by at most 7e-8 (`lambda = 0`) and 4e-3 (0.1). Domain lengths 1e-3, 4 and 86400 agree up to rounding.
- **References.** The optimality conditions hold to 1e-7 on the returned warps. Accelerated gradient descent in the test, on the same warps, gives the same β (1e-6) and value (1e-10). With 2 points and classes that overlap, the result is that of an
  ordinary logistic regression.
- **`converged`** (new field): β changed by less than `tol`. One iteration gives false; a converged fit is identical with a larger `max_iter`. If false, α and β still minimise the criterion for the returned warps.
- **Separable classes**, the normal case because the warps use the labels: a penalty of at least 1e-8 times the mean squared norm of the SRSFs, so β is finite.
- **`lambda`**: new value = old value * (m - 1) / L on an even grid. Derived from the two criteria; the old fit does not reach its minimum, so its results cannot be reproduced. A negative value is an error.
- Multinomial and conformal versions use this fit. Prediction is unchanged. No explanation function uses it.

## 2. Small curves

| `lambda = 0`, 30 curves times c | c = 1e-9 | 1e-6 | 1e-3 | 1e6 |
|---|---|---|---|---|
| `elastic_regression`, size of β before (right: 1) | 0.05 | 0.08 | 0.29 | 1 |
| now | 1 | 1 | 1 | 1 |
| `scalar_on_shape`, relative error of β before | 1.5 | 1.5 | 0.9 | 1e-10 |
| now | 5e-10 | 5e-10 | 5e-10 | 1e-10 |

- The limit of the singular values is now 1e-11 times the trace of Φ'Φ (was 1e-10 times the domain length).
- `scalar_on_shape` also had a fixed ridge of 1e-10 in the polynomials for level and shape score. If all values are below 0.1, they are now fitted in units of the largest value.

## 3. `elastic_pcr`

- The alignment divides the SRSFs by the root of their sum of squares over the points, while the penalty is an integral. So `lambda` is a stronger penalty with more points.
- 121 against 181 points, `lambda = 0.1`: the results differ by 0.197 (joint) and 0.201 (vertical); with `lambda * (m - 1)` constant by 0.037 and 0.043. Horizontal: 0.187 and 0.143; the rest was not traced further.

## 4. `lambda`

Swept with NaN and both infinities. Faults before: `Ok` with NaN (`fem_smooth`, `elastic_logistic`, `elastic_multinomial`, `conformal_elastic_logistic`, `fregre_basis_cv`, `elastic_nonconformity`), `Ok` for some values (`lpeer`, `sobolev_least_squares_score`,
`scalar_on_shape` with `dp_lambda`), an unrelated error (`fem_smooth_gcv`, `boost_fosr`, `gamlss_fosr`, `stability_selection`, `elastic_regression`, `conformal_elastic_regression`, `scalar_on_shape`, `peer`, `elastic_conformal_anomaly`), a panic
(`karcher_mean_closed`). Now all `InvalidParameter`. `boost_fofr` ignores its `lambda`.

Beyond penalties: the weights of the EWMA charts are documented to be in (0, 1] but accepted NaN; `spm_amewma_monitor` panicked. Same fix.

## 5. `detect_peaks`

- Peaks of prominence 1 and 0.25 had 0.4 and 0.1 for a range of 4e-16, and 0.004 and 0.001 for 4e-18. Curves that are constant up to rounding still use 1e-15.
- `min_distance`: a peak of 0.2 at 0.30 removes one of 1.0 at 0.45. In 338 of 999 random curves with five bumps and a distance of 0.2 the highest peak is missing. `min_prominence` is applied afterwards and does not help: again 338.

## Bits

5616 results (six kinds of curves, even and uneven grids, times 0.1, 100, 1e150, 1e-150, NaN, infinite, constant, zero), 376 differ:

- `elastic_logistic`: all with finite curves that are not constant or zero.
- `detect_peaks`: only curves times 1e-150.
- `elastic_regression` at the size of the original curves: 3 of 72 with `lambda = 0` for 10 and 15 basis functions; none with 6, and none with `lambda > 0`. In these three the system is nearly singular; fitted values change by 0.02 to 0.4.
  Times 0.1 and 100: 35 of 144, also only with `lambda = 0`. Times 1e150 and 1e-150: many.
- `scalar_on_shape`: 1 of 36 with 15 functions and `lambda = 0` at the original size, 4 of 36 times 100; else only curves with all values below 0.1.
- Everything else identical: boosting, `gamlss`, `peer`, `fregre_basis_cv`, Sobolev score, closed mean, `elastic_pcr`, conformal anomaly, EWMA, peak timing.

## Tests

`tests/elastic_penalties_and_units.rs` (14) and `tests/finite_penalties_and_small_ranges.rs` (7). On 98601781, without the assertions on the new field, all fail but two that guard what stays: the convention of the alignment penalty, and ripples of
rounding errors. No existing test was changed, none conflicts.

## Decisions for the maintainer

1. `detect_peaks` with `min_distance`: keep the higher of two close peaks, as `find_peaks_1d` does? Changes results.
2. Should the alignment penalty of all elastic functions be independent of the number of points? This would leave the fdasrvf convention.

## Not fixed

- Read: `elastic_regression` passes `lambda / 100` to the alignment, so this small part depends on the number of points.
- Read: `scalar_on_shape` divides β by at least 1e-15 when it normalises, so extremely large curves or a tiny response may get a wrong β.

## Gates

- fmt, clippy (`--all-targets --features linalg,parallel`), rustdoc with `-D warnings`, serde check, Rust 1.81 check: passed.
- Lib and integration tests: `linalg` 4909, default 4893 passed, none failed. Doc tests: default 579, `linalg` 580.
- pmat: exits with 1, as before, because of 36 findings; none in `fdars-core`.
