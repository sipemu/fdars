---
quick_id: 261227-gj2
issues: [143, 173]
status: complete
commits: [fd5c36cc, 4611c5b6]
---

# Summary: GH #143 and the two bugs of `fosr_2d` in GH #173

Measured on d5efb441 and on the change. L is the length of the domain.

| Item | Real | Result |
|---|---|---|
| `elastic_regression` on [10, 14] | was real, solved by d8c7808a (GH #159) | test |
| short domains, `elastic_regression` and `scalar_on_shape` | yes, new finding | fixed |
| step of the multiresolution refinement | yes | fixed |
| `fdata::deriv` on uneven grids | yes | fixed inside the domain, 1D and 2D |
| the same in the SRSF | yes, but the fix makes means worse on a gap | **not changed, decision** |
| coarse start | yes | measured only |
| `fosr_2d`, axes | yes | fixed |
| `fosr_2d`, GCV | yes | fixed |

## `elastic_regression` on other domains

Fitted values on 121 and 181 points, root mean square difference (data of the test for #139):

| commit | [0, 1] | [10, 11] | [0, 4] | [10, 14] |
|---|---|---|---|---|
| aec3bafa, 4 basis functions | 0.041 | 0.041 | 0.18 | 0.18 |
| aec3bafa, 10 basis functions | 0.036 | 0.036 | 0.65 | 0.65 |
| d8c7808a and d5efb441 | < 0.001 | < 0.001 | < 0.001 | < 0.001 |

- The shift never mattered, only the length. Two causes together: the warps were centred without beta (removed in d8c7808a), and the same `lambda` smooths beta L^4 times less on a longer domain. On [0, 1] a small `lambda` was
  just as unstable (0.73 with 0.1/256, 1.3 with 0).
- With `lambda = 0` the fit is now the same in every unit of time (1e-9 to 1e9, difference below 1e-11). Before, beta was off by 95 to 100 % for L <= 1e-4: singular values below a fixed 1e-10 were dropped, but
  they are proportional to L.
- `scalar_on_shape` had the same limit and a fixed ridge for powers of the integrals of the curves. R² was -0.30 instead of 0.79 at L = 1e-3 and 0.64 at 0.01. Now equal to 1e-9.
- `lambda` keeps its unit; documented for `elastic_regression`.
- `elastic_logistic`: see "Not fixed".

## Multiresolution refinement

Both the difference step and the descent step have a unit. Distance of a pair, 0.2484 without refinement:

| L | 1e-6 | 1e-3 | 0.1 | 1 | 4 | 100 | 86400 |
|---|---|---|---|---|---|---|---|
| before | 0.2484 | 0.2484 | 0.2414 | 0.2095 | 0.2225 | 0.2483 | 0.2484 |
| now | 0.2095 | 0.2095 | 0.2095 | 0.2095 | 0.2095 | 0.2095 | 0.2095 |

With seconds since 1970 the rounding of the times (1e-12 of a day) changes single accept decisions, so the warp is not the same there (distance 0.8 % off in the test).

## `fdata::deriv`

Largest error of the slope inside the domain, 81 / 161 / 321 points, against the closed form:

| grid | before | now |
|---|---|---|
| even | 0.059 / 0.015 / 0.0037 | same bits |
| steps 7 to 3 | 0.69 / 0.35 / 0.17 | 0.050 / 0.012 / 0.0031 |
| gap of 4 points | 1.4 / 0.61 / 0.25 | 0.17 / 0.047 / 0.012 |
| jitter | 0.37 / 0.47 / 0.18 | 0.067 / 0.024 / 0.0054 |
| t = u² | 0.083 / 0.021 / 0.0053 | 0.086 / 0.022 / 0.0055 |

- Second derivative on the gap and jitter grids: the error did not decrease (41 and 48 with 321 points), now 2.6 and 0.53.
- The ends keep the one-sided difference on every grid, first order as before. A better formula only on uneven grids would make the ends depend on whether a grid counts as even.
- A repeated point keeps the old quotient. A NaN at a point now reaches the derivative there on uneven grids.
- Users: `fpca_der` (singular values 10.791 instead of 10.786 with 41 points, 10.831 is right) and `detect_peaks` (time error of a peak 0.0092 instead of 0.0084 on strongly jittered grids, 0.0089 on even ones, step 0.0167: no gain).

## SRSF: tried, taken back

With the new derivative the SRSF is 6 to 70 times closer to the closed form on gap, jitter and 7-to-3 grids, but the results built on it are not always better. Errors from `UNEVEN_REPORT=1` of
`tests/uneven_grid_alignment.rs`, 81 points, old to new difference:

| Result | gap | jitter |
|---|---|---|
| Distance of a pair | 0.21 to 0.018 | 0.039 to 0.018 |
| Mean of warped curves | 0.023 to 0.048 | 0.0065 to 0.0060 |
| Mean of identical curves | 0.011 to 0.023 | 0.0089 to 0.0044 |
| Vertical scores | 0.053 to 0.16 | 0.041 to 0.015 |
| Elastic tolerance band | 0.026 to 0.046 | 0.015 to 0.0093 |
| Beta of elastic regression (121 points) | 0.12 to 0.22 | 0.031 to 0.0044 |

- On t = u² and the shifted grid nothing changes much. With 31 points most results get worse on gap and jitter (mean 0.084 to 0.17 and 0.047 to 0.079).
- Cause: the slope between the neighbours is the mean slope over both steps. The trapezoidal rule of `srsf_inverse` then adds up to the curve, also across a gap. With the slope at the point, the error of the rule
  over the gap stays in the mean.
- Ten existing tests fail with it: five in `uneven_grid_alignment` (`identical_curves_have_the_curve_as_mean_and_identity_warps`, `mean_and_warps_...`, `elastic_fpca_...`, `elastic_regression_and_pcr_...`,
  `tolerance_bands_...`), all on the gap grid, and in the library `karcher_aligned_mean_is_pointwise_mean_and_tracks_level`, `classic_and_default_config_are_bit_identical_to_pre_change` and the three
  `*_bit_identical_to_unpruned`. The other integration tests were not run with it.
- So the SRSF keeps its difference (`fdata::slopes_between_neighbours`, documented), and all elastic results on uneven grids keep their bits.

## Coarse start (not changed)

| points | warps of identical curves off the identity | without coarse start | Karcher mean, 8 curves |
|---|---|---|---|
| 51 | 2.4e-3 | 0 | 18 ms, without 20 ms |
| 81 | 1.6e-3 | 0 | 49 ms, without 107 ms |
| 161 | 6.6e-4 | 0 | 166 ms, without 329 ms |

The means differ by 0.006 to 0.01 (curves of height 1.1).

## `fosr_2d`

- The data have s as the fastest index, the Kronecker products had t. Now `I_t ⊗ P_s` and `P_t ⊗ I_s`.
- GCV uses `p tr((I + P)^-1) / m` degrees of freedom instead of `p`, computed from the eigenvalues of the two 1D penalties; also for the reported `gcv`.
- Mean squared error of beta, 20 data sets with noise:

| | 12 x 12 | 14 x 9 |
|---|---|---|
| no smoothing | 0.0366 | 0.0341 |
| automatic, before | 0.0366 (always 0) | 0.0341 (always 0) |
| automatic, now | 0.0044 | 0.0039 |
| `lambda` = 10 for both, before | 0.092 | 0.50 |
| `lambda` = 10 for both, now | 0.092 | 0.051 |

- If GCV has no finite value, a `lambda` that was given is now reported and used instead of 0.
- `predict_fosr_2d` and the reshape methods use the right order. `SurfaceSmoother` (`fosr_2d_argvals_penalty`) too; no other function uses a Kronecker penalty of surfaces.

## Bits

3864 results on both versions (derivatives, SRSF, elastic models, `karcher_mean`, multiresolution, `detect_peaks`, `fosr_2d`; six grids; clean, constant, zero, NaN, infinite, times 1e150 and 1e-150). 3526 are
identical. The others are only: derivatives and peaks on the uneven grid; `fosr_2d` with a penalty; multiresolution and `scalar_on_shape` with L other than 1. This includes a grid on [0, 1] built by adding
steps, which ends at 1 only up to rounding. `fosr_2d` without penalty is identical everywhere.

## Tests

`tests/elastic_domains_and_derivatives.rs` (9) and `tests/fosr_2d_penalty.rs` (4). On d5efb441 six of the first and all of the second fail; the other three check what must stay as it is. Two tests of the first file were changed after that run (smaller grids, bound for seconds since 1970) and not run there again.
References: the same curves on [0, 1], closed forms, dense matrices built from the definition. No existing test was changed.

## Decisions for the maintainer

1. SRSF on uneven grids: keep the difference (recommended), or change it, with ten tests to adapt. It would pay off only together with a better `srsf_inverse` across gaps.
2. Coarse start: removing it doubles the time of a Karcher mean above 50 points and gives exact identity warps.
3. `elastic_logistic`: see below; a fix changes its results on [0, 1].

## Not fixed

- Measured: `elastic_logistic` depends on the number of points and on L, also with `lambda = 0`. Loss after 20 iterations with 31, 61, 121 points on [0, 1]: 0.38, 0.49, 0.56; accuracy 1, 0.75, 0.63. With L = 1e-3 it stays at 0.66, with L = 4
  it is 0.24. The descent uses the gradient at the points, which is proportional to the step. Read: its penalty is a sum over the points, not an integral. `elastic_multinomial` uses it.
- Measured: the fixed limit of 1e-10 in `elastic_regression` also matters for curves in small units: for curves times 1e-6 on [0, 1] with `lambda = 0`, beta has 3 % of its right size. A relative limit could change ordinary results.
- Measured: `elastic_pcr` with `lambda = 0.1` differs by 0.16 to 0.26 between 121 and 181 points on all domains. Not looked into.
- Measured: `detect_peaks` returns the point before the change of sign, not the nearest: error 0.0089 instead of 0.0041 with a step of 0.0167, also on even grids.
- Measured: `fosr_2d` accepts NaN as `lambda` and then selects by GCV.

## Gates

- fmt, clippy (`--all-targets --features linalg,parallel`), rustdoc with `-D warnings`, serde check, Rust 1.81 check: passed.
- Lib and integration tests: `linalg` 4877, default 4861 passed, none failed. Doc tests: default 579, `linalg` 580.
- pmat: exits with 1, as before, because of 36 findings; none in `fdars-core`, all in directories that the runbook ignores.
