---
quick_id: 261228-9zc
issues: [175, 173, 132]
status: complete
commits: [032df903, ec2c426f, 8cc49636]
---

# Summary: bugs of #175, standard errors of fast_fmm, varimax rotation

Baseline 339c0543. New tests: `mean_test_small_samples` (4), `absolute_limits_and_labels` (10), `fast_fmm_standard_errors` (6), `varimax_rotation` (10). No existing test changed. One change is held back as a patch; the ALE patch was applied after the review.

## #175

| item | cause | state |
|---|---|---|
| `two_sample_mean_test` | the pooled variance contained the difference of the means; p from chi-square instead of F | **fixed, p-values change**; T² and p agree with `manova` (Hotelling-Lawley) and `t.test` in R |
| `calinski_harabasz`, small units | absolute limit on the sum of squares within the clusters | fixed, limit relative to the data |
| `silhouette_score`, label near `usize::MAX` | memory for all label numbers | fixed |
| `seasonal_strength_spectral` and its callers, small units | absolute limit 1e-15 on the power | fixed, limit relative to the data |
| `Shapelet::from_source` with NaN or infinity | no check | fixed, now an error |
| closed curves with a repeated end point | the repeated point is rotated into the curve | option `ClosedEndPoint::Detect`; as the default **held back** |
| `fpc_ale`, `fpc_ale_logistic`, `generic_ale` | values of the upper edges, positions of the midpoints | **fixed after the review, results change**; values now belong to the midpoints |

Two-sample test, simulation, level 5 %, before -> after:

| curves | components | rejections without a difference | shift 0.7 in one component | shift 0.5 of the level |
|---|---|---|---|---|
| 5 + 5 | 2 | 2.0 -> 4.8 % | 18.6 -> 32.0 % | 7.9 -> 14.9 % |
| 5 + 5 | 4 | 0 -> 5.1 % | 0 -> 18.5 % | 0 -> 77.3 % |
| 6 + 12 | 4 | 2.5 -> 5.1 % | 28.4 -> 42.7 % | 76.4 -> 83.0 % |
| 10 + 10 | 4 | 2.9 -> 5.5 % | 43.5 -> 55.3 % | 88.2 -> 91.4 % |
| 25 + 25 | 4 | 4.2 -> 5.0 % | 97.3 -> 97.8 % | 93.7 -> 94.1 % |
| 100 + 100 | 2 | 4.3 -> 4.4 % | 58.5 -> 58.7 % | 5.2 -> 5.2 % |

(The shift is smaller for 100 + 100.) No other test in `inference/` pools the variance in this way (read).

## Held back

`closed-detect-by-default.patch` changes a default and waits for a decision (GH #175). The ALE patch was applied after the review, with the doc test of `fpc_ale` changed to the midpoints.

- `ale-values-at-midpoints.patch`: a value becomes the mean of the effects at the two edges of its bin. Checked against the steps of `ALEPlot` 1.1 in R (on the bins of ALEPlot the steps give exactly its result). In that example the values were up to 1.72 wrong at the midpoints, on a range of 9. It breaks the doc test of `fpc_ale`, which computes the slope from the upper edges (-2.908 instead of -2.878, tolerance 1e-9). All other ALE tests pass.
- `closed-detect-by-default.patch`: `Detect` as the default. It breaks two tests that pin bits for curves with a repeated end point: `closed_curve_hoist_is_bit_identical_to_pre_change` and `touched_entry_points_bit_identical_to_pre_change`.

## #173

Reported standard error divided by the true standard deviation, 4 curves per subject:

| case | before | `robust` |
|---|---|---|
| independent errors, window 5 | 2.0 to 2.2 | 0.94 to 1.08 |
| independent errors, `fast_fmm_with_argvals`, width 0.2 | 3.0 to 3.2 | 0.97 to 1.12 |
| variance between subjects, intercept and covariate of the subject | 0.4 to 0.55 (25 to 43 % of p below 0.05) | 0.95 to 1.12 (2 to 8 %) |

So the standard errors were wrong in two ways, and the variance between subjects matters more than the smoothing. New field `FastFmmResult::robust`: jackknife over subjects, t distribution with G - 1 degrees of freedom. The existing fields keep their bits (38400 of 38400 results). `fast_fmm` takes 16 to 60 % longer.

## #132

`varimax_fpca(&FpcaResult, k)` gives `VarimaxResult` with the rotated `FpcaResult`, rotation matrix, variances, `project` and `project_with_argvals`. Checked against `varmx.pca.fd` (fda 6.3.0) for k = 2, 3, 5 and against a search over the angle for k = 2. With 3, 4 and 6 components 30 random starts found a larger criterion in 4 of 600 cases, by up to 2.6 %. The scores are correlated after the rotation, so the result must not be used for T².

## Bits

Same as the baseline: silhouette (three forms), `calinski_harabasz_from_distances`, all closed alignments and means. The others differ only as intended: `calinski_harabasz` for units of 1e-6 and 1e-150, seasonal strength and amplitude modulation for 1e-150 and some smooth curves at 1e-6, shapelets with NaN or infinity.

## Found, not fixed

- Measured: the rotation search for closed curves does not wrap around. A start one sample later with 80 points gives rotation 0 and distance 0.082 instead of 0.
- Measured: `silhouette_score` and `calinski_harabasz_from_distances` are 0 for units of 1e-11, `seasonal_strength_variance` and `seasonal_strength_wavelet` for 1e-9.
- Only read: the bin edges of ALE use an absolute limit of 1e-15; `scb_two_sample_*` uses only the first min(n_a, n_b) curves; `frechet/anova.rs` and `validation.rs` reserve memory for the largest label.

## Gates

On 8cc49636: fmt, clippy (all targets, `linalg,parallel`), rustdoc, `serde`, Rust 1.81: ok. Library and integration tests: 5035 passed with `linalg`, 5019 by default, 0 failed (84 binaries each). Doc tests: 679 by default, 680 with `linalg`, 5 ignored, 0 failed. pmat: 36 known findings, none in fdars-core.
