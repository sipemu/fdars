---
quick_id: 261228-czj
issues: [175, 131, 129]
status: complete
commits: [05b203c0, cecaae47, 7880c1b8]
---

# Summary: findings of #175, partially linear regression (#131), quantile regression (#129)

Baseline de7fe69b. New tests: `relative_limits` (6), `partially_linear_regression` (9), `functional_quantile_regression` (10). No existing test changed. Two changes are held back as patches in `~/.cache/fdars-175b`, because existing tests pin the old bits.

## #175

| item | finding | state |
|---|---|---|
| rotation search of closed curves | confirmed: rotation 0 instead of 79 with 80 points | **held back**: `closed-rotation-across-the-start.patch`; limit documented |
| `silhouette_score`, `calinski_harabasz_from_distances` | confirmed, limits 1e-10 and 1e-15 | fixed, relative |
| `seasonal_strength_variance`, `_wavelet` | confirmed; also constant curves around 3e9 had a strength of 1 (variance), 0.006 (wavelet) and 0.27 (spectral) | fixed, relative |
| ALE bin edges | confirmed: 5 instead of 8 bins for units of 1e-14, all effects 0 from 1e-15 | fixed, relative |
| `scb_two_sample_*` with min(n_a, n_b) curves | level right, but power is lost and the decision depends on the order | documented; `scb-two-sample-all-curves.patch` **held back** |
| memory for the largest label in `frechet/anova.rs`, `validation.rs` | not confirmed: neither reserves memory; labels are checked before. But `usize::MAX + 1` overflowed (panic in debug builds) | overflow fixed, now an error |

Closed curves, 400 random pairs with 20 to 129 points: 386 the same bits, 14 smaller distances, none larger. The patch breaks `closed_curve_hoist_is_bit_identical_to_pre_change`, `other_dp_paths_bit_identical_to_unpruned` and `touched_entry_points_bit_identical_to_pre_change`.

Two-sample bands, 400 simulations, level 95 %, now -> with the patch (`sqrt(s_a²/n_a + s_b²/n_b)`, multipliers for all curves; samples of the same size stay paired):

| n_a, n_b, sd_b | coverage | power | decision changes with the order |
|---|---|---|---|
| 20, 60, 1 | 91.5 -> 94.5 % | 76 -> 84 % | 30 -> 3 % |
| 20, 200, 1 | 91.5 -> 94.0 % | 76 -> 92 % | 30 -> 2 % |
| 10, 100, 1 | 85.0 -> 87.0 % | 76 -> 91 % | 32 -> 2 % |
| 20, 200, 3 | 91.2 -> 97.0 % | 22 -> 67 % | 34 -> 6 % |

The patch breaks `scb_test_bit_identical_to_legacy_and_band_agrees` and `scb_band_matches_mean_scb_of_paired_difference`.

Bits: 60 random data sets for each of 7 units. All results with units from 1e-6 to 1e9 are the same, also with NaN and infinity. Changes only for 1e-9 and 1e-150, from 0 to the value of the other units.

## #131

`fregre_plm`, `predict_fregre_plm`, `FregrePlmResult`. Coefficients, fitted values and predictions agree with `fregre.plm` (fda.usc 2.2.0) to 1e-10 for the same bandwidth and distance. With an infinite bandwidth coefficients and standard errors are those of `lm`. The leave-one-out errors agree with real refits. `fregre.plm` uses the first of several bandwidths for all of them, so it selects nothing.

Standard errors, 300 to 1000 simulations with 50, 100 and 200 curves: 1.0 to 1.2 times the true ones, up to 1.5 times if the effect of the curves is large; coverage 95 to 100 %. If covariate and response depend on the curves in the same curved way, β is biased (0.06 to 0.65 with 200 curves) and the coverage goes down to 0. Documented.

## #129

`fregre_quantile`, `predict_fregre_quantile`, `FregreQuantileResult`, `CrossingQuantiles`. Exchange algorithm in `check_loss.rs`. `fregre_l1` was not reused: its loss is up to 2e-5 (relative) above the minimum.

- 24000 small fits, most with ties, against all vertices: largest difference 1e-14, also for the choice among several minima.
- `quantreg::rq` 6.1: the same coefficients to 1e-10 for three levels; the same losses for 8 data sets with 500 to 3000 curves and 5 levels, with ties, nearly collinear covariates and Cauchy errors.
- 20000 curves, 10 components, 3 levels: 0.17 s.

## Open

- Apply the two patches? Both are recommended; the pinned tests must be recorded again.
- `calinski_harabasz_from_distances` is 0 if all distances within the clusters are 0, `calinski_harabasz` is infinite. Not changed.

## Gates

On 7880c1b8: fmt, clippy (all targets, `linalg,parallel`), rustdoc, `serde`, Rust 1.81 (`parallel,serde`), WASM check: ok. Library and integration tests: 5061 passed with `linalg`, 5045 by default, 0 failed (88 binaries each). Doc tests: 683 by default, 684 with `linalg`, 5 ignored, 0 failed. pmat: 36 known findings, none in fdars-core.
