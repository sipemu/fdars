# Changelog

All notable changes to fdars-core will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.52.0] - 2026-12-30

This release adds five models and fixes wrong results. **Many results change for valid input.** Check
these first when you upgrade; the entries under Fixed have the details:

- **`lambda` has another meaning or scale**: `elastic_logistic`, `elastic_multinomial` and
  `conformal_elastic_logistic` (convert it as described below, GH #174), and `smooth_monotone`, which now
  uses its penalty (GH #163). `fosr_2d` smooths along the right axes: if you swapped `lambda_s` and
  `lambda_t` to make up for this, swap them back (GH #173).
- **`peer` and `lpeer`** with a penalty selected by REML, and `lpeer` also with GCV: other penalties and
  coefficients (GH #163, #172).
- **`scalar_on_shape`** with the default `IndexMethod::Identity`: `beta` has the size of the effect
  instead of norm 1 (GH #172).
- **Standard errors and tests**: `beta_se` of `fregre_lm`, `functional_logistic` and `functional_glm`
  with several correlated coefficients (GH #176), `two_sample_mean_test`, and `scb_two_sample_test` and
  `scb_two_sample_band` for samples of different size (GH #175).
- **Peaks, landmarks and periods**: `detect_peaks` and the functions that use it, flat tops in
  `detect_landmarks`, `peak_persistence`, period detectors for series with a trend, and the flags of
  `ssa_seasonality` and `matrix_profile_seasonality` (GH #134, #144, #166, #171, #174).
- **Control charts and clusters**: build charts of `mf_spm_phase1` again if the grids are uneven or have
  different numbers of points. `predict_gmm` gives an error if the new grid does not cover the training
  range (GH #165).
- **Densities**: `lqd_transform`, `inverse_lqd`, Wasserstein distances and Fréchet methods (GH #146).
- **Closed curves** that repeat the first point at the end, and rotations across the start (GH #175).
- **Uneven grids**: derivatives by `deriv` (GH #143).
- **More input is an error** instead of a panic or a wrong number, above all NaN values, a `lambda` that
  is not finite, and grids with repeated points (GH #149, #150, #169, #172, #174).

New: `fregre_cox`, `fregre_quantile`, `fregre_plm`, `fclassif_naive_bayes` and `fclassif_svm`, varimax
rotation with `varimax_fpca`, robust standard errors for `fast_fmm`, and variants of several methods whose
results do not depend on the grid (GH #125, #129–#133, #173).

### Added
- **`fclassif_naive_bayes`: naive Bayes classification** (GH #133) on FPC scores and scalar covariates, with normal densities or kernel densities (`NaiveBayesDensity`). The posterior probabilities are computed in logarithms, so they are finite far away from the curves, too. Rules for classes with a single curve or without variance in a feature are documented and do not depend on units. The results agree
  with `naiveBayes` of the R package e1071 except where that replaces densities of 0 by 0.001.
- **`"naive_bayes"` for `conformal_classif` and `conformal_classif_with_argvals`** (GH #175): conformal prediction sets with naive Bayes with normal densities. In simulations with 40 to 400 curves the sets of the score LAC held the true class in 90 to 92 % of the cases for a coverage of 90 %, also if the densities are not normal. `"svm"` is an error that says why:
  a support vector machine has no class probabilities. The other classifiers keep their results.
- **`fclassif_svm`: support vector machine** (GH #133) on FPC scores and scalar covariates, with a linear or radial kernel (`SvmConfig`), one against one for more than two classes. Features are scaled to unit variance as in e1071, or not at all. The solver is part of the crate and exact to a documented tolerance: in 600 random data sets the predictions agree with `svm` of e1071 except for
  ties, which here go to the smallest label. There are no class probabilities; `SvmModel::decision_values` has the decision values.
- Both have the variants `_with_argvals`, `_fit` and `_fit_with_argvals`, work with the generic explanations, and are the methods `"naive_bayes"` and `"svm"` of `fclassif_cv`. New fields `naive_bayes` and `svm` of `ClassifCvConfig` have their options. New variants `NaiveBayes` and `Svm` of `ClassifMethod`; saved fits still load, and results of the other classifiers keep their bits.
- **`fregre_cox`, `predict_fregre_cox` and `predict_fregre_cox_survival`: functional Cox regression** (GH #130) for right-censored times given a curve and scalar covariates, on FPC scores. Events at the same time are treated as by Efron (default) or Breslow. `FregreCoxResult` has β(s) and the other coefficients with standard errors and covariance matrix, likelihood ratio, Wald and score test,
  the baseline cumulative hazard, linear predictors and the concordance index. The results agree with those of `coxph`, `survfit` and `concordance` of the R package survival for the same scores. With `ncomp = 0` the number of components has the largest cross-validated partial likelihood. If a coefficient is infinite because the events are separated, this is an error; `coxph`
  returns a large number with a warning. The standard errors of β(s) include the correlation of the coefficients. There is no penalised form.
- **`fregre_quantile` and `predict_fregre_quantile`: functional quantile regression** (GH #129): quantiles of a scalar response given a curve and scalar covariates, for one or several levels, with a coefficient function per level. The check loss is minimized exactly on the FPC scores, and the losses agree with those of `rq` in the R package quantreg. If there are several minima, the one with
  the smallest mean of the fitted quantiles is returned, whatever the order of the curves; without predictors this is the usual sample quantile. Quantiles of different levels can cross. `CrossingQuantiles::Rearrange` sorts the predicted ones, the default `CrossingQuantiles::Keep` returns them as they are.
- **`fregre_plm` and `predict_fregre_plm`: partially linear functional regression** `y = z'β + m(X) + error` (GH #131), with linear effects of scalar covariates and a kernel estimate of the effect of the curve (Aneiros-Pérez & Vieu 2006). The bandwidth is given or selected by leave-one-out cross-validation, in which the curve is left out from β, too. The result has β with
  standard errors, the effect of every curve, fitted values, residuals and leave-one-out predictions. Coefficients, fitted values and predictions agree with `fregre.plm` of the R package fda.usc for the same bandwidth and distance; the documentation lists the differences. The standard errors do not include the bias of the kernel: if covariate and response depend on
  the curves in the same curved way, they are too small.
- **`varimax_fpca`: varimax rotation of the first k functional principal components** (GH #132), in the new module `varimax`. The rotated components are large in some regions and close to 0 elsewhere, which makes them easier to interpret. `VarimaxResult` has the rotated components and scores as an `FpcaResult`, the rotation matrix, the variance per component, and `project` for new curves. The total
  variance and the reconstruction from all k components do not change. The integration weights of the FPCA are used, so the grid may be uneven. Order and signs are fixed: decreasing variance, positive where a component is largest. The rotation agrees with `varmx.pca.fd` of the R package fda; the documentation lists the differences. The scores of the rotated components are correlated, so
  the result must not be used for a T² statistic.
- **Standard errors of `fast_fmm` that include the smoothing and the variance between subjects** (GH #173): new field `robust` of `FastFmmResult` with a `FastFmmRobustInference`, for `fast_fmm` and `fast_fmm_with_argvals`. `t_stats` and `p_values` keep their values, but they are wrong in most cases. In simulations with 4 curves per subject and equal variances between and within
  subjects, the standard errors of the intercept and of covariates that are constant within a subject were half of the true ones, and about 35 % of the p-values were below 0.05 without an effect. If the errors of neighbouring points are independent, the smoothing makes the standard errors too large: by a factor of 2 with a window of 5 points, 3 with one of 11 points. The new ones come from a jackknife over subjects.
  They were 0.94 to 1.12 times the true ones, with 2 to 9 % of the p-values below 0.05.
- **Closed curves that repeat the first point at the end** (GH #175): new option `ClosedAlignConfig::end_point` with `ClosedEndPoint::Detect`, for `elastic_align_pair_closed_with_options`, `elastic_distance_closed_with_options` and `karcher_mean_closed_with_options`. The rotation of such a curve doubled the repeated point inside: the distance between a sine and the same
  sine with another start was 0.049 instead of 0 with 81 points. `Detect` is the default, see Fixed below. New fields `rotation_period` and `rotation_periods` of the results: the number of points that were rotated.
- **Conventions that differ from other packages: options and strict variants** (GH #128). No default result changes.
  - `silhouette_score_with` and `silhouette_score_from_distances_with` with the new `SingletonSilhouette`: `Zero` gives 0 to a curve that is alone in its cluster, as scikit-learn and R do. The other silhouette functions keep the value 1.
  - `conformal_prediction_band_strict`, `conformal_prediction_residuals_strict` and `jackknife_plus_regression_strict` return an error if the calibration set is too small for the coverage. The functions without `_strict` then use the largest score, and the guarantee does not hold: with 5 calibration curves and a coverage of 0.95, a band
    covers a new curve with probability 5/6. The other conformal functions already gave infinite intervals, sets with all classes, or an error. New function `conformal_rank`: the rank of the calibration score, or an error that says how many curves are needed.
  - `try_extremal_depth`, `try_extreme_rank_length_depth` and `try_total_variation_depth` return an error if `data_obj` is not the same as `data_ori`. The functions without `try_` still ignore the values of `data_obj` and give the depths of the curves of `data_ori`.
  - Documentation of these conventions, and that `r_squared_adj` returns the plain R² with `p + 1` or fewer observations, where `try_r_squared_adj` returns an error.
- **`peer`, `lpeer` and `fast_fmm` with penalty and smoother in units of t** (GH #173). Existing results keep their bits.
  - `PeerPenalty::Curvature`: the integral of the squared second derivative of β, for `peer` and `lpeer`. The default `PeerPenalty::Difference` uses the differences of neighbouring points, so the same `lambda` smooths less on a finer grid: in an example with `lambda = 1`, β(0.5) of `peer` was 0.54 with
    51 points and 0.70 with 201; for `lpeer`, β(0.1) was 0.27 and -0.70. With the new penalty the values are the same within 0.002 and 0.01, also on an uneven grid. Selection of `lambda` by GCV and REML then does not depend on the units of the curves and of t. On an even grid with step h, a `lambda` of `Difference` corresponds to about `lambda * h^3`.
  - New function `fast_fmm_with_argvals`: the width of the smoother is given in units of t. `fast_fmm` smooths over a number of points: with a window of 5 points a peak of height 1 was 0.42 high with 21 points and 0.998 with 401.
- **`gmm_on_grid`: the clusters of a fit for new curves on a coarser grid** (GH #172). `predict_gmm` compares basis coefficients, which depend on the grid if the basis cannot represent the curves. The new function computes the means and covariances of the clusters from the
  training curves at the points of the new grid; pass its result to `predict_gmm`. In simulations with full covariances and 6 to 21 points, 13 of 36000 new curves got another cluster than on the training grid, instead of 844; with diagonal ones 562 instead of 904. With 3 or 4 points it hardly helps: too little of the curves is seen, 27 % and 19 % still get another cluster,
  and `coefficients_determined` of the result is `false`. `predict_gmm` itself does not change.
- **`wcr`: equal weights for the wavelet coefficients** (GH #148): `WcrConfig::weighting` with the new `WcrWeighting::Equal`. The components of PCR and PLS weight neighbouring coefficients 4:2, because Simpson's rule was
  applied to their index, which is not a variable of integration. The default `WcrWeighting::Simpson` keeps this, so no result changes. In simulations with a known β the squared prediction error at the best number of components was
  lower with equal weights by a factor of 1.3 on average for PCR (1.0 to 3.3) and 1.2 for PLS (0.9 to 2.3). With one component either can be better, and with as many components as the curves have both are the same. Stored configurations
  without the field still load.
- **Variance components, FPC coefficients and roughness penalties that do not depend on the grid** (GH #125). Some results changed when the same curves were sampled at more points, or at uneven ones. There are now
  fields and functions without this fault, next to the old ones. All existing results keep their bits.
  - `fmm`, `dense_flmm`, `multi_famm`: new fields `sigma2_u_l2` and `sigma2_eps_l2`. The old `sigma2_u` and `sigma2_eps` are divided by `m - 1`: with 401 instead of 21 points they are 20 times
    smaller for the same curves. The new ones are the variances of the integrals of the curves with the components. If the errors are independent at each point, no such number is independent of
    the grid: `sigma2_eps_l2` then decreases with more points. The documentation says what to use instead.
  - `fosr_fpc`: new field `beta_scores_l2`, the coefficients without the division by `sqrt(m - 1)`.
  - New function `fosr_with_argvals`: `fosr` with the integral of the squared second derivative as penalty. In `fosr`, a given `lambda` smooths less on a finer grid, and on an uneven grid a large `lambda` gives
    straight lines in the index, not in t. On an even grid with step h, a `lambda` of `fosr` corresponds to about `lambda * h^4`. A negative `lambda` is selected by GCV. Very large values are
    also computed accurately.
  - New function `fosr_2d_argvals_penalty`: the same for surfaces. `fosr_2d` ignores the values of its grid.
  - New function `profile_phase1_argvals_penalty`: a profile chart with the penalty of `fosr_with_argvals`. The new field `ProfileChart::argvals_penalty` records it, and `profile_monitor` uses the same penalty.
    With the penalty of `profile_phase1`, T² of the same curves differed by up to 3 between grids (T² up to 7.4); with the new one by less than 0.01 for a `fosr_lambda` up to 0.01 and 101 or more points.

### Fixed
- **Results change: `ssa_seasonality` and `matrix_profile_seasonality` without a threshold no longer call noise seasonal** (GH #171), nor do `try_ssa_seasonality` and `try_matrix_profile_seasonality`. The default limit of 0.1 for the confidence is replaced by a significance test: after a parabola is removed, there must be a significant sinusoid or a significant repeated shape.
  - White noise: nearly every series was called seasonal with the default windows. Now it is 3 to 5 % with 30 to 2000 values and less with fewer, for all window lengths. A sine with the standard deviation of the noise is found in 60 % of the series with 24 values, 96 % with 40 and all with 100; narrow peaks of one point with the same standard deviation in 37 % with 40 and 98 % with 100.
  - `ssa_seasonality` now also finds seasons with a strong trend or a mean far from 0, which had a low confidence. The flags no longer depend on the level and the units of the values.
  - Strongly correlated noise and steps are still often called seasonal. For `ssa_seasonality` this is now more frequent for long series: random walks with 400 values 100 % instead of 22 %, steps 94 % instead of 5 %. Remove such trends first. Series with fewer than 8 values, and narrow peaks with fewer than three cycles, are not seasonal.
  - Only the flag changes: period and confidence keep their bits, and so does the flag with an explicit threshold. Pass `Some(0.1)` for the old rule.
- **Results change: `scalar_on_shape` with `IndexMethod::Identity`, the default** (GH #172). β had norm 1 and this link has no slope, so the fit was only useful if the response happened to have the size of the SRSFs: R² was -1e10 for responses around 1e-5. Now `beta` has the size of the effect, as in `elastic.regression` of fdasrvf, and the fit does not depend on the units of the response.
  In simulations the error for new curves fell from 1.18 to 0.70 standard deviations of the response, and from 1.98 to 0.70 for the same response times 1000.
  - `beta`, `beta_coefficients` and `shape_scores` have the units of the model now: `fitted_values` are `shape_scores` plus the effect of the level, as before, and `h_coefficients` stays `[1.0]`. Divide `beta` by its norm if you need a function with norm 1.
  - The size is the least-squares slope of the response on the scores of the aligned curves, and it is not negative.
  - The model still has no intercept. If the mean of the response is far from 0 compared with its variation, centre it or use `IndexMethod::Polynomial(1)`.
  - `Polynomial` and `NadarayaWatson` keep their bits. There is no option for the old fit.
- **Results change: `peer` and `lpeer` with `LambdaChoice::Reml` and `PeerPenalty::Difference` or `PeerPenalty::Decree`** (GH #172). REML gave all directions of β with a penalty the same variance, but the variance belongs to the inverse of the eigenvalue of the penalty. So β was much too rough, and more so on finer grids: in one example β(0.5) was 2.19 with 51 points and 2.54 with 201, now it is 0.53 with both, and the true value is 0.5.
  The `lambda` of `peer` and `lpeer` now agrees with `mgcv::gam(method = "REML")` with `paraPen`. In simulations with rough curves the mean squared error of β(t) for `peer` fell from 0.30 to 0.006 with little and from 4.8 to 0.27 with much noise; with GCV it is 0.02 and 1.9.
  - For `lpeer` with these penalties REML now also takes into account that β lies in the space of the principal components. The error fell from 0.61 to 0.22 in the noisy example, and from 0.42 to 0.06 if β is a straight line. For a rough β and little noise it is up to 3 % larger.
  - GCV, fixed penalties, `PeerPenalty::Ridge` and `PeerPenalty::Curvature` keep their bits. A `Decree` matrix whose eigenvalues are all 0 or 1 gives the same up to rounding with `peer`. There is no option for the old criterion; `LambdaChoice::Fixed` with the old `lambda` gives the old fit.
- **Results change: `smooth_monotone` for fits that did not converge** (GH #172), above all with a small `lambda` or none. The iterations could stay near a constant: a noisy step had a sum of squares of 0.69 instead of 0.023 after 1000 iterations. Now steps that must lower the penalised sum of squares start again from the straight line, for up to `max_iter` iterations, and the better fit is returned.
  In 6000 random fits with 200 iterations, 258 instead of 871 are more than 1 % of the variation off the best minimum found from several starts, and none is worse than before. The rest are other local minima, data without a trend, or fits that need more iterations. All fits with `converged = true` keep their bits. A fit that did not converge takes up to twice as long. There is no option for the old behaviour.
- **Results change: `fpca_tolerance_band` and `fpca_tolerance_band_with_argvals` with `BandType::Simultaneous` if all curves have the same value at a point** (GH #175), for example 0 at both ends, and `elastic_tolerance_band`, which uses them. Rounding errors at such points were divided by 1e-15, so the whole band was too wide:
  with curves that are 0 at both ends about 480 times in units of 1000, and up to 2.1 times in units of 1. These points no longer count for the critical value, and the band has no width there. All other bands keep their bits.
- **Results change: `fpca_tolerance_band` and `fpca_tolerance_band_with_argvals` for very small units** (GH #175), and `elastic_tolerance_band`, which uses them. Standard deviations of the scores below 1e-15 were raised to this value, and the simultaneous band divided by at least 1e-15. For curves in units of about 1e-13 or less the pointwise band was too wide, in units of 1e-15 by a factor of up to 76,
  and the simultaneous one by a factor of up to 8. The limits now follow such units. In 4000 random data sets in units of 1e-6 to 1e6 all bands keep their bits.
- **Results change: `scb_mean_degras`, `mean_scb`, `scb_two_sample_test`, `scb_two_sample_band` and the equivalence tests with `EquivalenceBootstrap::Multiplier` for very small units** (GH #175), and with them `elastic_local_difference_test` with `LocalTestMethod::Scb`. Standard deviations below 1e-15 were raised to this value. Curves in units of about 1e-14 or less got a band of nearly constant width, on average 5 to 9 % too wide,
  and that of `equivalence_test_one_sample` was up to `sqrt(n)` times too wide. The limit is now relative to the largest standard deviation if that is at most 1e-5, so the bands follow the units. 4000 random data sets in units of 1e-4 to 1e6 keep their bits, also with a point where all curves have the same value.
- **Conformal intervals and bands use the score of the documented rank** (GH #177), `ceil((n + 1) * coverage)` for n calibration curves. They were too wide, never too narrow.
  - **Results change: `explain::conformal_prediction_residuals` and `conformal_prediction_residuals_strict`.** The half width was a value between this score and the next larger one, now it is the score itself. All intervals become slightly narrower, except where the largest score is used: with 20 calibration curves and `alpha = 0.1` by 1 %, with 10 and 0.2 by 3 %. The coverage in
    3000 simulations went from 0.911 to 0.907 and from 0.833 to 0.819, where theory gives 19/21 = 0.905 and 9/11 = 0.818. Predictions and scores keep their bits.
  - **Results change: `conformal_prediction_band`, `try_conformal_prediction_band` and `conformal_prediction_band_strict` for some sizes.** Rounding made the rank one too large, for example 8 instead of 7 with 25 calibration curves and a coverage of 0.25, or with 35 and 0.8. This concerns 3.5 % of the combinations of up to 1000 curves and the levels 0.01, 0.02, ..., 0.99, none of them with 0.95 or 0.99.
  - **Results change: quantiles of bootstrap samples for a few levels**, by the same rounding: `equivalence_test` and `equivalence_test_one_sample` with `alpha` 0.09, 0.21 or 0.29 and 1000 replicates, and `fpca_tolerance_band`, `scb_mean_degras` and the `scb_*` tests with 100 or 200 replicates and a level of 0.55. The critical value was the next larger one. The usual levels (0.8, 0.9, 0.95, 0.99) keep their bits.
- **Results change: `detect_peaks` with `min_distance`** (GH #174), and with it `analyze_peak_timing` and `classify_seasonality`, which ask for 0.7 periods between peaks. Of two close peaks the earlier one stayed, also if the later one was higher, so the highest peak of a curve could be lost: in 14 % of 6000 random curves.
  Now the peaks are taken from the highest to the lowest, and each one that is left removes those closer than the distance; of equal ones the earlier stays. Without `min_distance` the results keep their bits. There is no option for the old rule: call `detect_peaks` without a distance and drop the peaks that are too close to the one before.
  In a simulation with two peaks per cycle, the second 10 % lower, and a small trend, the mean error of the timing went from 0.17 to 0.01 of a cycle. If both are equally high, a trend or noise decides which one is found.
- **Results change: limits in the alignment scores that did not follow the units of the curves** (GH #175), only for curves in small units or almost constant ones; 1500 random data sets in units of 0.01 to 1e6 keep their bits.
  - `alignment_quality`: `phase_fraction()` was 0 for a total variance below 1e-10, and `pointwise_variance_ratio` 1 for variances below 1e-15, for example for curves in units of 1e-9. They are now 0 and 1 only if the curves are equal up to rounding errors, or differ very little compared with other points.
  - `pairwise_correlation_score` gave 0 for pairs of curves in units of 1e-9. A pair now counts as 0 only if one of the curves is constant up to rounding errors.
  - `elastic_local_difference_test` with `LocalTestMethod::Scb` found no regions if the curves or the points of time were in units of 1e-12 or less. Below units of about 1e-15 its bands were also 30 to 50 % too wide, see the entry for `scb_mean_degras`.
- **Results change: `peak_persistence`** (GH #134). The height of a peak was measured over its two neighbouring points, so it became smaller on finer grids, and peaks were lost: two clear Gaussian peaks of width 0.1 counted as 2 with up to 301 points and as 0 with 501 or more. It is now the prominence, the height over the higher of the two lowest points around the peak.
  In simulations with two smooth peaks and 101, 201 or 401 points all means now have 2 peaks; before, 76 %, 24 % and none did. A count can only become larger, also for means with noise, where small peaks were and are counted: smooth such curves first. `peak_counts`, `persistence_pairs` and the optimal lambda can change.
- **Results change: `scb_two_sample_test` and `scb_two_sample_band` for samples of different size** (GH #175), and with them `elastic_local_difference_test` with `LocalTestMethod::Scb`. All curves are used, with the standard error `sqrt(s_a² / n_a + s_b² / n_b)`. Before, curve i was compared with curve i and the other curves of the larger sample were ignored, so the decision depended on their order.
  In simulations with 20 and 200 curves a difference was found in 83 % instead of 59 % of the cases, and the level did not change (7.8 % instead of 7.9 % for a nominal 5 %). Samples of the same size keep their bits. If the first curves are pairs, pass only these to compare them in pairs as before.
- **Results change: closed curves that repeat the first point at the end** (GH #175) are recognised by default, in `elastic_align_pair_closed`, `elastic_distance_closed` and `karcher_mean_closed` and their variants `_with_config` and `_with_options`. The default of `ClosedAlignConfig::end_point` is now `ClosedEndPoint::Detect`. The rotation of the other points is used if it gives a smaller distance,
  so the distance of two curves never becomes larger: of 200 random pairs with a repeated point 116 changed, by 7 % on average. The search takes twice as long for such curves. A Karcher mean can end at another local optimum: for 100 sets of 6 curves the squared distances of the aligned curves to their mean were 16 % smaller in total, but larger for 20 sets, by up to 47 %.
  Curves that do not repeat the point keep their bits. `ClosedEndPoint::Separate` with the functions `_with_options` gives the previous results.
- **Results change: `geodesic_distances` of `warp_statistics`** (GH #134). The field has the distances of the warps from their Karcher mean, but contained those from the identity. For the warps `t^1.5` and `t^2.5` it gave 0.20 and 0.44 instead of 0.13 for both. The distances from the identity are available as `warp_complexity`. All other fields keep their bits.
- **Results change: `amplitude_distance_at_warp_generic` and its `try_*` version on uneven points** (GH #134). The slopes used the mean step for all points. The distance of the line `3 t` to its own square root slope was 1.41 instead of 0 on the points 0, 0.1, 0.3, 0.7 and 1.5. On even points the results keep their bits.
- **Conformal ranks for levels like 0.18, 0.41 or 0.57** (GH #134). The rank of the calibration score `ceil((n + 1) (1 - alpha))` was one too large if the number is an integer and its computed value is slightly above it, and the lower rank of `jackknife_plus_regression` one too small. With 149 calibration curves and `alpha = 0.18` the 124th smallest score was used instead of the 123rd. The coverage was
  never too small. **Results change** only for such combinations; of the levels 0.01, 0.02, ..., 0.99 with up to 1000 curves these are 0.6 %, none of them with `alpha` 0.01, 0.05, 0.1 or 0.2. The intervals are slightly narrower there. This concerns the split, cross-conformal and jackknife+ functions of `conformal`,
  `elastic_conformal_anomaly`, `elastic_conformal_anomaly_full` and `spm_local_phase1`. `conformal_rank` already gave the right rank.
- **Results change: `beta_se` of `fregre_lm`, `functional_logistic` and `functional_glm`** (GH #176), also with `_with_argvals`, and `beta_se` of a `RegressionLayer` made from `fregre_lm`. The standard error of β(t) added the variances of the coefficients of the components, but left out their covariances. These are 0 only in `fregre_lm` without scalar covariates, where the values change by rounding errors at most.
  In 150 simulated data sets with a correlated covariate the old values were 0.71 to 3.0 times the right ones. Now they agree with `sqrt(diag(Phi V Phi'))`, where V is `vcov` of `lm` or `glm` in R for the same scores. Intervals and `significant_regions_from_se` that use them change, too. `std_errors` and all other fields keep their bits.
- **Results change: rotation of closed curves across the start** (GH #175), in `elastic_align_pair_closed`, `elastic_distance_closed` and `karcher_mean_closed` and their variants `_with_config` and `_with_options`, with 40 or more points. The search tried every `m / 20`-th rotation and then the neighbours of the best one, but not those on the other side of the start. If the second curve started one sample
  later, the rotation could be 0 instead of `m - 1`, and the distance 0.082 instead of 0 in an example with 80 points. The distance of two curves can only become smaller: of 400 random pairs 14 changed, all of them to a smaller distance. A Karcher mean can also change if the distance of one curve to the mean does. The iteration then can end at another local optimum: of 60 random sets of
  curves, the sum of the squared distances to the mean became smaller in 7 and larger in 5 (by 1.4 to 4.7 %), and 48 did not change.
- **Results change: limits that did not follow the units of the data** (GH #175). Other results keep their bits.
  - `silhouette_score` and its variants gave 0 for distances below 1e-10, or 1e-15 for a distance matrix, and `calinski_harabasz_from_distances` for mean squared distances below 1e-15 within the clusters. They are now 0 only if the distances are rounding errors.
  - `seasonal_strength_variance` and `seasonal_strength_wavelet` gave 0 for a variance below 1e-15, for example for curves in units of 1e-9. They and `seasonal_strength_spectral` are now 0 exactly for curves that are constant up to rounding errors. Constant curves with large values had a strength of up to 1.
  - `fpc_ale`, `fpc_ale_logistic` and `generic_ale` merged bins whose edges differ by less than 1e-15: with scores around 1e-14 there were fewer bins, below 1e-15 all effects were 0.
- **`validate_labels`, `frechet_anova` and `frechet_anova_space` with the label `usize::MAX`** (GH #175) give an error that names the label. The number of classes overflowed, which is a panic in debug builds.
- **`fpc_ale`, `fpc_ale_logistic` and `generic_ale`: the values belong to the midpoints of the bins** (GH #175). **Results change**: `ale_values[b]` was the effect up to the upper edge of bin `b`, but the result has `bin_midpoints` of the same length, and plotted there the curve was shifted by half a bin. It is now the mean of the effects at the two edges, as in the R package ALEPlot. The bins and the lengths of the vectors do not change. Code that plots the values at `bin_edges[1..]` must use `bin_midpoints`.
- **Results change: `two_sample_mean_test`** (GH #175). The variance of the scores contained the difference between the groups, and the p-value came from the χ² distribution. So the statistic could not exceed n - 1, and small samples hardly reached significance: with 2 + 2 curves and 2 components the p-value was at least 0.22. Now it is Hotelling's test with the covariance within
  the groups and the F distribution, the same as `manova` in R for the scores. The statistic T becomes (n - 2) T / (n - 1 - T). In simulations at the 5 % level with 5 + 5 curves and 4 components, 5.1 % instead of 0 % were rejected without a difference and 77 % instead of 0 % with one; with 10 + 10 curves 5.5 % instead of 2.9 %, and with 100 + 100 curves almost nothing changes.
  Components without variance no longer count for the degrees of freedom. **New error** if more than n - 2 components are used, because the test does not exist then; the p-value did not depend on the curves.
- **Results change: `calinski_harabasz` for small units** (GH #175). The index was infinite if the sum of squares within the clusters was below 1e-10, for example for curves in units of 1e-6. Now it is infinite only if the curves of a cluster are the same up to rounding errors. Other results keep their bits.
- **Results change: `seasonal_strength_spectral`, `seasonal_strength_windowed` with `StrengthMethod::Spectral`, `detect_amplitude_modulation` and `detect_amplitude_modulation_wavelet` for small units** (GH #175). The strength was 0 if the variance of the curve was below 1e-15, and score and trend of the modulation were 0 if the amplitude was below 1e-10. Constant curves
  still give 0, and other results keep their bits.
- **`silhouette_score` and its variants with very large labels** (GH #175). They reserved memory for all numbers up to the largest label and panicked for labels near `usize::MAX`. The scores do not depend on the numbers.
- **New error: `Shapelet::from_source` with NaN or infinite values in the window** (GH #175). The shapelet had only NaN values.
- **Results change: `ShapeQuotient::ReparameterizationTranslationScale`** in `shape_distance`, `shape_self_distance_matrix`, `shape_mean` and `orbit_representative` (GH #119). The scale was not removed completely: a curve was divided by the norm of its SRSF, which grows only with the root of the scale. So the distance between a curve and 3 times the curve was 0.44 in an example.
  Now the curve is divided by the square of the norm, its total variation, and this distance is 0. The field `scale` of `OrbitRepresentative` is that square. The other two quotients keep their bits.
- Documentation: runnable examples with known results for 83 more functions, mostly in `alignment`, `metric`, `depth`, `seasonal` and `explain` (GH #119). Closed curves for `elastic_align_pair_closed` must not repeat the first point at the end.
- **Results change: `detect_amplitude_modulation_wavelet` for very small units of time.** Score and trend were 0 if the wavelet amplitude, which is proportional to the root of the period, was below 1e-10, for example for a period of 1e-30. The limit now follows the period. Other results keep their bits.
- **New error: `shapelet_distance` with NaN or infinite values.** Windows with NaN were skipped, or the distance was NaN if the first window had one. The other shapelet functions already returned an error.
- **Results change: `calinski_harabasz` and `calinski_harabasz_from_distances`, also with `try_`, for labels with unused numbers** (GH #128). Every number up to the largest label counted as a cluster, so the index depended on the numbering: for 7 curves in 3 clusters it was 59.5 with the labels 0, 1 and 2, but 0 with 1, 3 and 6.
  Now it is 59.5 for both, as in scikit-learn. Labels without gaps keep their bits.
- **Results change: `scalar_on_shape` with responses that are very small compared with the curves** (GH #174), below about 1e-15 times the square root of the size of the curves. β was not normalised to 1 there: its norm was 2e-5 for responses of 1e-20, and 0 for responses of 1e-200 or 1e160. Now β and the fit are the same in all units, for
  the index methods `Polynomial` and `NadarayaWatson`. Their results for other data keep their bits. For `Identity` see the entry on GH #172.
- **`fosr` with a very large penalty** (GH #173). **Results change if `lambda` is more than 1e6 times an eigenvalue of `Z'Z`** (Z are the centred predictors). There, rounding errors grew with `lambda`: straight lines were off by 7e-5 for 1e12 and by 1 % for 1e15, and for 1e20 the fit failed with a wrong message. Now they are exact up to about 1e-13.
  Up to 1e9 the change is below 1e-7 relative. Smaller values of `lambda` keep their bits, and so did the selection by GCV, except for constant curves, whose coefficients are rounding errors.
- **New error: `fast_fmm` with too few or too many rows of covariates** (GH #173). Too few panicked, and additional ones were ignored.
- **Repeated grid points in control charts, covariate rows and spline orders** (GH #172). Results for valid input keep their bits.
  - **New errors: `spm_phase1` and `frcc_phase1` name a grid that is not strictly increasing.** They reported a failed SVD. With an even number of points, of which the last two were the same, there was no error, but the last point had no weight. This is an error now, too.
    `mf_spm_phase1` still accepts a point that occurs twice inside a grid; its error for other repeated points now names the point and the reason.
  - **Results change: `spe_contributions` with a repeated point** gives the parts of the SPE instead of NaN.
  - **New error: `gmm_cluster` with too few or too many rows of covariates.** Too few panicked, and additional ones were ignored.
  - **New error: `smooth_monotone` with `order` 1 or 2 and a positive `lambda`.** Such splines have no second derivative, so `lambda` had no effect. `lambda = 0` works as before.
- **Period detectors: linear trends and fewer than two cycles** (GH #171). Results for series without a trend and with two or more cycles keep their bits.
  - **Results change: `estimate_period_acf`, `estimate_period_acf_refined` and `sazed` for series with a linear trend.** The trend lowers the peaks of the autocorrelation and hides long periods. If the trend hides the period, the detectors now use the series without its line.
    In simulations with a trend (12 shapes, 2.2 to 80 cycles) the period is right in 89.1 % instead of 86.7 % for `estimate_period_acf`, 91.7 % instead of 89.6 % for the refined version and 85.0 % instead of 81.1 % for `sazed`.
    The other side: noise with a trend is now treated like noise without one. `sazed` reports a period for 24 % of such series with 20 points (15 % before), 21 % with 60 (18 %) and 6 % with 240 (0.3 %). `estimate_period_acf` finds a peak more often if a curved trend has no period; what a straight line leaves of it looks like one
    of about half the series.
  - **Results change: `autoperiod` with fewer than two cycles.** No candidate then has an autocorrelation at its period, all scores are 0, and the weakest candidate was returned. Now it is the one with the largest FFT power. In simulations with 1.5 to 2 cycles this raises the share of right periods from 12.0 % to 13.4 %.
- **STL as in R, and trends of differences** (GH #154). Default results of STL keep their bits.
  - **New: `StlConfig::variant` with `StlVariant::Cleveland`**, the published algorithm: cycle-subseries smoothed one period beyond both ends, moving averages of `period`, `period` and 3 points, full LOESS windows at the ends, and
    `l_window = nextodd(period)`. It gives the results of R's `stl` with `s.degree = 1` and jumps of 1 for `nottem` and `co2`, up to rounding (about 1e-11). With `robust`, R 4.6.2 takes a wrong median in some iterations, which is not copied. The default `StlVariant::Truncated` differs from them by up to 2.7 degrees for `nottem`
    (root mean square 0.29) and up to 0.8 ppm for `co2` (0.09), mostly in the first and last periods. The number of outer iterations counts the first pass: `outer = k` in R is `outer_iterations = Some(k + 1)`.
  - **Results change: `trend` of `detrend_diff` and `try_detrend_diff` with order 2.** It was the curve itself. Now it is the line through the two points before, so that `trend[j] + detrended[j - 2]` is the curve, as `trend[j] + detrended[j - 1]` is for order 1.
    The documentation gives this rule, and says that the last `order` values of `detrended` are 0. The differences are the same.
  - Documentation: with one group, `ssa` leaves all other components in `noise`, also the season; `classify_seasonality` takes the peak timing from the first curve only, so pass the mean curve for several curves.
- **Classifiers: classes missing from a fold, number of components, and input that is not valid** (GH #150). Results for ordinary data keep their bits.
  - **Results change: `fclassif_cv` never predicts a class without training curves in a fold**, for "lda", "qda" and "dd". Such a class had a mean of 0 (or a depth of 0) and could be predicted, so the error rate could be 0 for a class with a single curve.
    "lda" also divides the variance by the number of curves minus the number of classes that have curves. The folds are not stratified; this is documented now.
  - **Results change: equal depths in `fclassif_dd` and `fclassif_cv` with "dd".** A curve beside all classes has the same depth, 0, in each, and went to the last class. Now the class with the nearest mean curve wins, in units of the spread of the class.
    In simulations this lowers the error among such curves from 55 % to 28 %. Curves with a single deepest class keep their class.
  - **Results change: `best_ncomp` of `fclassif_cv`** for "lda", "qda" and "knn", if more components are requested than exist. It repeated the request, for example 50 for curves with 5 points. It is now the largest number that a fold used. The error rates are the same.
  - **Results change: `ncomp` of `fclassif_lda`, `fclassif_qda` and `fclassif_knn`** with covariates, if fewer components exist than requested. The covariates were counted as components. The predictions are the same.
  - **Results change: the confusion matrix of `cv_fdata` is empty if a label or a prediction is above 4095.** The accuracy is still there. The matrix has a row and a column for each class up to the largest one, so a single prediction of 1e6 needed 8 TB. `create_stratified_folds`
    needs no memory for unused labels any more, with the same folds.
  - **New errors:** NaN and infinite values in `discover_shapelets`, `shapelet_transform`, `shapelet_transform_fit` and `ShapeletTransformFit::transform` (windows with NaN were skipped, or the distance was NaN); negative distances in `knn_classify_from_distances`;
    NaN and infinite features in `gmm_em`, and such data, covariates and weights in `gmm_cluster` (all curves went to cluster 0, and the fit counted as converged);
    "kernel" in `fclassif_cv`, if a curve is infinitely far from all training curves (it went to the last class); an infinite variance in `generate_gaussian_process` (the sample was infinite and NaN).
- **Limits in units of time, and clearer errors** (GH #149). Results for ordinary time spans keep their bits.
  - **Results change for very small or very large units of time**, where absolute limits had an effect: `lomb_scargle` for time spans below 1e-10 (the period was that of a span of 1e-10); the amplitude trends of `detect_amplitude_modulation` and `detect_amplitude_modulation_wavelet`, which were 0 for time spans of about 1e-6 and below;
    `autoperiod` for spans below about 1e-8 (trend not removed); `estimate_period_acf` and `estimate_period_regression` for periods below 1e-15 (frequency 0); `estimate_period_fft` and `sazed` for periods above 1e15 (infinite or missing);
    `landmark_register` for landmarks closer than 1e-15; `gradient_nonuniform` and `gradient` on uneven grids with steps below 1e-154 or above 1e154 (NaN).
  - **Results change: `CovKernel::Matern` for points closer than 1e-15 with a length scale below 1e-7.** They counted as the same point. The distance is now compared with the length scale. `CovKernel::WhiteNoise` keeps the absolute limit of 1e-15,
    because the same grid point can round to 2e-16 on one grid and to 0 on another. This is documented now.
  - **Results change: warps in `phase_accepted` of `partial_conformal_predict` no longer decrease.** With steep warps, 17 of 269 went back, by up to 0.01. The corrected warps can be accepted where
    the old ones were not, so `phase_radius`, `phase_lower` and `phase_upper` can change too. In one of nine test cases the radius is 0.1985 instead of 0.2051.
  - **New error: `kernel_classify_from_distances` rejects negative distances** between two curves. `funfem_cluster` names `argvals` in its error for repeated points and decreasing grids; it was an error about the SVD before.
- **Grids with tiny steps, repeated points, and weights and distances that are not valid** (GH #149). Results for other input keep their bits.
  - **Results change: `gradient` and `try_gradient` on uneven grids with steps below 1e-12, and `iterative_shift_registration` there.** Such grids counted as even, because the limit was absolute: on [0, 1, 3, 4] times 1e-13 a line with the slope 2 had
    the slopes 1, 3, 3, 1. The limit is now relative as well. `sobolev_least_squares_score` rejects uneven grids of any scale, and the template check of the exponential-family registration notices a different range of any scale.
  - **New errors: `user_weights` that are negative, NaN or infinite** in `try_lp_self`, `try_lp_cross`, `try_deriv_self` and `try_deriv_cross`. The functions without `Result` give NaN. Distances were negative, NaN or infinite. For `p = f64::INFINITY` the weights are not
    used and not checked. **`fregre_np_from_distances` rejects negative distances** between two observations.
  - **New errors: grids that repeat a point so that it has no valid integration weights**, in `kmeans_fd`, `fuzzy_cmeans_fd`, their `predict`, `kcfc_cluster`, `try_silhouette_score`, `try_calinski_harabasz`, `try_l2_distance_matrix`, `try_hshift_self`, `try_hshift_cross`, `try_geometric_median`,
    `try_normalize_with_argvals` with `CurveLp`, and the `deriv` distances of order 0. The functions without `Result` give NaN. K-means and `kcfc_cluster` put all curves into one cluster, the geometric median was another curve, and distances were NaN, infinite or too large. Grids where the repeated
    point has a valid weight still work, for example a repeated last point of an even number of points. `kcfc_cluster` also rejects decreasing grids, which gave one cluster.
  - **New errors: any repeated point for `deriv` distances of order 2 and above**, which grew without limit on finer grids (41 instead of 8.4 with 801 points). Order 1 converges to the right value and stays.
  - **New error: a test curve with NaN in `elastic_conformal_anomaly`.** Its score was NaN; with 5 calibration curves it was not flagged, with 30 it was. `elastic_conformal_anomaly_full` was an error already. A NaN in a calibration curve has been an error since GH #169.
- **Steep densities did not come back from the log-quantile-density transform, and quantile functions ended before the grid** (GH #146).
  - **Results change: `inverse_lqd` if ψ changes by more than ln 2 between two quantiles.** Simpson's rule was used for values up to 1e20 at the ends of the quantile function. For a normal density with standard deviation 0.05
    and height 8 on [0, 1], the largest error after `lqd_transform` and `inverse_lqd` was about 7 with any number of points. It is now 0.67 with 201 points and quantiles, and 0.008 with 2001 and 20001. For an exponential density with rate 20
    (height 20) on 201 or more points it was 199 to 3555 and is now at most 0.7. Other results of `inverse_lqd` keep their bits.
  - **Results change: `lqd_transform`, and with it `lqd_fpca`.** ψ(1) is now minus the log density at the last point. For many densities it was the value a little before it, which differed by 0.01 for a normal density with
    standard deviation 0.15 on 41 points and by 0.8 for a density that is nearly 0 at the end. If the distribution function missed 1 by more than a tenth of a quantile step (coarse grids), it is now divided by its last value;
    several quantiles near the end had the value at the end before. All other values of ψ keep their bits.
  - **Results change: `wasserstein2_distance`, `wasserstein_barycenter`, `frechet_mean`, `frechet_variance`, `frechet_anova` and Fréchet regression of densities**, where a density is nearly 0 at the right end or the grid is coarse for it.
    The distribution function could reach 1 before the last point, by rounding or because Simpson's rule gives another total than the normalisation, and the last quantile was that point. It is now the end of the grid, and a total that misses 1 by more than a quantile step is corrected.
    For two groups of normal densities on 20 points the statistic of `frechet_anova` was 1173 and is now 14439; exact quantile functions give 16332. The barycenter of normal densities with standard deviation 0.05 on 2001 points had an error of 4.6, now 0.03.
    In 432 comparisons with exact quantile functions per function (8 shapes, 6 widths, 9 grids) the summed error fell by a factor of 6 for distances, 12 for barycenters and 9 to 12 for regression. Distances got worse by more than 5 % in 48 of them, by 0.018 at most, on grids that do not resolve the density or its jumps.
  - **Results change: extrapolation with Fréchet regression of densities beyond the grid.** Several quantiles at the end of the grid could give a density of up to 2000 there and nearly 0 elsewhere.
  - The distribution functions can no longer decrease for a peak narrower than the grid step.
  - Limit, now documented at `inverse_lqd`: ψ does not show the shape of the density between two quantiles. If a flat part of the support holds less probability than one quantile step, use more quantiles or a shorter grid.
    A normal density with standard deviation 0.05 plus 0.01 has an error of 3.7 with 201 quantiles (2.1 before) and 0.028 with 2001 (0.019 before).
- **`elastic_logistic` depended on the number of points and on the unit of time, and small curves lost their β** (GH #174).
  - **Results change: `elastic_logistic`, and with it `elastic_multinomial` and `conformal_elastic_logistic`.** The fit was far from the minimum of its criterion after 20 iterations, and further away with more points: in one data set the accuracy
    was 1.0, 0.75 and 0.63 with 31, 61 and 121 points, and β was far too small. For fixed warps, α and β are now the exact minimum. The same curves give the same fit in any unit of time, and nearly the same with any number of points.
  - **`lambda` of these functions has a new scale.** The penalty was a sum over the points and is now the integral `lambda / 2 * ∫ β(t)² dt`. For the penalty you had with `lambda` on an even grid of m points over a domain of length L, use
    `lambda * (m - 1) / L`. On [0, 1] with 101 points, 0.001 becomes 0.1. The penalty is on the size of β; the documentation called it a roughness penalty. A negative `lambda` is now an error.
  - If the classes can be separated, there is no finite β without a penalty. A very small one is therefore always used; with `lambda = 0` the probabilities end within about 1e-6 of 0 and 1.
  - New field `ElasticLogisticResult::converged`: false if the warps were still changing after `max_iter` iterations. `ncomp_beta` never had an effect, which is now documented.
  - **Results change: `elastic_regression` and `scalar_on_shape` for small or large curves with `lambda = 0`.** A fixed limit removed directions that belong to the fit: for curves times 1e-6, β had 3 to 8 % of its size. The limit is now relative to
    the curves. Ordinary results keep their bits. The exception is `lambda = 0` with nearly as many basis functions as the curves can determine, or more: β was not well determined there and can change a lot.
  - **Results change: `scalar_on_shape` if all values of the curves are below 0.1 in absolute value**, with any `lambda`. The polynomials for the level and the shape score used a fixed ridge, which was too large for small curves: the fit of
    curves times 0.001 had little to do with that of the original curves.
  - `elastic_pcr` with `lambda > 0` gives different results on different grids. This is the convention of fdasrvf, and is now documented: keep `lambda * (m - 1)` constant for the same effect on another grid.
- **A penalty weight that is not finite is an error, and prominences of very small data** (GH #174).
  - These functions now return `InvalidParameter` if `lambda` is NaN or infinite: `fem_smooth`, `fem_smooth_gcv` (its range), `boost_fosr`, `gamlss_fosr`, `stability_selection`, `karcher_mean_closed`, `elastic_regression`, `elastic_logistic`,
    `elastic_multinomial`, `scalar_on_shape` (also `dp_lambda`), `conformal_elastic_regression`, `conformal_elastic_logistic`, `sobolev_least_squares_score`, `elastic_nonconformity`, `elastic_conformal_anomaly`, `peer`, `lpeer` and `fregre_basis_cv`
    (its list). Before, some returned `Ok` with NaN, some an unrelated error, and `karcher_mean_closed` panicked.
  - The weights of `ewma_scores`, `spm_ewma_monitor`, `spm_mewma_monitor`, `spm_amewma_monitor` and `arl0_ewma_t2` must be in (0, 1], but NaN was accepted. It is now an error.
  - **Results change: `detect_peaks` if the range of the data is below 1e-15.** The prominences were too small, and `min_prominence` removed the peaks: 0.004 instead of 1 for a range of 4e-18. Curves that are constant up to rounding
    errors keep their results.
- **Flat-topped peaks, false inflections, the place of peaks, and warps from small ψ** (GH #144, GH #174). Landmarks found before keep their bits, except as described here.
  - **Results change: `detect_landmarks` and `detect_and_register` for peaks and valleys with a flat top.** A peak was missed if its highest value occurs at two or more neighbouring points, as in
    counts, rounded or cut-off data. It is now one peak, in the middle in time between the first and the last of these points. A flat part that rises further on one side, or that reaches
    the start or the end, is still no peak. If rounding errors split a flat top into several peaks of the same height, all were dropped by a `min_prominence`. It is now found as one peak.
  - **Results change: `detect_landmarks` with `Inflection` on straight parts.** The second derivative is only rounding error there and gave many false inflections (14 for a line with 101 points). It now counts as 0 if
    it is not larger than the rounding errors of the curve and the grid. A straight part between a convex and a concave one is one inflection in its middle. Inflections of smooth and noisy curves
    stay as they were. The exception is a curve so close to rounding errors that its second derivative cannot be computed: for a sine of height 1 the positions change slightly from a level of 1e6 with 10000 points or 1e8
    with 1000. At 1e10 with 1000 points about 7 % of the true inflections are lost, but also 80 % of the false ones.
  - **Results change: `detect_peaks`, and with it `analyze_peak_timing` and `classify_seasonality`.** In about half of the cases a peak was reported one point before its highest value. Its prominence was then 0, so **`min_prominence` removed
    about half of all peaks**. Now the highest point is reported, with its prominence. Flat tops follow the rules above; the start of a flat part that rises further or reaches the end was reported as a peak before.
  - **Results change: `estimate_period_acf`, `estimate_period_acf_refined` and `sazed` for some rounded data** with a period between two steps. The autocorrelation has two equal values there, and twice the period was
    returned: 15 instead of 7 (refined 7.50) for a period of 7.5. `sazed` had the right period in these cases and moves by up to about 2 %.
  - **Results change: `psi_to_gam`** if the integral of ψ² is below 1e-10. The warp ended below 1, at 0.01 for ψ = 1e-6. Values above about 1e154 gave NaN, also in `try_psi_to_gam`. The size of ψ no longer matters.
  - `fosr`, `fosr_2d` and `variable_selection` return `InvalidParameter` for a NaN or infinite `lambda`. `fosr_2d` and `variable_selection` took NaN and minus infinity as a request to select it,
    `variable_selection` accepted infinity and dropped all predictors, and `fosr` reported collinear predictors for NaN and infinity.
- **Elastic methods on short and long domains, and derivatives on uneven grids** (GH #143). Elastic results on domains of length 1, such as [0, 1], and derivatives on even grids are unchanged.
  - **Results change: `fdata::deriv` and `try_deriv` on uneven grids**, in 1D and 2D, and with them `fpca_der` and `detect_peaks`. The wider of two neighbouring steps had more weight, so the error
    only halved with twice as many points. Inside the domain it now falls to a quarter: with steps in the ratio 7 to 3 and 321 points the largest error of a slope is 0.003 instead of 0.17. The first and the last
    point still have a one-sided difference, as on even grids. On an uneven grid a NaN now also affects the derivative at the point itself.
  - `srsf_transform` and the elastic methods keep the old difference on uneven grids, because the elastic mean is rebuilt from it. The more accurate one gave worse means on grids with a gap.
  - **Results change: `elastic_align_pair_multires` if the domain does not have length 1.** The steps of the refinement did not follow the domain. On domains of length 100 or 0.001 the refinement did next to nothing,
    and at length 4 it did about half as much as on [0, 1]. The same curves now get the same warp in every unit of time.
  - **Results change: `elastic_regression` and `scalar_on_shape` on short domains.** A fixed limit removed directions that belong to the fit. For `elastic_regression` with `lambda = 0` the coefficients were off by about their
    own size on domains of length 1e-4 or less. `scalar_on_shape` was already wrong at length 0.01. For lengths of 0.5 or more its results change by less than 1e-6.
  - `elastic_regression` on [10, 14] is no longer unstable since the change for GH #159. There is now a test for it. The effect of its `lambda` still depends on the unit of time, which is now documented.
- **`fosr_2d` smooths along the right axes, and its automatic choice smooths** (GH #173). `lambda_s = lambda_t = 0` is unchanged.
  - **Results change: `fosr_2d` with a positive `lambda_s` or `lambda_t`.** With as many points along s as along t, `lambda_s` smoothed along t and `lambda_t` along s. With different numbers, points were smoothed together
    that are not neighbours. If you swapped the two values to make up for this, swap them back. The size of the values means the same as before.
  - **Results change: `fosr_2d` with a negative `lambda_s` or `lambda_t`.** GCV did not count that smoothing uses fewer degrees of freedom, so it always selected 0. It now selects a penalty.
  - **Results change: `Fosr2dResult::gcv` of `fosr_2d`** with a penalty uses the degrees of freedom of the smoothed fit.
- **`smooth_monotone` with a large penalty, and NaN values that caused a panic or a wrong number** (GH #169).
  - **Results change: `smooth_monotone` with a large `lambda`.** It failed as singular (from about 1e6 with 12 basis functions, at 1e9 with 6), or drifted away from the minimum in thousands of iterations. It now reaches the
    limit `a + b exp(ct)` for every large `lambda`. Fits that converged before keep their bits. The exception is data without a trend, where some fits were
    wrongly reported as converged.
  - **Results change: `smooth_monotone` that does not converge** returns the best parameters it visited, not the last ones. The last ones could be worse than the start by many orders of magnitude. For fits
    near a constant see the entry for GH #172.
  - NaN values made these functions panic. They now return `InvalidParameter`: `anchor_explanation`, `anchor_explanation_logistic`, `generic_anchor`, `fpc_ale`, `fpc_ale_logistic`, `generic_ale`, `conformal_prediction_residuals`,
    `conformal_generic_regression` (calibration curves only; a test curve with a NaN still gets a NaN interval), and `spe_limit_robust` and `t2_limit_robust` except with `Parametric`.
    `metric_lp_irreg` returns NaN for a curve with a NaN time. `jackknife_plus_regression` no longer panics if a model returns NaN for some curves; the interval gets wider or NaN.
  - **Results change: NaN or infinite values gave a plausible but wrong result** in these functions, and are now an `InvalidParameter` error: `itp_one_pop`, `itp_two_pop` and `itp_flm` (NaN got the smallest possible
    p-value), `wasserstein2_distance`, `wasserstein_barycenter` and the `frechet_*_reg` functions, and `elastic_conformal_anomaly` for calibration curves (every new curve was flagged).
- **`predict_gmm` for curves with NaN and for coarse grids, and SPE with repeated points** (GH #170).
  - **Results change: `predict_gmm` for a curve with a NaN or infinite value.** It got the label 0 and equal memberships. The label is now `usize::MAX` and the memberships are NaN, as in the elastic logistic
    classifier. The other curves are unchanged.
  - **Results change: `predict_gmm` on a grid with fewer points than needed for the basis.** Many curves moved to another cluster: with 12 B-splines and 4 points 69 of 200, now 0, with full covariances. The memberships now use
    only what the points determine. With 3 points many curves can still be wrong. New field `GmmFitResult::coefficients_determined`: if the training grid was too coarse itself, nothing changes.
  - **Results change: `spe_univariate`, `spe_multivariate`, `mf_spm_phase1` and `mf_spm_monitor` with a repeated grid point.** The SPE and its limit were NaN. The trapezoidal rule is now used for such a grid.
  - Documentation: in the SPE of several variables, a variable with a longer domain counts more. Rescale the grids to the same length if this is not wanted.
- **Period detectors: trends, the shortest period, periods between lags, and a false alarm probability for short series** (GH #166).
  - **Results change: `autoperiod` and `cfd_autoperiod` for series with a trend.** The trend raised the autocorrelation at short lags, so half the period often won if each cycle has two
    humps. Candidates are now checked without the linear trend. In simulated series with a trend the period is right in 87 % instead of 82 to 83 %. Confidence and scores change
    for all series with a trend; without one they stay the same. For two humps with a stronger second harmonic, half the period is still the most frequent result: `matrix_profile` finds
    the period in 87 % of these series, `autoperiod` in 31 %.
  - **Results change: `autoperiod` and `cfd_autoperiod` find periods of two steps** (1, -1, 1, ...). The highest frequency was never considered, and an unrelated or no period was returned. In noise a
    candidate of about two steps can be added to `candidates` and `periods`.
  - **Results change: `false_alarm_probability` of `lomb_scargle` for a narrow range of frequencies** (or a `nyquist_factor` below about 0.7). It was too large, because the range was
    counted like the whole one: of 100 values without a period 0.1 to 1 % fell below 5 %, now 3 to 4 %. Power and peak are unchanged.
  - New field `LombScargleResult::false_alarm_probability_baluev` (Baluev 2008), also right for few values, where `false_alarm_probability` is too large: for 15 values without a period
    `false_alarm_probability` is below 5 % in 0.1 % of the series, the new one in 2.5 to 4 %.
  - New function `estimate_period_acf_refined`: the period of `estimate_period_acf` is a whole number of steps, the new one lies in between. It is within 1 % of the period in 74 instead of 28 % of
    simulated series.
  - Documentation: how to tell whether there is a period at all. `autoperiod`, `estimate_period_acf`, `ssa` and `matrix_profile` return one for noise, too, so a reported period
    does not mean that there is one. The limits for shapes with two humps and for fewer than two cycles are described.
- **Selected penalties, stopping rules and limits no longer depend on the units; `smooth_monotone` uses its penalty** (GH #163).
  Rescaled data (1e-9 to 1e9) now give rescaled results. Except for the changes named here, results at ordinary scales have the same bits.
  - **Results change: `lpeer` with `LambdaChoice::Gcv` or `LambdaChoice::Reml`, for all data.** The penalty was selected for the plain sum of squares of `peer`, but the
    fit divides the sum of squares by the variances. So the penalty was too weak or too strong by the residual variance, and beta(t)
    depended on the units of the response. It is now selected for the criterion of the fit, without the differences between subjects. In simulations (90 curves,
    15 subjects) the integrated squared error of beta(t) with GCV fell from 0.19 to 0.40 to 0.11 with the difference penalty, and from 0.22 to 0.54
    to 0.18 with the ridge penalty. With REML it is 0.19 instead of 0.22 to 0.89 for the ridge penalty; for the difference penalty see
    the entry on GH #172. `lambda` in the result is the value used; it gives the same fit with
    `LambdaChoice::Fixed`. Fits with a fixed penalty are unchanged.
  - **Results change: `peer` with `LambdaChoice::Reml`, for all data.** The iterations stopped after 100 steps, before the maximum, and small or large curves
    or grids gave another fit or an error. The REML criterion is now maximised directly; the penalty agrees with mgcv. In one example it was 2 % off
    with the ridge penalty. For the difference penalty see the entry on GH #172.
  - **Results change: `smooth_monotone` with `lambda > 0`.** The penalty only slowed the iterations and was not part of what they solved, so fits
    that converged were unpenalised, and others depended on `max_iter`. The fit now minimises the penalised sum of squares, as
    `smooth.monotone` in the R package fda does (there `lambda` is divided by the number of points). Existing fits get smoother, and a `lambda` chosen by eye should be chosen
    again. `lambda = 0` is unchanged.
  - **Results change: `spm_monitor_partial` with `DomainCompletion::ConditionalExpectation`** (the default). The noise variance was the median SPE divided by the number of
    points; the SPE is an integral, so it is now divided by the length of the domain. Completed curves, scores and T² depended on the units
    of the grid. On `[0, 1]` the noise was underestimated by about the number of points. This matters for noisy curves.
  - R² of a constant response, whose mean is not always exact, could be any number (-1.28, 0.98, -8e32) and is now 0: `fregre_lm` and other scalar-on-function models,
    `elastic_regression`, `scalar_on_shape`, and each point of `fof_regression`. `sobol_indices` and `loo_cv_press` return
    the error for a constant response in these cases, and permutation importance has a baseline of 0. `flm_gof_test` no longer tests residuals that are rounding errors.
  - **Results change for curves with small values** (a variance below 0.01; the largest value at which each was off in tests): `funfem_cluster` and soft-DTW barycenters
    (1e-3), `outliers_threshold_lrt` (1e-6), `kcfc_cluster`, `muod`, `two_sample_mean_test` and `oneway_anova_vstat` (1e-9). `generic_sobol_indices` returned an error for
    predictions around 1e-9. `funfem_cluster` was also off for grids shorter than about 1e-6.
  - `generate_gaussian_process` adds a jitter relative to small variances. With an absolute jitter of 1e-10, **samples with a variance of 1e-6 or less** were
    off by up to 50 %, with 1e-12 they were mostly jitter. For large variances the Gaussian kernel gave an error; it now gets a larger jitter then.
- **`elastic_regression` does not depend on the units of the response; NaN stays visible in explanations and scores; rounding errors are not taken for data** (GH #168).
  - **Results change: `elastic_regression`.** The search for the warp of each curve stopped at a fitted value within 1e-6 of the response, in any units. This limit is now 1e-6 of the range of the
    response. Coefficients were off by 0.04 to 0.2 for responses in units of 1e-6, by about their own size for 1e-9, and by 3e-4 for 1e-3. For ordinary responses
    they change by about 1e-5. Coefficients and fitted values are now also right for responses around 1e160.
  - `conditional_permutation_importance` and `generic_conditional_permutation_importance` panicked for curves with a NaN. The importance is now NaN, as for
    `fpc_permutation_importance`.
  - `elastic_pcr_attribution` returned an importance of 0 for a response with NaN, infinite or overflowing values; it is now NaN.
  - `functional_explained_variance` counted a true curve with a NaN or infinite value as 0, and gave 1 if the squares of all values overflow; the score is now NaN.
  - `smooth_monotone` reported `converged = false` for most fits with a large `lambda`, although they had reached the minimum. The fits themselves are unchanged.
  - `two_sample_mean_test` with more components than the curves support divided rounding errors by a fixed limit: the statistic was off by 3e-6 for curves with values
    around 1e6, and by a factor of up to 10 around 1e9. A small variation around a high level had the same effect (0.1 at 1e9).
  - `sequential_transform_outliers` with `T2` after `T1` normalised the rounding errors of constant curves with values above about 1000 and could report the curves as outliers. It
    now returns the error for curves without a norm, as it did for smaller values. Curves with a norm below 1e-15 are normalised if all curves are that small.
- **GMM prediction, SPM charts of several variables and multivariate FPCA use the grids of the curves** (GH #165).
  - **Results change: `predict_gmm` for curves on another range than the training curves.** The basis was stretched to the range of the new grid, and curves changed cluster
    without a sign: in one example 114 of 200 for a grid from -0.21 to 1.23 instead of 0 to 1. The basis now stays on the training range. A longer grid is cut to it. **A grid that does not cover
    the training range is now an error**, also if only a little is missing; before, half of the range moved 133 of 200 curves to another cluster. Grids with the same range give the same bits as before.
    `GmmFitResult` has a new field `argvals_range`. It is `None` for fits of `gmm_em`, which do not know the grid; set it to get the same behaviour.
  - **Results change: `mf_spm_phase1` and `mf_spm_monitor` with unevenly spaced grids, or with different numbers of points per variable.** A dense part of a grid and a variable with
    more points got more weight in the components, so T² and SPE depended on where the curves were measured. In one example with 201 and 41 points T² was off by 1.13 on average (mean T² 2.26), now by
    0.03. Build such charts again. Evenly spaced grids with the same number of points give the same bits as before. Grids with NaN or infinite values or in the wrong order are now an error.
  - **New: `mfpca_with_argvals`**, multivariate FPCA with integrals over the domains instead of sums over the points, so that the components do not depend on the
    grids. `project`, `reconstruct` and `t2_contributions_mfpca` use the same integrals. The results of `mfpca` are unchanged; they still depend on the grids.
    `reconstruct` now reads the public field `eigenfunctions`, which matters only if you change it.
  - `profile_monitor` ignored `argvals`; a wrong number of points is now an error. The statistics are unchanged, as the chart holds the grid. As in the other monitors, the values are not compared.

## [0.51.0] - 2026-12-25

This release fixes wrong results. **Some results change for valid input.** Check these first when you
upgrade:

- **Period detection** (`autoperiod`, `cfd_autoperiod`, `estimate_period_acf`, `sazed`, `ssa`,
  `matrix_profile`, `detect_multiple_periods`, `lomb_scargle`): other periods, amplitudes or false alarm
  probabilities (GH #147, #153, #157).
- **Elastic regression, logistic and multinomial models, and `conformal_elastic_*`**: predictions and
  intervals change. Refit logistic and multinomial models that were saved by an older version (GH #159).
- **`scalar_on_shape`**: all results change (GH #151).
- **`gamlss_fosr`**: all fits change; choose `mstop` again (GH #160).
- **Data with very small or large values**: results that depended on the units are corrected
  (GH #152, #160).
- **Explanations**: those of models with scalar covariates, of curves other than the training curves, and
  the stability measures change (GH #124, #155, #156, #158).
- **Classifiers** give an error instead of an arbitrary class (GH #121).

New: predictions for curves measured at other points than the training curves, with
`predict_with_argvals`, `project_with_argvals` and `curves_on_fit_grid` (GH #126).

### Added
- **`FpcPredictor::requires_scalar_covariates`** (GH #121): whether the model has no prediction without
  its scalar covariates. The default is `false`; it is `true` for a classifier fitted with covariates.
  `ClassifFit` has a field `n_scalar_covariates`.
- **`PaceFpcaResult::uncovered_pairs`** (GH #122): the pairs of work grid points for which no curve has
  observations near both, so that the data do not determine the covariance (all Gaussian weights
  are 0, from about 38 bandwidths). `pace_fpca` and
  `face_trajectory` take it as 0 there, as before; the scores and bands are unchanged.
- **`ScalarOnShapeResult::h_response`** (GH #122): the responses that the kernel index method smooths.
  Predictions for new curves need them.
- **`StlResult::l_window`** (GH #123): the window of the LOESS step of the low-pass filter, or `None`.
- **`fpc_permutation_importance_with_covariates`, `fpc_permutation_importance_logistic_with_covariates` and
  `generic_permutation_importance_with_covariates`** (GH #124): permutation importance for models with
  scalar covariates. Only the scores are permuted; each curve keeps its covariates.
- **`generic_exact_shap_values`** (GH #124): exact Shapley values of the FPC scores for any model with up to 20
  components, without sampling. `ExactShapValues` has one base value per curve, so that
  `base_values[i]` plus the values of curve `i` is its prediction, also for nonlinear models and models
  with covariates.
- **`ScalarOnShapeResult::dp_lambda`** (GH #151): the alignment penalty of the fit, which predictions now use.
- **`ElasticRegressionResult::training_srsfs` and `ElasticLogisticResult::training_srsfs`** (GH #159): the SRSFs of
  the training curves, which predictions for new curves need. `None` in a logistic or multinomial result that an
  older version saved with `serde`.
- **`predict_elastic_pcr`, `try_predict_elastic_pcr`, `ElasticPcrResult::predict` and `ElasticPcrResult::try_predict`** (GH #161):
  predictions of elastic principal component regression for new curves. They need the grid of the fit.
- **`KarcherTemplate`** (GH #161): what the last Karcher iteration aligned the curves to, and the centring of the warps
  afterwards. New fields `ElasticPcrResult::template`, `ElasticPcrResult::lambda`, `JfpcaModel::template` and
  `ElasticPcaToleranceRegion::karcher_template` keep what the alignment of new curves needs.
- **`elastic_conformal_anomaly_full`** (GH #162): elastic conformal anomaly detection without a template that keeps the nominal
  rate of false alarms also for few calibration curves. The template of each test curve is the Karcher mean of
  the calibration curves and this curve (full conformal prediction). `elastic_conformal_anomaly` without a template flags
  normal curves too often: 11 to 12 % for 10 calibration curves and 10 to 12 % for 20 with `alpha = 0.1` in simulations, where 9.1 and
  9.5 % are exact, and 10 % for 50. Its results are unchanged, and the docs now say this. With a template from other
  curves the rate is right.
- **Curves on another grid than the fit** (GH #126): new module `fit_grid`. Functions for new curves only compare the
  number of points, so curves from another grid with as many points gave wrong results without a sign.
  - `predict_with_argvals` on `FregreLmResult`, `FregreRobustResult`, `FunctionalLogisticResult`, `FunctionalGlmResult`,
    `PlsRegressionResult`, `MultiFregreLmResult`, `FofResult` and `FofReResult`; `project_with_argvals` on `FpcaResult`,
    `PlsResult` and `FpcPredictor` (so also for `ClassifFit`); `JfpcaModel::transform_with_argvals`.
  - For everything else, the trait `FitGrid` (27 types) with `fit_argvals` and `curves_on_fit_grid`, `MfSpmChart::curves_on_fit_grids`,
    and the function `curves_on_fit_grid` for a grid of your own: move the curves to the grid of the fit, then call the
    function as usual.
  - On the grid of the fit the results have the same bits as before. Another grid that covers it is interpolated linearly;
    one that does not is an error, and so are NaN and grids that do not increase. A fit from a function
    without `argvals` holds the uniform grid on [0, 1] and accepts only new curves that also range from 0 to 1.
  - Interpolation averages noise: SPE limits of control charts are then too high (see the module documentation).
  - New field `argvals` on `FpcaResult`, `PlsResult`, `PeerResult`, `LocalPeerResult`, `FtsmResult`, `ElasticLogisticResult` (all
    `Option`, `None` in results saved by an older version), `KmeansResult`, `FuzzyCmeansResult`, `ElasticRegressionResult`,
    `ScalarOnShapeResult` and `ProfileChart`; `MfSpmChart::argvals_list`.
- **`estimate_period_fft_refined`** (GH #157): the period of `estimate_period_fft`, moved between two FFT frequencies if the data
  show it. It returns a `Result`. `estimate_period_fft` still returns the period of the FFT frequency.

### Fixed
- **Classifiers no longer fall back to an arbitrary class** (GH #121).
  - `fclassif_cv` predicted class 0 for a fold with a singular covariance ("lda", "qda") and counted
    other failed folds and unknown methods as error rate 1. It now returns `ComputationFailed` with the
    fold and the reason, and `InvalidParameter` for an unknown `method` or for `ncomp == 0` with
    "lda", "qda" and "knn". The same holds for `fclassif_cv_with_config`.
  - **Changed results:** `fclassif_lda_fit`, `fclassif_qda_fit`, `fclassif_knn_fit` and their
    `_with_argvals` versions ignored `scalar_covariates`. The covariates are now features, as in
    `fclassif_lda`, `fclassif_qda` and `fclassif_knn`, and predictions, the generic explanations and
    `conformal_classif` use them. For a classifier with covariates, `predict_from_scores` without
    them gives NaN and explanations without them give an error, as does
    `generic_permutation_importance`, which takes none (use
    `generic_permutation_importance_with_covariates`). `conformal_classif` needs covariates for both data
    sets or for neither. Results without covariates have the same bits.
  - `fclassif_kernel` and `kernel_classify_from_distances` chose the last class if all kernel weights
    underflowed, also while they selected a bandwidth. They now compare the weights relative to the
    largest one. A curve that is infinitely far from all others is an error, also in
    `knn_classify_from_distances`.
  - The classification metrics and `CvType::Classification` counted a label of -1 as class 0 and cut
    1.6 to 1. A label that is not 0, 1, 2, ... (predictions are rounded first) now gives NaN, or
    an error from the `try_*` versions. **Labels -1 and 1 have to be recoded to 0 and 1.**
  - `elastic_multinomial` and its predictions chose the first class if the probabilities of all classes
    rounded to 0, or of several to 1. They now compare the log-odds; a row of probabilities whose sum
    is below 1e-15 is normalised from the log-odds instead of being set to `1/k`.
  - `conformal_classif` compared the calibration labels with class indices, which was wrong for labels
    other than `0..G`, and for a class without a curve in the proper-training subset.
  - NaN was given some class. `fclassif_kernel`, `fclassif_dd`, the classifiers from distances,
    `conformal_classif`, `conformal_logistic`, `conformal_generic_classification`, the shapelet
    classifier, and permutation importance, anchors and counterfactuals of classifiers now return an
    error; `ClassifFit::predict_from_scores` gives NaN.
  - Covariates with the wrong number of rows (a panic in the kernel classifier) or with NaN are an
    error in all classifiers. `elastic_logistic` and `conformal_elastic_logistic` reject labels other
    than -1 and 1; `conformal_logistic` and binary `conformal_generic_classification` reject labels
    other than 0 and 1.
- **Smoothers return no made-up value where there are no data** (GH #122).
  - `nadaraya_watson`, `local_linear` and `local_polynomial` returned 0 at a point where the kernel
    weights summed to less than 1e-10. **With "epanechnikov" and "tricube", a point of `x_new` without
    an observation in its window is now a `ComputationFailed` error that names the point.** With
    the Gaussian kernel the weights only underflow, and the result is now their limit: the mean of the
    nearest observations for Nadaraya-Watson, the line or polynomial through the nearest ones for
    the others (an extrapolation outside the data).
  - **Changed results:** `local_linear` and `local_polynomial` compared determinants and pivots with an
    absolute 1e-10. On a small range of `x`, with few points in the window or from degree 2, terms were
    dropped without notice, down to a local constant fit. The limits are now relative, and results do
    not depend on the units of `x`. This also changes `concurrent_regression`, `scb_mean_degras`,
    `detrend_loess`, `auto_detrend`, `decompose_additive` and `decompose_multiplicative` on a small
    time range, and `detrend_loess` on uneven grids with few points in the window.
  - `cv_smoother` predicted 0 for an observation whose neighbours had no weight, so
    `optim_bandwidth` with `CvCriterion::Cv` could prefer a bandwidth far too small. Gaussian weights are
    now compared with the largest one. With a compact kernel the score is infinite, and
    `try_cv_smoother` returns an error with the observation.
  - `optim_bandwidth` returned the lower end of the range if the criterion was infinite at
    every bandwidth. `h_opt` is now NaN, and `try_optim_bandwidth` returns an error.
  - `knn_gcv` depended on the units of `x` if neighbours were closer than 1e-10.
  - `scalar_on_shape` with `IndexMethod::NadarayaWatson` used the responses as their own smooth (R² = 1)
    if the bandwidth was not finite and positive. This is now an error.
  - **Changed results:** `predict_scalar_on_shape` with this method returned the link values of the
    training curves for new data with as many curves as the training data, and the shape score
    itself otherwise. It now evaluates the kernel estimate at the new shape scores.
  - `fam` and `fregre_gsam` with `ncomp = 0` replaced a component by zeros if its smoother failed, e.g.
    for a single curve. This is now an error.
  - `face_covariance` and `mface_covariance` took the covariance as 0 where no curve has observations
    near both points, and smoothed these zeros into the rest of the surface. This is now a
    `ComputationFailed` error that names the first pair. `cov_irreg` gives the surface with NaN there.
- **Options of the decompositions that had no effect** (GH #123).
  - **Changed results:** `decompose_additive` and `decompose_multiplicative` ignored `trend_method` and always
    used LOESS. `"spline"` is now a least-squares cubic spline, `"linear"`, `"polynomial(d)"` and `"auto"`
    are the detrending functions of these names. **Any other name gives NaN parts, or an error from
    the `try_*` versions.** `"loess"` gives the same bits as before.
  - **Changed results:** STL ignored `l_window`. `Some(w)` now smooths the low-pass filter with LOESS over
    `w` points, as R's `stl`. `None` gives the same bits as before: there is no such step, although the
    docs named the period as the default.
  - The docs now say that the decompositions raise `bandwidth` to 0.3 and how to get a narrower trend,
    how STL differs from R's `stl`, that `robust` has no effect with one outer iteration, that the
    automatic grid of `lomb_scargle` stops at 10000 frequencies, that `ssa` detects groups only if
    none is given, and that `analyze_peak_timing` and `classify_seasonality` use the peaks of the first curve.
- **Explanations of models with scalar covariates** (GH #124). Results of models without covariates have the
  same bits unless stated.
  - `fpc_permutation_importance`, `fpc_permutation_importance_logistic` and `generic_permutation_importance`
    left the covariates out, the logistic one only after permuting. The R² was not that of the model,
    and the importances were wrong as well if the covariates are correlated with the scores (0.70 instead
    of 0.41 in one example). **For a model with covariates they now return an error; use the
    `*_with_covariates` versions.**
  - **Changed results:** `friedman_h_statistic` returned an H² between 0.1 and 1.1 instead of 0 for models with
    covariates. The partial dependences left them out, but were centred with a mean that included them.
  - **`scalar_covariates = None` is now an error for a model with covariates** in functions that compared
    fitted values with covariates to predictions, leverages or refits without them, or computed a metric
    without them: `conditional_permutation_importance`, `conditional_permutation_importance_logistic`,
    `generic_conditional_permutation_importance`, `influence_diagnostics`, `dfbetas_dffits`,
    `loo_cv_press`, `regression_depth`, `regression_depth_logistic`, `anchor_explanation`,
    `anchor_explanation_logistic` and `counterfactual_logistic`.
  - The logistic functions counted a NaN prediction as class 0. `fpc_permutation_importance_logistic`,
    `conditional_permutation_importance_logistic`, `anchor_explanation_logistic` and
    `counterfactual_logistic` now return an error for NaN or infinite values, the last one only if they
    are in the curve it explains.
  - **Changed results:** the baseline of the two logistic permutation importances was the accuracy for the
    training curves, even if other curves were given.
  - `generic_stability` panicked if `scalar_covariates` had fewer rows than `data` and ignored
    additional rows. Both are now an error.
  - The docs of `fpc_shap_values` said that `base_value` plus the values of a curve is its fitted value. With
    covariates this only holds on average. The docs of `generic_shap_values` said that the values
    converge to the exact ones, which was true only for linear models until GH #156 (below).
- **`lomb_scargle` searches the whole frequency range of long series** (GH #153). The automatic grid stopped
  after 10000 frequencies, so that a series of more than about 5000 values was not searched up to
  `nyquist_factor`: 12000 values with a period of 2.5 could give 50. Longer grids now use FFTs,
  which also makes them faster (12000 values: 0.02 s instead of 3 s). The false alarm
  probability of these series counts all frequencies. Grids of up to 10000 frequencies and given
  `frequencies` have the same bits. An automatic grid of more than 2^24 frequencies (8 million values, or
  a very large `oversampling`) is an error in `try_lomb_scargle` and gives a NaN peak, instead of being cut.
- **`detect_multiple_periods` removes each sinusoid at its own period** (GH #147). It used the nearest FFT
  frequency: of a sinusoid with 5.5 cycles more than half of the variance was left, and reported as further periods.
  - **Changed results:** `period`, `amplitude`, `phase` and `strength` of periods between two FFT frequencies,
    and what is found after them, usually fewer periods. The period of the FFT frequency is kept with the same bits
    unless the data clearly show another one.
  - An alternating series (period of two steps, even length) was reported with twice its amplitude, and again in
    every iteration. It is now one period with the right amplitude.
  - Rounding errors that are left after the last sinusoid are no longer reported if both thresholds are 0. A
    constant series then has no period.
- **Explanations of curves other than the training curves** (GH #155). Several functions in `explain` with a
  `data` argument used the fitted values, residuals or scores of the training curves instead. Results for the
  training curves have the same bits.
  - **Changed results:** `functional_pdp`, `conditional_permutation_importance`, `counterfactual_regression`,
    `counterfactual_logistic`, `anchor_explanation`, `anchor_explanation_logistic`, `friedman_h_statistic`,
    `friedman_h_statistic_logistic` and `sobol_indices` now use the given curves and covariates. The original prediction of a
    counterfactual was that of a training curve, and H² of a linear model was not 0. Some of them
    panicked with more curves than in training. `functional_pdp` now takes any number of curves.
  - **`influence_diagnostics`, `dfbetas_dffits` and `loo_cv_press` now return an error for data other than the
    training data**, also for the training curves in another order. They combined the leverages of the given curves with
    the residuals of the training curves, or panicked. Curves are compared by their scores, with a tolerance
    of 1e-6 of the largest score; covariates and, in `loo_cv_press`, `y` are compared as well.
  - `functional_pdp` and `counterfactual_regression` return an error if a model has covariates, `scalar_covariates`
    is `None` and the curves are not the training curves. For the training curves `None` stays valid.
- **Sampled SHAP values, VIF and generic saliency** (GH #156).
  - **Changed results:** `generic_shap_values` and `fpc_shap_values_logistic` did not converge to the Shapley values for
    nonlinear models. The regression did not require that the values add up to the prediction (they missed it by up to 0.41
    in one example), and its weights were wrong from 4 components. They are now exact if `n_samples >= 2^ncomp`, and
    otherwise means over random orders of the components, without bias. Without covariates, `base_value` plus the values
    of a curve is its prediction for any `n_samples`. Values of linear models change by rounding (about 1e-10) and are now
    right for few samples too. Both functions give the same values for the same seed. With covariates, a single
    `base_value` cannot fit all curves; the docs now say what it means.
  - **Changed results:** `fpc_vif`, `fpc_vif_logistic` and `generic_vif` did not centre the predictors, so the VIF depended on the
    means of the covariates: 561 instead of about 1 for two independent covariates with mean 10. They are now
    `1 / (1 - R²)` with an intercept, as in the R package car. This also changes the VIF of curves other than the training
    curves. For the training curves without covariates it has the same bits. A constant predictor is an error.
  - **Changed results:** `generic_saliency` and `generic_domain_selection` lost the signs of the effects. They now agree with
    `functional_saliency` and `domain_selection` for a linear model. The saliency of a curve is the sum of its
    SHAP values times the components, for all models. For domain selection each component has the sign of the association
    between its SHAP values and its scores.
  - **Changed results:** `beta_depth` of `regression_depth` and `regression_depth_logistic` compared coefficients of different
    components, since a refit has its own, which can change their sign and order. The coefficients of the refits are now
    those for the components of the fit. The depths of the scores are unchanged.
  - **`prediction_intervals` now returns an error if `train_data` and `train_scalar` are not those of the fit**, in the same order. Other
    curves gave wrong standard errors.
  - **`calibration_diagnostics` and `expected_calibration_error` now return an error if `y` is not the labels of the fit**, in
    the same order. They are compared by their log-likelihood.
  - A NaN or infinite label counted as a wrong prediction. The permutation importances of classifiers and logistic
    models (`fpc_permutation_importance_logistic`, `conditional_permutation_importance_logistic`,
    `generic_permutation_importance`, `generic_conditional_permutation_importance` and the `*_with_covariates` versions) now
    return an error.
- **`scalar_on_shape`: the fitted values are the predictions for the training curves** (GH #151). They differed by up to 1.4 with
  `y` from 5 to 16.
  - **Changed results:** the fit centred the warps without warping `beta` as well, and used warps for the `beta` of the
    iteration before. Its shape scores were therefore not the largest inner products with `beta`, which the model
    is about. The curves are now aligned to the current `beta`, without centring, before `h` and `g` are estimated. This
    changes all fields of the result. In a simulation with the identity link the error for new curves fell from 0.98
    to 0.09.
  - **Changed results:** predictions ignored `ScalarOnShapeConfig::dp_lambda`.
- **Results no longer depend on the units of the data through absolute limits** (GH #152).
  - Regression on FPC scores (`fregre_lm`, `fregre_huber`, `fregre_l1`, `fregre_lm_multi`, `functional_logistic`, the functional
    GLMs, cross-validation) and `fosr` rejected valid designs in small units as singular, such as 12 curves
    in units of 1e-6 with 5 components, and accepted singular ones in large units. All Cholesky factorizations now
    compare a pivot with its diagonal element (1e-12 of it). Components beyond the rank of the curves are singular in any units. A covariate
    whose mean is more than about 1e6 times its standard deviation, such as a time stamp in seconds, can now be rejected;
    centre it.
  - `concurrent_regression`, `fregre_basis_cv`, `fof_regression`, `boost_fofr`, `fmm`, `lpeer`, `frechet_global_reg`,
    `frechet_local_reg` and LIME gave wrong results for curves or covariates in small units, because a ridge or a pivot limit
    was too large for them. Ridges are now multiplied by the mean square of a predictor if it is below 0.01 (for local
    Fréchet regression: the squared bandwidth).
  - `helpers::gaussian_kernel` was 0 for bandwidths below 1e-15. It now depends on `d / h` only. The bandwidths
    that kernel regression and kernel classification try are no longer cut off at 1e-15 or 1e-10 either.
  - `ssvd` did not smooth for bandwidths up to 1e-10, whatever the grid. Now only a bandwidth of 0 means no smoothing.
  - The mixed models behind `fmm` and `lpeer` had lower limits for the variances that were wrong for curves in small units.
  - `history_index` dropped lags with a sum of squares below 1e-15.
  - `mean_irreg`, `cov_irreg`, `face_covariance` and `mface_covariance` lost digits at points about 21 to 38 bandwidths from the data, where the
    Gaussian weights are close to underflow. NaN still means that there are no data near: all weights are 0.
  - **Changed results** for data on usual scales: `functional_logistic` and the binomial GLM for perfectly separated classes,
    which have no finite solution, run on instead of stopping at a limit, and their standard errors are then very large instead of NaN.
    `lpeer` and mixed models with small covariates change by up to about 3e-9 (relative), since the ridge is smaller.
- **Elastic regression, logistic and multinomial models align new curves** (GH #159).
  - The predictions of `elastic_regression`, `elastic_logistic` and `elastic_multinomial` used unaligned curves with a
    `beta` that belongs to aligned ones. A new curve now gets the warp of the training curve with the closest SRSF, as in fdasrvf. The
    predictions for the training curves are the fitted values, unless identical curves have different responses.
    **All predictions of these models change.**
  - `conformal_elastic_regression` and `conformal_elastic_logistic` aligned the calibration and test curves to `beta`, which gives
    the largest possible prediction for every curve. They now use the predictions of the models. The coverage was right
    and still is (0.90 to 0.91 for a nominal 0.9 in a simulation), but the regression intervals were 3 to 13 times wider.
  - **A logistic or multinomial fit saved with `serde` by an older version has no predictions until it is fitted
    again:** the `try_*` functions return an error, the others NaN or the label `usize::MAX`.
  - `elastic_regression` centred the warps after each iteration without moving `beta` along, so the final warps did not belong to
    `beta`: the error on the training curves was about half of `sd(y)` although the alignment reaches the
    responses, and the iteration did not converge. **`beta`, warps, fitted values and `r_squared` of
    `elastic_regression` change.** The residuals are now close to 0 for most data, as in fdasrvf, because the
    alignment of the training curves uses their responses; judge the model by its error on new curves.
- **New curves get the elastic FPCA scores of the fit** (GH #161).
  - `conformal_elastic_pcr` computed other scores than `elastic_pcr`: it aligned without `lambda`, used the Karcher mean instead
    of the mean of the aligned SRSFs, left out the level of the curves, did not map the warps to shooting vectors, and
    had no phase part for the joint method. It now uses `try_predict_elastic_pcr`, whose predictions for the training curves are the
    fitted values up to rounding. **Its predictions and intervals change.** The coverage was right and still is (0.90 to 0.91 for a
    nominal 0.9 in a simulation). The median width of the intervals there, before and after: joint 2.7 and 0.9 with `lambda = 0`, 3.4 and 2.1 with
    `lambda = 1`; horizontal 3.0 and 3.0, 15.4 and 4.2; vertical 2.6 and 2.7, 3.4 and 2.1.
  - `elastic_pcr` gave coefficients of 1e15 and more to components whose scores are only rounding errors, which occur if the curves or
    warps vary in fewer directions than `ncomp`, for example with the horizontal method and a large `lambda`. The fitted values then
    depended on the order of the curves, and predictions could be larger than 1e30. Such a component now gets the coefficient 0.
    **Only these fits change**, and the results based on them; all others have the same bits.
  - `JfpcaModel::transform`, and `project` and `contains_curves` of the region from `elastic_pca_tolerance_region`, aligned new curves to the
    centred Karcher mean, so the training curves did not get their training scores (differences of 2 to 6 % in an example). They now align
    as the fit does. **Their results for new curves change slightly.** The fits have the same bits. Models and regions saved with
    `serde` by an older version, and regions from `elastic_pca_tolerance_region_from_karcher`, align to the mean as before.
- **Stability analysis for the same components, and labels that are not classes** (GH #158).
  - **Changed results:** `coefficient_std` and `importance_stability` of `explanation_stability`, `explanation_stability_logistic` and
    `generic_stability` compared coefficients of different components, since each bootstrap refit has its own, which can change
    their sign and order. The coefficients of the refits are now those for the components of all curves. `coefficient_std` agrees
    with the standard errors of the linear and the logistic model; it was 2 to 30 times too large in examples with components of similar variance. `beta_t_std`, `beta_t_cv` and `metric_std` do not
    depend on the components and have the same bits.
  - These functions panicked, or used coefficients of covariates, if `ncomp` was larger than the number of components of the fits (at most
    `n - 1` and the number of points). `coefficient_std` then has one value per component of the fits.
  - **Labels that are not classes of the model are now an error.** They counted as wrong predictions: with labels coded -1 and 1 every curve
    of class 0. This holds for `fpc_permutation_importance_logistic`, `conditional_permutation_importance_logistic`, `generic_permutation_importance`,
    `generic_conditional_permutation_importance` and the `*_with_covariates` versions. The classes are 0 and 1, or `0..g` for a
    model with `g` classes. A classifier fitted to other labels, such as 1 to `g`, numbers its classes in ascending order from 0.
  - `regression_depth_logistic` returned a `beta_depth` of 0 for such labels, because no refit succeeded. This is now an error, and the stability functions
    for binary models name the label instead of reporting too few refits, or using only the resamples without it.
  - `cv_conformal_classification` used the probability of the wrong class for labels that are not indices into the class
    probabilities, such as 1 to `g`. It now returns an error if no fold has a probability for the largest label.
- **Results no longer depend on the units of the curves, the response, the covariates or the grid through hidden constants** (GH #160). Penalties, priors
  and tuning constants that are arguments keep their units, which the docs now state; their defaults are unchanged.
  - **Changed results: `gamlss_fosr`.** The step length of the model of the mean was divided by the variance of the response. With a standard deviation of 3
    the mean explained 42 % of the variance after 40 iterations where `boost_fosr` explained 81 %, with 30 it was 0.6 %, and with 0.15 or less the
    fit diverged. The step now has the size `nu` in all units. **All fits change**, except for a response with standard deviation 1, where the
    difference is rounding. A value of `mstop` chosen for the old steps should be chosen again.
  - **Changed results: `fclassif_lda`, `fclassif_qda`, their `_fit` versions and `fclassif_cv` with "lda" or "qda".** The ridge of 1e-6 on the covariance is now
    relative to the variance of the scores, and of each covariate with a variance below 1. Class probabilities changed by up to 4e-4 in ordinary units (up to 0.012 with
    8 components for 36 curves), and 0 of 32400 classes for LDA and 2 of 32400 for QDA. For curves or covariates with values around 1e-3 or
    less, the ridge decided the classes.
    For collinear covariates with large values (1e6 and above) it depended on rounding whether there was an error; now there always is one.
  - **Changed results: `fregre_l1` and `fregre_huber`.** The iterations stop when the fit no longer changes, not the coefficients in whatever units they have, and
    the smallest residual of `fregre_l1` is relative to the standard deviation of the response. Fitted values changed by up to 2e-4 (L1) and
    7e-6 (Huber), relative to the largest.
  - **Changed results: `smooth_monotone`.** The ridge, the start and the stopping rule are relative to the ranges of the data and the grid. For data
    with a range around 1 or less, the iterations stalled far from the solution in some examples, with `converged = false`; they now converge.
    Fits that converged change by about 1e-11; those with a penalty that had not after 200 iterations, by up to 1e-4.
  - `boost_fosr` and `gamlss_fosr` returned an error for a predictor with values around 1e-6, whose penalty exceeds the data by far. They now give the
    limit of a large penalty, the least-squares line. Other fits of `boost_fosr` have the same bits.
  - `fem_smooth`, `fem_basis_eval` and `assemble_fem_matrices` rejected meshes smaller than about 1e-6, and B-spline bases were 0 on grids with knots closer than 1e-10.
  - `pace_fpca` and `optimal_design` with a `sigma2` so small that a covariance is singular add a ridge relative to it. They gave an error for large values and
    other results for small ones. **These fits change**, by about 5e-5 for `pace_fpca` and up to 0.2 (relative) for the D criterion, a determinant of rounding errors; all others have the same bits. The candidates of `optimal_design` are matched with a tolerance relative
    to a grid shorter than 1.
  - R² was 0 for a response with very small values (a sum of squares below 1e-15): `r_squared`, `metric_r_squared`, `fosr`, `boost_fosr`, `boost_fofr` and the F statistic of `fanova`.
    `functional_explained_variance` was wrong already for values around 1e-6. The limit is now relative; other values have the same bits.
- **Period detectors return the period instead of an FFT frequency, a short lag, a multiple or a part** (GH #157). **Results
  change.** The shares are for 7392 simulated series (6 shapes, 2.2 to 80 cycles, 50 to 400 points, with and without noise
  and trend) that were not used for tuning; right means within 5 % or half a point.
  - `autoperiod` and `cfd_autoperiod` refine the periods of their 5 strongest candidates between the FFT frequencies: 86 % right instead
    of 60 and 58 %. With 2.5 cycles they were 25 % off. The gradient ascent of `autoperiod` can now also go to shorter periods, and moves
    only if the autocorrelation is clearly higher there. Both take several milliseconds longer per series.
  - `estimate_period_acf` returns the first peak that is about as prominent as the largest one, not the first local
    maximum, which was often noise at lag 2 or 3: 89 % right instead of 46 %. It also finds a period of 2 points.
  - `sazed` uses both: 83 % right instead of 51 %. For noise with a trend it reports a period in 7 % of the series instead of 56 %.
  - `ssa` recognises oscillations with periods from about 20 points to two window lengths. They were
    put in the trend, and 2 or another short lag was reported: 65 % right instead of 32 %. `trend`, `seasonal` and `noise` change with
    this, and `detected_period` need not be a whole number. A trend component is no longer also part of `seasonal`.
  - `matrix_profile` reports a period inside the exclusion zone (1/8 of the length by default) instead of a multiple of it: 89 % right
    instead of 44 %. `detected_periods` then no longer holds the multiples, and `confidence` counts all of them. The profile
    itself does not change.
  - `detect_multiple_periods` finds one period of two steps in an alternating series of odd length also with noise. The amplitude was
    wrong, sometimes by orders of magnitude, and the rest was reported as further periods.
- **`lomb_scargle`: right false alarm probability for `nyquist_factor > 1`** (GH #157). **Results change** for uneven times and
  frequencies above the pseudo-Nyquist frequency: the count of independent frequencies stopped at the number of values, so that
  noise fell below 5 % in 18 % of the series for a factor of 5 and in 58 % for 20 (100 random times). Now it is 5 % or less.
  Results up to a factor of 1 and for evenly spaced times stay the same, bit for bit.

## [0.50.0] - 2026-12-24

This release fixes wrong results. **Some results change for valid input**, and some calls that returned
numbers for invalid input now return NaN or an error. Check these first when you upgrade:

- **PLS** (`fdata_to_pls`, `fregre_pls`, `fplsr`, `wcr` with `WcrMethod::Pls`): all results change (GH #145).
- **`horiz_fpns`**: components, scores and variances change (GH #141).
- **Elastic methods on unevenly spaced grids**: results change; even grids do not (GH #139).
- **FPCA-based models on other grids than an even one on `[0, 1]`**: use the new `*_with_argvals`
  functions. The old ones still assume that grid (GH #116).
- **(Nearly) rank-deficient data**: SVD-based results that were wrong are corrected (GH #120).
- **NaN or infinite values** no longer hang FPCA and the models built on it; they give an error (GH #115).
- **Invalid input** gives NaN of the usual shape (labels: `usize::MAX`) or an error. The new `try_*`
  functions return the reason (GH #117, #118, #127).
- **The `linalg` feature needs Rust 1.87**, not 1.84 as documented. Default features still need 1.81.

### Minimum Rust version

- The `linalg` feature needs Rust 1.87, not 1.84 as documented: `argmin` 0.11, a dependency of
  `anofox-regression`, does not build on older versions. Default features still build on 1.81. CI now
  checks both (#119).

### Added

- **`try_add_error_pointwise`, `try_add_error_curve` and `RollingReference::try_new`** (GH #127). They
  return `FdarError` for empty or non-finite data, a standard deviation that is not finite and >= 0, and
  a window without capacity or points. For valid input they return what the existing functions return.
- **`*_with_argvals` versions of the FPC-based models** (GH #116). `fregre_lm` and the functions
  below take no evaluation grid and assume a uniform grid on `[0, 1]`. On `[0, 10]` that made
  `beta_t` 10 times too large; on a non-uniform grid the principal components were wrong as well,
  and with them the fit whenever components were left out. The new functions take `argvals` after
  the response and use it in the FPCA, the choice of `ncomp`, cross-validation, standard errors and
  prediction. `argvals` must match the data and be finite and strictly increasing.
  - Scalar-on-function: `fregre_lm`, `fregre_cv`, `model_selection_ncomp`, `fregre_l1`,
    `fregre_huber`, `functional_logistic`, `functional_glm`, `bootstrap_ci_fregre_lm`,
    `bootstrap_ci_functional_logistic`.
  - Explainability and conformal prediction: `explanation_stability`,
    `explanation_stability_logistic`, `generic_stability`, `conformal_fregre_lm`,
    `conformal_logistic`, `conformal_classif`.
  - Mixed models and function-on-scalar: `fmm`, `fmm_test_fixed`, `dense_flmm`, `multi_famm`,
    `fosr_fpc`.
  - Classification: `fclassif_lda`, `fclassif_qda`, `fclassif_knn` and their `_fit` versions.
  - Tolerance bands: `fpca_tolerance_band`, `exponential_family_tolerance_band`.

  The functions without `argvals` give the same results as before, bit for bit, and now document
  the grid they assume.
- `FregreLmResult`, `FunctionalLogisticResult` and `ClassifFit` have a field `argvals`, the grid
  of the fit; `FpcPredictor` has a method `argvals()` that returns `None` by default (GH #116).
- **`try_*` versions of the predictions that do not return `Result`** (GH #117). They return
  `FdarError::InvalidDimension` if new curves are not on the grid length of the fit, or if scalar
  covariates are missing, extra, or have the wrong number of rows or columns, and otherwise the
  same values as the existing functions, bit for bit: `try_predict_fregre_lm`,
  `try_predict_curve_generic`, `try_predict_fregre_robust`, `try_predict_functional_logistic`,
  `try_predict_fregre_np`, `try_predict_fregre_np_from_distances`,
  `try_predict_elastic_regression`, `try_predict_elastic_logistic`,
  `try_predict_elastic_multinomial`, `try_predict_fosr`, `try_fmm_predict`,
  `try_project_scores_generic`. The result types with a `predict` method for these have
  `try_predict`, and `FpcaResult` has `try_project_generic`.
- `FpcPredictor` has methods `try_project`, `try_predict_from_scores` and `n_scalar_covariates`
  (default `None`: not known) (GH #117).
- **`try_*` versions of the functions that take data and do not return `Result`** (GH #118). They
  return `FdarError` for mismatched lengths, empty input, invalid parameters, data with NaN and,
  where a method needs even spacing, uneven grids. The error names the parameter. For valid input
  they return the same values as the existing functions, bit for bit. What the existing functions
  return for invalid input is under "Fixed".
  - Depth: `try_band`, `try_modified_band`, `try_modified_epigraph_index`, `try_fraiman_muniz`,
    `try_modal`, `try_modal_depth_generic`, `try_random_projection`,
    `try_random_projection_1d_seeded`, `try_random_tukey`, `try_random_tukey_1d_seeded`,
    `try_rpd_depth`, `try_rpd_depth_1d_seeded`, `try_functional_spatial`,
    `try_kernel_functional_spatial`.
  - Distances, each with `_self` and `_cross`: `try_basis_coef`, `try_deriv`, `try_dtw`,
    `try_fourier`, `try_hausdorff`, `try_hshift`, `try_kl`, `try_soft_dtw`, `try_soft_dtw_div`.
  - Clustering: `try_silhouette_score`, `try_calinski_harabasz` and their `_from_distances`
    versions.
  - Outliers: `try_outliers_threshold_lrt`, `try_outliers_threshold_lrt_with_dist`,
    `try_detect_outliers_lrt`.
  - Utility: `try_integrate_simpson`, `try_inner_product`, `try_inner_product_matrix`,
    `try_compute_adot`, `try_pcvm_statistic`, `try_rp_stat`, `try_knn_predict`, `try_knn_loocv`.
  - Seasonal: all functions of `seasonal` that take data, for example `try_estimate_period_fft`,
    `try_autoperiod`, `try_sazed`, `try_lomb_scargle`, `try_ssa`, `try_matrix_profile`,
    `try_detect_peaks`, `try_seasonal_strength_variance` and `try_classify_seasonality`.
  - Detrending: `try_auto_detrend`, `try_detrend_linear`, `_loess`, `_diff` and `_polynomial`,
    `try_decompose_additive` and `_multiplicative`, `try_stl_decompose`,
    `try_stl_decompose_with_config`, `try_stl_fdata`.
  - Basis: `try_bspline_basis`, `try_bspline_basis_from_knots`, `try_fourier_basis`,
    `try_fourier_basis_with_period`, `try_fourier_basis_eval`, `try_fdata_to_basis` and
    `try_basis_to_fdata` with their `_1d` and `_with_range` versions, `try_pspline_fit`,
    `try_pspline_fit_gcv`, `try_pspline_evaluate`, `try_select_basis_auto`,
    `try_select_fourier_nbasis_gcv`.
  - Smoothing: `try_smooth_basis_gcv`, `try_smooth_basis_aic`, `try_basis_nbasis_cv`,
    `try_bspline_penalty_matrix`, `try_penalty_value_generic`, `try_cv_smoother`,
    `try_gcv_smoother`, `try_aic_smoother`, `try_optim_bandwidth`, `try_knn_gcv`, `try_knn_lcv`.
  - Cross-validation: `try_cv_fdata`, `try_cv_fdata_with_metrics`, `try_create_stratified_folds` and
    one for each `metric_*` function.
  - Helpers and `fdata`: `try_l2_distance`, `try_linear_interp`, `try_trapz`,
    `try_cumulative_trapz`, `try_gradient`, `try_gradient_nonuniform`, `try_r_squared`,
    `try_r_squared_adj`, `try_bandwidth_candidates_from_dists`, `try_fdata_interpolate`,
    `try_deriv`, `try_geometric_median`, `try_normalize_with_argvals`.
  - Other: `IrregFdata::try_from_lists`, `try_mean_irreg`, `try_cov_irreg`, the simulation functions
    `try_sim_kl`, `try_sim_fundata` and `try_eigenfunctions` with its three variants,
    `try_from_reference` of the streaming reference states, `StreamingDepth::try_depth_one` and
    `try_depth_batch`, `RollingReference::try_push` and `try_mbd_one`, `try_equivalence_test`,
    `try_equivalence_test_one_sample`, `try_conformal_prediction_band`.
  - Elastic alignment of pairs: `try_elastic_align_pair_banded`, `try_elastic_distance`,
    `try_elastic_distance_banded`, `try_amplitude_distance`, `try_phase_distance_pair`,
    `try_elastic_decomposition`, `try_diagnose_pairwise`; for curves in R^d
    `try_elastic_align_pair_nd`, `try_elastic_distance_nd`, `try_srsf_transform_nd` and
    `try_srsf_inverse_nd`.
  - Elastic alignment of sets: `try_elastic_self_distance_matrix` and
    `try_elastic_cross_distance_matrix` with their `_banded` and `_with_band` versions,
    `try_amplitude_self_distance_matrix`, `try_phase_self_distance_matrix`, `try_karcher_mean` with
    `_banded` and `_with_band`, `try_align_to_target`, `try_alignment_quality`,
    `try_pairwise_consistency`, `try_tsrvf_transform` and `try_tsrvf_from_alignment` with their
    `_with_method` versions, `try_tsrvf_inverse`.
  - SRSFs and warps: `try_srsf_transform`, `try_srsf_inverse`, `try_reparameterize_curve`,
    `try_compose_warps`, `try_warp_inverse_error`, `try_warp_complexity`, `try_warp_smoothness`,
    `try_normalize_warp`, `try_invert_gamma`, `try_phase_distance`, `try_gam_to_psi`,
    `try_gam_to_psi_smooth`, `try_psi_to_gam`, `try_inner_product_l2`, `try_l2_norm_l2`,
    `try_exp_map_sphere`, `try_inv_exp_map_sphere`, `WarpOptimConfig::try_rbfgs_lambda_factor`,
    and `try_registered_data` of `ExpFamRegistration` and `RegisterFpcaResult`.
  - DTW and kernels: `try_dtw_distance`, `try_soft_dtw_distance`, `try_soft_dtw_divergence`,
    `try_soft_dtw_barycenter`, `try_soft_dtw_barycenter_with_config`, `try_gak`, `try_sigma_gak`,
    `try_hausdorff_3d`.
  - Differentiable: `try_amplitude_distance_at_warp_generic`, `try_soft_dtw_distance_generic`,
    `try_directional_derivative`.
  - `try_detect_landmarks`, `try_l2_distance_matrix`, `try_z_normalize_into` and, with `linalg`,
    `try_ridge_regression_fit`.
- `rpd_depth_1d_seeded` is re-exported from the crate root (GH #118).

### Fixed

- **More functions check their input** (GH #127). Results for valid input do not change, bit for bit.
  The calls below returned a plausible value, NaN with `Ok`, or panicked.
  - `depth_based_median` and `trim_mean` give an error for data with NaN. Every depth was then NaN, so the
    median was the last curve and the curves to trim were arbitrary. `trim_mean` also gives an error for
    curves without points, where it panicked. Infinite values are still valid: only ranks count.
  - `lp_self`, `lp_cross` and `norm_lp` give NaN for a grid that is not finite and increasing, and their
    `try_*` versions an error; for surfaces it names the grid. On a decreasing grid distances with `p = 1`
    were negative, and the `try_*` versions returned `Ok` with NaN. For `p = f64::INFINITY` the
    values of the grid do not matter, and only its length is checked.
  - These functions and `functional_spatial` and `kernel_functional_spatial` also reject a grid that repeats
    a point so that Simpson's rule has no finite weights. `kernel_functional_spatial` gave every curve
    depth 0 there.
  - `gradient` and `gradient_nonuniform` give NaN at a repeated point; they gave 0, or values such as 1e15
    or infinity at the ends. Steps below 1e-15 are no longer taken for repeated points in
    `gradient_nonuniform`. `Lfd::apply` and `principal_differential_analysis`, which take derivatives with
    `gradient`, give an error if `argvals` is not finite and strictly increasing, as documented.
  - `add_error_pointwise` and `add_error_curve` give NaN if `sd` is not finite and >= 0. NaN and infinity
    panicked, and a negative `sd` was used without its sign.
  - `RollingReference::new` no longer panics for capacity 0: such a window stays empty and its depths are
    NaN. Nor does it for a very large capacity; memory is now allocated as the window grows.
  - Scalar-on-function models give an error that names the parameter if the curves, `y` or the scalar
    covariates have NaN or infinite values: `fregre_l1`, `fregre_huber` (also for a NaN `k`),
    `functional_logistic`, `functional_glm`, `fregre_pls`, `fregre_lm_multi`, `fregre_np_mixed`,
    `fregre_np_from_distances`, `fregre_np_cv`, `fregre_basis_cv`, `fam`, `fregre_gsam`, `fregre_gkam`,
    `variable_selection`, `history_index` and `model_selection_ncomp`. Most returned `Ok` with NaN, the
    gamma family all zeros, and `fregre_gkam` R² = 1.
  - Those that take a grid also give an error if it is not finite and increasing. `fregre_np_mixed`,
    `fregre_np_cv`, `fregre_gkam`, `history_index`, `fregre_basis_cv` and `fregre_lm_multi_cv` returned a
    result.
  - `functional_logistic`, the nonparametric fits and `variable_selection` give an error for covariates
    with the wrong number of rows, and `fregre_lm_multi_cv` for a short `y`; they panicked.
    `fregre_np_from_distances` gives an error for a NaN distance; infinite distances are still valid.
    `fregre_np_mixed` and `fregre_np_from_distances` reject a NaN bandwidth.
  - `fregre_lm_multi_cv` needs at least 3 curves, as `fregre_lm_multi` does. `model_selection_ncomp` now
    gives `InvalidDimension` or `InvalidParameter` for bad input instead of `ComputationFailed`.
  - `conformal_elastic_pcr`, `conformal_elastic_regression` and `conformal_elastic_logistic` check all
    curves and responses. A test curve with NaN had an ordinary interval, because the alignment skips NaN,
    and one in the calibration part changed all intervals.
  - `elastic_regression` and `scalar_on_shape` name a grid that does not increase; they suggested a larger
    `lambda`. The elastic predictions give NaN, `usize::MAX` for labels, or an error for such a grid.
    `predict_elastic_multinomial` gives a curve with NaN the label `usize::MAX` instead of the first class.
  - `pca_self` and `pca_cross` give `InvalidParameter` for NaN and infinite values and name the data set.
    `pca_cross` returned `Ok` with NaN distances for `data2`.
- **PLS results were wrong: `fdata_to_pls`, `fregre_pls`, `fplsr` and `wcr` with `WcrMethod::Pls`**
  (GH #145). **All PLS weights, scores, loadings, coefficients and `beta_t` change**, on even grids too.
  There were three errors:
  - *From the second component on, all results.* The loadings contained the integration weights, so only
    about `1/m` of a component was removed before the next one was computed. The scores were not
    orthogonal (cosines up to 0.8 in a test with 41 points), and with more components the fit
    often failed with "matrix is singular". Scores are now orthogonal, and with as many components as the
    rank of the curves the fit is least squares.
  - *From the first component on, weights and scores.* The weight functions contained the integration weights
    twice. On uneven grids dense regions counted too little, and this did not improve with more points
    (R² with one component 0.854 instead of 0.900 for `t = 0.3u + 0.7u²`, for 41 and 201 points). On even
    grids the first score and fit change little for smooth curves, but the weight functions, and with them
    `beta_t`, jumped between neighbouring points by the factor 2 of Simpson's rule. The weight function is
    now the function with `∫ w² = 1` whose score has the largest covariance with y: standard PLS on
    the curves times the root of the integration weights. It agrees with scikit-learn on such data.
  - *`beta_t` of `fregre_pls`, from the second component on.* It was computed from the weight functions, which
    belong to curves with earlier components removed. Now `intercept + ∫ beta_t (x - mean) + z'gamma` is
    equal to the fitted values and predictions. In the test above with 5 components the relative error of
    `beta_t` falls from 0.29 to 0.08.

  Also changed:
  - Weight functions have L2 norm 1; before, the sum of squares over the grid points was 1. Scores are therefore
    larger (by about 6 for 41 points on `[0, 1]`) and no longer depend on the number of grid points.
  - If the curves or y are used up before `ncomp` components are found, the remaining columns are zero.
    `fregre_pls` gives them the coefficient 0 and does not count them as parameters in `r_squared_adj`,
    `residual_se`, `aic` and `bic`; `wcr` reports the number of components used. Before, these were
    components made of rounding errors, or an error.
  - Curves or domains in very small units no longer make `fregre_pls` fail.
  - `fdata_to_pls` gives an error if `argvals` is not finite and increasing.
- **Norms, distances and densities on uneven grids** (GH #142). Where neighbouring steps differ by a
  factor of 2 or more (a gap in the grid, for example), Simpson's rule can give a grid point a negative
  weight. Squared norms and distances could then be negative or NaN, decompositions that take the root
  of the weights failed, and `elastic_spm_phase1` could stop with "SPE mean=-0.00009". Such grids now get
  trapezoidal weights, as in `fdata_to_pc`. **Results on them change**; on even grids and wherever all
  Simpson weights are positive they are the same bit for bit.
  - Norms, inner products and distances: `norm_lp`, `normalize` with `CurveLp`, `geometric_median`,
    `inner_product`, `inner_product_matrix`, `l2_distance_matrix`, `lp_self`, `lp_cross`, `hshift_*`,
    `deriv_*`, spatial depths, and the clustering, kernel and nonparametric methods built on them.
  - Decompositions: `fdata_to_pls`, `pace_fpca`, `fsvd`, `ssvd`, `dynamical_correlation`, `dpca`,
    `face_covariance`, `optimal_design`.
  - Statistics and errors: SPE and its contributions, partial-domain monitoring, scoring metrics,
    `fof_cv`, `functional_acf`, `stationarity_test`, `t_perm_test`, `oneway_anova_vstat`, segment
    distances in partial conformal prediction.
  - `peer` and `lpeer`: the coefficient function belongs to the new weights. `lpeer` mixed two sets of
    weights on such grids, so its fitted values were wrong there.
  - Densities (`lqd_transform`, `inverse_lqd`, `wasserstein_barycenter`, `wasserstein2_distance`,
    Fréchet regression for densities) and the warps of partial conformal prediction: the running
    integral no longer uses Simpson's rule for steps that differ by more than a factor of 2 on these
    grids.

  `simpsons_weights`, `simpsons_weights_2d`, `cumulative_trapz` and `integrate_simpson` are unchanged;
  the documentation of the first three describes the negative weights.
- **`horiz_fpns` returned nearly the same component every time** (GH #141). Only about `1/(m - 1)` of a
  component was removed before the next one was computed, because components had length 1 as a sum
  over grid points while scores were integrals. Direction, length, scores and removal now use the
  sum over grid points, as `horiz_fpca` does.
  - Components are orthogonal, and no variance is left along a component that was removed.
  - The first component and the first mean do not change, bit for bit, with one exception: if the first
    curve lies near the mean, the search could stop at a direction with less variance, or
    return zeros. It now finds the direction with the most variance.
  - **All scores are about `m - 1` times larger and all variances about `(m - 1)²` times larger.** They now have
    the scale of `horiz_fpca`, and a score times its component is the part of the curve along it.
  - Components, scores and variances agree with `horiz_fpca` up to the sign of a component. The docs
    say why, and how the function differs from the Principal Nested Spheres of Jung et al. (2012).
- **`detect_landmarks` finds zero crossings and inflections that fall on a grid point** (GH #140). A
  curve with the values -1, 0, 1 had no zero crossing, and `x³` on a symmetric grid no inflection. Now a
  curve that is exactly 0 between opposite signs has one crossing: at the point that is 0, or in the
  middle between the first and the last zero of a run. Zeros without a sign change or at the ends are
  not crossings. Sign changes between values so small that their product underflows are found too.
  Landmarks that were found before keep their bits; the new ones are inserted in order, so "the first
  N" can be others. This also applies to `detect_and_register` and
  `elastic_align_pair_with_landmarks`.
- **`try_detect_and_register` gives an error if a curve has no landmark** (GH #140). In this case no
  curve is registered, and the curves came back unchanged with `Ok`. The error names the curve. The
  kind `Custom`, which is never detected, is an error too; `expected_count = 0` is not.
  `detect_and_register` still returns the unchanged curves; its docs now say so and how to see it:
  `target_landmarks` is empty. The docs of `landmark_register` now state clearly that nothing is
  registered if the landmarks are for another number of curves.
- **`psi_to_gam` no longer returns a decreasing warp** (GH #140). Simpson's rule made it decrease after
  a steep drop of ψ, for example for ψ = [3, 0, 0, 1, 1]. It now stays constant there. This
  corrects the warps of `JfpcaModel::principal_directions` and
  `HorizFpcaResult::eigenfunctions_gam`, and can change the `balance_c` that `joint_fpca` selects, and
  with it the results of joint FPCA and `elastic_pcr`, if a decreasing warp occurred in the search.
  Warps that did not decrease keep their bits.
- **`normalize_warp` no longer ends above the domain** (GH #140). A value above the end of the domain
  raised the end point; it is now set to the end of the domain.
- **Elastic methods were wrong on unevenly spaced `argvals`** (GH #139). Many steps took the grid as
  even, as fdasrvf and fdasrsf do. For three identical curves on `t = u²` the Karcher mean was off by
  more than the height of the curve and the warps by half the domain; now the warps are the identity
  and the mean is the curve up to discretisation error. All steps now use the time points.
  **Results on even grids do not change, bit for bit**, on any domain and also if the grid is even
  only up to rounding. On uneven grids these results change:
  - `karcher_mean*`, `karcher_mean_nd`, `karcher_median`, `robust_karcher_mean`, `tsrvf_*` and
    everything built on a Karcher mean. Above 50 points the mean no longer starts on every fourth
    point if the grid is uneven, so it takes longer there.
  - `phase_distance`, `warp_complexity` and `warp_smoothness`, which were not 0 for the identity warp,
    and warp statistics, phase box plots, geodesics, shape and generative models.
  - `vert_fpca`, `horiz_fpca`, `joint_fpca`, `horiz_fpns`, `pca_nd` and the joint FPCA model. Each point
    counts with the width of its cell, and eigenfunctions `φ` have `Σ_j w_j φ_j² = 1` with relative
    cell widths `w`. The level of the curve is taken next to the middle of the domain.
  - `elastic_regression`, `elastic_logistic`, `elastic_pcr`, their predictions, attribution and
    conformal intervals, the elastic changepoint tests, the elastic tolerance bands and elastic SPM.
  - Distances where neighbouring steps differ by a factor of 2 or more. Simpson's rule then has
    negative weights, and a distance could be far too large or NaN; the elastic functions now use the
    trapezoidal rule there, and so does `srsf_inverse` for the pairs of steps concerned.
- `ElasticPcrResult` has a field `argvals`, the grid of the fit; `elastic_pcr_attribution` needs it
  (GH #139).
- **Invalid input no longer gives results that look valid** (GH #118). This applies to the whole
  crate; the next entries give the details by area. A function that does not return `Result` gives
  NaN of the usual shape, one that returns `Option` gives `None`, and one that returns `Result` gives
  an error. Results that cannot be NaN take the value that misleads least, for example
  `converged = false`; the docs of each function name it. A few functions keep an older documented
  result, such as an empty vector for empty input; their `try_*` version gives the error. Results for
  valid input do not change, bit for bit, except where an entry says so.
- **Elastic alignment, warping, landmark, DTW and kernel functions check their input** (GH #118).
  - The elastic functions skipped NaN values, so a curve with NaN had a finite distance and a warp,
    and was part of the Karcher mean. Now its distance, warp and aligned curve are NaN. In distance
    matrices and `align_to_target` only the results of this curve are NaN;
    `karcher_mean` and `tsrvf_transform` give NaN for everything and `converged = false`.
  - The same functions give NaN for an `argvals` of the wrong length, or one that is not finite and
    strictly increasing, for curves of different lengths, a negative `lambda` and a NaN band, and
    `karcher_mean` for `max_iter = 0` and a NaN `tol`. They used parts of the data, gave zeros or
    panicked. `elastic_align_pair` still treats a negative `lambda` as no penalty, and gives the
    identity warp with a NaN distance for curves of different lengths.
  - Elastic functions that return `Result` give an error for NaN or infinite data and invalid grids.
    They gave plausible results: the `*_with_config` functions, `karcher_mean_nd`, `karcher_median`,
    `robust_karcher_mean`, `elastic_depth`, `elastic_outlier_detection`, `elastic_boxplots`,
    `elastic_dpmeans`, `lambda_cv`, `peak_persistence`, `transfer_alignment`, `curve_geodesic`,
    `elastic_align_pair_multires`, `elastic_align_pair_closed`, `elastic_partial_match`,
    `bayesian_align_pair`, `shape_mean`, `shape_distance`, `horiz_fpns`, `gauss_model`,
    `warp_statistics`, `phase_boxplot`, `diagnose_alignment`, the registration scores,
    `elastic_logistic`, the elastic changepoint tests, `elastic_spm_monitor` and others. Those that
    compute a Karcher mean also reject `max_iter = 0` and a negative `lambda`.
    `elastic_align_pair_constrained_with_config` still returns `Ok` for curves with NaN, but with a
    NaN warp, curve and distance; its `try_*` version gives the error.
  - `diagnose_pairwise` flags a pair that it cannot diagnose.
  - The warp and sphere functions of `warping` give NaN for lengths that do not match and for NaN;
    `invert_gamma` also for a warp that decreases or is constant.
  - `landmark_register` and `detect_and_register` give NaN curves for an invalid grid. They returned
    the curves unchanged, or registered them on the wrong grid.
  - `dtw_distance`, `soft_dtw_distance`, `soft_dtw_divergence`, `soft_dtw_barycenter`, `gak`,
    `sigma_gak` and `hausdorff_3d` give NaN for empty input, NaN and invalid parameters. They gave 0,
    1, infinity or another plausible value. Series of different lengths are still valid, and a DTW
    window that allows no path still gives infinity. `dtw_distance_windowed`, `gak_triangular`,
    `gak_gram_matrix` and `gak_gram_predict` give an error for NaN. `dtw_distance` no longer
    overflows for a very large window.
  - `l2_distance_matrix` gives NaN for a grid that does not match, where it could panic;
    `dbscan_fd` gives an error for data with NaN. `ridge_regression_fit` gives NaN for all numbers
    where it reports an error, and reports a negative `lambda`; intercept and R² were 0.
    `z_normalize_into` fills the output with NaN if the lengths differ, and `directional_derivative`
    gives NaN; both panicked.
- **Seasonal methods that need an even grid no longer answer on an uneven one** (GH #118). The FFT,
  the autocorrelation, the Hilbert and wavelet transforms and moving windows use only the mean step
  of `argvals`. For a true period of 2.5, `estimate_period_fft` gave values between 1.5 and 5.0
  without an error. Such functions now give NaN, or an error in their `try_*` version, if a point is
  more than a fifth of a step from its even position; rounded times and calendar months still pass.
  `lomb_scargle` is the function for uneven grids; `estimate_period_regression` and
  `seasonal_strength_variance` also use the times themselves and accept them.
- **`smooth_basis`, `fourier_fit` and `pspline_fit` reject data with NaN or infinite values**
  (GH #118). They returned a fit whose affected curve and whose GCV, AIC and BIC were NaN.
  `smooth_basis` also gives an error for a negative `lambda` and a penalty matrix of the wrong size,
  which panicked. `smooth_basis_gcv`, `smooth_basis_aic`, `basis_nbasis_cv` and `pspline_fit_gcv`
  return `None` for such data.
- **Seasonal, detrending, basis, smoothing, cross-validation and other functions give NaN for
  invalid input instead of a plausible value or a panic** (GH #118).
  - Detrending a curve with NaN gives NaN for that curve; it gave a zero trend. `rss` is NaN if no
    trend could be fitted, not 0.
  - Seasonal strengths and amplitudes that cannot be computed are NaN, not 0.
    `estimate_period_acf` gives NaN for `max_lag < 4`, `ssa` no components for `n_components = 0`,
    and `detect_peaks` no peaks for an invalid `smooth_nbasis`; it used the unsmoothed curve.
  - `basis_to_fdata` and its variants give NaN if the number of coefficients does not match the
    basis; they used the first ones. `pspline_evaluate` gives NaN outside the fitted domain, where
    the splines fall to 0.
  - Basis functions, penalties and eigenfunctions give NaN for NaN or infinite points; the constant
    function was 1 there and some splines 0. `penalty_value_generic` gives NaN if the matrix does
    not have the size of the coefficients.
  - `select_basis_auto` marks a curve without a fit with `edf` NaN and an infinite score.
  - The kernel and k-NN smoothers give an error for NaN or infinite points or bandwidths; NaN points
    were ignored or gave 0. `optim_bandwidth` and `knn_gcv` give NaN for data with NaN, the criteria
    `cv_smoother`, `gcv_smoother` and `aic_smoother` infinity, and `knn_lcv` 0 neighbours.
  - The `metric_*` functions, `r_squared`, `l2_distance`, `trapz`, `linear_interp`,
    `cumulative_trapz` and `gradient` give NaN if the lengths differ. The metrics compared only the
    first values, and precision, recall and F1 were 0 without data.
  - `cv_fdata` gives NaN for a curve without a prediction; it was predicted as 0. The accuracy of
    predictions with NaN is NaN.
  - `fdata_interpolate` and `deriv` give NaN for a grid of the wrong length; they gave plausible
    curves or zeros. `normalize_with_argvals` gives NaN for an invalid order `p`, for which it
    returned the data unchanged, and for a curve with NaN.
  - `mean_irreg` and `cov_irreg` give NaN for a negative bandwidth. **Changed for valid input:**
    `cov_irreg` gives NaN, not 0, at points without observations near them, as `mean_irreg` does.
  - Streaming depths are NaN for a curve of the wrong length or with NaN, and for a reference with
    NaN. A NaN pushed into a `RollingReference` stayed in its sorted columns after its curve had left
    the window, so that all later depths were wrong.
  - `equivalence_test`, `equivalence_test_one_sample` and `conformal_prediction_band` return `None`
    for data with NaN.
- **Depths, distances, cluster-validity scores, outlier flags and k-NN predictions of invalid
  input no longer look valid** (GH #118).
  - Functions that do not return `Result` now return NaN of the usual shape. The depths gave
    zeros, other plausible values or a panic if the reference curves had another number of
    columns, and plausible depths for data with NaN (`random_tukey` gave every curve the same
    depth). `knn_predict`, `inner_product` and `integrate_simpson` gave 0 on a length mismatch;
    `inner_product_matrix`, `silhouette_score`, `rp_stat` and the `_self` and `_cross` distance
    matrices, including `lp`, were empty; `calinski_harabasz` gave 0. `knn_loocv` gives infinity,
    as before for other invalid input.
  - A curve with NaN now has NaN distances, including to itself. The DTW, Hausdorff,
    horizontal-shift and Kullback-Leibler distances were finite or infinite.
  - `detect_outliers_lrt` flags every curve if the data or the threshold have NaN; it flagged
    none. `outliers_threshold_lrt` gives NaN.
  - Functions that return `Result` now give an error for data with NaN: `kmeans_fd` (it reported
    convergence with a NaN objective), `fuzzy_cmeans_fd`, the `predict` methods of both,
    `functional_depth`, `functional_boxplot`, `half_region_depth`, `modified_half_region_depth`,
    `epigraph_index`, `hypograph_index`, `modified_hypograph_index`, `linfinity_depth`,
    `extremal_depth`, `extreme_rank_length_depth`, `total_variation_depth`, `outliergram`,
    `magnitude_shape_outlyingness`, `tvdmss`, `muod`, `depthgram` and
    `sequential_transform_outliers`. The half-region depths and the epigraph and hypograph
    indices also check the number of columns.
- **`fclassif_cv` and `fclassif_cv_with_config` cross-validate the methods "kernel" and "dd"**
  (GH #118). They were documented but not implemented and always gave an error rate of 1. The
  bandwidths of "kernel" are selected on the training folds. A `y` of the wrong length and
  covariates with NaN or infinite values are now errors.
- **`predict_fregre_np` and `predict_fregre_np_from_distances` predict curves far from the training
  curves** (GH #118). If all kernel weights underflowed, the prediction was 0; it is now the weighted
  mean computed without underflow, in the limit the response of the nearest training curve. A new
  curve with NaN is predicted as NaN instead of 0. A bandwidth that is not positive gives NaN, or an
  error in the `try_*` versions; it gave 0.
- **`conformal_fregre_np` with a bandwidth of 0 uses the bandwidth selected by its fit** (GH #118).
  All predictions were 0.
- **`domain_selection`, `domain_selection_logistic` and `generic_domain_selection` count every grid
  point once in the importance of an interval** (GH #118). Points shared by overlapping windows
  were counted once per window, so the importance of merged intervals could exceed the total and
  their order could be wrong.
- **Explanations use the scalar covariates they are given** (GH #118). `generic_lime`,
  `lime_explanation`, `lime_explanation_logistic`, `generic_counterfactual`,
  `counterfactual_logistic`, `generic_conditional_permutation_importance`,
  `conditional_permutation_importance` and its logistic version left the covariate terms out of the
  predictions, even if covariates were given. Predictions, intercepts, counterfactuals and
  importances change for models with covariates; results without covariates do not.
- **Explainability functions check the shape of the covariates** (GH #118): one row per curve and
  the columns of the fit, otherwise `FdarError::InvalidDimension`. They ignored extra columns or
  gave wrong values or a panic. This applies to the functions above and to `functional_pdp`,
  `fpc_shap_values`, `sobol_indices`, `anchor_explanation` and `regression_depth`, each with its
  logistic version, and to `friedman_h_statistic_logistic`, `functional_saliency`,
  `influence_diagnostics`, `dfbetas_dffits`, `loo_cv_press` and `counterfactual_regression`.
  `explanation_stability` and its logistic version check the number of rows. Missing covariates are
  still accepted where they were.
- **Predictions for curves or covariates that do not match the fit no longer look valid**
  (GH #117). With a model fitted on 101 points, `predict_fregre_lm` gave wrong numbers for curves on
  51 points and panicked for 151. Covariates that were missing or had too few columns were left out,
  extra columns were ignored, and too few rows could read values of other curves.
  - Functions that do not return `Result` now return NaN for every prediction, with NaN
    gradients: `predict_fregre_lm`, `predict_curve_generic`, `predict_fregre_robust`,
    `predict_functional_logistic`, `predict_fregre_np`, `predict_fregre_np_from_distances`,
    `predict_elastic_regression`, `predict_elastic_logistic`, `predict_fosr`, `fmm_predict`,
    `project_scores_generic`, `FpcaResult::project_generic`, `FpcPredictor::project`, and
    `FpcPredictor::predict_from_scores` of the models in this crate.
    `predict_elastic_multinomial` returns the label `usize::MAX`. The `try_*` versions give an
    error instead.
  - Functions that return `Result` now give an error: `predict_fregre_pls`,
    `predict_fregre_lm_multi`, `predict_gmm`, `prediction_intervals`,
    `conformal_prediction_residuals`, `conformal_fregre_lm`, `conformal_fregre_np`,
    `conformal_logistic`, `conformal_classif`, `conformal_generic_regression`,
    `conformal_generic_classification`, `cv_conformal_regression`, `cv_conformal_classification`,
    `jackknife_plus_regression`, `fregre_cv`, `fregre_lm_multi_cv`, `fclassif_cv`,
    `elastic_spm_monitor`, `spm_monitor_partial` (`n_observed` beyond the grid) and the
    `generic_*` explainability functions that use covariates. Explainability functions still
    accept missing covariates and leave their terms out.
  - `cv_conformal_regression`, `cv_conformal_classification` and `jackknife_plus_regression` also
    return an error if the closure predicts only NaN or the wrong number of values.

  Results for valid input do not change, bit for bit.
- **Wrong SVDs and eigendecompositions of (nearly) rank-deficient matrices** (GH #120). For such
  matrices nalgebra can return factors that do not reproduce the matrix, without an error. In the
  default build `fdata_to_pc` was affected, and with it the FPC-based models; for noise-free
  curves of rank 1 the reconstruction could be off by the size of the curves. The other functions
  that use an SVD or a symmetric eigendecomposition (elastic FPCA, PACE, SSA, k-Shape, penalized
  fits and others) were exposed in every build, including `linalg`. Each decomposition is now
  checked against its matrix and recomputed with another algorithm if it is inaccurate. Accurate
  results do not change, bit for bit.
- **`fclassif_cv` and `fclassif_cv_with_config` use the `argvals` they are given** (GH #116). The
  FPCA of every fold ran on a uniform `[0, 1]` grid instead. Error rates change on non-uniform
  grids, and for k-NN with scalar covariates also on uniform grids of another length. `argvals` is
  now validated.
- **`elastic_tolerance_band` and the amplitude band of `elastic_tolerance_band_with_config` use
  `argvals` in the FPCA of the aligned curves** (GH #116). Bands change on non-uniform grids; on
  uniform grids they agree up to rounding.
- **`profile_phase1` uses `argvals` in the FPCA of the coefficient functions** (GH #116); it used
  the column index. T² and the control chart change on non-uniform grids only.
- **`fdata_to_pc` works on grids whose spacing changes by a factor of 2 or more between
  neighbours**, such as `t_j = (j / (m - 1))^2` (GH #116). Simpson's rule has weights there that are
  negative, which gave an error, or zero, which gave eigenfunctions that were 0 at those points. It
  now uses trapezoidal weights on such grids; other grids are not affected.
- `conformal_prediction_residuals`, `regression_depth` and `regression_depth_logistic` refit on the
  grid of the fit, and `domain_selection`, `domain_selection_logistic` and
  `generic_domain_selection` weight grid points by their spacing on non-uniform grids (GH #116).
  Results for fits without `argvals` do not change. The three refitting functions now return an
  error if the data do not have as many columns as the fit.
- **NaN or infinite values no longer hang the SVD-based functions** (GH #115). nalgebra's
  SVD has no iteration limit, so one NaN in the data made `fdata_to_pc`, and through it
  `fregre_lm`, FPC classification, SPM and others, run forever or panic. Every SVD and
  symmetric eigendecomposition that user data can reach now checks its matrix first, which
  also catches values that overflow inside the computation and decreasing grids.
  - Functions that return `Result` give an `FdarError`; the others give their existing
    failure value (`None`, zero trend, `n_components = 0`, infinite CV score).
  - `kshape_fd`, `curve_shape_pca`, `joint_gauss_model`, `face_covariance`, `peer` (REML),
    `ssvd`, `functional_acf` and the SPD metric used to return `Ok` with NaN results and
    now return an error.
  - `fregre_lm`, `fregre_cv`, `elastic_regression`, `elastic_pcr` and `scalar_on_shape`
    also reject a non-finite `y`; `smooth_basis`, `fdata_to_basis` and `pspline_fit` a
    non-finite grid. `kcfc_cluster` and the cross-validation and stability functions
    report non-finite data instead of skipping the affected folds or refits.
  - `ridge_regression_fit` (`linalg`) reports non-finite input in `error`; it could panic.
  - Results on finite input are unchanged. Functions that accept NaN by design (partial
    and fragmented curves) are not affected.

## [0.49.2] - 2026-12-22

### Added
- **`ms_outlyingness`: the Dai & Genton (2018) magnitude–shape plot (GH #114).** Directional
  outlyingness `O(t) = (X(t) − med(t)) / MAD(t)` (pointwise median, normal-consistent MAD),
  mean `MO` and variation `VO` per curve, the squared robust Mahalanobis distance of
  `(MO, VO)` from the raw minimum covariance determinant estimate, and the Hardin–Rocke
  F-approximation cutoff (quantile 0.993 by default) with flagged rows, in
  `MsOutlyingnessResult` (`MsOutlyingnessConfig`: `quantile`, `n_starts`, `seed`). The MCD is a
  new in-crate FAST-MCD (concentration steps; all 3-point starts for `n ≤ 32`, seeded random
  starts above) with the exact consistency factor. Validated against R `fdaoutlier` 0.2.1
  `dir_out` (MO, VO), `robustbase::covMcd` (MCD subset) and the Hardin–Rocke formulas in R.
  `fdaoutlier::msplot` uses a reweighted MCD and simulated cutoff tables, so its distances and
  flags differ from the paper's rule implemented here.
- **`KarcherMeanResult::aligned_mean` / `ShapeMeanResult::aligned_mean` (GH #114):** pointwise
  mean of `aligned_data`, the level-faithful mean to plot over the aligned curves.
- **`AlignmentQuality::phase_fraction()` (GH #114):** `phase_variance / total_variance`, the
  value of the field `phase_amplitude_ratio` under a name that says what it is.
- **`fdata_to_basis_with_range` / `basis_to_fdata_with_range` and
  `BasisProjectionResult::domain` (GH #114):** basis projection and reconstruction on an
  explicit domain `(a, b)`, so coefficients fitted on `[0, 1]` can be evaluated on a sub-grid
  or another grid without the basis stretching to the new grid's span. `None` gives the old
  grid-span behaviour bit for bit.
- **`try_elastic_align_pair` (GH #114):** validating counterpart of `elastic_align_pair`
  (bit-identical on valid input), matching the existing `try_*` constrained / penalized
  variants.

### Fixed
- **Lp family: `p = ∞` is the sup norm / distance; invalid `p` no longer gives silent
  garbage (GH #113).** `lp_self`, `lp_cross` (1-D and 2-D), `norm_lp` (both `Dim` arms),
  `norm_lp_irreg` and `metric_lp_irreg` computed `(Σ|d|^p w)^(1/p)` for every `p`, so
  `p = f64::INFINITY` returned exactly 1.0 for every distance and norm (even the zero curve),
  and `p ≤ 0` / NaN returned meaningless numbers. `p = ∞` now gives `max |f − g|` / `max |f|`
  over the grid (integration and user weights do not enter); for irregular data it is the
  exact sup of the piecewise-linear interpolants (max over the observations, resp. over the
  union grid on the common range). This equals R `fda.usc` 2.2.0 `metric.lp(lp = 0)` /
  `norm.fdata(lp = 0)` (fda.usc's sentinel for the sup metric, which fdars does not adopt;
  fda.usc's own `lp = Inf` has the same 1.0 bug). `p ≤ 0`, `−∞` and NaN now return NaN
  (all entries, shape unchanged), and new fallible variants `try_lp_self`, `try_lp_cross`,
  `try_norm_lp`, `try_norm_lp_irreg`, `try_metric_lp_irreg` return
  `FdarError::InvalidParameter` instead (plus `InvalidDimension` for grid mismatches in the
  regular-grid ones); they are bit-identical to the infallible functions on valid input.
  `0 < p < 1` stays allowed and is documented as a quasi-norm, as in fda.usc. Results for
  every finite `p > 0` are bit-identical to before.
- **`optim_bandwidth`: the default search brackets the optimum, edge optima are flagged, and
  AIC no longer always picks the smallest bandwidth (GH #111).** The default range was
  `[h_d/5, 5·h_d]` with `h_d = range / n^0.2`, whose lower end already lay past the GCV/CV
  optimum of ordinary signals (every criterion returned it: 0.0915 at n = 50 for a GCV optimum
  of 0.0257), searched on a linear grid. The default is now data-driven: from the largest
  nearest-neighbour distance divided by the kernel radius `u*` with `K(u*)/K(0) = e^-2` (every
  point keeps a neighbour with non-negligible weight; Δ/2 for the Gaussian on an equispaced
  grid) up to half the range of `x`. The grid is log-spaced (also for a user `h_range`) and an
  interior grid minimum is refined by golden-section search in `ln h`.
  `OptimBandwidthResult` gains `boundary: BandwidthBoundary` (`Interior` / `Lower` / `Upper`)
  and `h_range` (the range actually searched, which also exposes the documented fallback to the
  default for an invalid `h_range`). `aic_smoother` (and `CvCriterion::Aic`) now computes the
  AICc of Hurvich, Simonoff & Tsai (1998), `ln(RSS/n) + 1 + 2(tr S + 1)/(n − tr S − 2)`
  (`INFINITY` once `n − tr S − 2 ≤ 0`); the plain `n·ln(RSS/n) + 2·tr S` tends to −∞ as h → 0
  and selected interpolation on any wide grid. On the issue repro GCV, CV and AICc agree with
  R `fda.usc` 2.2.0 (`S.NW` + `GCV.S` / `CV.S`) to 1e-3 in h and 1e-9 in value. Bandwidths
  that `fam`, `permutation_test_fam` and `history_index` select through `optim_bandwidth`
  defaults change accordingly.
- **`knn_gcv`: honest leave-one-out error; k = 1 no longer wins on equally spaced x
  (GH #112).** On a grid an interior point has two neighbours at the same distance, so the
  bandwidth `(d_k + d_{k+1}) / 2` equalled `d_k` and the k-th neighbour got zero
  Epanechnikov weight; for k = 1 all weights vanished and the fallback predicted the
  held-out `y[i]` with itself (LOO error 0.0029 for noise of variance 0.043, `optimal_k = 1`
  even for pure noise). The bandwidth now reaches the midpoint to the first distance
  *strictly* greater than `d_k`, so every one of the k neighbours has positive weight; ties
  are broken by ascending observation index (documented); a vanishing weight sum falls back
  to the unweighted neighbour mean, never `y[i]`. The function is documented as exact LOO
  (no GCV trace approximation). On the issue repro the selected k is 11 (oracle k = 12) and
  every LOO error exceeds the noise variance. Results on tie-free designs are unchanged;
  fewer than two observations now give `cv_errors = [NaN]`.
- **Nadaraya–Watson LOO / CV in `fregre_np_mixed`, `fregre_np_from_distances` and
  `fregre_np_cv` no longer predict a held-out response with itself (GH #112).** When all
  Gaussian weights underflowed (an isolated curve, or a small bandwidth on the grid) the
  fallback returned the held-out `y`, giving zero error and biasing bandwidth selection
  toward tiny `h`. The prediction is now the exact NW mean computed with max-shifted
  log-weights (the nearest-neighbour limit). Cases without underflow are unchanged.
- **`spline_interpolate` / `spline_interpolate_with_policy` are now true interpolants (GH #110).**
  The knots were uniform and independent of the data sites, with the outer basis functions
  vanishing at every site: the `m × m` system had rank `m − 2` and the SVD pseudoinverse
  returned a least-squares fit (errors ≈ 0.3 at the sites when interpolating unit vectors),
  and on non-uniform grids Schoenberg–Whitney failures blew up between the sites (values in
  `[−3061, 3725]` for data in `[98, 177]`). The knots are now the clamped "not-a-knot"
  knots of SciPy's `make_interp_spline(argvals, y, k = order − 1)` (order 2 = piecewise
  linear, order 4 = the not-a-knot cubic spline, equal to SciPy's `CubicSpline` default),
  and the banded, totally positive collocation system is solved by banded LU instead of a
  truncated pseudoinverse. `f(argvals[j]) = y_j` to rounding for every order; values match
  SciPy 1.17.1 to 1e-10. Output values of both functions change. `argvals` must now be
  strictly increasing and finite (`InvalidParameter`); the `order` docs are corrected
  (order = degree + 1: 1 = piecewise constant, 2 = linear, 4 = cubic).
- **`fosr`: the roughness penalty λ now smooths β_j(t) along t (GH #108).** The penalty
  was a second-difference matrix over the coefficient index `[μ, β_1, …, β_p]`, and one
  factorisation was reused at every t, so the fit at t never saw its neighbours: λ was a
  no-op with one predictor and with p ≥ 2 it pulled the coefficients toward a line
  *across predictors* (R² 0.85 → 0.29 in the issue's repro while β(t) stayed rough).
  `fosr` now computes the joint penalized least-squares fit
  `min Σ_i Σ_t (X_i(t) − μ(t) − Σ_j z_ij β_j(t))² + λ Σ_j Σ_t (Δ²β_j(t))²`, with μ(t)
  unpenalised (profiled out by centring, so the fit is shift-equivariant in the
  predictors). The system is solved exactly via the eigenvectors of `Z_c'Z_c` and p
  pentadiagonal solves (O(n·m·p)). Larger λ gives monotonically smoother β_j(t) and
  λ → ∞ drives each β_j(t) to a straight line; on the repro the roughness of β(t) falls
  4.5 → 0.6 (p = 1) and 9.0 → 1.0 (p = 2) at λ = 100 while R² drops by < 0.01. GCV
  selection (`lambda < 0`), `gcv` (effective df tr(H)/m) and `beta_se` (sandwich SE of
  the penalized estimator) use the same penalty; the GCV grid is now relative to the
  predictor scale. **Behaviour change:** results for `lambda != 0` change (and so do
  `frcc_phase1` / profile monitoring with `fosr_lambda > 0`); `lambda = 0` is
  bit-identical. A constant predictor column (an explicit intercept) is now rejected
  with `InvalidParameter` explaining that fosr adds μ(t) itself, and a rank-deficient
  design reports a fosr-specific error instead of the FPC-score Cholesky message.
- **`phase_tolerance_band` and the phase part of `elastic_tolerance_band_with_config`
  returned crossing, under-covering warp bounds (GH #109).** The band was built in the
  tangent space of the ψ = √γ' sphere as `center ± half_width`, and those two tangent
  vectors were mapped to warps. That map (exponential map + `γ = ∫ψ²`) is non-linear and
  non-local, so the images crossed (`gamma_lower > gamma_upper` at 49 of 101 points in
  the issue's repro) and did not bound the warps (0 % of the training warps inside the
  95 % simultaneous band, 48-62 % of (warp, t) pairs covered). The warp bounds are now
  formed in γ-space: warps are drawn from the same tangent-space FPCA model (with
  parametric-bootstrap parameter uncertainty; `nb` replicates, at most 20 000 draws),
  each mapped to γ, and the band is an envelope of pointwise order statistics of the
  draws: per-t central quantiles for `BandType::Pointwise`, the extreme-rank global
  envelope (Myllymäki et al. 2017) containing a `coverage` fraction of the draws entirely
  for `BandType::Simultaneous`. Both bounds are warps (monotone, endpoints fixed) with
  `gamma_lower <= gamma_upper` by construction. On the repro, 100 % of the training warps
  lie inside the simultaneous band and the pointwise band covers ≥ 95 % at every t in
  [0.05, 0.95];
  with Gaussian tangent scores the pointwise coverage of new warps is 0.94 (nominal 0.95).
  **Behaviour change:** `gamma_lower` / `gamma_upper` values change (and depend on the
  new draws); `tangent_band`, `gamma_center` and the amplitude band are bit-identical.
- **Infallible `elastic_align_pair*` no longer panic on mismatched lengths (GH #114).**
  `elastic_align_pair`, `elastic_align_pair_banded`, `elastic_align_pair_penalized`,
  `elastic_align_pair_constrained` (and through them `elastic_distance`,
  `elastic_distance_banded`, `elastic_align_pair_with_landmarks`) panicked deep inside the DP
  (index out of bounds / dimension invariant) when `f1`, `f2` and `argvals` differed in
  length, and the constrained variant also for a grid of fewer than 2 points with landmarks.
  They now return a NaN-flagged result (identity `gamma`, all-NaN `f_aligned`, NaN
  `distance`). This also applies to the one mismatch that did not panic (`f2` longer than
  `argvals`, which silently aligned a prefix of `f2`). Results on valid input are unchanged;
  use the `try_*` variants for a contextual `FdarError`.

### Deprecated
- **`AlignmentQuality::phase_amplitude_ratio` (GH #114):** it is `phase / total`, not
  `phase / amplitude`; use `phase_fraction()` (same value). The field stays populated.

### Documentation
- **GH #114 naming clarifications.** `magnitude_shape_outlyingness` now states that it is not
  the Dai–Genton MS-plot (a pure shift also scores high in its `shape`, an oscillating curve
  can be missed) and points to `ms_outlyingness`. `KarcherMeanResult::mean`,
  `ShapeMeanResult::mean` and `karcher_mean` document the level drift of the SRSF-based mean
  on noisy data (Jensen bias of averaging SRSFs, the fdasrsf convention) and recommend
  pre-smoothing / `aligned_mean`. `fdata_to_basis`, `basis_to_fdata`, `bspline_basis` and
  `fourier_basis` document that the basis domain is the span of the grid passed in.

### CI
- Determinism Guardrail job (#106): builds the test profile once at `opt-level = 2`
  (debug assertions and overflow checks unchanged) and runs the lib + integration
  suite (`--lib --tests`, doctests stay in the `test` jobs) 3x in parallel plus once
  with `RAYON_NUM_THREADS=1`. Expected runtime drops from 4.5-5.5 h to ~40-50 min.
  Explicit `timeout-minutes` on the guardrail (100), `test` (200) and coverage (270)
  jobs; guardrail steps use `set -o pipefail` so a build failure can't pass silently;
  guardrail cache now points at the workspace `target/` dir.

## [0.49.1] - 2026-12-18

### Added

- **Fallible `try_elastic_align_pair_constrained_with_config` and
  `try_elastic_align_pair_penalized` (GH #105).** Result-returning siblings in the
  pattern of GH #90 / #94, bit-identical to the existing functions on valid input.
  The constrained one rejects landmark pairs that `elastic_align_pair_constrained_with_config`
  silently drops (out of order, outside the domain, snapping onto an already used grid
  row/column or onto the boundary in one coordinate) and non-finite curves / grids; the
  penalized one validates lengths, grid, finiteness, `lambda` and `second_order_weight`
  (the documented smoothing-weight floors are kept). The old functions' docs point to
  them as 1.0 replacement candidates. Re-exported from `alignment` and the crate root.

- **PERMDISP bias adjustment (GH #105).** `inference::PermdispConfig { kind, bias_adjust }`
  and `permdisp_with_config(dist, labels, strata, n_perm, seed, &cfg)`: vegan
  `betadisper(bias.adjust = TRUE)` (`zᵢ · √(n_g/(n_g − 1))`, Stier et al. 2013) for the
  centroid and spatial-median types, applied before the ANOVA and the residual
  permutations as in `permutest()`. Matches vegan 2.7.8 to 1e-8 (distances, group
  dispersions, F, parametric p) on Euclidean and non-Euclidean cases. Default unchanged
  (`permdisp` / `permdisp_with` untouched); singleton groups are rejected when adjusting.

- **Exceedance-region adapters for partial conformal and two-sample SCB bands (GH #105).**
  `PartialConformalPrediction::exceedance_regions(&aligned, &argvals, &cfg)` localises
  where realised aligned curves `f ∘ γ*` leave the amplitude prediction band (calibrated
  flag for the simultaneous band; unbounded bands are reported as an error).
  `ScbTwoSampleBand::exceedance_regions(&argvals, null_difference, &cfg)` treats the
  estimated mean difference as the curve and `δ₀ ± half_width` as the band, so regions are
  exactly where the SCB excludes `δ₀` (`None` = 0 reproduces `regions` / `rejected`; adds
  interpolated start/end, durations, areas and standardised excursions).

### Performance

- **Default elastic DP ~4× faster, bit-identical (GH #103).** The piecewise-linear
  edge cost (the default since GH #102: `nbhd_dim = 10`, `DpEdgeCost::PiecewiseLinear`)
  now runs a table-driven, lane-parallel grid fill: per-move merged-breakpoint segment
  tables replace the branchy integer walk, the row-constant q2 interpolants are
  computed once per (row, move), and the cells of a DP row — independent because every
  move has `dr ≥ 1` — are relaxed move by move with the pruned candidates packed and
  evaluated four at a time (auto-vectorised, each lane in the reference
  floating-point order). Every warp, distance, cost grid and parent pointer is bitwise
  identical to the previous engine (randomized bit-identity test against the retained
  scalar reference; fdasrvf goldens and all pins unchanged). `elastic_align_pair`
  m = 100: 19.8 → 5.0 ms, m = 200: 80.9 → 20.4 ms; `karcher_mean` n = 20, m = 50:
  203 → 81 ms (criterion, same session). Applies to every path through the 1-D DP
  engine (pair / distances / Karcher / closed / RBFGS seed / regression internals,
  any `dp_scl`, banded, non-uniform grids) and to the piecewise-linear R^d
  (`elastic_align_pair_nd`, Karcher R^d), curve-shape and landmark-constrained DPs
  (channel sums and sub-grids reproduced exactly; R^d pair m = 100/200 ≈ 4.3×/5.3×,
  constrained ≈ 3.5×). The legacy piecewise-constant engine is unchanged.

### Documentation

- **Elastic alignment re-measured after v0.49.0 (GH #104).** The README speed table and
  `documentation/PERFORMANCE.md` claimed that elastic alignment was 1.22 / 1.18 times faster
  than scikit-fda / R at N = 500, M = 200. That was measured with the pre-0.49.0 default DP
  and did not hold for v0.49.0 as released, whose new default DP costs about five times as
  much per pair. The elastic row was re-run through the cross-language harness on `main`
  (with GH #103), with the same fairness controls and with the agreement gate passing on
  all six cells. At M = 200 the fdars default now runs at about 17 ms per pair, against
  about 35 ms for scikit-fda 0.10.1 and 34 ms for fdasrvf 2.5.0: roughly twice as fast,
  going by quiet-window repeat rounds that passed the noise gate.
  The docs now state that the locked comparators run the older 35-move piecewise-constant
  DP. They add two same-DP comparisons. With the new bench group `crosslang_elastic_legacy`,
  fdars running the legacy DP is about twice as fast as those comparators. Against
  fdasrvf 2.6.0, which runs the same DP as the fdars default, fdars is about five times
  as fast. Every cell has a noise-gate status, and the v0.47.0 numbers are kept as
  history. The evidence is in `benchmarks/results/elastic_v0490/`.

## [0.49.0] - 2026-12-16

### Changed

- **⚠ Behaviour change — the default elastic DP is now fdasrvf 2.6.0's (GH #102).
  Numeric results of every default elastic alignment change, hence this MINOR
  release.** `WarpOptimConfig::default()` now uses `nbhd_dim = 10` (63
  coprime moves) with `dp_cost = DpEdgeCost::PiecewiseLinear`, which reproduces fdasrvf
  2.6.0 `optimum.reparam(method = "DP")` (DPQ2) exactly (max |Δγ| 2.2e-16 on the
  validation set). The previous default (35 moves, `nbhd_dim = 7`, piecewise-constant
  cost) moved warps by up to 4 grid cells and elastic distances by up to 36 %. Every
  entry point that runs the shared DP switches: `elastic_align_pair` / `_banded` /
  `_penalized`, `elastic_distance`, the self / cross distance matrices, `align_to_target`,
  `karcher_mean` (+ banded / median / robust), closed curves, R^d curves (`*_nd`),
  landmark-constrained and partial matching, `curve_shape_*` (`CurveShapeConfig::warp_optim`
  default), the RBFGS coarse seed, the geodesic, multi-resolution, Bayesian
  initialisation (`BayesianGroupConfig::init_dp`) and everything built on them (elastic
  FPCA / regression / logistic / scalar-on-shape, tolerance bands, changepoint, SPM,
  clustering, conformal, outlier detection, phase–amplitude and local-difference tests).
  **To get the old results:** pass `WarpOptimConfig::legacy()` (new; `nbhd_dim = 7`,
  piecewise-constant, otherwise default) to any `*_with_config` entry point, as
  `CurveShapeConfig::warp_optim`, `LocalDifferenceConfig::warp`, or the new
  `BayesianGroupConfig::init_warp`; this reproduces pre-change outputs bit-for-bit
  (pinned tests). Entry points without a warp-optimiser option (e.g. elastic regression,
  conformal, partial matching) always use the new default. Runtime: the DP evaluates
  63 instead of 35 moves with a costlier edge integral — about 5× per pairwise DP
  (exact pruning, on by default, recovers ~1.7× of it; m = 100: 4.5 → 21.8 ms per pair,
  m = 200: 17 → 83 ms in `alignment_benchmarks/dp_options`).
- `BayesianGroupConfig` gains `init_warp: WarpOptimConfig` (warp optimiser of the
  `init_dp` start; default the default DP).

### Added

- **Band exceedance regions per curve (GH #100, additive).** New
  `tolerance::band_exceedance_regions(data, argvals, lower, upper, &ExceedanceConfig)`
  returns, for every curve, the maximal intervals where it lies strictly outside a
  pointwise `[lower, upper]` pair: start / end (linearly interpolated crossing points),
  duration, side (`ExceedanceSide::Above` / `Below`), maximal deviation (absolute and in
  band half-widths `(upper − lower)/2`), area outside, plus a per-curve summary
  (`any_exceedance`, `total_time_outside`, `total_area`) and a minimal-duration filter
  (`ExceedanceConfig::min_duration`). `CurveExceedance::flagged` (outside at any grid
  point, unaffected by the filter) is the band's calibrated decision — for a sup-norm
  `conformal_prediction_band` exactly the conformal flag; the regions are descriptive.
  Adapters: `ToleranceBand::exceedance_regions` (conformal, FPCA, Degras, elastic,
  exponential-family bands) and `ConformalAnomalyResult::exceedance_regions` (regions
  from a band, flag from `elastic_conformal_anomaly`). Existing functions unchanged.
- **SPM local residual statistics for short events (GH #101, additive).** New
  `spm::local_residual` with `spm_local_phase1(data, argvals, &SpmConfig,
  &LocalResidualConfig)` and `spm_local_monitor`. Per new curve: (a) sup statistic
  `max_t |z(t)|` of the pointwise-standardised FPCA reconstruction residual and (b) a scan
  statistic `max_w (S_w − a_w)/b_w` with `S_w` = most extreme standardised window mean of
  width `w` (widths configurable, default 1, 2, 4, … ≤ m/4; `ScanDirection` two-sided / dips /
  spikes). Standardisation and limits use the out-of-sample calibration curves with
  leave-one-out moments; limits are conformal order statistics with stated false-alarm rate
  `(n_cal+1−k)/(n_cal+1) ≤ α` and `ARL₀ = 1/rate`. Outputs statistic, limit, alarm, sup
  argmax and the most extreme window (width/start/end). The embedded SPE / T² chart and
  monitoring results are exactly `spm_phase1` / `spm_monitor` (bit-identical, tested).
  Simulation (2σ dips over 5 of 100 points): scan power 0.52 vs SPE 0.20 at the same nominal
  rate (0.26 at the scan's realised false-alarm rate); clean false-alarm rate 0.044 vs nominal
  0.046.
- **Partial conformal prediction with fragmented / sparse reference curves (GH #99,
  additive, opt-in).** `PartialConformalConfig::reference_missing =
  PartialReferenceMissing::ObservedSupport` accepts `NaN`-coded unobserved values in the
  training / calibration curves of `partial_conformal_fit*` (default `Reject` keeps the
  #89 error; complete data give bit-identical results). Template and registrations use
  linearly completed curves; amplitude responses are kept only on each calibration curve's
  observed response support; only calibration curves observed on the new curve's pattern
  are used (`PartialConformalPrediction::n_calibration_used`); pointwise intervals use the
  curves with a response at `t`, simultaneous bands a bound valid for any response support
  of the new curve. Finite-sample coverage under missing-completely-at-random masks.
  `min_reference_observed` (default 0.5) gives a clear error for curves with too little
  observed support.
- **fdasrvf `pcaTB`-compatible elastic tolerance region (GH #98, additive).** New
  `tolerance::elastic_pca_tolerance_region(data, argvals, &ElasticPcaToleranceConfig)` and
  `elastic_pca_tolerance_region_from_karcher` port fdasrvf 2.6.0 `pcaTB`: Karcher alignment
  (default DP = fdasrvf 2.6.0's, `nbhd_dim = 10` + piecewise-linear cost) → joint FPCA with
  fdasrvf's augmentation index `round(m/2)` → hyper-ellipsoid `(x − x̄)ᵀS⁻¹(x − x̄) ≤ k` on the
  joint scores. `ElasticPcaToleranceRegion` carries `k`, the joint FPCA, score mean/covariance
  and the state to score new curves (`project`, `project_aligned`, `contains_curves`,
  `contains_scores`, `mahalanobis_sq`). New `tolerance::mvnorm_tolerance_factor` +
  `MvTolMethod` port R `tolerance` 3.0.0 `mvtol.region` (Krishnamoorthy–Mondal Monte Carlo,
  thread-count-independent seeding; closed forms AM, GM, HM, MHM, V11, HM.V11). Validated
  against R: KM statistic on R's own draws and closed forms to ≤ 1e-9, joint FPCA scores /
  eigenvalues / Mahalanobis distances on an fdasrvf-computed alignment to 1e-6 / 1e-7, the KM
  factor in distribution across seeds, and a coverage simulation. Unlike
  `elastic_tolerance_band` (amplitude-only pointwise/simultaneous band over t) this is one
  ellipsoid over amplitude + phase scores. Existing functions are unchanged
  (`joint_fpca_from_alignment` now delegates to a shared core, bit-identical).

- **Exact PL (a,b) distance: Theorem-6(3) pruning (GH #97, non-breaking).** The
  searchlight sweep of `ab_elastic_match_pl` / `ab_elastic_match_pl_with` now only
  enumerates P-segments whose initial slope lies in the Lahiri–Robinson–Klassen (2015)
  Theorem 6(3) window relative to the last P-segment of the stored best path (widened by
  1e-6; grids with a rounding-level segment are solved unpruned). Distances, similarities,
  matching paths, rotations and cuts are bit-identical to the full enumeration (tested on
  all existing fixtures and hundreds of random open/closed/rotated, planar and space
  polygons). Speed-up (release, random planar polygons): 3.7× / 5.6× / 7.7× / 11× at
  N = 20 / 40 / 80 / 160 segments open, 2–3× closed. New `AbPlConfig::prune` (default
  `true`) switches it off.

- **PERMDISP spatial-median type (GH #96, additive).** New `inference::PermdispType`
  (`Centroid` default, `Median`) and `inference::permdisp_with(dist, labels, strata,
  n_perm, seed, kind)`; `PhaseAmplitudeTestConfig` gains `dispersion_type` (default
  `Centroid`). `Median` reproduces vegan's default `betadisper(type = "median")`: PCoA
  embedding, spatial median computed separately on the positive- and negative-eigenvalue
  axes by a line-for-line port of R `optim(method = "BFGS")` from the coordinate-wise
  median, `z = √max(0, real² − imaginary²)`. Matches vegan 2.7.8 distances, group
  dispersions and F to 1e-8 on Euclidean and non-Euclidean (9 and 11 negative
  eigenvalues) distance matrices; p-values within Monte-Carlo error. `permdisp` and the
  centroid default are bit-identical.

- **1-D closed (periodic) alignment: sub-sample circular-shift refinement (GH #95,
  additive, opt-in).** New `ClosedAlignConfig { warp_optim, seed_refine }` and
  `elastic_align_pair_closed_with_options`, `elastic_distance_closed_with_options`,
  `karcher_mean_closed_with_options`. With `seed_refine = true` the best integer shift
  `k` is followed by a search of the offset `δ ∈ (−1, 1)` samples (grid pre-scan at
  ±0.125…±0.875, then golden section on ±0.25 around the best grid point); each
  evaluation restarts the source curve at `k + δ` by periodic cubic-spline interpolation
  and re-runs the full pair alignment, accepting only strict improvements (never worse).
  New result fields `ClosedAlignmentResult::rotation_offset` and
  `ClosedKarcherMeanResult::rotation_offsets` (always `0.0` on the existing paths).
  Defaults and the existing `elastic_align_pair_closed[_with_config]` /
  `karcher_mean_closed[_with_config]` results are unchanged (pinned hashes). The
  periodic spline and golden-section search are now shared with the #92 curve-shape
  refinement (`alignment::periodic_refine`, bit-identical refactor).

- **Exact piecewise-linear `(a, b)` elastic distance: rotation quotient and closed
  polygons (GH #91, additive, opt-in).** `ab_elastic_match_pl_with` /
  `ab_elastic_distance_pl_with` with `AbPlConfig { rotation, closed, rotation_grid,
  rotation_tol, max_iter }` (default = `ab_elastic_match_pl`, bit-identical).
  `rotation = true` minimises over `R ∈ SO(d)` applied to `c2`, every evaluation by the
  exact PL dynamic program: planar curves by a global 1-D angle search (grid incl. the
  identity + golden-section refinement), `d ≥ 3` by a multi-start exact-match ↔
  weighted-Kabsch alternation with a compass-search polish (never worse than the
  non-rotated distance). `closed = true` closes both polygons (last → first vertex,
  repeated first vertex allowed) and minimises over all `N1·N2` starting-vertex cuts,
  so the distance is independent of the vertex labelling. New result fields
  `AbPlMatching::rotation`, `start1`, `start2`. Lahiri et al. Theorem-6(3) slope pruning
  is not implemented.

- **Closed-contour curve shapes: sub-sample start-point refinement (GH #92, additive,
  opt-in).** `CurveShapeConfig::seed_refine` (default `false`, serde default): after the
  integer seed search, a golden-section search of the fractional start offset
  `δ ∈ (−1, 1)` samples around the best seed restarts the contour by periodic
  cubic-spline interpolation and re-runs the rotation ↔ warp alternation per evaluation;
  only strict improvements are accepted, so the distance is never larger than the integer
  search. Applies to every closed-contour path sharing the seed search (pairwise
  alignment / distance, distance matrix, Karcher mean / median, TSRVF / PCA, boxplot, CI).
  New result fields `CurveShapeAlignment::seed_offset`,
  `CurveShapeKarcherResult::seed_offsets`, `CurveShapeTsrvfResult::seed_offsets`.
  Default results unchanged.

- **Partial-curve conformal: residual-standardised simultaneous bands and explicit
  regime limits (GH #89, additive).** `PartialBandScale` gains `TrainingResidualSd` and
  `TuningResidualSd`: the sup-norm score `sup_t |r(t)|/σ(t)` of
  `PartialAmplitudeBand::Simultaneous` is standardised by the RMS of leave-one-out
  Nadaraya–Watson residuals on the training fold or the held-out tuning split, under the
  new curve's observation pattern, so the joint finite-sample coverage is kept.
  `PartialConformalModel` gains `training_data` / `training_aligned`. Non-finite
  (NaN-coded fragmented) training, calibration or template values are now rejected with
  `FdarError::InvalidParameter` (previously NaN propagated); fragmented / sparse
  observation remains supported for the new curve only, as documented in
  `conformal::partial`. Defaults (pointwise band) are bit-identical.

- **Phase/amplitude test companions: energy statistic, PERMDISP, stratified permutations
  (GH #88, additive).** `PhaseAmplitudeTestConfig` gains opt-in `energy`, `dispersion`
  and `strata` (defaults `false` / `false` / `None` keep results bit-identical to GH #62);
  `PhaseAmplitudeTestResult` gains `{amplitude,phase,joint}_energy` and
  `{amplitude,phase,joint}_dispersion`. New standalone tests on any distance matrix:
  `inference::energy_test` (k-sample Székely–Rizzo E statistic and pairwise e-distances,
  `EnergyTestResult`; matches R `energy::eqdist.etest` / `edist` 1.7.12 to 1e-10),
  `inference::permdisp` (Anderson 2006 distances to group centroids in the PCoA embedding,
  ANOVA F, residual permutations, `PermdispResult`; matches `vegan::betadisper(type =
  "centroid")` + `permutest` 2.7.8 to 1e-10) and `inference::permanova_stratified`
  (blocked permutations, vegan `how(blocks = )`). `energy_test` and `permdisp` take an
  optional stratum vector. Permutation p-values agree with R within Monte-Carlo error.

- **Kneip–Ramsay amplitude/phase decomposition (GH #87, additive).** New
  `alignment::amplitude_phase_decomposition(data, registered, argvals)` returns
  `AmplitudePhaseDecomposition { r_squared, mse_amplitude, mse_phase, mse_total, c_r }`,
  the estimand of scikit-fda's `AmplitudePhaseDecomposition` (golden-tested against
  scikit-fda 0.10.1 to 1e-12). `alignment_quality` is unchanged: its variance split omits
  the `C_R` factor, so its `phase_amplitude_ratio` equals scikit-fda's `R²` only when
  `C_R = 1`; its docs now state the exact relation.

- **Data-driven ITP `nbasis` (GH #86, additive).** The fixed default `nbasis = 15` of
  `itp_two_pop_regions` / `elastic_local_difference_test` (ITP path) can smear a strong,
  sharp effect into many alternating regions or miss a moderate effect in the closure.
  New opt-in `ItpNbasisSelection::Auto` (fields `nbasis_selection` + `nbasis_candidates`
  on `ItpRegionConfig` and `LocalDifferenceConfig`) picks, without looking at the labels,
  the finest candidate with at least two grid points per basis function, floored at the GCV
  choice for the pooled mean (`itp_select_nbasis`, `ItpNbasisChoice`; reported in
  `ItpRegionsResult::nbasis_selection` / `LocalDifferenceTest::nbasis_selection`). Being
  label-free, the choice keeps the ITP's interval-wise error control.
  `itp_two_pop_regions_ladder` returns the regions for every candidate (sensitivity
  diagnostic); `ITP_DEFAULT_NBASIS_CANDIDATES` is the default ladder. Defaults unchanged
  (`Fixed`, bit-identical results); the docs of both functions describe the two failure
  modes.

- **Fallible landmark-constrained elastic alignment (GH #94, additive).**
  `try_elastic_align_pair_constrained` and `try_elastic_align_pair_with_landmarks` (in
  `alignment`, re-exported at the crate root) return
  `Result<ConstrainedAlignmentResult, FdarError>` and reject inconsistent input that the
  infallible `elastic_align_pair_constrained` / `elastic_align_pair_with_landmarks`
  silently accept: `f1` / `f2` / `argvals` of different lengths or `m < 2` (`m < 3` for
  detection), non-finite or non-increasing `argvals`, non-finite curves, negative or
  non-finite `lambda`; landmark pairs that are non-finite, outside the domain, not
  strictly increasing in both coordinates, or that grid snapping would silently drop
  (same grid point as the previous pair, or on the domain boundary in only one
  coordinate); `LandmarkKind::Custom` (detects nothing), NaN `min_prominence`, and fewer
  detected landmarks than `expected_count`. Errors name the parameter and the offending
  pair or curve. On valid input the result is bit-identical to the infallible function.
  The infallible functions are unchanged; their docs point to the new ones, which are the
  candidates to replace them at 1.0.

- **Fallible landmark registration (GH #90, additive).** `try_landmark_register` and
  `try_detect_and_register` (in `landmark`, re-exported at the crate root) return
  `Result<LandmarkResult, FdarError>` and reject inconsistent input that the infallible
  `landmark_register` / `detect_and_register` silently answer with identity warps: empty
  data, `argvals` of the wrong length or not finite/strictly increasing, a landmark list
  whose length differs from the number of curves, curves with different landmark counts,
  non-finite, out-of-domain or non-increasing landmarks, and a target of the wrong length
  or with invalid values (`InvalidDimension` / `InvalidParameter` naming the parameter and
  curve). On valid input the result is bit-identical to the infallible function. The
  infallible functions are unchanged; their docs point to the new ones, which are the
  candidates to replace them at 1.0.

### Documentation

- **Parity notes (GH #87).** `alignment_quality` documents how its variance fields relate to
  scikit-fda's `MSE_amp`/`MSE_phase`/`R²`/`C_R`; `elastic_tolerance_band` documents that it is
  not fdasrvf `pcaTB` (which returns a joint-FPCA hyper-ellipsoid tolerance factor, not a
  band) and that only the alignment step is comparable (golden-tested against fdasrvf 2.6.0
  `time_warping`).

### Testing

- **Legacy `validation/R` fdasrvf goldens regenerated with fdasrvf 2.6.0 (GH #93).** Tests
  and validation data only; no library code or numeric change. Alignment, elastic FPCA,
  elastic PCR, elastic changepoint and the elastic tolerance centre are regenerated, and each
  file records its R and package versions in `_meta`. The alignment goldens use fdars'
  central-difference SRSF convention, and the distance tests use the fdars DP configuration
  equivalent to fdasrvf 2.6.0's default DP (`nbhd_dim = 10`, `DpEdgeCost::PiecewiseLinear`),
  which reproduces 2.6.0's warps exactly. Tolerances tighten from 5–20 % to 1e-10 for
  distances, 0.05 to 1e-12 for SRSFs, 1e-6 to 1e-12 / 5e-9 for vertical / horizontal-joint
  elastic FPCA eigenvalues (plus new score checks), and PCR SSE 5 % to 1–5 %. The remaining
  gaps (classic default DP, Karcher mean, phase stencil) are explained in
  `validation/VALIDATION.md`.

## [0.48.1] - 2026-11-27

**Bug-fix release.** Fixes GH #77–#85 and the `itp_two_pop` permutation scheme, and adds
localised group-difference testing (GH #76, additive). No public signature changes; new
fields only on `#[non_exhaustive]` results. Several fixes intentionally change numeric
output — see *Fixed* below:

- `transfer_alignment` composes warps in the correct order (#77).
- `landmark_register` / `detect_and_register` return identity warps instead of zeros on
  inconsistent input (#78).
- TSRVF pole and Schild's ladder transports are correct (#79).
- `joint_gauss_model` samples the full joint covariance; `gauss_model` and
  `joint_gauss_model` build samples with the inverse warp (#80).
- `elastic_align_pair_multires` refinement never increases the objective and honours
  `lambda` (#81).
- `wcr` / `wnet` map `beta_t` through the DWT adjoint (Symmetric and odd-length Periodic) (#82).
- `continuous_registration` reports a per-curve `termination`; `converged` is true only on
  genuine convergence (#83).
- `itp_two_pop` permutes both groups (it permuted only group B) and excludes all-zero basis
  functions from the adjustment.
- Automatic `balance_c` in joint elastic FPCA / `jfpca_fit` no longer collapses to
  c ≈ 0; it minimises the SRSF reconstruction error as fdasrsf does (#84).
- Corrected journal venues in the exp-family registration and changepoint citations (#85).
- New (#76): `elastic_local_difference_test`, `scb_two_sample_band`,
  `itp_two_pop_regions`, `itp_pointwise_pvalues`, `fdars_core::regions`.

Detailed entries follow.


### Added
- **Localised group differences (GH #76).** `alignment::elastic_local_difference_test`
  aligns all curves label-free to one Karcher mean (`karcher_mean_with_config`,
  `WarpOptimConfig`), then runs a local two-sample test on the aligned curves
  (amplitude) and on the warps (phase: `γ(t) − t` or `ψ = √γ'`), returning grid
  regions `[t_start, t_end]` with direction (A above/below B; A earlier/later via
  `LocalDifferenceTest::timing`) and adjusted p-values (ITP, default) or the band
  (SCB). Config `LocalDifferenceConfig`; result `LocalDifferenceResult`.
- `inference::scb_two_sample_band` → `ScbTwoSampleBand` exposes the difference band
  (`estimate`, `lower`, `upper`, `half_width`, `critical_value`) and its regions;
  `scb_two_sample_test` is unchanged (bit-identical, shares the band core).
- `inference::itp_pointwise_pvalues` (`ItpDomainMapping::{Dominant, Support}`) maps
  B-spline ITP adjusted p-values to the grid (fdatest's nearest-component
  convention on fdars's basis); `inference::itp_two_pop_regions`
  (`ItpRegionConfig`, `ItpRegionsResult`) returns directed regions with
  adjusted p < α. ITP closure validated against R `fdatest` 2.1.1 `ITP2bspline`
  (`pval.matrix` and `corrected.pval` reproduced exactly).
- New shared module `regions` (`DifferenceRegion`, `difference_regions`);
  `significant_regions`, `significant_regions_from_se`, `SignificantRegion`,
  `SignificanceDirection` moved there and re-exported unchanged from `explain`
  (these types now also derive serde under the `serde` feature).

### Fixed
- **Automatic `balance_c` in joint elastic FPCA no longer collapses to c ≈ 0 (#84).**
  `joint_fpca`, `joint_fpca_from_alignment`, `jfpca_fit` and everything built on them
  with `balance_c = None` (`elastic_pfi`, `veesa_pipeline`, elastic PCR / changepoint)
  used to minimise the residual variance of `[q | c·v]`, which shrinks with c and drove
  the search to the lower bracket end — the joint model then ignored phase. C is now
  chosen as in fdasrsf `jointFPCA` (`find_C`): minimise the reconstruction error of the
  original SRSFs from the rank-`ncomp` joint reconstruction (amplitude via the SRSF
  block, phase via shooting vector → warp), over `(0, round(max q_aug) + 1]`, by a grid
  scan plus golden-section refinement. On a pure phase-shift example fdars now selects
  c = 4.0 (fdasrsf 2.7.5: 4.0) and the first joint score has |corr| 0.99 with the shift
  (was c ≈ 3e-4, |corr| 0.42). **Numeric output changes** whenever `balance_c = None`;
  explicit `Some(c)` is unchanged.
- Literature citations (#85): Wrobel et al. 2019 is *Biometrics* 75(1):48–57 (not
  *JCGS*), Gertheiss, Goldsmith & Staicu 2017 is *Computational Statistics & Data
  Analysis* 105:46–52 (not *Stat*), Tucker & Yarger is 2024 (*Environmetrics* 35(1)).
- `alignment::tsrvf_transform_with_method` / `tsrvf_from_alignment_with_method`:
  the Schild's and pole ladder transports were mis-constructed — `PoleLadder`
  returned exactly 0 and `SchildsLadder` exactly 2× the `LogMap` tangent vectors.
  Both ladders now follow the standard one-rung constructions (Lorenzi & Pennec
  2014); the pole ladder matches closed-form sphere parallel transport to
  round-off, Schild's ladder converges at third order, and all three TSRVF
  methods now agree (the transported vector lies on the geodesic). Ladder
  `tangent_vectors` change accordingly (intentional; `LogMap` unchanged) (GH #79).
- `landmark::landmark_register` / `detect_and_register` returned all-zero
  `gammas` (not a valid warp) without an error on inconsistent input (`n == 0`,
  `m == 0`, `argvals.len() != m`, `landmarks.len() != n`); they now return identity
  warps on `[argvals[0], argvals[last]]` alongside the unchanged curves. Signatures
  are unchanged (a fallible variant would be a breaking change) (GH #78).
- `alignment::transfer_alignment` composed the bridge and within-target warps in the
  wrong order (`γ_b∘γ_i`); the total warp is now `γ_i∘γ_b`, which is what maps
  `f_i` onto the source mean (`f_i∘γ_i ≈ μ_T`, `μ_T∘γ_b ≈ μ_S`). The orders only
  coincide for commuting warps, so results change for multi-feature curves
  (`gammas`, `aligned_data`, `distances`; intentional) (GH #77).

- `wavelet::wcr` / `wavelet::wnet` (GH #82): `beta_t` is now the adjoint of the DWT
  analysis operator applied to `coeff_weights`, so `intercept + Σ_t x(t)·β(t)`
  reproduces `fitted_values` under every boundary mode. Previously β(t) was the
  inverse DWT, which is only the adjoint when the transform is orthogonal; with
  `BoundaryMode::Symmetric` β(t) was shrunk by ≈ 2⁻ˡᵉᵛᵉˡ (and periodic mode with odd
  per-level lengths was slightly off). Fits, `fitted_values`, `coeff_weights`,
  `intercept` and `predict` are unchanged; periodic even-length `beta_t` is
  bit-identical.
- `inference::itp_two_pop` permutation null relabelled only group B (group A kept
  its observed rows), inflating permutation statistics and destroying power; both
  groups are now relabelled as in `fdatest` (`coeff[sample(n), ]`). The B-spline
  components whose basis function vanishes on the grid (two per extended-knot
  basis; identically-zero coefficients) are now excluded from the interval-wise
  closure and reported with adjusted p-value 1.0 — they carried no information
  and diluted every interval containing them. `itp_two_pop` numeric results
  change accordingly (intentional; Fourier ITP is affected only by the
  permutation fix).
- `alignment::joint_gauss_model` (GH #80) sampled the joint amplitude/phase
  scores from a *diagonal* Gaussian, dropping the amplitude–phase
  cross-covariance it is documented to preserve; it now samples
  `N(mean, Σ)` with the full sample covariance of the joint score matrix (PSD
  square root, robust to rank deficiency), equivalent in distribution to jfPCA
  sampling. Both `joint_gauss_model` and `gauss_model` also composed the sampled
  amplitude with the sampled alignment warp `γ` instead of `γ⁻¹`
  (`aligned = f ∘ γ` ⇒ `f = aligned ∘ γ⁻¹`), mirroring the phase and reversing
  any amplitude–phase correlation (fdasrsf 2.7.5 has the same flip: corr −0.99
  on the issue's data, +0.99 with `γ⁻¹`). Samples now use `γ⁻¹`; the returned
  `warps` are unchanged (alignment convention). Sampled curves change for both
  functions (intentional).
- `alignment::elastic_align_pair_multires` (GH #81): the gradient-refinement
  stage took fixed-size finite-difference coordinate steps with no descent
  check, so it *increased* the elastic distance of the coarse-DP warp (issue,
  m = 400: 0.354 → 0.639 with defaults, ≈ 2.7 with 40 steps of 0.1), and it
  ignored `lambda`. Refinement now minimises the penalised objective
  `‖q₁ − SRSF(f₂∘γ)‖² + λ Σ (Δγ/Δt − 1)² Δt` with per-coordinate backtracking,
  accepting only strict decreases, so it never worsens the coarse warp
  (same example: 0.354 → 0.179). Results with `n_refine_steps > 0` change
  (intentional).
- `alignment::continuous_registration` (GH #83) reported `converged = true`
  whenever the Levenberg–Marquardt step search stalled (including when
  candidate steps were rejected by the coefficient limit), so `converged` did
  not mean the tolerance was met (e.g. `tol = 0` reported convergence). A stall
  now reports `converged = false` unless the criterion has been reduced to
  `≤ tol ×` its starting value (zero-residual fits at round-off level). New
  `ContinuousRegistrationResult::termination` gives the per-curve reason
  (`ContinuousRegistrationTermination::{Converged, Stalled, CoefLimit,
  MaxIter}`). Fitted warps, coefficients and criteria are unchanged.

## [0.48.0] - 2026-11-26

**Alignment & registration release.** Closes the alignment gap analysis backlog
(GH #42–#62, tracking #63) and its caveat follow-ups (GH #64–#75). Additive and
non-breaking with respect to public API signatures (new fields only on
`#[non_exhaustive]` configs/results; existing defaults produce bit-identical
results, proven by hash tests recorded on the pre-change code); no new crate
dependency. One intentional numeric change: the Bayesian group alignment
template-band centring fix (GH #64, see *Fixed* below).

Highlights:
- **Elastic engine:** Riemannian L-BFGS warp optimiser and in-objective penalties
  (#42/#43), configurable DP neighbourhood / DP2 cost / `scl` refinement (#49),
  exact DP pruning now on by default (~1.4–1.6× faster, bit-identical; #66),
  RBFGS for curve shapes, N-d, landmarks, robust Karcher, closed curves, band
  support and a unified λ scale (#65/#67).
- **Registration methods:** iterative and landmark shift (#46), Ramsay–Li
  continuous registration incl. periodic (#47/#72), affine/dilation warps and
  warp classes in `align_cluster_fd` (#50), exponential-family registration
  with variational-EM and two-step GFPCA (#60), Tang–Müller pairwise
  synchronisation (#61), sparse/irregular elastic curves (#53).
- **Shape analysis:** R^d curve shape space with rotation/scale/closed contours
  (#48), downstream TSRVF/depth/boxplot/outliers/CI (#54), general (a,b)
  elastic metrics incl. closed curves and the exact piecewise-linear distance
  (#59/#68), fdasrvf-compatible model-based shape CI (#71).
- **Inference & UQ:** Bayesian group alignment (pCN + infHMC, parallel
  tempering; #52/#64/#69), split-conformal amplitude/phase sets for partially
  observed curves incl. simultaneous bands, bandwidth tuning and fragments
  (#51/#72), amplitude/phase PERMANOVA test (#62), elastic boxplots and DP-means
  (#55).
- **DTW family:** warping paths, windows, soft-DTW alignment matrix, GAK
  triangular kernel (#44), DBA and DTW k-means (#45), the aeon elastic-distance
  family (#57), lower bounds + EAPrunedDTW + exact k-NN (#58/#73), multivariate
  series and shape-DTW (#73).
- **Quality:** rustdoc `-Dwarnings` clean, pmat CI pin 3.45.1 with 0 violations
  (#75), fdasrvf goldens regenerated with 2.6.0 (#74).

Detailed per-item entries follow.


**fdasrvf golden values regenerated with 2.6.0 (GH #74 ALN-CAV).** Tests only; no
library code or numeric change.

### Changed

- The R fdasrvf goldens of the curve-shape depth/box plot (#54) and SRSF smoothing (#56)
  tests, first generated with fdasrvf 2.5.0, are regenerated with CRAN fdasrvf 2.6.0 (the
  >= 2.5.1 pin). `curvebox_data` and `smooth.data` are bit-identical; `curve_depth` moved
  (amplitude <= 3.5e-4, phase up to 1.2e-2) through 2.5.1's DP changes and unit-norm
  `gam_to_psi`. Phase depths now agree with fdars to 1.0e-2 (was 2.2e-2), so a numeric phase
  bound is added; the amplitude depth bound tightens 3e-3 -> 2.5e-3 and the box plot distance
  bound 1e-12 -> 5e-14. `SrsfSmoothing::SmoothingSpline` is now compared pointwise with the
  real 2.6.0 `f_to_srvf(smooth = TRUE)` (L2 distance 2.7e-3).

**pmat version drift (GH #75 ALN-CAV).** Internal refactor + CI tooling only; no public API
or numeric change.

### Changed

- CI pmat pin bumped 3.18.0 → 3.45.1 so local and CI quality gates agree; the no-op
  `--fail-on-violation` flag is dropped (3.32+ exits non-zero on blocking violations by
  default) and the installed-version check compares only the first `pmat --version` line.
- Decomposed the 9 functions pmat 3.45 flagged for cognitive complexity
  (`ClassifFit::predict_from_scores`, `CorrelationMatrixSpace`/`SphericalSpace`
  `weighted_frechet_mean`, `Lfd::apply`, `MfpcaResult::project`, streaming BD,
  `RollingReference::push`, and a soft-DTW test oracle) into private helpers. Outputs are
  bit-identical: FNV-1a fingerprints of every output bit were recorded on the unmodified code
  before the refactor and are pinned in tests.

**Missing options for continuous registration and partial-curve conformal (GH #72 ALN-CAV).**
Opt-in; default results are bit-identical (FNV-hash tests pinned before the change).

### Added

- `ContinuousRegistrationConfig::periodic` (default `false`): R `register.fd(periodic = TRUE)`.
  A free time shift `δᵢ` is estimated jointly with `Wᵢ` (R's use of the first W coefficient);
  curves are registered as `yᵢ(hᵢ(t) + δᵢ)` on their periodic extension (natural cubic spline
  over three concatenated periods), with the exact shift gradient. The shift is returned in
  the new `ContinuousRegistrationResult::shift`; returned warps are `hᵢ + δᵢ` as R's `warpfd`.
  Golden-tested against R fda 6.3.0 (Fourier `yfd`, both criteria): criterion ≤ R's,
  shifts within 6e-4 of R's.
- `ContinuousRegistrationConfig::r_defaults()`: R's default W basis (2 linear B-splines,
  `lfd_order = 0`, `iterlim = 20`, `crit = 2`); golden-tested against
  `register.fd(..., WfdParobj = NULL)`. `ContinuousRegistrationConfig::default()` is unchanged.
- Partial-curve conformal (`conformal::partial`): **simultaneous amplitude bands**
  (`PartialConformalConfig::band = PartialAmplitudeBand::Simultaneous`) from the max-type score
  `sup_t |Y − Ŷ|/σ(t)` with `σ` from `PartialBandScale::{Constant, TrainingSd, Custom}`; the band
  `ĉ ± Rσ` provably contains the full-conformal set, so `P(Y(t) ∈ band ∀t) ≥ 1 − α` in finite
  samples (`PartialConformalPrediction::amplitude_radius`). Pointwise stays the default.
- **Held-out bandwidth tuning**: `PartialConformalConfig::tuning_fraction` reserves a seeded part of
  the calibration curves, on which `h` minimising the mean leave-one-out band width is selected
  (candidates `bandwidth_candidates` or distance quantiles); `partial_conformal_select_bandwidth`
  exposes the selector and `PartialBandwidthSelection` reports it. Since `h` depends on the tuning
  curves only, coverage stays exact (the paper's same-data Liang–Zhu–Foygel Barber rule has no
  closed form for the affine full-conformal scores). On the simulation model it roughly halves the
  band width (0.30 → 0.16 at α = 0.2, n = 60) at nominal coverage.
- **Fragmented / sparse observation**: `partial_conformal_predict_observed` with
  `PartialObservation::{Prefix, Fragments, Sparse}` — fragments use the paper's length-weighted
  product distance, sparse points the Euclidean distance of (interpolated) values; every fragment
  is located in the template with `elastic_partial_match` (`fragment_registrations`).
- New model fields `tuning_indices`, `tuning_data`, `tuning_aligned`, `training_sd`. Validated by
  exact leave-one-out rotation counts (simultaneous, fragments, sparse), a brute-force containment
  check of the simultaneous bound, a public-API recomputation of the tuning criterion and seeded
  Monte-Carlo coverage (simultaneous 0.81–0.87, sparse/tuned pointwise 0.81–0.83 at 1 − α = 0.8).

**Parallel tempering for Bayesian group alignment (GH #69 ALN-CAV).** Opt-in; default pCN
and infHMC results are bit-identical (FNV-hash tests pinned before the change).

### Added

- `BayesianGroupConfig::n_temperatures` (default 1 = off) and `pt_min_inv_temp` (default 0.1):
  parallel tempering inside each chain of `bayesian_align_group` (either sampler). Replica `k`
  targets `L^{β_k}·prior`, `β_k = β_min^{k/(K−1)}`; every sampler step (pCN ratios, infHMC
  kinetic scale, Gibbs template and σ²) is tempered, adjacent replicas exchange states with
  exact Metropolis–Hastings acceptance (even/odd pairing) and only `β = 1` is reported.
  `BayesianGroupChain::swap_acceptance` reports per-pair exchange rates. On the 5-curve
  problem where plain infHMC leaves a chain in a poor mode (σ² 0.66 vs 0.22, R̂(σ²) 3.4; stuck
  for 4 of 6 seeds) 6 replicas put every chain in the good mode (R̂(σ²) ≤ 1.002) at ≈ 3× the
  run time, with equal or better ESS per draw. Validated against quadrature of the tempered
  warp conditional and against plain infHMC / long pCN posterior moments.

### Documentation

- `bayesian_group` module docs: "Multimodality" — reading `rhat_sigma2`, `mode_spread`,
  `multimodal_curves` and per-chain log-likelihoods, when a chain may be discarded, and how to
  size the tempering ladder from `swap_acceptance`. Independence / pCN jumps mixed into infHMC
  were evaluated and not added (unreliable escape, see the quick-task summary).

**DTW family gaps (GH #73 ALN-CAV).** Additive only: every existing function returns
bit-identical results (the multivariate variants with one channel reproduce the univariate
ones bit-for-bit, pinned by tests).

### Added

- **Multivariate (multichannel) series** for the DTW family — one `d × m` `FdMatrix` per
  series (channels as rows, aeon's `(n_channels, n_timepoints)` layout), collections as
  `&[FdMatrix]`, with aeon / tslearn's dependent semantics (squared Euclidean cost across
  channels): `dtw_distance_multivariate`, `dtw_path_multivariate`,
  `dtw_pairwise_distance_multivariate`; `dtw_barycenter_averaging_multivariate`
  (`DbaMultivariateResult`, new `DbaInit::CustomMultivariate`, variable-length series with
  tslearn's `nanmean` initialisation); `dtw_kmeans_multivariate`
  (`DtwKMeansMultivariateResult` + `predict`, new `DtwKMeansInit::CentroidsMultivariate`);
  and `<name>_{distance,pairwise_distance,cost_matrix,alignment_path}_multivariate` for the
  whole aeon elastic family (DDTW, WDTW, WDDTW, ADTW, ERP, EDR, TWE, MSM with aeon's
  `independent` per-channel sum / dependent vector cost, LCSS). Golden-tested against aeon
  1.6.0 and tslearn 0.10.0 (`dtw_path`, `dtw_barycenter_averaging`, `TimeSeriesKMeans`).
- **Shape DTW** (Zhao & Itti 2018, aeon `shape_dtw_*`): `shape_dtw_distance`,
  `shape_dtw_pairwise_distance`, `shape_dtw_cost_matrix`, `shape_dtw_alignment_path` (+
  `_multivariate`), with `reach` and `ShapeDtwDescriptor` — `Identity` (aeon's default) plus
  sktime's `Paa`, `Dwt`, `Slope` and `Derivative` descriptors. Golden-tested against aeon
  1.6.0 (other descriptors via sktime 1.3.0 transformers fed to aeon as precomputed
  transformations).
- **Exact DTW k-NN**: `dtw_k_nearest_neighbors(queries, references, k, p, window)` →
  `DtwKNearestNeighbors` (per-query indices / distances ordered by `(distance, index)`), the
  LB_Keogh → LB_Kim → LB_Webb → EAPrunedDTW cascade of `dtw_nearest_neighbor` with the k-th
  best distance as cutoff; equals brute force exactly. `dtw_nearest_neighbor` is now its
  `k = 1` case — indices, distance bits and pruning statistics pinned unchanged.
- **DTW lower bounds** `lb_improved` (Lemire 2009, `p ≥ 1`) and `lb_enhanced` (Tan, Petitjean
  & Webb 2019, `v` bands), for every `DtwWindow` and unequal lengths; validated against
  Lemire's `lbimproved` C++ (p = 1) and Tan et al.'s `LbEnhanced` Java code (p = 2), and
  `LB_Keogh ≤ LB_Improved ≤ DTW`, `LB_Enhanced ≤ DTW` on thousands of random pairs.

**fdasrvf-compatible model-based shape CI for R^d curves (GH #71 ALN-CAV).** Additive; the
default `CurveShapeCiMethod::Bootstrap` path of `curve_shape_confidence_interval` is unchanged.

### Added

- `CurveShapeCiMethod { Bootstrap (default), ModelBased }` and the `CurveShapeCiConfig`
  fields `method`, `n_components` (fdasrvf `no`, 5), `n_samples` (`Nsamp`, 100) and
  `n_warp_components` (5). `ModelBased` ports fdasrvf 2.6.0 `shape_CI` / `sample_shapes`:
  Karcher median → zero-mean Gaussian on the leading shape-PCA directions of its shooting
  vectors → geodesic shooting (exact step for open curves, fdasrvf's 4-step projected and
  parallel-translated shooting for closed contours) → random warps from the horizontal FPCA
  of the median's warps (if `reparam`) and von Mises rotations (if `rotation`, planar only)
  → elastic box plot of the posed samples with `alpha = 1 − confidence_level`.
- `CurveShapeCiResult::model: Option<CurveShapeModelCi>` with fdasrvf's `Q1a` / `Q3a`
  (`q1a`, `q3a`), the box plot, the PCA, the sampled scores, unposed / posed samples and
  their SRVFs, warps and rotations. Validated against fdasrvf 2.6.0 on RNG-independent
  quantities (median shape, covariance eigenvalues) and on sample-distance moments.

**(a,b) elastic metrics: closed contours, exact piecewise-linear distance, branch search
(GH #68 ALN-CAV).** Additive; every SRVF result and every open-curve `(a,b)` result with the
default `branch_search = false` is bit-identical (the λ = 1 closure path dispatches to the
existing SRVF projector).

### Added

- `CurveShapeConfig::closed = true` now works with `CurveShapeMetric::Elastic { a, b }` in
  every `curve_shape_*` function (align/distance/matrix, Karcher mean/median, covariance,
  PCA, TSRVF, depth, outliers, box plot, CI). Closure condition in F-space: the curve rebuilt
  from `F` has displacement `(4b²)⁻¹ ∫ |F|² e^{iφ/λ}` (`φ` the lifted `arg F`, λ = a/(2b));
  transforms are projected onto `{∫ |F|² e^{iφ/λ} = 0}` by Gauss–Newton along its L²
  gradients `b_x = 2cos(φ/λ)F − λ⁻¹sin(φ/λ)iF`, `b_y = 2sin(φ/λ)F + λ⁻¹cos(φ/λ)iF`, and the
  Karcher tangent spaces use these normals. Seed search as for the SRVF.
- `ab_closure_residual(f, a, b)` and `ab_project_closed(f, a, b)` (public helpers; `a = 1,
  b = 1/2` = `closure_residual` / `project_closed_srvf`).
- `CurveShapeConfig::branch_search` (default `false`): with the elastic metric and
  `rotation = false`, also try the relative F-branches `e^{±2πiλ}` of `β2` (initial tangents
  on opposite sides of the `±π` cut) without rotating the curve.
- `ab_elastic_distance_pl(c1, c2, a, b)` / `ab_elastic_match_pl` → `AbPlMatching`: exact
  `(a,b)` elastic distance (modulo translation and reparametrisation) between piecewise-linear
  curves in R^d, with the optimal generalised matching — Bauer et al. (J. Nonlinear Sci. 2024)
  §4.1 via the Lahiri–Robinson–Klassen P/N-segment structure: vertex longest-path DP, P-segment
  rays swept by initial slope in straightened coordinates, `O(N1²N2²(N1+N2))`.

**Bayesian group alignment band calibration (GH #64 ALN-CAV).** One fix to the posterior
summaries of `bayesian_align_group`; the chains, warp / σ² summaries and every
`center_draws = false` result are bit-identical (FNV-hash tests pinned on the previous commit).

### Fixed

- `bayesian_align_group` with `center_draws = true` (the default): the re-centred template
  draws (`template_srsf*`, `template*`, `template_srsf_draws`, per-chain `template_srsf_mean` /
  `mode_template_srsf`) warped the *linear interpolant* of the template's grid values by the
  centring warp; its chord error biased every draw and shifted the template bands off the
  truth. The B-spline template is now evaluated exactly at the centring warp. On data simulated
  from the model (40 data sets × 4 chains, infHMC) template-band coverage at nominal 95% went
  from 0.899 ± 0.012 to 0.945 ± 0.008 (SRSF noise 0.01) and from 0.827 ± 0.014 to
  0.915 ± 0.011 (noise 0.1).

### Documentation

- `bayesian_group` module docs: "Calibration of the credible bands" — in-model coverage study
  (warps 0.92–0.96, template 0.91–0.95 for both samplers: the samplers are calibrated), the
  remaining misfit (pointwise interpolated-SRSF pseudo-likelihood under-estimates σ² by
  0.90× at noise 0.1, 0.74× at 0.3; function-space noise is not iid SRSF noise — 0.83–0.87
  warp coverage in the original study), the `beta0` floor `≈ 2β₀/(nT)` on σ², and why raw
  (`center_draws = false`) warp bands over-cover. A function-space likelihood option was not
  added. Coverage tests tightened (short f-noise study > 0.85, long > 0.80) and new in-model
  calibration tests (short + `#[ignore]` long study).

**RBFGS optimiser coverage: N-d, landmarks, robust Karcher, band semantics, λ scale (GH #67
ALN-CAV).** Additive and non-breaking: defaults (and the default RBFGS path) are bit-identical
(FNV-hash tests recorded before the change); no new crate dependency.

### Added

- `_with_config` entry points taking a `WarpOptimConfig` (RBFGS, the DP options `nbhd_dim` /
  `dp_scl` / `dp_cost` / `dp_prune`, `L2Psi`, band, λ conversion):
  `elastic_align_pair_nd_with_config`, `elastic_distance_nd_with_config`,
  `karcher_mean_nd_with_config` (R^d shared warp; RBFGS data term summed over coordinates),
  `elastic_align_pair_constrained_with_config` (landmarks: segmented DP, then per-segment RBFGS
  on the affinely mapped segment with the global penalty restricted to it — landmarks hit exactly),
  `karcher_median_with_config`, `robust_karcher_mean_with_config`, `align_to_target_with_config`,
  `karcher_mean_closed_with_config`.
- `WarpOptimConfig::band_frac` (default 0 = off): Sakoe–Chiba band for every `_with_config` entry
  point. DP: index corridor (equals `*_banded`). RBFGS: banded input-grid DP seed, unconstrained
  RBFGS, pointwise projection `|γ(t) − t| ≤ b` and the better of projected RBFGS / seed — always
  within the band and never worse than the banded DP. Rejected by curve shapes and landmarks.
- `WarpOptimConfig::lambda_scale: WarpLambdaScale` (`Native` default, `Dp`, `Fdasrsf`) and
  `WarpOptimConfig::rbfgs_lambda_factor`: exact DP ↔ RBFGS λ conversion
  `λ_rb = φ·λ_dp`, `φ = scl·‖q1‖‖q2‖/(‖q1ᶠ‖‖q2ᶠ‖)` for 1-D (`φ = 1 + O(1/m)`), `scl/(e1e2)` for
  curve shapes, total-norm form for the R^d shared-warp DP; derivation in the `WarpLambdaScale`
  docs.

### Changed

- The RBFGS coarse-DP seed honours `nbhd_dim` / `dp_scl` / `dp_cost` / `dp_prune` (1-D, R^d,
  curve shapes); with the default options it is unchanged.

**Elastic DP residual floor: diagnosis + refined warp optimisers for curve shapes (GH #65
ALN-CAV).** Additive and non-breaking: defaults are bit-identical (FNV-hash tests recorded before
the change); no new crate dependency.

### Added

- `CurveShapeConfig::warp_optim: WarpOptimConfig` — warp optimiser of every `curve_shape_*`
  function (pairwise, distance matrices, Karcher mean/median/PCA, TSRVF, depth, outliers, box plot,
  CI; open and closed curves, SRVF and `(a,b)` metrics): `WarpOptimMethod::Rbfgs` (Riemannian
  L-BFGS summed over coordinates) or the DP options `nbhd_dim` / `dp_cost` / `dp_scl` / `penalty`.
  Default = the classic 35-move DP. The penalty weight stays `CurveShapeConfig::lambda`
  (`warp_optim.lambda` must be 0).
- `elastic_align_pair_closed_with_config` / `elastic_distance_closed_with_config` — 1-D closed
  (periodic) alignment with a configurable optimiser (shift search and final alignment).
- serde derives for `WarpOptimConfig`, `WarpOptimMethod`, `WarpObjectivePenalty`, `DpEdgeCost`
  (`serde` feature).

### Notes

- Diagnosis: the DP restricts `γ'` to the slopes `{dr/dc : dr, dc ≤ nbhd_dim}`, so `d(β, β∘γ)` has
  a grid-independent floor (SRVF ≈ 0.0186 for m = 81…321; `nbhd_dim = 10` + linear cost ≈ 0.011);
  the resampling/quadrature floor with the exact warp is O(h) (0.0018 → 0.00046). RBFGS with
  `align_iter ≥ 4` reaches that floor (0.0019 → 0.00051); with the default `align_iter = 2` the
  unconverged rotation ↔ warp alternation leaves ≈ 0.002 (hidden below the DP floor).
  Recommended: `warp_optim.method = Rbfgs` + `align_iter = 4`.

**Exact DP pruning on by default (GH #66 ALN-CAV).** Behaviour-preserving and non-breaking: every
result is bit-identical (FNV-hash tests recorded on the unpruned code); no signature change, no new
crate dependency.

### Changed

- `WarpOptimConfig::dp_prune` now defaults to `true` (was `false`). Set it to `false` to run the
  unpruned reference fill.
- The shared elastic DP engine now prunes in the classic paths too — `elastic_align_pair`
  (+ `_banded`, `_penalized`, `_constrained`, `_with_landmarks`, `_multires`), `elastic_distance`,
  the self/cross distance matrices, `karcher_mean` (+ `_with_band`/`_banded`), closed-curve
  alignment, R^d (`elastic_align_pair_nd`, `karcher_mean_nd`), planar `curve_shape_*`, partial
  matching, geodesics, the RBFGS coarse DP start and every downstream user of the DP (elastic
  regression, conformal, FPCA, …). Pruning skips a predecessor whose accumulated cost already
  reaches the target's best; it is exact whenever every edge cost is non-negative, so it is applied
  only when `λ ≥ 0` and the grid is finite and strictly increasing (a new internal gate
  `dp_prune_is_exact`); a negative or NaN `λ` is never pruned.
- Speed (criterion `--quick`, same build, pruned vs `dp_prune = false`): pair alignment m = 100
  6.5 → 4.2 ms (1.5×), m = 200 26.7 → 16.3 ms (1.6×); `karcher_mean` n = 20, m = 50
  87.5 → 60.7 ms (1.4×). The `dp_options` bench rows are renamed (`default` = pruned,
  `*_unpruned` = reference) and `karcher_mean/n20_m50_unpruned` is added.

**Permutation test of group amplitude and phase differences (GH #62 ALN-PHTEST).** Additive and
non-breaking (new modules `alignment::phase_amplitude_test` and `inference::permanova`; existing code
untouched apart from re-exports); no new crate dependency.

### Added

- `alignment::elastic_phase_amplitude_test` (+ `PhaseAmplitudeTestConfig`, `PhaseAmplitudeTestResult`,
  `AmplitudeMetric`) — tests H0 "no group difference" (2+ groups) separately for amplitude, for phase
  and (optionally) jointly in the elastic quotient space. All curves are aligned jointly and
  label-free to their Karcher mean (so permuting labels with fixed distance matrices is an exact test
  under exchangeability); amplitude distances are pairwise elastic distances (default) or L² between
  template-aligned SRSFs, phase distances are Fisher–Rao geodesics `arccos⟨ψᵢ, ψⱼ⟩` between the warps,
  and the joint distance combines both scale-free. Each is tested with a PERMANOVA pseudo-F and a
  seeded permutation p-value (`seed + k`, parallel over permutations, identical with or without the
  `parallel` feature). Returns statistics, p-values, both distance matrices and the alignment.
- `inference::permanova` (+ `PermanovaResult`) — one-way PERMANOVA (Anderson 2001) on any symmetric
  distance matrix; pseudo-F, sums of squares and R² match R `vegan` 2.7.8 `adonis2` to 1e-10, and the
  p-value uses vegan's tie tolerance `F* ≥ F − √ε`.

**Tang–Müller pairwise curve synchronisation (GH #61 ALN-WFDA).** Additive and non-breaking (new
module `alignment::wfda`; existing code untouched apart from re-exports); no new crate dependency.

### Added

- `alignment::pairwise_synchronization(data, argvals, &WfdaConfig) -> WfdaResult` — port of R
  fdapace 0.6.0 `WFDA` (Tang & Müller 2008, Biometrika): per curve, penalised monotone
  piecewise-linear (`nknots` 1–7) or random-search pairwise warps to a seeded random subset of
  partners (`subset_prop`), truncated (cost ≤ 0.9 quantile) or inverse-cost-weighted averaging
  (`WfdaChoice`) into the inverse warp, inversion and registration; fdapace's data-driven default
  λ. `WfdaResult` returns warps, inverse warps, aligned curves, costs, λ and the partners /
  pairwise warps / pairwise costs. `WfdaCostMeasure::FdapaceLegacy` reproduces fdapace's pairwise
  cost, which indexes a single matrix element instead of the partner curve; the default
  `PairwiseFit` uses the intended data-fit cost. Golden-tested against fdapace 0.6.0 (warps within
  1e-4).

**Exponential-family registration with generalized FPCA (GH #60 ALN-EXPFAM).** Additive and
non-breaking (new module `alignment::expfam`; existing code untouched apart from re-exports); no new
crate dependency.

### Added

- `alignment::register_fpca` / `register_fpca_regular` — port of R `registr` 2.2.1
  `register_fpca` (Wrobel et al. 2019 Biometrics; Wrobel & Bauer 2021 JOSS, `fpca_type =
  "variationalEM"`): alternating likelihood-based registration with monotone cubic B-spline
  inverse warps (`kh` basis functions per curve) and variational-EM generalized FPCA of the
  registered data, for gaussian, binomial, gamma and poisson families (`ExpFamily`), irregular
  long-format input (`IrregFdata`, curve-specific grids), optional `Y_template`, and incomplete
  curves (`CurveIncompleteness::{Leading, Trailing, Full}` with endpoint penalty `lambda_inc`).
- `alignment::register_expfam` — one registration pass to the spline-GLM population mean
  (registr `registr` without an FPCA object); `ExpFamRegistration` (registered times, `hinv_beta`,
  inner knots, per-curve losses, gamma scales).
- `alignment::gfpca_variational` (+ `GfpcaConfig`, `GfpcaResult`) — registr `fpca_gauss` /
  `bfpca` (Jaakkola–Jordan variational bound for binary data) on irregular data; reproduces R to
  ~1e-7 given the same initial FPC coefficients (`psi_init`, `xi_init`).
- `alignment::evaluate_inverse_warp`, `RegisterFpcaConfig`, `RegisterFpcaResult`.
- `alignment::gfpca_two_step` and `RegisterFpcaConfig::fpca_type = FpcaType::TwoStep` — registr
  `gfpca_twoStep` (Gertheiss, Goldsmith & Staicu 2017), family-specific GFPCA for gaussian,
  binomial, gamma and poisson data, implemented natively (no mgcv / gamm4): P-spline GLM mean with
  GCV/UBRE, cross products smoothed by a tensor-product P-spline (`te(bs = "ps")`, mgcv's `np`
  reparameterisation) with GCV, latent transform, `nearPD`, eigen-decomposition on the rounded
  time grid (`GfpcaConfig::index_significant_digits`), and a P-spline + random-FPC-score GLMM
  (REML for gaussian, two-stage Laplace as lme4 `glmer` otherwise). Matches R to ≈ 1e-6
  (covariance, eigenvalues), 1e-7 (gaussian mean/scores) and ≲ 5e-4 (Laplace fits); usable in
  `register_fpca` end-to-end (re-registration to per-curve latent spline fits).
- `GfpcaConfig::npc_criterion` (`NpcCriterion { var_explained, min_component_share }`) — registr
  `npc_criterion` / `determine_npc` (both elements for the two-step GFPCA; the first, with
  registr's `Kt = 20`, for the variational EM).
- `GfpcaConfig::periodic` — periodic B-spline (`pbs::pbs`) template / FPC basis (registr
  `periodic = TRUE`).
- `RegisterFpcaConfig::warping = WarpingType::PiecewiseLinear2` and `prior_sd` — registr's
  two-knot piecewise-linear inverse warps on the scaled domain with optional normal priors
  (binary data).
- `GfpcaResult` gains `fpca_type`, `evalues_sum`, `variance_components`, `yhat`.
- Deviations (documented on the module): exact monotone reparameterisation + L-BFGS with analytic
  gradients for all families instead of `constrOptim` (losses ≤ R's on every curve where R's
  optimum is feasible); Rust RNG for the EM start; native GCV/UBRE, REML and Laplace optimisers
  instead of mgcv / lme4; the > 10⁷-row subsampling of the template GLM is not ported (memory
  guard, not needed).

**General (a,b) elastic metrics for planar curves (GH #59 ALN-ABMETRIC).** Additive and
non-breaking: new `CurveShapeConfig::metric` field (default `CurveShapeMetric::Srvf`, which keeps
every existing result bit-identical); no new crate dependency.

### Added

- `alignment::CurveShapeMetric` (`Srvf` | `Elastic { a, b }`) and `CurveShapeConfig::metric` —
  the Kurtek–Needham (SIAM J. Imaging Sci. 2020) first-order elastic metric
  `∫ a²⟨D_s h,N⟩⟨D_s k,N⟩ + b²⟨D_s h,T⟩⟨D_s k,T⟩ ds` for open planar curves, through the
  F-transform. All `curve_shape_*` functions (align/distance/distance matrix, Karcher
  mean/median, covariance, PCA, TSRVF, depth, outliers, box plot, bootstrap CI) accept it:
  reparametrisation by the shared DP (F transforms like an SRVF, `(F∘γ)√γ'`), rotation by
  F-space Procrustes (exact quotient over rotations and branches; curve rotation `ψ/λ`),
  scale on the unit sphere. Conventions follow geomstats 2.8.0 `ElasticMetric(a, b)`: SRVF is
  `a = 1, b = 1/2`; `k = 0` branch `θ(0) = atan2 ∈ (−π, π]`. Closed contours are not supported
  with the elastic metric (validated).
- `alignment::ab_transform(beta, a, b)` / `ab_transform_inverse(f, a, b)` — the F-transform
  `2b|c'|^{1/2}(c'/|c'|)^{a/(2b)}` and its inverse (left inverse for `a/(2b) ≤ 1`, right
  inverse for `≥ 1`). Validated against geomstats 2.8.0 (`FTransform`, `ElasticMetric.dist`).

**DTW lower bounds and exact 1-NN search (GH #58 ALN-LB).** Additive and non-breaking: new
`metric::dtw_lb` module; existing DTW code paths and results unchanged; no new crate dependency.

### Added

- `metric::dtw_lb` — `lb_envelope(x, radius)` (tslearn `lb_envelope`, Lemire streaming min/max),
  `lb_envelope_windowed(y, query_len, window)` (envelope under any `DtwWindow` / unequal lengths),
  `lb_keogh(query, &envelope, p)`, `lb_kim(x, y, p)`, `lb_webb(x, y, p, window)` (Webb &
  Petitjean 2021, generalised to every `DtwWindow`; `p ≥ 1`),
  `dtw_distance_early_abandon(x, y, p, window, cutoff)` (EAPrunedDTW, Herrmann & Webb 2021;
  bit-identical to `dtw_distance_windowed` when `≤ cutoff`, else `None`) and
  `dtw_nearest_neighbor(queries, references, p, window)` (exact 1-NN: LB_Keogh-ordered cascade
  LB_Keogh → LB_Kim → LB_Webb → EAPrunedDTW with cumulative LB_Keogh bound, parallel over
  queries; equals brute force in index and distance bits) with `DtwEnvelope`,
  `DtwNearestNeighbors`, `DtwSearchStats`. All bounds use the `dtw_distance_windowed`
  convention `Σ|x_i − y_j|^p` with no root (tslearn/dtaidistance report the square root).
  Golden-tested against tslearn 0.10.0, dtaidistance 2.5.1 and the authors' LB_Webb Java code.
- Bench `dtw_lb_benchmarks` (1-NN vs brute force).

**aeon elastic-distance family (GH #57 ALN-ELDIST).** Additive and non-breaking: new
`metric::elastic_family` module plus two new `DtwWindow` variants (`#[non_exhaustive]` enum);
existing variants, DTW / soft-DTW / DBA code paths and results unchanged; no new crate dependency.

### Added

- `metric::elastic_family` — DDTW, WDTW, WDDTW, ADTW, ERP, EDR, TWE, MSM and LCSS, each with
  aeon's four functions `<name>_distance`, `<name>_pairwise_distance` (self with `other = None`,
  or cross; parallel), `<name>_cost_matrix` and `<name>_alignment_path` (→ `ElasticDistancePath`).
  Parameter names and defaults follow aeon (`g`, `warp_penalty`, `epsilon`, `nu`/`lmbda`, `c`,
  `independent`); DDTW/WDDTW use aeon's Keogh–Pazzani average-of-slopes derivative (interior
  points only, length `n − 2`). Golden-tested against aeon 1.6.0 (distance, cost matrix,
  path; unequal lengths, Sakoe-Chiba fraction and Itakura windows) to 1e-10, cross-checked
  against tsdistances 0.1.9. Shared padded-lattice DP core.
- `DtwWindow::SakoeChibaFraction { window }` and `DtwWindow::ItakuraFraction { max_slope }` —
  exact ports of aeon's `create_bounding_matrix(window=…)` / `(itakura_max_slope=…)`; accepted
  by every windowed DP in the crate.

**Sparse / irregular elastic alignment and means (GH #53 ALN-SPARSE).** Additive and
non-breaking: new `alignment::sparse` module only (new config/result fields default to the
previous behaviour); no existing code path touched; no new crate dependency.

### Added

- `alignment::sparse_elastic_align_pair(&SparseCurve, &SparseCurve, &SparseAlignConfig)` →
  `SparseAlignmentResult` — elastic (SRV) alignment of two curves in R^d (d >= 1) observed at
  their own, differing point sets (R elasdics 1.1.3 `align_curves`, Steyer, Stöcker & Greven,
  Biometrics 2023): curves as polygons with piecewise-constant SRV, warp optimised at the
  observation points by coordinate-wise analytic maximisation; open and closed curves
  (periodic extension + starting-point pre-alignment).
- `alignment::sparse_elastic_mean(&[SparseCurve], &SparseElasticMeanConfig)` →
  `SparseElasticMeanResult` — elastic mean of sparse open curves with a linear
  (`SparseMeanType::Smooth`) or constant (`SparseMeanType::Polygon`) SRV spline on given knots
  (elasdics `compute_elastic_mean`), alternating a least-squares spline fit of the warped SRVs
  with per-curve alignment (parallel under `parallel`); `srv_eval` / `mean_curve` evaluators.
- `SparseCurve` (points `d × m` + optional parametrisation, arc length by default) and
  `sparse_curves_from_irreg(&IrregFdata)` for 1-D irregular functional data.
- Validated against elasdics 1.1.3 goldens (open/closed `align_curves` examples to 1e-12,
  polygon mean coefficients to 1e-9, smooth mean within optimiser tolerance) and invariants
  (collinear-point and reparametrisation invariance, mean of one curve on different grids,
  dense-grid limit vs `karcher_mean`). Deviations (documented): closed-curve distance taken
  before wrapping the warp (elasdics reports an overestimate after wrapping); exact spline
  integrals in the smooth mean.
- Closed sparse elastic means: `SparseElasticMeanConfig { closed, pen_factor, closure_steps }`
  (defaults `false`, `100`, `1`; open results bit-identical) — elasdics `fit_mean_closed`
  generalised from 2-D to any `d`: all-pairs starting-point pre-alignment, periodic SRV spline,
  penalised closedness via one Brent line search per iteration (port of R `optimise`) on the
  analytic closure-penalty gradient, final closure step; `closure_steps > 1` adds Gauss–Newton
  projections that close the mean to round-off. `SparseElasticMeanResult { closed,
  start_indices }` and `closure_residual()`. Validated against elasdics 1.1.3: closed polygon
  means (help-page spirals, noisy closed shapes) match coefficients, warps and closure residual
  to 1e-9; closed smooth means compared on the exact objective; invariants (start-point
  relabelling, reparametrisation, recovery from different grids/starts, 3-D).
- The open smooth-mean golden test now asserts optimiser-independent quantities (objective
  ≤ R's re-scored by the exact integrator, triangle-inequality distance bounds, a 5 %-of-norm
  mean-curve margin from R's `rel.tol = 0.1`) instead of near-limit coefficient tolerances.

**Bayesian group alignment (GH #52 ALN-BAYESGRP).** Additive and non-breaking: new
`alignment::bayesian_group` module only; `bayesian_align_pair` and every existing code path
unchanged; no new crate dependency.

### Added

- `alignment::bayesian_align_group(data, argvals, &BayesianGroupConfig)` →
  `BayesianGroupResult` — joint posterior sampling of all warps, the template SRSF and the
  SRSF noise variance (model of fdasrsf 2.7.5 / fdasrvf 2.6.0 `time_warping_bayes`):
  Fourier tangent-space warps on the Hilbert sphere, quadratic B-spline template, Z-mixture
  pCN updates for warps and template, exact inverse-gamma Gibbs step for σ², periodic
  re-centring. Multi-chain (`n_chains`, chain `k` seeded `seed + k`, parallel under
  `parallel`, bit-identical either way); pooled posterior-mean (ψ-mean) and median warps,
  pointwise credible bands for warps / template SRSF / template function, σ² interval,
  per-curve warp and template acceptance rates, per-chain modes (`BayesianGroupChain`:
  chain-mean warps, max-log-likelihood draw, traces), between-chain `mode_spread`, split-R̂
  for σ², log-likelihood and per-curve warps, full pooled draws. Defaults `init_dp` (start
  from DP alignment) and `center_draws` (summarise exactly re-centred draws) can be switched
  off for fdasrsf behaviour. Validated against fdasrsf 2.7.5 `time_warping_bayes`
  (posterior-mean warps within 0.06), scipy B-spline design matrix, hand-computed split-R̂,
  and distributional checks (recovery, coverage, noise → wider bands, R̂ ≈ 1, determinism).
- `BayesianSampler::InfHmc` (`BayesianGroupConfig::sampler`; default `Pcn` stays
  bit-identical, pinned by a hash test): infinite-dimensional, prior-preconditioned HMC for
  each curve's warp coefficients (fdasrsf 2.7.5 / fdasrvf 2.6.0 `time_warping_bayes_infHMC`,
  Beskos et al. 2011 splitting integrator, `1..=L` leapfrog steps, per-curve dual-averaging
  step sizes during burn-in) with the exact SRSF-likelihood gradient (validated by finite
  differences), plus an exact conjugate Gibbs draw of the template. Config fields
  `hmc_step_size`, `hmc_max_leapfrog`, `hmc_adapt`, `hmc_target_accept`, and
  `injective_warps` (truncate warps to `‖v‖ < π`; always on for infHMC). New diagnostics on
  `BayesianGroupResult`: `ess_sigma2`, `ess_log_likelihood`, `ess_warps` (Geyer ESS summed
  over chains), `warp_bimodality` (Sarle coefficient) and `multimodal_curves`;
  `BayesianGroupChain::warp_step_sizes`. On a two-curve problem at equal iterations infHMC
  reaches ESS/draw ≈ 0.3–0.5 (pCN 0.004–0.03) and R̂ ≈ 1.000 (pCN ≈ 2.5–4); its posterior
  moments match a 10⁶-iteration pCN run and exact 2-D quadrature within MC error.

**Conformal prediction for partially observed curves (GH #51 ALN-CONFPART).** Additive and
non-breaking: new `conformal::partial` module only; no existing code path changed; no new crate
dependency.

### Added

- `conformal::partial_conformal_fit(data, argvals, &PartialConformalConfig)` /
  `partial_conformal_fit_with_template` → `PartialConformalModel` — joint registration
  + split-conformal model of Wang, Kurtek & Zhang (JCGS 2026): random training /
  calibration split, Karcher-mean template on the training part, DP registration of
  the calibration curves (amplitude responses `f_i ∘ γ_i*`, phase responses `γ_i*`).
- `conformal::partial_conformal_predict(&model, observed_prefix, &cfg)` →
  `PartialConformalPrediction` — for a curve observed on `[t_0, s]`: partial registration
  onto the template (`elastic_partial_match`), a pointwise amplitude prediction band and a
  phase (warp) prediction set with finite-sample coverage `1 − α`, using leave-self-out
  Nadaraya–Watson neighbourhood smoothing over L² / SRSF / elastic prefix distances
  (`PartialPredictorDistance`). The amplitude full-conformal interval is computed exactly
  in closed form (affine scores) instead of a trial-value grid; the phase set is exact via
  `PartialConformalPrediction::phase_set_contains`, with a geodesic trial-family envelope
  and radius for display. Validated by the exact rotation (exchangeability) invariant and
  Monte-Carlo coverage at α ∈ {0.1, 0.2, 0.3}. Not implemented: the paper's
  efficiency-oriented bandwidth tuning and fragmented / sparse observation regimes.

**R^d curve downstream analyses (GH #54 ALN-NDDOWN).** Additive and non-breaking: the
`curve_shape` Karcher mean code path is unchanged (same alignment sweep, update and stopping
rule); no new crate dependency.

### Added

- `alignment::curve_shape_karcher_median` — Karcher (geometric) median of R^d curve shapes
  (fdasrvf `multivariate_karcher_mean(ms = "median")`: Weiszfeld tangent step, medoid start).
- `alignment::curve_shape_tsrvf(mean, curves)` → `CurveShapeTsrvfResult` — TSRVF /
  tangent-space coordinates of training or new curves at the Karcher mean (sphere log map,
  closure-normal projection for closed contours; reproduces `shooting_vectors` exactly), and
  `curve_shape_tangent_to_curve(mean, v)` for the inverse map.
- `alignment::curve_shape_depth(curves, cfg)` → `CurveShapeDepthResult` — amplitude / phase
  elastic depth of curves (fdasrvf `curve_depth`); agrees with fdasrvf 2.5.0 to 2.1e-3
  (amplitude) with identical depth rankings.
- `alignment::curve_shape_outlier_detection(curves, &CurveShapeOutlierConfig)` →
  `CurveShapeOutlierResult` — shape-distance outliers around the Karcher median / mean
  (`CurveShapeCentre`), reusing the `OutlierThreshold` Tukey / quantile rules.
- `alignment::curve_shape_boxplot(median, cfg)` / `curve_shape_boxplot_from_aligned` →
  `CurveShapeBoxplot` (`CurveShapeBoxplotConfig { alpha = 0.05, k_a = 1.0 }`) — port of fdasrvf
  `curve_boxplot` (median, quartile and `(1 − alpha)` curves, whiskers, outliers, extremes);
  golden-matched to fdasrvf 2.5.0 `curvebox_data` (distances to 1e-12, all indices).
- `alignment::curve_shape_confidence_interval(curves, shape, &CurveShapeCiConfig)` →
  `CurveShapeCiResult` — bootstrap confidence region of the Karcher mean shape (geodesic
  radius + pointwise bands of the aligned bootstrap means).

**Elastic box plots and DP-means (GH #55 ALN-BOX).** Additive and non-breaking: existing
functions return identical values (`PhaseBoxplot` gains two fields); no new crate dependency.

### Added

- `alignment::amplitude_boxplot_from_aligned` → `AmplitudeBoxplot` and
  `alignment::elastic_phase_boxplot` → `ElasticPhaseBoxplot`: ports of fdasrsf 2.7.5
  `ampbox` / `phbox` (median, quartile and `(1-alpha)` quantile functions chosen by the
  distance-to-median energy criterion, whisker distance `k_a · IQR`, outliers, extremes;
  phase median by the `SqrtMedian` Weiszfeld iteration on the Hilbert sphere). Configured
  by `ElasticBoxplotConfig { alpha = 0.05, k_a = 1.0 }`. Golden-matched to fdasrsf 2.7.5
  (distances, radii, quartile/outlier indices to 1e-10..1e-12).
- New-function classification (fdasrsf `ampbox.classify` / `phbox.classify`):
  `AmplitudeBoxplot::classify_srsfs`, `ElasticPhaseBoxplot::classify_warps` →
  `BoxplotClassification { distances, regions: Vec<BoxplotRegion>, sides: Vec<BoxplotSide> }`
  (`Central50` / `CentralAlpha` / `WithinWhiskers` / `Outlier`, Q1/Q3 side).
- `alignment::elastic_boxplots(data, argvals, lambda, &cfg)` → `ElasticBoxplots`: Karcher
  median alignment then both box plots; `ElasticBoxplots::classify(new_data, argvals)` aligns
  new functions to the fitted template and classifies them in both box plots.
- `PhaseBoxplot::classify_warps` for the band-depth phase box plot, plus the new
  `PhaseBoxplot::fence_lower` / `fence_upper` fields it uses (training warps are flagged
  exactly as in `outlier_indices`).
- `alignment::elastic_dpmeans(data, argvals, &DpMeansConfig)` → `DpMeansResult`: elastic
  DP-means clustering with alignment (fdasrsf 2.7.5 / fdasrvf 2.6.0 `dpmeans_align`), the
  number of clusters learned through the penalty `λ` (`penalty: None` = seeded k-means++
  heuristic). Cluster counts and labels match fdasrsf on a λ grid from 0 to 100.

**Alignment hygiene (GH #56 ALN-HYGIENE).** Additive and non-breaking; all defaults are
bit-identical (proven with pre-change FNV-1a bit-pattern hashes); no new crate dependency.

### Added

- `alignment::OutlierThreshold { TukeyFence { k }, Quantile }` and
  `ElasticOutlierConfig::threshold_method` (default `TukeyFence { k: 1.5 }`, the previous
  fixed fence). `Quantile` finally uses `ElasticOutlierConfig::alpha` (cutoff = empirical
  `(1 − alpha)` quantile of the elastic distances); `alpha` is now documented as having no
  effect under the default Tukey rule.
- `alignment::srsf_transform_smoothed(data, argvals, &SrsfSmoothing)` and
  `alignment::srsf_presmooth` — opt-in pre-smoothing before the SRSF transform:
  `SrsfSmoothing::None` (default, identical to `srsf_transform`), `BoxFilter { passes }`
  (fdasrvf `smooth.data`, golden-matched to fdasrvf 2.5.0) and `SmoothingSpline`
  (semantics of fdasrvf 2.5.1 `f_to_srvf(smooth = TRUE)`: per-curve GCV cubic smoothing
  spline).

### Performance

- Closed-curve rotation search (`elastic_align_pair_closed`, `elastic_distance_closed`,
  `karcher_mean_closed`): the target SRSF and Simpson weights are computed once instead of
  per candidate, and candidate rotations are evaluated in parallel —
  `elastic_align_pair_closed` m=50 37.7 → 17.1 ms, m=100 170.7 → 35.0 ms (new criterion
  bench `elastic_align_pair_closed`). Results unchanged.
- Elastic FPCA: the remaining per-curve loops (ψ conversion, sphere tangent mean,
  covariance build, score projection) dispatch via `iter_maybe_parallel!` above a work
  threshold with deterministic in-order reductions, the covariance is built from
  contiguous centred columns, and joint FPCA's balance search evaluates its two probe SVDs
  concurrently (`vert_fpca` n=100 m=50: 561 → 369 µs). Results bit-identical.
- `elastic_outlier_detection` computes its per-curve distances in parallel.

**Shift / dilation / affine warp registration + linear warp classes in `align_cluster_fd`
(GH #50 ALN-AFFINE).** Additive and non-breaking; `align_cluster_fd` defaults are
bit-identical (default warp class `Elastic` runs the unchanged elastic path); no new crate
dependency.

### Added

- `alignment::affine_registration(data, argvals, LinearWarpClass, ShiftTemplate,
  &AffineRegistrationConfig)` — registration with linear warps `h(t) = a·t + b`
  (`LinearWarpClass::{None, Shift, Dilation, Affine}`) to a re-estimated mean, fixed or
  closure template (reuses `ShiftTemplate` / `ShiftExtrapolation`), minimising
  `AffineMetric::{L2, NormalizedL2, Pearson}` (R fdacluster 0.4.2 definitions) on the full
  grid (`AffineDomain::Full`, default, with extrapolation) or on the warped-domain overlap
  (`AffineDomain::Overlap`, fdacluster); bounds = fdacluster `warping_options` (0.15, 0.15);
  deterministic grid search + golden-section / Nelder–Mead refinement; optional warp
  centring (mean dilation 1, mean shift 0). Returns `AffineRegistrationResult`.
- `alignment::affine_warp_curves` — apply `gᵢ(t) = fᵢ((t − bᵢ)/aᵢ)`.
- `clustering_advanced::AlignClusterWarp::{Elastic (default), None, Shift, Dilation,
  Affine}` with new sealed-config fields `AlignClusterConfig::warp_class` and
  `::linear_config`; `AlignClusterResult::affine_warps: Option<AffineWarps>` (per-curve
  dilations/shifts for linear classes). Linear classes run fdacluster-style k-means
  alignment (`fdakmeans(warping_class, centroid_type = "mean", metric)`).
- Validation: exact recovery of synthetic affine warps, invariants, hand-computed metrics,
  and golden values from R fdacluster 0.4.2 `fdakmeans` (k = 1 affine/dilation/shift,
  k = 2 shift/affine) compared through frame-invariant relative warps (max deviation
  9e-4 / 2.2e-4 / 1.1e-4 for k = 1; 1.6e-4 / 2.6e-3 for k = 2; memberships identical).

**Configurable elastic DP: neighbourhood, `dp_scl` refinement, DP2 cost, pruning (GH #49
ALN-DPACC).** Additive and non-breaking; defaults are bit-identical (existing FNV hash tests
unchanged); no new crate dependency.

### Added

- `WarpOptimConfig` (sealed; `default()` + field assignment) gains DP-only fields:
  - `nbhd_dim` (default `7`, the classic 35-move set; `1..=64`) — coprime move set
    `{(dr, dc) : 1 ≤ dr, dc ≤ nbhd_dim, gcd = 1}` (fdasrvf `nbhd_dim`, fdasrsf `grid_dim`;
    `10` = fdasrsf `DP2`'s 63 moves). A larger set never increases the DP's own optimum.
  - `dp_scl` (default `1`; `1..=64`) — fdasrsf ≥ 2.7.4 `DP` `scl`: SRSFs linearly
    resampled `dp_scl`× finer to evaluate each edge cost; the warp path stays on the input
    grid and `lambda` keeps its scale.
  - `dp_cost: DpEdgeCost` — `PiecewiseConstant` (default, classic) or `PiecewiseLinear`
    (fdasrsf ≥ 2.7.4 `DP2`: exact integral of the linearly interpolated SRSFs per edge).
    With `nbhd_dim = 10` it reproduces fdasrsf 2.7.5 `optimum_reparam(method="DP2")` warps
    to ≤ 2.3e-16 (golden tests, `l2gam` penalty included).
  - `dp_prune` (default `false`) — fdasrsf ≥ 2.7.4 candidate pruning: skip predecessors
    whose cost already reaches the target's best. Exact (bit-identical warps, proved by
    tests) since edge costs are non-negative; ≈ 1.55–1.75× faster DP.
- New public enum `DpEdgeCost` (re-exported from `alignment` and the crate root).
- Bench group `dp_options` in `benches/alignment_benchmarks.rs` (default vs pruned / linear
  / `nbhd_dim = 10` / `dp_scl = 3`).

**R^d curve shape analysis (GH #48 ALN-CURVE).** Additive and non-breaking; no
existing code path changed (the shared DP engine is reused, not modified); no new crate
dependency.

### Added

- New `alignment::curve_shape` module (re-exported from `alignment` and the crate root):
  elastic shape analysis of open curves and closed contours `β : [0,1] → R^d` (curves are
  `d × m` `FdMatrix`, sets are `FdCurveSet`). Sealed `CurveShapeConfig { rotation = true,
  allow_reflection = false, scale = true, include_length = false, closed = false,
  seed_search = true, seed_step = 4, reparam = true, lambda = 0, align_iter = 2 }`.
  - `curve_shape_align_pair` / `curve_shape_distance` / `curve_shape_self_distance_matrix`
    — shape distance modulo translation, rotation (SVD Procrustes / Kabsch over SO(d), or
    O(d) with `allow_reflection`), scale (pre-shape sphere, `arccos⟨q1,q2*⟩`, optional
    log-length term; flat L² size-and-shape distance with `scale = false`),
    reparametrisation (R^d DP on the shared coprime-neighbourhood engine) and, for closed
    contours, starting point (coarse/fine seed search). Rotation and warp are optimised
    by alternation. `CurveShapeAlignment { beta1, beta2_aligned, q1, q2_aligned,
    rotation, gamma, seed, length1, length2, distance }`.
  - `project_closed_srvf` (Srivastava–Klassen closure projection, fdasrsf
    `project_curve` generalised to R^d with the exact Jacobian), `closure_residual`,
    `curve_srvf`, `srvf_to_curve`, `optimal_rotation`, `curve_from_set`, `curves_to_set`.
  - `curve_shape_karcher_mean` (sphere or flat log/exp maps, closure-normal tangent
    projection for closed contours) → `CurveShapeKarcherResult` (mean, mean SRVF,
    aligned curves/SRVFs, rotations, warps, seeds, shooting vectors, distances, lengths,
    geometric mean length, energy); `curve_shape_karcher_covariance`; `curve_shape_pca`
    (L²-weighted tangent PCA via the Gram matrix) → `CurveShapePcaResult` with
    `mode_shape` principal-geodesic reconstruction.
  - Validated against fdasrsf 2.7.5 (`elastic_distance_curve`, `fdacurve.karcher_mean`):
    open 2-D/3-D and closed distances within 5e-3 (fdasrsf's own resolution spread is
    1–2e-3); with rotation fdars reaches a lower distance than fdasrsf's coordinate-space
    rotation; the fdars Karcher mean has lower energy than fdasrsf's. Exact recovery of
    rotations, scales, reflections and sample seed shifts; closure residual < 1e-9.

**Ramsay–Li continuous registration (GH #47 ALN-CC).** Additive and non-breaking;
no existing code path changed; no new crate dependency.

### Added

- `continuous_registration(data, argvals, target, &ContinuousRegistrationConfig)` — port
  of R `fda::register.fd` (non-periodic): monotone warps
  `h(t) = a + (b−a)·∫exp W / ∫ₐᵇexp W` with `W` a clamped B-spline expansion (R
  `create.bspline.basis` convention, first coefficient fixed at 0 as in R) and roughness
  penalty `λ∫(DᴸW)²`. `ContinuousRegistrationCriterion { LeastSquares (crit = 1),
  MinEigenvalue (crit = 2, default) }`; the minimum-eigenvalue criterion is solved by
  variable projection with the exact (envelope-theorem) gradient, both criteria by
  penalised Gauss–Newton with Levenberg–Marquardt step control (monotone criterion
  decrease). Target defaults to the cross-sectional mean; `max_template_iter > 1`
  re-estimates it Procrustes-style. Sealed `ContinuousRegistrationConfig { criterion,
  nbasis = 6, norder = 4, lambda = 0, lfd_order = 2, max_iter = 50, tol = 1e-8, n_fine,
  max_template_iter = 1, template_tol = 1e-4, initial_coefficients }`;
  `ContinuousRegistrationResult { registered_data, warps, w_coefficients, w_knots,
  criterion, target, n_iter, converged, n_template_iter }`. Validated against R fda 6.3.0
  `register.fd` (crit 1 and 2, with and without penalty): fdars reaches a criterion ≤ R's
  on every curve, warps within 1e-2 of R's basis-projected `warpfd`; W basis values and
  penalty matrix match `eval.basis` / `getbasispenalty` to 1e-9.

**Iterative least-squares shift registration + landmark shift registration (GH #46
ALN-SHIFT).** Additive and non-breaking; the existing golden-section
`least_squares_shift_registration` is unchanged; no new crate dependency.

### Added

- `iterative_shift_registration(data, argvals, template, &IterativeShiftConfig)` —
  Ramsay & Silverman (ch. 7) modified Newton–Raphson shift registration with the
  template re-estimated on every iteration, a port of scikit-fda 0.10.1
  `LeastSquaresShiftRegistration`. `ShiftTemplate { Mean (default), Fixed(&[f64]),
  Custom(&dyn Fn(&FdMatrix) -> Vec<f64>) }`; sealed `IterativeShiftConfig { max_iter = 5,
  tol = 1e-2, step_size = 1, restrict_domain = false, extrapolation, initial }` with
  `validate()`; `IterativeShiftResult` reports shifts, template, `n_iter`, `converged`
  and the (optionally restricted) registered grid. Matches scikit-fda golden shifts to
  < 1e-10 (restricted domain: < 1e-12 with SciPy's quadrature matched, < 1e-5 raw).
- `ShiftExtrapolation { Boundary (default), Linear, Periodic, Zeros }` and
  `shift_curves(data, argvals, shifts, extrapolation, restrict_domain)` (scikit-fda
  `FData.shift`).
- Landmark shift registration: `landmark_shift_deltas(landmarks, LandmarkLocation)`
  (`LandmarkLocation { Mean (default), MidRange, Fixed(f64), Custom(&dyn Fn(&[f64]) -> f64) }`),
  `landmark_shift_deltas_multi` (several landmarks per curve, least-squares common
  shift) and `landmark_shift_registration(data, argvals, landmarks, location,
  &LandmarkShiftConfig)` (scikit-fda `landmark_shift_deltas` /
  `landmark_shift_registration`).
- Sign convention: fdars registers `fᵢ(t − δᵢ)`, so all new shifts are the negation
  of scikit-fda's `deltas_`. Documented deviations: Boundary (not linear)
  extrapolation by default; restricted-domain integration recomputed each iteration
  (scikit-fda restricts cumulatively and asserts when the interval re-widens);
  fdars' even-N Simpson rule; zero Newton step for curves with zero derivative energy.

**Riemannian L-BFGS warp optimiser + in-objective warp penalties (GH #42 ALN-RBFGS,
GH #43 ALN-PEN).** Additive and non-breaking; every existing function is
bit-identical (proved against hashes recorded on the previous commit); no new
crate dependency.

### Added

- `WarpOptimMethod { Dp (default), Rbfgs }` — `Rbfgs` is a Riemannian
  limited-memory BFGS over `l = √γ̇` on the unit Hilbert sphere (port of fdasrsf
  2.7.5 `optimum_reparam(method="RBFGS")`, after Huang, Gallivan, Srivastava &
  Absil): exp-map steps, parallel-translated BFGS pairs, cautious update, fading
  barrier, exact discrete gradient; seeded by a coarse (≤ 51 point) DP warp and
  refined on SRSFs resampled `scl` times finer. Reuses the soft-DTW L-BFGS
  two-loop recursion. Typically lower alignment cost than DP with smooth warps;
  matches fdasrsf RBFGS warps to < 0.015 (sup) and its cost to < 5% on golden
  cases.
- `WarpObjectivePenalty { L2Gam (default), L2Psi, Roughness, Geodesic }` —
  warp penalties applied **inside** the objective (fdasrvf/fdasrsf
  `penalty`/`penalty_method`). `L2Gam` (the classic first-order penalty) and
  `L2Psi` are applied pointwise inside the DP; `Roughness` (`∫ γ̈²`) and
  `Geodesic` need `Rbfgs` (DP with `lambda > 0` returns `InvalidParameter`, as
  fdasrsf raises).
- `WarpOptimConfig` (sealed; `method`, `lambda`, `penalty`, `max_iter`, `scl`)
  with `validate()`, and the entry points `elastic_align_pair_with_config`,
  `elastic_distance_with_config`, `elastic_self_distance_matrix_with_config`,
  `elastic_cross_distance_matrix_with_config`, `karcher_mean_with_config`
  (all `Result<_, FdarError>`). The default config equals the classic
  functions bit-for-bit.

### Deprecated (documentation only)

- The post-hoc Tikhonov smoothing behind `WarpPenaltyType::SecondOrder` /
  `Combined` (`elastic_align_pair_penalized`) — prefer the in-objective
  `Rbfgs` + `Roughness` penalty. Behaviour unchanged; no `#[deprecated]`
  attribute.

**DTW-family alignment extensions (GH #44).** Additive and non-breaking;
existing functions are numerically unchanged; no new crate dependency.

### Added

- `dtw_path` / `DtwPath` — optimal hard-DTW warping path via traceback, with
  tslearn `dtw_path` tie-breaking (diagonal, then vertical, then horizontal);
  `cost` equals `dtw_distance(x, y, p, max(n, m))` bit-for-bit.
- `DtwWindow` (`None` / `SakoeChiba { radius }` / `Itakura { max_slope }`) plus
  `DtwWindow::mask` — global warping windows whose admissible cells match
  tslearn's `sakoe_chiba_mask` / `itakura_mask` exactly.
- `dtw_distance_windowed` — O(m)-memory hard-DTW distance under a `DtwWindow`.
- `soft_dtw_distance_windowed` — soft-DTW value under a `DtwWindow` (masked
  cells act as `+inf`).
- `soft_dtw_alignment` / `SoftDtwAlignment` — soft-DTW value plus the `n × m`
  expected alignment matrix `E` (tslearn `soft_dtw_alignment`), with a
  mask-respecting backward pass (masked cells get exactly zero weight).
- `gak_triangular` — normalized GAK with Cuturi's triangular parameter `T`,
  computed in log space; `T = 0` is bit-identical to `gak`.
- `GakConfig::triangular` + `GakConfig::with_triangular` — triangular `T` for
  `gak_gram_matrix` / `gak_gram_train` (and kernel k-means); default `0` keeps
  the previous Gram matrices bit-identical.
- `GakGramTrain::triangular` — the training `T`, reused by `gak_gram_predict`.

tslearn parity: window masks, `dtw_path` tie-breaking and `soft_dtw_alignment`
reproduce tslearn's documented values; tslearn's `gak` has no `T`, so the
triangular parameter follows Cuturi (2011, "Fast Global Alignment Kernels").

**DTW Barycenter Averaging (GH #45).** Additive and non-breaking; no new crate
dependency.

### Added

- `dtw_barycenter_averaging` / `DbaConfig` / `DbaInit` / `DbaResult` — Petitjean
  DTW Barycenter Averaging with mean (default), medoid or custom
  initialisation, an optional `DtwWindow`, per-series weights and a resampled
  `barycenter_size`. Built on `dtw_path`; loop, stopping rule and tie-breaking
  follow tslearn's `dtw_barycenter_averaging`.
- `dtw_kmeans` / `DtwKMeansConfig` / `DtwKMeansInit` / `DtwKMeansResult`
  (+ `predict`) — DTW k-means with DBA centroids warm-started from the previous
  centroid (tslearn `TimeSeriesKMeans(metric="dtw")`), k-means++ seeding on DTW
  costs, `n_init` restarts seeded `seed + r`, and in-place re-seeding of empty
  clusters.

Validation: golden barycenters from tslearn 0.10.0 (mean, Sakoe-Chiba, Itakura,
resampled, weighted, custom and medoid init) and dtaidistance 2.5.1 (`dba`,
`dba_loop`), plus tslearn `TimeSeriesKMeans` labels and centroids from a fixed
initialisation.

## [0.47.0] - 2026-09-25

**Performance — Cross-Language Benchmarks & Optimization Pass.** Strictly
non-breaking and numeric-identical; no public API, signature or visibility
change; no new crate dependency.

A measure-first milestone: an external harness timed `fdars-core` against
scikit-fda and the R FDA ecosystem on identical seeded inputs (single-threaded,
gated on numeric agreement before any timing was trusted), the ranked hot
paths were optimized or confirmed already near-optimal, and every source
change is proven numeric-identical by golden-value fixtures plus the full
existing test suite. Single-threaded, `fdars-core` is faster than
scikit-fda 0.10.1 and R on all six overlapping operations (FPCA, basis
smoothing, depth, functional boxplot, FPCR, elastic alignment) at N=500,
M=200 — see
[the performance report](https://github.com/sipemu/fdars/blob/main/documentation/PERFORMANCE.md).

### Changed (internal only)

- **face_covariance covariance surface — upper-triangle computation (OPT-02).**
  A new crate-internal helper `sym_cov_irreg` computes only the upper triangle
  of the symmetric kernel-smoothed covariance surface and bit-copies the
  mirror, sharing a single kernel-weight table (halving the Gaussian-kernel
  evaluations). Output is numeric-identical, locked by the
  `tests/equivalence_phase115.rs` golden fixture in debug and release;
  measured **1.19× faster** single-threaded in a thread-pinned,
  noise-gate-clean controlled A/B (n=200, m=30) — see
  [the performance report](https://github.com/sipemu/fdars/blob/main/documentation/PERFORMANCE.md).
- **Elastic alignment and SVD/FPCA — already near-optimal, no speedup
  claimed.** The elastic banded-DP fill (`dp_fill_grid`) now iterates its
  diagonal corridor directly instead of skip-scanning the grid (OPT-01);
  output is bit-identical (golden fixture `tests/equivalence_phase114.rs`)
  and the measured difference is within noise. The faer thin SVD already on
  the `linalg` path was re-benchmarked and left unchanged.

- **dp_fill_grid decomposed (pmat guardrail).** The banded and unbanded DP fill arms of
  the elastic-alignment dynamic program now share one private corridor-bounds helper
  (`dp_band_cols`), bringing the function back under the pmat cognitive-complexity bar so the
  v0.46.0 CI quality-gate guardrail stays green. Visitation order unchanged; output
  bit-identical (golden fixture `tests/equivalence_phase114.rs`, debug + release).

### Added (tooling & docs)

- **`crosslang_grid` criterion bench** (`benches/crosslang_grid.rs`, six
  grid-aligned groups) plus a `functional_boxplot` group in
  `benches/depth_benchmarks.rs` — dev-only, no library API change; reads the
  external harness CSVs when present, otherwise falls back to a deterministic
  seeded synthetic dataset, so it compiles and runs from the published crate.
  Golden-value fixtures `tests/equivalence_phase114.rs` /
  `tests/equivalence_phase115.rs`.
- **The performance report** — before/after tables, N×M scaling, methodology,
  reproduction instructions — and a README "Performance" speed story.
- External cross-language harness in the repository's `benchmarks/` directory
  — not part of this crate.

## [0.46.0] - 2026-09-14

**Quality Hardening — pmat Complexity Pass & CI Guardrail.** Strictly non-breaking and
numeric-identical: every change is pure internal decomposition into private helper
functions, documentation, or CI tooling. No public API/signature/visibility change, no new
crate dependency. Proven by the full existing suite (2942 lib tests + 215 doctests + 28
examples) staying green throughout.

### Changed (internal only — behavior/numeric-identical)

- **Complexity decomposed to the pmat gate bar (cognitive ≤23 / cyclomatic ≤30).** ~114
  functions across the crate were decomposed into smaller private helper functions so
  `pmat quality-gate` reports 0 complexity findings. Worst hotspots included
  `funfem_cluster`, `elastic_net_cd`, `boost_fofr`, `pace_fpca`, `bayesian_fosr` (top-level,
  QUAL-01); the `src/spm/` cluster (`spm_amewma_monitor`, `mfpca`, `spm_mewma_monitor`, …,
  QUAL-02); and a broad 97-function tail across `alignment/`, `peer.rs`, `clustering_advanced.rs`,
  `scalar_on_function/`, `boosting_regression/`, `fpca_variants.rs`, `gmm/`, and ~50 other
  files (QUAL-03). All loop bodies were lifted verbatim — no floating-point accumulation
  reorder, and all seeded-RNG draw orders and iterative recurrences preserved bit-for-bit.
- **Entropy reduced** (QUAL-04): repeated `DataTransformation` idioms factored into shared
  `#[cfg(test)]` and private helpers (71 test call-sites + 5 production files), numeric-identical.

### Fixed

- Replaced the one critical `.unwrap()` (`depth/rpd.rs`) with `.expect(...)` documenting its
  by-construction invariant — no signature change, no new panic on valid input (QUAL-05).
- Reworded two SATD doc-comment false-positives (`depth/dispatch.rs`, `metric/lp.rs`) so the
  pmat SATD analyzer no longer flags them — prose only, no code change (QUAL-05).

### Added (tooling — not shipped in the crate)

- **pmat quality-gate CI guardrail** (CI-01): a GitHub Actions job installs pmat 3.18.0 and
  runs `pmat quality-gate --checks complexity,satd,dead-code,duplicates --fail-on-violation`
  against `fdars-core`, failing the build (and gating release) on any reintroduced violation.
  The stochastic `entropy` analyzer is deliberately excluded from the gate (its sampler is
  non-deterministic and would make CI flaky); entropy remains an untracked advisory metric.

## [0.45.0] - 2026-09-13

**Soft-DTW Barycenter — Global Optimizer (SDTW-O1).** Strictly additive, non-breaking;
no new crate dependency.

### Added

- In-crate hand-rolled L-BFGS optimizer (two-loop recursion, m=10 VecDeque history,
  Armijo backtracking) replaces the MM diagonal-Newton step in `soft_dtw_barycenter`;
  wasm32-safe, no `linalg`/`argmin` gating (`SDTW-01`).
- Deterministic multi-restart wrapper: unperturbed pointwise-mean seed + per-column
  Gaussian perturbations via `StdRng::seed_from_u64(seed + k)`, lowest-cost restart
  selected with bit-identical determinism for a fixed seed (`SDTW-02`).
- `SoftDtwBarycenterConfig` (#[non_exhaustive], manual Default: gamma=1.0, n_restarts=10)
  and `soft_dtw_barycenter_with_config`; both re-exported at crate root and prelude. The
  existing 4-arg `soft_dtw_barycenter` preserved as a thin non-breaking wrapper (`SDTW-03`).
- Quality-evidence tests: `escape_from_local_minimum` (367% cost improvement on bimodal
  Gaussian-pulse MM-stall dataset) and `legacy_bounded_convex_hull` (legacy path stays
  within per-column convex hull) (`SDTW-04`).

## [0.44.0] - 2026-09-11

**Differentiable Core — Reverse-Mode & Broadened Subset.** Strictly additive, non-breaking;
no new crate dependency. Completes the differentiable-core section of the 1.0 roadmap
(DIF-F1/F2/F3).

### Added

- Reverse-mode (VJP) autodiff: in-crate Wengert-list tape, `Var` scalar (implements
  `Scalar`), and a single-sweep `vjp` entry point; validated vs forward-mode `Dual` and
  finite differences (`DIF-F1`).
- Generic-over-`Scalar` hot-path signatures for `l2_distance` / `trapz` / `inner_product` /
  `inner_product_l2`; existing f64 call sites, all 28 examples, and R/WASM surfaces compile
  unchanged (`DIF-F3`).
- Broadened differentiable subset, all f64-parity + FD-checked at `Dual`/`Var`:
  `bspline_basis_from_knots<T>` + `fourier_basis_eval<T>` (basis eval), `predict_curve_generic<T>`
  (FPCR prediction), `penalty_value_generic<T>` (roughness penalty `λ·cᵀRc`),
  `modal_depth_generic<T>` (functional depth) (`DIF-F2`).
- Unified `grad`/`jacobian`/`vjp` gradient API with an end-to-end composition demo and a
  running module doctest (`API-01`).

## [0.43.0] - 2026-09-09

**Test Determinism & Release Hardening.** Docs/tests/CI only — no numeric or behavioral
change to `fdars-core`; MSRV unchanged (1.81 crate / 1.84 for `linalg`). Clears the
**Quality** blocker on the 1.0 gap checklist.

### Fixed

- **Golden-test flake (`co_cluster` / `svd_sign`) — root-caused and fixed.** The three
  golden bit-identity tests (`golden_co_cluster_parallel`,
  `golden_co_cluster_below_threshold`, `svd_sign_fpca_two_matrix_bit_identical`) were not
  an environmental/disk-pressure flake (hypothesis overturned). Their reference values
  were captured under the `faer` SVD backend (`--features linalg`); a build without
  `linalg` routes `fdata_to_pc` through the `nalgebra` backend, which diverges the FPCA
  rotation categorically. Fixed with a test-side `#[cfg_attr(not(feature = "linalg"),
  ignore)]` guard on exactly those three tests — no new dependency, no tolerance
  relaxation, no `src/` change. They pass under both documented `linalg` configs and are
  reported *ignored* (not failed) without `linalg`; the PACE sibling is left unguarded.

### Added

- **CI `determinism-guardrail` job** (`rust-ci.yml`): runs the full parallel
  `cargo test --features linalg,parallel,serde` repeatedly and once with
  `RAYON_NUM_THREADS=1`, and positively asserts the golden tests actually ran under
  `linalg` (anti-silent-skip). Gates the `publish` job. Catches a reintroduced
  determinism regression loudly instead of silently.

### Notes

- A suite-wide robustness audit (integration + lib + doctests) found **zero further
  fragile tests**: backend-fragility fully covered, RNG/thread-order robust under a
  `RAYON_NUM_THREADS` sweep, no env/disk dependence.
- **0.43.0 supersedes the unpublished 0.41.0 and 0.42.0** (registry at 0.40.0 — one
  publish catches all three up). The operator-driven `git tag v0.43.0` → crates.io
  publish (auto via `release.yml`) is the sole remaining step, not performed in any
  development phase.

## [0.42.0] - 2026-09-08

**BREAKING — 1.0 API Finalization Pass.** The second breaking release: it clears the
entire **API section** of the 1.0 gap checklist (`documentation/ROADMAP-TO-1.0.md`) —
sealing the `wire` interchange surface, future-proofing every public config struct with
`#[non_exhaustive]`, and finishing the `_1d`/`_2d` → `Dim`-dispatch naming unification.
**Breaking is API *shape* only — there is no numeric or behavioral change** to any
retained computation (every consolidated signature routes to a byte-identical private
body; a code-review gate confirms no drift). **MSRV is unchanged** (1.81 for the crate,
1.84 for the `linalg` feature). This is the last breaking pass before a deliberate future
1.0 cut.

### Changed

#### Surface sealing — `wire` (SEAL-01 / AUD-09 + AUD-13)

- The `wire` module is now `pub(crate)` (`pub mod wire` → `pub(crate) mod wire`). Its ~24
  interchange types (`FdaData`, `LayerKey`, `Layer`, the `*Layer` structs, …) are no
  longer reachable by external callers. There were no crate-root/prelude re-exports of
  wire types, so no re-export removals were needed. `wire` was an unwired, unsupported
  interchange surface with no JS/R consumer; it is sealed until bindings need it, at which
  point it will be re-exposed deliberately.

#### Config structs `#[non_exhaustive]` + construction idiom (SEAL-02 / SEAL-03 / AUD-12)

- `#[non_exhaustive]` added to the **38** public `*Config` structs that did not already
  carry it (of 66 total; 28 were already sealed). Fields can now be added post-1.0 without
  a breaking bump.
- **Downstream impact (construction idiom change):** external code can no longer construct
  these configs with a struct literal — **not even functional-update `..Default::default()`
  form** (Rust rejects any struct expression on a `#[non_exhaustive]` type from another
  crate). All 38 already implement `Default`; construct them via
  `let mut c = SomeConfig::default(); c.field = …;` and pass `c`. Each struct's docs show
  the supported path.

#### Naming unification — small families (NAME-01/02/03/05 / AUD-19/20/21/23)

- `geometric_median_1d`/`_2d` → **`geometric_median(…, dim: Dim)`**.
- `hausdorff_self_1d`/`_2d`, `hausdorff_cross_1d`/`_2d` → **`hausdorff_self(…, dim: Dim)`** /
  **`hausdorff_cross(…, dim: Dim)`** (`hausdorff_3d` is unchanged — it takes point clouds).
- `functional_spatial_1d`/`_2d` → **`functional_spatial(…, dim: Dim)`**;
  `kernel_functional_spatial_1d`/`_2d` → **`kernel_functional_spatial(…, dim: Dim)`**.
- `LpeerResult` → **`LocalPeerResult`** (matches the `PeerResult` sibling), incl. `lib.rs`/
  `prelude.rs` re-exports.

#### Naming unification — large suffix batch (NAME-04 / AUD-22)

- **41** remaining lone `_1d` functions across `depth`, `metric`, and `fdata` are now
  reached through a single `Dim`-dispatched public signature per family — e.g. `band`,
  `hypograph_index`, `total_variation_depth`, `center`, `norm_lp`, and the metric
  self/cross families `dtw_self`/`dtw_cross`, `fourier_self`/`fourier_cross`,
  `pca_self`/`pca_cross`, `soft_dtw_self`/`soft_dtw_cross`, etc. Call the old `_1d` sites as
  `name(…, Dim::One)`.
- **5** genuinely-1D-only functions are plain-renamed to drop the now-meaningless `_1d`
  suffix (no `Dim` parameter): **`fdata_to_pc`**, **`fdata_to_pls`**, **`fourier_fit`**,
  **`pspline_fit`**, **`select_basis_auto`**.
- Unchanged: the `*_2d` functions with no `_1d` sibling (`fosr_2d`, `predict_fosr_2d`,
  `simpsons_weights_2d`), the `*_1d_seeded` RNG variants, and the R-interop shims
  (`fdata_to_basis_1d`, `basis_to_fdata_1d`).

### Migration

- Replace struct-literal config construction with `Config::default()` + field assignment.
- Replace a removed `name_1d(args)` call with `name(args, Dim::One)` (for consolidated
  families) or the bare `name(args)` (for the 5 plain-renamed functions).
- Rename `LpeerResult` → `LocalPeerResult`.
- All 28 bundled examples and all doctests were migrated to the new surface and compile
  against it — they are worked references for the new call forms.

## [0.41.0] - 2026-09-07

**BREAKING — 1.0 API Stabilization Pass.** This is the first breaking release after a
long additive run. It settles the public API ahead of a future 1.0 by removing
long-deprecated dimensional forms, sealing internals that were unintentionally public,
marking forward-compatible enums/structs `#[non_exhaustive]`, and unifying naming.
**Breaking is API *shape* only — there is no numeric or behavioral change** to any
retained computation. **MSRV is unchanged** (1.81 for the crate, 1.84 for the `linalg`
feature). See `documentation/STABILITY.md` for the semver + MSRV policy and
`documentation/ROADMAP-TO-1.0.md` for the remaining 1.0 gap checklist.

### Removed

- **API-01 — deprecated dimensional forms removed.** The 6 long-deprecated `*_2d`/
  legacy forms and their crate-root/prelude re-exports are gone:
  - `mean_2d` → use `mean(…, Dim::Two)`
  - `fanova` → use `fanova_seeded(…, 42)` (pass an explicit seed for determinism)
  - `random_tukey_2d` → use `random_tukey(…, Dim::Two)`
  - `random_projection_2d` → use `random_projection(…, Dim::Two)`
  - `fraiman_muniz_2d` → use `fraiman_muniz(…, Dim::Two)`
  - `modal_2d` → use `modal(…, Dim::Two)`

### Changed

#### Surface sealing (API-02)

- `sort_nan_safe` and `solve_gaussian_pub` are now `pub(crate)` (they were
  unintentionally `pub`). These were internal numerical helpers with no intended
  external contract; there is no public replacement.

#### `#[non_exhaustive]` (API-03)

- `#[non_exhaustive]` added to 10 public enums — `PeerPenalty`, `LambdaChoice`,
  `LambdaMethod`, `DesignCriterion`, `OptimalityKind`, `ExtrapolationPolicy`,
  `ImputationMethod`, `SelectionCriterion`, `BasisType`, `BasisCriterion` — and to 2
  result structs — `OptimBandwidthResult`, `KnnCvResult`.
  - **Downstream impact:** exhaustive `match` on these enums now requires a wildcard
    (`_ => …`) arm, and struct-literal construction of the two result structs from
    outside the crate is no longer possible; use the constructing API and read fields.
    This allows future variants/fields to be added without a breaking bump.

#### Naming unification (API-04)

- Renamed for casing/consistency:
  - `funhddC_cluster` → `fun_hddc_cluster`
  - `FosrResult2d` → `Fosr2dResult`
  - `GmmResult` → `GmmFitResult`
  - **Migration:** update call sites / type references to the new names (signatures
    and semantics are unchanged).
- Collapsed dimensional pairs into single dispatchers over a domain enum:
  - `deriv_1d` / `deriv_2d` → `deriv(…, DerivDomain)` returning `DerivResult`.
    **Migration:** call `deriv(&data, DerivDomain::OneD { argvals, nderiv })` and match
    `DerivResult::OneD(m)` (or `DerivDomain::TwoD { … }` / `DerivResult::TwoD(…)`).
  - `lp_self_1d` / `lp_cross_1d` / `lp_self_2d` / `lp_cross_2d` → `lp_self` / `lp_cross`
    taking an `LpDomain`. **Migration:** call `lp_self(…, LpDomain::OneD { … })` (or
    `LpDomain::TwoD { … }`) instead of the dimension-suffixed variants.

### Added

- **Stability documentation (API-04 / STAB deliverables):**
  - `documentation/STABILITY.md` — the semver + MSRV policy (0.x breaking-in-minor
    rule, feature-gate MSRV, deprecation approach).
  - `documentation/ROADMAP-TO-1.0.md` — the remaining 1.0 gap checklist.
- **New public types backing the collapsed APIs:** the `DerivDomain` and `LpDomain`
  domain-selector enums and the `DerivResult` return type.

## [0.40.0] - 2026-09-07

Release Hardening & Ship v0.40.0 (Phase 80). Folds in the unpublished v0.39.0
forward-mode AD core and applies correctness / build fixes from Phases 78 and 79.

### Fixed

- **CORR-01 — soft-DTW backward endpoint-seed gradient bug**: `soft_dtw_backward`
  previously overwrote the required `E[n][m] = 1` endpoint seed in its reverse loop,
  producing an all-zero gradient for every call. All gradient-dependent code paths
  (`soft_dtw_barycenter`, the generic autodiff path) now receive the correct gradient.
  (Phase 78)
- **BUILD-01 — serde feature build**: `cargo build --features serde` now compiles
  cleanly. The build had been broken since Phase 60 due to `ShapeletTransformClassifier`
  embedding a non-serde `ClassifFit`; serde derives have been added to `ClassifFit` and
  all affected types. (Phase 79)

### Changed

- **soft-DTW barycenter convergence (intentional behavior change)**: `soft_dtw_barycenter`
  now genuinely converges to the barycenter via an inverse-curvature optimizer step,
  replacing the previous behavior of silently returning the pointwise mean on an all-zero
  gradient. Output values will differ from prior versions wherever `soft_dtw_barycenter`
  was called. (Phase 78, SDTW-O1 for a full L-BFGS optimizer is backlogged.)
- **CORR-02 — gradient-pass audit**: All hand-written gradient implementations were
  audited; no additional bugs were found beyond CORR-01. (Phase 78)

## [0.39.0] - 2026-09-07

Forward-Mode Automatic Differentiation Core (Phases 75–77). Code-complete but never
published to crates.io; folded into this release.

### Added

- **Scalar trait + Dual number substrate (DIF-01)**: New `src/autodiff.rs` module
  exports a generic `Scalar` trait and a `Dual<T>` value/tangent number type, enabling
  forward-mode AD over arbitrary scalar types. Includes known-answer tests, central
  finite-difference cross-checks, and f64-parity tests. (Phase 75)
- **Differentiable elastic distance + FPCA scores (DIF-02, DIF-03)**: `soft_dtw_distance_generic`
  is a fully generic soft-DTW distance instantiable with `Dual<f64>` for exact gradient
  computation; `amplitude_distance_at_warp` likewise. FPCA score projection is now
  differentiable via the generic `Scalar` interface — `∂score_k/∂curve[j]` equals the
  analytic closed form `rotation[j,k] · weights[j]` to ≤1e-12. All three validation tiers
  (oracle, finite-difference, f64-parity) are covered by inline tests. (Phase 76)
- **Gradient API + composition demo (DIF-04)**: `grad(f, x)` returns `(value, gradient)`
  for any scalar objective over `Vec<f64>`; `jacobian` provides the full Jacobian matrix.
  A composition demo wires two Phase-76 differentiable ops into a single objective and
  verifies the composed gradient against central finite differences (≤1e-6). Crate-root
  and `prelude::*` re-exports for `Scalar`, `Dual`, `diff`, `grad`, and the generic
  distance functions. Module doctest passes under `cargo test --doc`. (Phase 77)

## [0.38.0] - 2026-09-05

VEESA — Elastic Shape Explainability & Conformal Anomaly Detection (Phases 72–74).
Closes the gaps against the VEESA paper (Goode, Tucker & Ries), the `sandialabs/veesa`
R package, and arXiv 2504.01172 (elastic conformal anomaly detection). Reuse-first over
the shipped jfPCA / elastic-distance / conformal machinery; no new dependency.

### Added

- **jfPCA fit/transform seam** — `jfpca_fit` returns a reusable `JfpcaModel` (stores the
  trained Karcher-mean template, `mean_q`/`mean_psi`/`mean_srsf`, joint eigenvector
  components, `balance_c`, `argvals`, eigenvalues, and the embedded `JointFpcaResult`);
  training scores reproduce `joint_fpca` within 1e-8. `JfpcaModel::transform` projects new
  out-of-sample curves onto the trained basis (aligns to the trained template via
  `align_to_target`); `JfpcaModel::score_training` gives the exact training round-trip;
  `JfpcaTransform` result. (VEE-01, VEE-02)
- **Model-agnostic permutation feature importance** — `elastic_pfi` over jfPCA PC scores,
  generic over any predictor closure `Fn(&FdMatrix) -> Vec<f64>`; `PfiMetric`
  (Mse/Mae/Accuracy/Custom); deterministic under seed; `ElasticPfiResult`. (VEE-03)
- **Principal-direction reconstruction** — `JfpcaModel::principal_directions` reconstructs
  μ ± c·σⱼ split into amplitude and phase parts (`PrincipalDirections`); `c = 0` reproduces
  the jfPCA mean. (VEE-04)
- **VEESA pipeline** — `veesa_pipeline` ties fit → transform → PFI end-to-end
  (`VeesaPipelineResult`). (VEE-05)
- **Elastic conformal anomaly detection** — `NonConformityScore` extended with
  `AmplitudeElastic` / `PhaseElastic` / `CombinedElastic`; `elastic_nonconformity` (scores a
  curve against a reference template, non-negative, zero for an identical curve);
  `elastic_conformal_anomaly` inductive detector (per-curve conformal p-values, anomaly flags
  at level α, calibrated threshold — catches magnitude AND shape outliers);
  `ConformalAnomalyConfig` / `ConformalAnomalyResult`. The existing `conformal_prediction_band`
  path is unchanged. (ECA-01, ECA-02, ECA-03)

## [0.37.0] - 2026-09-04

WAV — Wavelet-Domain Functional Regression (Phases 69–71). Promotes GAP-07.

### Added

- **Discrete wavelet transform** — new `wavelet/` module: single-level orthonormal DWT
  (Haar + Daubechies db2–db10) with exact-adjoint analysis/synthesis under periodic and
  symmetric boundaries; multi-level Mallat pyramid (`WaveletCoeffs`, `decompose`,
  `reconstruct`) plus the `FdMatrix` batch path; perfect reconstruction ≤1e-10 across
  families, levels, boundary modes, and non-power-of-2 lengths.
- **`wcr`** — wavelet-domain scalar-on-function regression (PCR or PLS on per-curve
  concatenated wavelet-coefficient designs; β(t) recovered by inverse DWT); `WcrResult` with
  out-of-sample `predict` + coefficient/fitted accessors.
- **`wnet`** — wavelet-domain elastic-net scalar-on-function regression (per-coefficient
  L1+L2 coordinate descent, deterministic cross-validated λ); `WnetResult` with `predict`.
  Full crate-root + prelude re-exports and a running end-to-end module doctest.

## [0.36.0] - 2026-09-04

PEER — Structured-Penalty & Longitudinal Scalar-on-Function Regression (Phases 66–68).
Promotes GAP-06. (Crate versions 0.36.0 and 0.37.0 were code-complete but not published
separately — their code ships in the 0.38.0 crate release.)

### Added

- **`peer`** — structured-penalty scalar-on-function regression via the null-space/range-space
  decomposition of the penalty operator; `PeerPenalty` families (Ridge, 2nd-difference,
  caller-supplied Decree Q); `PeerResult` (β(t), intercept, fitted values, effective df,
  diagnostics).
- **Automatic λ selection** — `LambdaChoice` (Fixed / Gcv / Reml): deterministic GCV grid +
  self-contained REML EM.
- **`lpeer`** — longitudinal PEER with subject random effects (REML EM via `famm`);
  `LpeerResult` with variance components. Out-of-sample `predict` on both; full re-exports +
  doctest.

## [0.35.0] - 2026-09-03

Optimal Experimental Design for Sparse FDA (FOptDes, Phases 64–65). Promotes GAP-05.
Crate bumped 0.34.0 → 0.35.0.

### Added

- **`design_criterion`** — evaluates a candidate design under `DesignCriterion::Trajectory`
  (integrated BLUP-MSE) or `DesignCriterion::Score(A|D)` (FPC-score posterior covariance A-/
  D-optimality); `OptimalityKind` enum. New `optimal_design.rs`.
- **`optimal_design`** — deterministic greedy sequential forward selection over an estimated
  `PaceFpcaResult` (read-only, no re-estimation); `OptDesConfig` / `OptDesResult`. Full
  re-exports + doctest + criterion benchmark.

## [0.34.0]

### Added

- **Shape-Based Distance (SBD)** (`metric::sbd`): `sbd(x, y) -> Result<SbdResult, FdarError>` computes the shape-based distance via FFT normalized cross-correlation between z-normalized series — `SBD = 1 − max_w NCCc_w`, `NCCc_w = CC_w/(‖x‖·‖y‖)`, cross-correlation via FFT zero-padded to `next_power_of_two(2m−1)` — returning `SbdResult { distance, shift }` (the distance in `[0,2]` plus the signed optimal lag aligning the series). `sbd_distance_matrix(data) -> Result<FdMatrix, FdarError>` builds the symmetric n×n SBD matrix (parallel, one FFT planner per thread). Reuses the existing `rustfft` dependency and the v0.33.0 z-normalization; scale/offset-invariant, with a constant-series guard. Reference: tslearn `cdist_normalized_cc`; Paparrizos & Gravano 2015.
- **k-Shape clustering** (`kshape`): `kshape_fd(data, config) -> Result<KShapeResult, FdarError>` — the k-Shape algorithm (Paparrizos & Gravano 2015): iterative SBD assignment + centroid refinement via **shape extraction** (the top eigenvector of the shift-aligned, mean-centered normalized covariance `M = QᵀSQ`, sign-corrected and re-z-normalized — not an arithmetic mean), with `n_init` random restarts (default 10), in-place empty-cluster recovery, and deterministic per-restart seeding. `KShapeConfig` (serde-gated, `Default`), `KShapeResult { centroids, cluster, inertia, iter, converged, n_init_best }` with `KShapeResult::predict(new_data)` for out-of-sample assignment. Reference: tslearn `KShape`.
- **SBD-based k-medoids** (`kshape`): `sbd_kmedoids(data, config) -> Result<KMedoidsResult, FdarError>` — a convenience that builds the SBD distance matrix and clusters it with the existing `kmedoids_from_distances`, offering a shape-based clustering alternative to k-Shape.
- All additive/non-breaking: existing public signatures unchanged; no new crate dependency (builds on `rustfft`, `nalgebra::SymmetricEigen`, the v0.33.0 `shapelet` z-normalization, and the existing clustering machinery). A `kshape` criterion benchmark is added.

## [0.33.0]

### Added

- **Shapelet distance core** (`shapelet`): a new `src/shapelet/` module for discovery-based shapelet analysis. `z_normalize_window`/`z_normalize_into` (per-window z-normalization, population std ddof=0, constant-window guard → zero vector, never NaN) and `shapelet_distance(shapelet_z, series, best_so_far) -> Result<(f64, usize), FdarError>` — the minimum over sliding windows of the z-normalized Euclidean distance, with an explicit `best_so_far` early-abandon parameter, returning `(distance, best-match offset)`. The `Shapelet` struct stores the z-normalized values plus provenance (source series/offset/length/quality). Scale- and offset-invariant matching (Ye & Keogh 2009).
- **Shapelet discovery & ranking** (`shapelet`): `discover_shapelets(data, labels, config) -> Result<ShapeletSet, FdarError>` — candidate-subsequence generation across a length range (exhaustive or deterministic contracted/random sampling bounded by `max_candidates`, seeded), scored by discriminative quality via a `QualityMeasure` (`InfoGain` on the optimal distance-split threshold, default; or `FStatistic`), then top-K selection with self-similarity pruning (overlapping same-series candidates dropped) → a non-redundant `ShapeletSet`. `ShapeletDiscoveryConfig` (serde-gated) with sktime-compatible defaults. Reproducible: seeded sampling + `total_cmp` tie-break → byte-identical fits; sequential and `parallel` agree. Reference: sktime `RandomShapeletTransform`, pyts `ShapeletTransform`, Hills–Lines 2014.
- **Shapelet transform** (`shapelet`): `shapelet_transform(&ShapeletSet, data) -> Result<FdMatrix, FdarError>` maps a curve set through a fitted `ShapeletSet` to an n×K distance-feature matrix. `shapelet_transform_fit(data, labels, config) -> Result<ShapeletTransformFit, FdarError>` discovers then transforms the training set; `ShapeletTransformFit::transform(new_data)` applies the identical stored shapelets/normalization out-of-sample (transform consistency within 1e-12).
- **Bundled shapelet classifier** (`shapelet`): `shapelet_classifier_fit(data, labels, config) -> Result<ShapeletClassifierFit, FdarError>` — end-to-end discover → transform → classify pipeline; `ShapeletClassifier` selects the inner classifier (kNN default, per canonical Hills/Lines; LDA optional), reusing the existing `classification/` module on the n×K shapelet-distance features. `ShapeletClassifierFit::predict(new_data)` classifies new curves reusing the stored shapelets + inner classifier. Reference: sktime `ShapeletTransformClassifier`. A criterion `shapelet` benchmark is added.
- All additive/non-breaking: existing public signatures unchanged; no new crate dependency (builds on `classification`, `distance`, `metric`, `parallel`, `FdMatrix`). Learning-shapelets (gradient) intentionally out of scope.

## [0.32.0]

### Added

- **Global Alignment Kernel (GAK)** (`metric::gak`): a positive-semi-definite Triangular Global Alignment Kernel (Cuturi 2011) for curve sets, built atop the existing soft-DTW alignment machinery. `gak(x: &[f64], y: &[f64], sigma: f64) -> f64` returns the normalized pairwise similarity in `[0,1]` (unit self-similarity) computed via a **log-domain** (log-sum-exp) forward DP — mandatory for numerical stability, as the raw-product recursion underflows to zero for series longer than ~50 points. `gak_gram_matrix(data: &FdMatrix, config: &GakConfig) -> Result<FdMatrix, FdarError>` builds an n×n Gram matrix that is symmetric by assignment (bit-exact) and PSD (unit diagonal), parallelized under the `parallel` feature. `sigma_gak(data: &FdMatrix) -> f64` provides a median-distance bandwidth heuristic. `GakConfig { sigma: Option<f64> }` (serde-gated) selects an explicit or auto σ. Reference baseline: tslearn@0.9.0 `gak`/`cdist_gak`/`sigma_gak`.
- **GAK Gram-matrix export for external precomputed-kernel SVM** (`metric::gak`): `gak_gram_train(data, config) -> Result<GakGramTrain, FdarError>` produces a training Gram (n_train × n_train, PSD, unit diagonal) plus the stored training self-kernels and resolved σ; `gak_gram_predict(&GakGramTrain, new_data) -> Result<FdMatrix, FdarError>` produces an n_test × n_train prediction Gram cross-normalized against the **stored** training self-kernels — matching the `sklearn SVC(kernel='precomputed')` convention. The split train/predict API prevents the silent self-kernel-normalization bug. fdars ships no SVM of its own; the exported Gram is fed to an external precomputed-kernel classifier.
- **Kernel-k-means clustering on curves** (`kernel_kmeans`): `kernel_kmeans_fd(data, config) -> Result<KernelKmeansResult, FdarError>` clusters a curve set through the GAK kernel using the kernel trick (feature-space assignment, **no explicit centroid curve**), with `n_init` random-partition restarts, empty-cluster recovery, and deterministic per-restart seeding. `KernelKmeansConfig { n_clusters, n_init, max_iter, tol, seed, gak }` (serde-gated, `Default`: n_init=10, max_iter=300, tol=1e-4). `KernelKmeansResult::predict(&FdMatrix)` assigns out-of-sample curves reusing the fitted σ/normalization via `gak_gram_predict`. Reference baseline: tslearn@0.9.0 `KernelKMeans`.
- All additive/non-breaking: existing public signatures are unchanged; no new crate dependency (builds on `metric::soft_dtw`, `distance`, and the existing clustering machinery).

## [0.22.0]

### Added

- **Unified PACE sparse FPCA** (`pace_fpca`): `pace_fpca(data: &IrregFdata, config: &PaceFpcaConfig) -> Result<PaceFpcaResult, FdarError>` in the new `pace_fpca` module — a single-call PACE (Yao–Müller–Wang) FPCA for sparse / irregularly-sampled functional data. Produces a kernel-smoothed mean, a symmetric eigendecomposition of the smoothed covariance surface (`irreg_fdata::cov_irreg`, eigenvalues + eigenfunctions), per-curve conditional-expectation (BLUP) FPC scores, and fitted continuous trajectories with pointwise prediction-variance confidence bands (`fitted_lower`/`fitted_upper`). `PaceFpcaConfig` carries `ncomp`, `bandwidth`, `sigma2`, `work_grid`, and `alpha`. Entry-point guards (empty data, curves with fewer than 2 observations, `ncomp` too large, non-positive `bandwidth`/`sigma2`, mismatched work grid, non-finite smoothed mean) return `FdarError` rather than panicking. Reuses existing `irreg_fdata` / smoothing / linear-algebra machinery; no new dependency.
- **Elastic multinomial regression** (`elastic_regression`): `elastic_multinomial(data, y: &[usize], argvals, ncomp_beta, lambda, max_iter, tol) -> Result<ElasticMultinomialResult, FdarError>` plus `predict_elastic_multinomial` — multi-class (K ≥ 2) elastic logistic regression over SRSF/SRVF space via one-vs-rest, extending the existing binary elastic logistic to complete fdars' elastic-regression family. `ElasticMultinomialResult` carries the per-class models, row-normalized class posteriors, argmax predicted labels, and training accuracy, with a `predict` convenience method. Input guards (fewer than 2 classes, non-contiguous labels, label/curve-count mismatch, empty/short input) return `FdarError`. The binary `elastic_logistic` / `predict_elastic_logistic` are retained unchanged; `ElasticLogisticResult` gains a feature-gated serde derive.
- All additive/non-breaking: existing public signatures are unchanged; no new crate dependency.

## [0.21.0]

### Added

- **Dense functional concurrent / varying-coefficient regression** (`concurrent_regression`): `concurrent_regression(response, predictors, argvals, bandwidth, kernel) -> Result<ConcurrentRegrResult, FdarError>` in the new `concurrent_regression` module — relates a functional response to one or more functional predictors on the *same* shared grid, recovering a smooth time-varying coefficient curve β(t). Estimated by pointwise OLS per grid column (with a ridge stabilizer) followed by local-linear kernel smoothing of the coefficient sequences, reusing the `smoothing` kernels. `ConcurrentRegrResult` carries `{ beta_curve (p×m), intercept, fitted, residuals, argvals }` with a time-varying intercept. Guards reject non-finite/non-positive bandwidth and underdetermined (`n ≤ p`) systems.
- **Functional GLM (exponential family)** (`scalar_on_function`): `functional_glm(data, y, family, scalar_covariates, ncomp, max_iter, tol) -> Result<FunctionalGlmResult, FdarError>` plus `predict_functional_glm` — an IRLS estimator over FPC scores (reusing the `functional_logistic` loop + `fdata_to_pc_1d`) generalized across a `#[non_exhaustive]` `GlmFamily { Binomial, Poisson, Gamma, Gaussian }`, each with its canonical link and variance function. `Binomial` reproduces the existing `functional_logistic` fit within tolerance. `FunctionalGlmResult` reports fitted values (μ), linear predictors (η), coefficients, dispersion-scaled standard errors, deviance, log-likelihood, AIC/BIC, and the embedded FPCA. Per-family response-domain and non-finite input guards return `FdarError` rather than panicking; the Poisson log-likelihood uses an inline Lanczos `ln_gamma`.
- All additive/non-breaking: existing public signatures (including `functional_logistic`) are unchanged; no new crate dependency.

## [0.20.0]

### Added

- **Constant/intercept basis** (`basis`): `constant_basis(t) -> Vec<f64>` — a column-major m×1 all-ones intercept column, usable in regression design matrices, mirroring the `bspline_basis`/`fourier_basis` convention.
- **AIC smoothing-parameter selection** (`smoothing`, `smooth_basis`): a new `CvCriterion::Aic` variant (`AIC = n·ln(RSS/n) + 2·tr(S)`, reusing the GCV hat-matrix trace) selectable in `optim_bandwidth`, and `smooth_basis_aic` for AIC-optimal basis-roughness λ selection alongside the existing `smooth_basis_gcv`. `CvCriterion` is now `#[non_exhaustive]`.
- **Unified depth dispatcher** (`depth`): `functional_depth(data, method: DepthMethod)` computes each curve's self-depth via a single entry point, with a `#[non_exhaustive]` `DepthMethod` enum (`FraimanMuniz { scale }`, `Band`, `ModifiedBand`, `RandomProjection { nproj, seed }`).
- **Depth-fence functional boxplot** (`depth`): `functional_boxplot(data, method, factor) -> FunctionalBoxplotResult` — the canonical López-Pintado–Romo boxplot with numeric outputs (median = deepest curve, 50% central region, `factor`×-inflated fence, and per-curve outlier flags). No plotting; numeric only.
- All additive/non-breaking: existing public signatures (kernel/basis smoothers, depth functions) are unchanged; no new dependency.

## [0.19.0]

### Added

- **Functional inference module** (`inference/`): fdars' first standalone functional-inference surface, closing the largest table-stakes gap identified in the R-ecosystem audit (functional inference was previously absent).
  - **Two-sample tests**: `t_perm_test` (integrated L2-of-difference permutation test), `f_perm_test` (integrated-F permutation test), `two_sample_mean_test` (Hotelling T² on a shared FPC basis), `mean_scb` (Degras simultaneous confidence bands for the mean), and `scb_two_sample_test` (SCB around the mean difference). Permutation tests default to 999 permutations with a deterministic `seed`; all return a `TestResult { statistic, p_value, n_perm }`.
  - **Functional-linear-model inference**: `flm_f_test` (overall-significance F-test on a fitted `FregreLmResult`), `flm_gof_test` (Ramsey–RESET-style residual lack-of-fit goodness-of-fit), and `oneway_anova_vstat` (asymptotic one-way functional ANOVA V-statistic with a Satterthwaite scaled-χ² p-value), added alongside the existing permutation `fanova`.
  - Self-contained χ² and F survival functions (regularized incomplete gamma / beta) — no new dependency.
  - All additive/non-breaking: existing public signatures (including `fanova`, `hotelling_t2`, `scb_mean_degras`) are unchanged.

_(No crate releases were published for the 0.15.0–0.18.0 development milestones' changelog entries; see the git history and `.planning/milestones/` for that work. 0.15.0–0.17.0 shipped to crates.io; 0.18.0 was an audit-only milestone with no code changes.)_

## [0.14.0]

### Added

- **Opt-in Sakoe–Chiba band for elastic alignment** (`alignment`): new `elastic_align_pair_banded`, `elastic_distance_banded`, `elastic_self_distance_matrix_banded`, `elastic_cross_distance_matrix_banded`, and `karcher_mean_banded`. A `band_frac` argument confines the dynamic-programming warp search to a diagonal corridor (`|γ(t) − t| ≤ band_frac` of the domain), turning the per-alignment cost from O(m²) into O(m·band) — ~4–5× faster at `band_frac = 0.1` — at the cost of disallowing warps wider than the band. Off by default; the existing unbanded functions are unchanged.

### Improved

- **Elastic DP alignment ~1.5–1.8× faster** (`alignment`, all callers: pairwise alignment, distance matrices, Karcher means): the `dp_edge_weight` inner loop now walks merged sub-interval breakpoints in integer units (exploiting the coprime neighborhood's `n ≤ 7`), eliminating four float divisions per step and hoisting the divisor out of the loop. Additional micro-opts: a precomputed `√(dr/dc)` table on uniform grids, hoisting `simpsons_weights` out of the O(n²) distance-matrix loops, thread-local reuse of the DP scratch buffers, and caching each curve's SRSF once per Karcher run. Results are unchanged within floating-point tolerance (R-validation suites pass).

### Fixed

- **`gmm_cluster` over-splitting** (#30): the covariance regularization floor was a fixed absolute `1e-6`, negligible on realistically-scaled features, so a collapsing component's log-likelihood could diverge and remove the BIC minimum (over-splitting) while saturating memberships. Replaced with a data-scaled floor `REG_REL · mean_j Var(feature_j)`, restoring the BIC minimum at the true K and graded posteriors for overlapping clusters.
- **B-spline basis path** (#33): (1) `fdata_to_basis` / `basis_to_fdata` transposed the result for `n > 1` curves — a curve-major buffer was passed to the column-major `FdMatrix::from_column_major`, so multi-curve projections/reconstructions were scrambled (worse than a constant fit, flat in `n_basis`, out of range); `n = 1` coincidentally worked. Now scattered into the matrix via `[(i, k)]` indexing. (2) `basis_nbasis_cv` (`Cv` criterion) always selected the maximum `n_basis` because it scored held-out curves against their own data (no true hold-out); now cross-validates over **time points** (fit on retained points, predict held-out), yielding a genuine complexity-penalizing criterion. GCV/AIC/BIC were already correct.
- **`gauss_model` / `joint_gauss_model` constant mean offset** (#34): generated samples were shifted by a constant (~+1) from the data mean. The augmented SRSF coordinate encodes the curve level at the domain midpoint (`m/2`), but reconstruction passed it to `srsf_inverse` as the start value `f(argvals[0])`. Now reconstructs from a zero start and shifts so the midpoint matches, so samples reproduce the data mean.

## [0.13.0]

### Added

- **`normalize()` / `normalize_with_argvals()`** (`fdata.rs`): Unified normalization with 8 methods via `NormalizationMethod` enum — column-wise: `Center`, `Autoscale` (unit variance), `Pareto` (sqrt-std), `Range` (min-max); row-wise: `CurveCenter`, `CurveStandardize`, `CurveRange`, `CurveLp(p)` (L1, L2, L-inf, any Lp via integration). (11 tests)

## [0.12.2]

### Added

- **`FdMatrix::submatrix`**, **`select_rows`**, **`select_columns`**: Efficient matrix subsetting methods.
- **`RegressionLayer.selection_extra`**: Model selection details (`serde_json::Value` behind serde feature).
- **`AlignmentLayer::to_karcher_mean_result()`**: Reconstruct `KarcherMeanResult` from layer fields for elastic FPCA/changepoint.
- **`SpmChartLayer::from_chart()`**: Lossless construction from `SpmChart` with all FPCA fields.
- **`SpmChartLayer::can_monitor()`**: Check if layer has enough state for field-based monitoring.

### Improved

- **API documentation**: Added import guidance section and feature flag table to `lib.rs`.
- **`linalg` feature**: Clarified in Cargo.toml that it gates `faer`/`anofox-regression` only; basic linear algebra (Cholesky, OLS) is always available.

## [0.12.1]

### Added

- **`ExplainLayer.extra` → `serde_json::Value`** (#29): Arbitrary JSON support behind `serde` feature, unblocking 8+ app node types. `serde_json` added as optional dependency.
- **`RegressionLayer.fpca`** (#29): Stores FPCA decomposition. `From<&FregreLmResult>` and `From<&PlsRegressionResult>` conversions preserve internal state for explain functions.
- **`vert/horiz/joint_fpca_from_alignment`** (#29): Accept raw fields (aligned_data, gammas, mean_srsf, argvals) instead of `KarcherMeanResult`.
- **`spm_monitor_from_fields`** (#29): Phase II monitoring from raw FPCA fields (mean, rotation, weights, eigenvalues, UCLs) instead of `SpmChart`. Bitwise-identical to `spm_monitor`.
- **`SpmChartLayer.fpca_rotation`**: Stores FPCA rotation matrix for field-based monitoring.

## [0.12.0]

### Added

- **`AlignmentOutput` trait** (#26): Common interface (`mean`, `mean_srsf`, `aligned_data`, `gammas`, `converged`, `n_iter`) implemented for `KarcherMeanResult` and `RobustKarcherResult`. `From<RobustKarcherResult> for KarcherMeanResult` conversion. Enables interchangeable alignment methods in downstream code.
- **`FdaData` layer enhancements** (#28): Multiple grouping variables (`Vec<GroupVar>`), outliergram parabola coefficients, regression model metadata (`model_name`, `n_obs`), alignment convergence info, SPM FPCA state.
- **Shared `linalg.rs` module**: Unified `cholesky_factor`, `cholesky_solve`, `cholesky_forward_back`, `compute_xtx` — eliminates 4x Cholesky duplication.
- **Shared `distance.rs` module**: Generic `pairwise_distance_matrix` builder with closure-based distance + parallelism. Presets: `l2_distance_matrix`, `euclidean_distance_matrix`, `cross_distance_matrix`.
- **Shared `validation.rs` module**: `validate_fdata`, `validate_response`, `validate_labels`, `validate_dist_mat`, `validate_ncomp`.
- **Shared helpers**: `gaussian_kernel`, `bandwidth_candidates_from_dists`, `quantile_sorted`, `r_squared`, `r_squared_adj`, `aic`, `bic`.
- **`CvSelectionResult<T>`**: Generic CV hyperparameter selection result type.

### Fixed

- **Deduplicated `quantile_sorted`** (4 implementations → 1 canonical in `helpers.rs`). Fixed unsafe `floor() as usize` without bounds check in `scalar_on_function/bootstrap.rs`.
- **Deduplicated `subset_rows`** (3 implementations → 1 in `cv.rs`).
- **Removed dead code**: `_srsf_single_wrapper` in generative.rs, dead `quantile_sorted` in conformal/mod.rs.
- **Consistent conventions**: Added `#[non_exhaustive]` to 17 public structs, `PartialEq` to 6 structs missing it.

## [0.11.0]

### Breaking Changes

- **Clustering refactored to distance-matrix-driven**: Removed `elastic_kmeans`, `elastic_hierarchical`, `ElasticClusterConfig`, `ElasticClusterMethod`, `ElasticClusterResult`, `ElasticDendrogram`. Replaced with generic `kmedoids_from_distances`, `hierarchical_from_distances`, `Dendrogram`, `KMedoidsConfig`, `KMedoidsResult`, `Linkage` — all work with any precomputed distance matrix.

### Added

- **PLS regression** (`scalar_on_function/pls.rs`): `fregre_pls` and `predict_fregre_pls` for scalar-on-function regression using PLS components with optional scalar covariates. New type `PlsRegressionResult`.
- **Pluggable CV metrics** (`cv.rs`): Standalone metric functions (`metric_rmse`, `metric_mae`, `metric_r_squared`, `metric_accuracy`, `metric_precision`, `metric_recall`, `metric_f1`) and `cv_fdata_with_metrics` for user-defined scoring. Convenience sets `regression_metrics()`, `classification_metrics()`.
- **OOF predictions in fregre_cv** (#25): `FregreCvResult` now includes `oof_predictions`, `fold_assignments`, and `fold_errors` at the optimal K.
- **Distance-matrix variants**: `knn_classify_from_distances`, `kernel_classify_from_distances`, `fregre_np_from_distances`, `predict_fregre_np_from_distances`, `silhouette_score_from_distances`, `calinski_harabasz_from_distances` — all accept any precomputed distance matrix.
- **FdaData wire module** (`wire.rs`): Unified layered data container for pipeline interchange with 15 layer types (Fpca, Pls, Alignment, Distances, Depth, Outliers, Clusters, Regression, Tolerance, Spm, Explain, etc.). Composable, serde-enabled, designed for visual pipeline apps.
- **Berkeley growth example** (example 28): CV experiment predicting adult height from growth curves with P-spline smoothing, GCV model selection, and 10-fold CV comparing `fregre_lm` vs `fregre_pls`.
- **Reference documentation**: `documentation/spm_references.md` and `documentation/alignment_references.md` mapping 100+ functions to source papers with DOI links.

## [0.10.0]

### Fixed

- **B-spline cross-grid evaluation** (issue #21): `pspline_fit_1d` now stores the knot vector and order in `PsplineFitResult`. New `pspline_evaluate` function evaluates fitted P-splines on arbitrary grids using stored knots. New `bspline_basis_from_knots` evaluates B-spline basis from pre-computed knots. `construct_bspline_knots` is now public. (4 regression tests)
- **FPCA grid-density invariance** (issue #22): `fdata_to_pc_1d` now accepts `argvals` and uses Simpson's-rule integration weights in the SVD, making scores invariant to grid resolution. `FpcaResult` stores weights; `project()` uses weighted inner products. `fdata_to_pls_1d` similarly updated. All 13 callers, 3 examples, and `FpcPredictor` trait updated. (6 regression tests)

### Added (issue #23 features)

- **`pspline_fit_gcv`** (`basis/pspline.rs`): Automatic lambda selection via GCV minimization over a 25-point log-spaced grid. (2 tests)
- **`fdata_interpolate`** (`helpers.rs`): Resample functional data to a new grid with `InterpolationMethod::Linear` or `CubicHermite` (Fritsch-Carlson monotone C1). (3 tests)
- **`outliergram`** (`outliers.rs`): Outliergram combining MEI and MBD with parabolic threshold and IQR-based outlier detection. New type `OutligramResult`. (3 tests)
- **`magnitude_shape_outlyingness`** (`outliers.rs`): Magnitude-shape decomposition of outlyingness (1 - MBD for magnitude, normalized direction distance for shape). New type `MagnitudeShapeResult`. (2 tests)
- **Serde support** (issue #24): Optional `serde` feature flag adds `Serialize`/`Deserialize` derives to `FdMatrix`, `FpcaResult`, `PlsResult`, `SpmChart`, `SpmConfig`, `ControlLimit`, `ControlLimitMethod`, `MfSpmChart`, `MfpcaResult`, `MfpcaConfig`, `SpmMonitorResult`. Enables persistent Phase I/II monitoring workflows. (1 roundtrip test)

### Added

#### Alignment Module — 6 new advanced features

- **Multivariate curve Karcher mean** (`alignment/nd.rs`): iterative Karcher mean, covariance estimation, and PCA for R^d curves with shared warping. New types: `KarcherMeanResultNd`, `PcaNdResult`. Functions: `karcher_mean_nd`, `karcher_covariance_nd`, `pca_nd`
- **Gaussian generative model** (`alignment/generative.rs`): sample synthetic curves from fitted amplitude (vertical FPCA) and phase (horizontal FPCA) Gaussian models; joint model preserves amplitude-phase correlation. New type: `GenerativeModelResult`. Functions: `gauss_model`, `joint_gauss_model`
- **Bayesian alignment** (`alignment/bayesian.rs`): pairwise alignment via preconditioned Crank-Nicolson (pCN) MCMC on the Hilbert sphere with posterior warping function samples, credible bands, and acceptance diagnostics. New types: `BayesianAlignConfig`, `BayesianAlignmentResult`. Function: `bayesian_align_pair`
- **Curve geodesic interpolation** (`alignment/geodesic.rs`): geodesic paths between curves in elastic space — amplitude interpolation in SRSF space, phase interpolation on the Hilbert sphere; 1-D and N-D variants. New types: `GeodesicPath`, `GeodesicPathNd`. Functions: `curve_geodesic`, `curve_geodesic_nd`
- **Peak persistence diagram** (`alignment/persistence.rs`): topology-based automatic lambda selection by tracking peak birth/death across a lambda sweep of Karcher means. New type: `PersistenceDiagramResult`. Function: `peak_persistence`
- **Horizontal FPNS** (`alignment/fpns.rs`): Functional Principal Nested Spheres for warping functions — nonlinear PCA on the Hilbert sphere via iterative geodesic principal direction extraction. New type: `FpnsResult`. Function: `horiz_fpns`
- 25 new alignment tests

#### Alignment Module — 9 additional gaps

- **Elastic depth** (`alignment/elastic_depth.rs`): amplitude + phase decomposed functional depth via inverse-average-distance on elastic distance matrices. New type: `ElasticDepthResult`. Function: `elastic_depth`
- **Robust Karcher mean** (`alignment/robust_karcher.rs`): Karcher median via iterative Weiszfeld algorithm on the elastic manifold, and trimmed Karcher mean that removes the most distant curves. New types: `RobustKarcherConfig`, `RobustKarcherResult`. Functions: `karcher_median`, `robust_karcher_mean`
- **SRVF outlier detection** (`alignment/outlier.rs`): detect outlier curves via elastic distances from a reference (mean or median) with Tukey fence thresholding and amplitude/phase decomposition. New types: `ElasticOutlierConfig`, `ElasticOutlierResult`. Function: `elastic_outlier_detection`
- **Closed curve alignment** (`alignment/closed.rs`): alignment for periodic/closed curves with coarse-to-fine rotation search over circular starting-point shifts, plus Karcher mean for closed curves. New types: `ClosedAlignmentResult`, `ClosedKarcherMeanResult`. Functions: `elastic_align_pair_closed`, `elastic_distance_closed`, `karcher_mean_closed`
- **Elastic partial matching** (`alignment/partial_match.rs`): find the best-aligned subcurve of a longer target curve via sliding variable-length window search. New types: `PartialMatchConfig`, `PartialMatchResult`. Function: `elastic_partial_match`
- **Multi-resolution alignment** (`alignment/multires.rs`): coarse DP on a subsampled grid + fine gradient refinement on the original resolution for faster alignment of long curves. New type: `MultiresConfig`. Function: `elastic_align_pair_multires`
- **Shape confidence intervals** (`alignment/shape_ci.rs`): bootstrap confidence bands for the elastic Karcher mean via resampling and alignment of bootstrap means. New types: `ShapeCiConfig`, `ShapeCiResult`. Function: `shape_confidence_interval`
- **Transfer alignment** (`alignment/transfer.rs`): align curves from a target population to a source population's coordinate system via bridging warps composed with within-population warps. New types: `TransferAlignConfig`, `TransferAlignResult`. Function: `transfer_alignment`
- 31 new alignment tests; total: 2,492 tests (1,808 unit + 684 integration/doc)
- All new types and functions re-exported in `lib.rs` and `prelude.rs`

## [0.9.0] - 2026-03-17

### Added

#### SPM Module — 12 new submodules

- **Automatic ncomp selection** (`spm/ncomp.rs`): `select_ncomp` with cumulative variance, elbow detection, and fixed methods. New type: `NcompMethod`
- **Per-PC T² contributions** (`spm/contrib.rs`): `t2_pc_contributions` returns an n × ncomp matrix whose rows sum to the Hotelling T² value, enabling per-component fault attribution
- **Runs/zone rules** (`spm/rules.rs`): Western Electric (WE1–WE4) and Nelson (5–7) pattern detection rules for control charts; custom run rules. New types: `ChartRule`, `RuleViolation`. Functions: `evaluate_rules`, `western_electric_rules`, `nelson_rules`
- **Bootstrap/robust control limits** (`spm/bootstrap.rs`): empirical quantile, bootstrap resampling, and Gaussian KDE alternatives to parametric chi-squared limits. New type: `ControlLimitMethod`. Functions: `t2_limit_robust`, `spe_limit_robust`
- **ARL computation** (`spm/arl.rs`): Monte Carlo average run length simulation for T², EWMA-T², and SPE charts with parallelized replicates. New types: `ArlConfig`, `ArlResult`. Functions: `arl0_t2`, `arl1_t2`, `arl0_ewma_t2`, `arl0_spe`
- **MEWMA monitoring** (`spm/mewma.rs`): multivariate EWMA with asymptotic or exact time-dependent covariance and chi-squared UCL. New types: `MewmaConfig`, `MewmaMonitorResult`. Function: `spm_mewma_monitor`
- **Profile monitoring** (`spm/profile.rs`): rolling-window FOSR coefficient monitoring via FPCA and T² for detecting changes in predictor–response relationships. New types: `ProfileMonitorConfig`, `ProfileChart`, `ProfileMonitorResult`. Functions: `profile_phase1`, `profile_monitor`
- **Partial-domain monitoring** (`spm/partial.rs`): monitor incomplete functional observations using conditional expectation (BLUP), partial projection, or zero-padding. New types: `DomainCompletion`, `PartialDomainConfig`, `PartialMonitorResult`. Functions: `spm_monitor_partial`, `spm_monitor_partial_batch`
- **Phase-aware (elastic) SPM** (`spm/elastic_spm.rs`): separates amplitude and phase variation via Karcher mean alignment, then monitors each component independently. New types: `ElasticSpmConfig`, `ElasticSpmChart`, `ElasticSpmMonitorResult`. Functions: `elastic_spm_phase1`, `elastic_spm_monitor`
- **CUSUM monitoring** (`spm/cusum.rs`): multivariate (Crosier's MCUSUM) and per-component univariate CUSUM charts for detecting small sustained shifts; optional automatic restart after alarms. New types: `CusumConfig`, `CusumMonitorResult`. Functions: `spm_cusum_monitor`, `spm_cusum_monitor_with_restart`
- **Adaptive EWMA (AMFEWMA)** (`spm/amewma.rs`): dynamically adjusts smoothing parameter λ_t based on prediction error magnitude — small λ for persistent shifts, large λ for sudden shifts. New types: `AmewmaConfig`, `AmewmaMonitorResult`. Function: `spm_amewma_monitor`
- **Iterative Phase I** (`spm/iterative.rs`): repeatedly builds charts, removes out-of-control observations, and re-estimates until convergence for robust chart construction from contaminated data. New types: `IterativePhase1Config`, `IterativePhase1Result`. Function: `spm_phase1_iterative`

#### Alignment Module — 8 new features

- **Lambda cross-validation** (`alignment/lambda_cv.rs`): K-fold CV for optimal alignment regularization parameter selection. New types: `LambdaCvConfig`, `LambdaCvResult`. Function: `lambda_cv`
- **Warp statistics** (`alignment/warp_stats.rs`): pointwise mean, standard deviation, confidence bands, and Karcher mean warp on the Hilbert sphere with geodesic distances. New type: `WarpStatistics`. Function: `warp_statistics`
- **Phase box plots** (`alignment/phase_boxplot.rs`): functional box plots for warping functions using modified band depth, with central region, whiskers, and outlier detection. New type: `PhaseBoxplot`. Function: `phase_boxplot`
- **Elastic clustering** (`alignment/clustering.rs`): k-means++ with Karcher mean centers and agglomerative hierarchical clustering (single/complete/average linkage) using elastic distances. New types: `ElasticClusterConfig`, `ElasticClusterMethod`, `ElasticClusterResult`, `ElasticDendrogram`. Functions: `elastic_kmeans`, `elastic_hierarchical`, `cut_dendrogram`
- **Registration diagnostics** (`alignment/diagnostics.rs`): detect registration failures via warp complexity, smoothness, and amplitude improvement metrics with configurable thresholds. New types: `AlignmentDiagnostic`, `AlignmentDiagnosticSummary`, `DiagnosticConfig`. Functions: `diagnose_alignment`, `diagnose_pairwise`
- **Elastic shape analysis** (`alignment/shape.rs`): quotient space operations under reparameterization, translation, and scale invariance — orbit representatives, shape distances, shape means, and distance matrices. New types: `ShapeQuotient`, `OrbitRepresentative`, `ShapeDistanceResult`, `ShapeMeanResult`. Functions: `orbit_representative`, `shape_distance`, `shape_mean`, `shape_self_distance_matrix`
- **Warp inversion** (`alignment/srsf.rs`): `invert_warp` computes γ⁻¹ via monotone interpolation; `warp_inverse_error` measures ‖γ∘γ⁻¹ − id‖∞
- **Penalized alignment** (`alignment/pairwise.rs`): `WarpPenaltyType` enum (first-order, second-order, combined) and `elastic_align_pair_penalized` for curvature-penalized registration

#### Test & documentation

- 98 new tests across SPM (55) and alignment (43); total: 2,436 tests (1,752 unit + 684 integration/doc)
- A-grade documentation on all 19 SPM files: equation/page citations, error bounds, `#[must_use]` attributes
- All new types and functions re-exported in `lib.rs` and `prelude.rs`

## [0.8.5] - 2026-03-14

### Added

- **Statistical Process Monitoring module** (`spm/`): complete FPCA-based control chart framework for functional data — Hotelling T² and SPE statistics (`stats.rs`), chi-squared and moment-matched control limits (`control.rs`), Phase I/II univariate and multivariate monitoring (`phase.rs`), EWMA smoothing with adjusted eigenvalues (`ewma.rs`), Functional Regression Control Chart via FOSR residuals (`frcc.rs`), per-variable T²/SPE contribution diagnostics (`contrib.rs`), self-contained chi-squared CDF/quantile implementation (`chi_squared.rs`). New types: `SpmChart`, `MfSpmChart`, `SpmMonitorResult`, `ControlLimit`, `EwmaConfig`, `EwmaMonitorResult`, `FrccChart`, `FrccConfig`, `FrccMonitorResult`, `MfpcaConfig`, `MfpcaResult`, `SpmConfig`
- **Multivariate FPCA** (`spm/mfpca.rs`): standardize p functional variables, stack, joint SVD with `project()` and `reconstruct()` methods on `MfpcaResult`
- **Scalar-on-Shape regression** (`elastic_regression/scalar_on_shape.rs`): phase-invariant scalar-on-function regression using Fisher-Rao inner product and DP alignment; three index function methods via `IndexMethod` enum (`Identity`, `Polynomial`, `NadarayaWatson`); alternating estimation of β, h, g with Fourier basis representation and roughness penalty. New types: `ScalarOnShapeConfig`, `ScalarOnShapeResult`, `IndexMethod`
- **Phase tolerance bands** (`tolerance/elastic.rs`): `phase_tolerance_band` maps warping functions to tangent space of the Hilbert sphere via shooting vectors, computes FPCA tolerance bands, and maps bounds back to warping functions (γ). `elastic_tolerance_band_with_config` computes both amplitude and phase bands in a single Karcher mean pass. New types: `PhaseToleranceBand`, `ElasticToleranceBandResult`, `ElasticToleranceConfig`
- 159 new tests: 55 SPM unit, 32 scalar-on-shape unit, 34 SPM integration/validation, 12 phase tolerance band unit, 16 phase band integration/validation, 7 conformal generic, 3 elastic changepoint
- SPM, scalar-on-shape, and tolerance band re-exports in `lib.rs` and `prelude.rs`
- `#[must_use]` on `elastic_tolerance_band`
- **Andrews curves** (`andrews.rs`): `andrews_transform` maps p-dimensional observations to Fourier curves on [-π,π]; `andrews_loadings` visualizes FPCA loading vectors as Andrews curves; `AndrewsResult`, `AndrewsLoadings` types
- **Covariance kernels & GP** (`covariance.rs`): `CovKernel` enum with 8 kernel types (Gaussian, Exponential, Matérn, Brownian, Periodic, Linear, Polynomial, White Noise) and Sum/Product kernel algebra; `covariance_matrix` builds m×m kernel matrices; `generate_gaussian_process` produces n GP sample paths via Cholesky decomposition; `GaussianProcessResult` type
- **RPD depth** (`depth/rpd.rs`): Random Projection with Derivatives depth — enriches random projections with finite-difference derivative information for shape-sensitive depth ordering; `rpd_depth_1d`, `rpd_depth_1d_seeded`
- **Three distance semimetrics**: PCA-based (`metric/pca.rs`, L2 in PC score space via SVD), derivative-based (`metric/deriv.rs`, L2 between k-th finite differences), basis coefficient (`metric/basis_coef.rs`, Euclidean distance in B-spline/Fourier coefficient space); each with `_self_1d` and `_cross_1d` variants
- **KL divergence** (`metric/kl.rs`): symmetrized Kullback-Leibler divergence treating curves as probability densities with epsilon regularization; `kl_self_1d`, `kl_cross_1d`
- **Robust regression** (`scalar_on_function/robust.rs`): L1 (LAD) regression via IRLS (`fregre_l1`), Huber M-estimation (`fregre_huber`), prediction (`predict_fregre_robust`), and `FregreRobustResult` struct
- **Predict/project methods on result types**: `FpcaResult::project()`/`reconstruct()`, `PlsResult::project()`, `KmeansResult::predict()`, `FuzzyCmeansResult::predict()`
- **`FdMatrix::iter_rows()`/`iter_columns()`**: row iterator (yields `Vec<f64>`), column iterator (zero-copy `&[f64]`)
- **Builder configs for smooth_basis**: `SmoothBasisGcvConfig`, `BasisNbasisCvConfig` with `Default` impls and `_with_config()` entry points
- **3 new benchmark files**: `smoothing_benchmarks.rs` (33 cases), `basis_benchmarks.rs` (22 cases), `matrix_benchmarks.rs` (45 cases)
- 89 new tests for Andrews curves (17), covariance/GP (35), RPD depth (7), semimetrics (22), KL divergence (8)
- 119 new `explain_generic` tests, 72 new `smooth_basis` tests, 14 new `famm` tests, and more across regression, clustering, matrix modules

### Changed

- **Smoothing API Result migration**: `nadaraya_watson`, `local_linear`, `local_polynomial`, `knn_smoother`, `smoothing_matrix_nw` now return `Result<Vec<f64>, FdarError>` with input validation
- **`famm.rs` parallelism**: per-component scalar mixed model fitting now uses `iter_maybe_parallel!`
- **`#[non_exhaustive]`** on 33 public enums and 102 public structs for forward-compatible API evolution
- **Actionable error diagnostics**: 30 `ComputationFailed` error messages across 20 files now include "what to try" hints (e.g., SVD → "try reducing ncomp", Cholesky → "try increasing lambda", zero variance → "check your data")
- Replaced last `.unwrap()` in library code (`seasonal/mod.rs`) with graceful fallback
- **Breaking**: `conformal_generic_regression` and `conformal_generic_classification` gain `calibration_indices: Option<&[usize]>` parameter for held-out calibration (pass `None` for previous random-split behavior)
- **Breaking**: `conformal_generic_classification` now rejects multiclass models with an error (previously produced degenerate one-hot conformal sets silently)
- **Breaking**: `elastic_amp_changepoint` and `elastic_ph_changepoint` remove unused `_cov_kernel` and `_cov_bandwidth` parameters
- Clippy pedantic cleanup (82 warnings fixed across 41 files)

## [0.8.4] - 2026-03-13

### Added

- **2D Function-on-Scalar Regression** (`fosr_2d`): surface-valued functional responses Y(s,t) with anisotropic tensor-product penalty (Kronecker-structured), GCV selection for both smoothing parameters, and convenience reshape methods (`beta_surface`, `r_squared_surface`, `residual_surface`). New types: `Grid2d`, `FosrResult2d`
- **`prelude` module**: `use fdars_core::prelude::*` imports ~30 most common types
- **`elastic` module**: unified re-export of all elastic_* modules
- **`ProjectionBasisType` enum**: replaces `basis_type: i32` magic numbers in GMM and basis modules
- **Builder config structs**: `GmmClusterConfig`, `StlConfig`, `ConformalConfig` with `Default` impls and `_with_config()` entry points
- **`FdMatrix` row methods**: `row_to_buf`, `row_dot`, `row_l2_sq` for zero-allocation row access
- **`lib.rs` re-exports** for 8 modules (regression, clustering, metric, depth, outliers, utility, fdata, basis)
- **`#[must_use]`** on 74 expensive public functions
- **`Debug + Clone`** on 65 public result types; `PartialEq` on 97 public types
- **Doc examples**: 37 new `# Examples` doc tests on public functions (alignment, basis, classification, conformal, depth, explain, metric, regression, scalar_on_function, smoothing, tolerance, etc.)
- Shared `test_helpers` module with `uniform_grid` replacing 17 duplicated definitions
- 37 new tests (conformal elastic, elastic regression configs, tricube kernel) and 12 new 2D FOSR tests

### Changed

- **Module splits**: 13 monolithic files split into submodule directories (classification, depth, streaming_depth, irreg_fdata, explain/helpers, metric, conformal, explain_generic, elastic_regression, basis, gmm, detrend, tolerance)
- Integration tests consolidated from 10 versioned files into 5 topically-named files
- Benchmark suite expanded with 4 new criterion benchmarks (classification, alignment, regression, explainability)
- Shared linalg helpers consolidated from duplicated Cholesky/Mahalanobis code into `linalg` module
- Complete `Result<T, FdarError>` migration: all public functions now return `Result`, including tolerance module
- NaN-safe sorting: replaced 46 inline patterns with `helpers::sort_nan_safe`
- Applied rustfmt to all source, bench, test, and example files
- **Clippy pedantic cleanup** (82 warnings fixed across 41 files): `let...else` patterns, explicit imports replacing wildcard `use super::*`, digit-separated numeric literals, `usize::from(bool)`, `sort_unstable`, `for x in &mut container`, inclusive ranges, `needless_pass_by_value` (Vec → &[T])

### Fixed

- Changepoint p-values: removed dead `CovKernel` enum and unused parameters; replaced Brownian bridge with permutation testing (#18)
- Generic conformal data leakage: `calibration_indices` parameter allows held-out calibration to preserve finite-sample coverage guarantee (#20)
- Generic conformal multiclass: reject multiclass models whose `predict_from_scores` returns class labels instead of probabilities (#20)
- Replaced `.unwrap()` calls with `Result<T, FdarError>` in clustering, `cholesky_factor`, and VIF diagnostics

### Performance

- kNN partial sort: `select_nth_unstable` replaces full sort (O(n) vs O(n log n))
- SHAP sparse coalitions: skip zero entries in ATA accumulation
- Pre-allocated buffers in SHAP and PDP inner loops
- SRSF caching: pre-compute transforms once in elastic distance matrices
- Eliminated `to_row_major()` copies in DTW, soft-DTW, Fourier, hshift metrics
- Parallelized hot loops in depth projections, k-means++, outlier variance/trimmed stats, FOSR fitted values

## [0.8.3] - 2026-03-11

### Added

- **Model selection framework**: `aic` and `bic` fields on `FregreLmResult` and `FunctionalLogisticResult`; new `SelectionCriterion` enum, `ModelSelectionResult` struct, and `model_selection_ncomp()` utility
- **Predict methods**: standalone `predict_functional_logistic`, `predict_elastic_regression`, `predict_elastic_logistic`; `.predict()` convenience methods on all result structs
- **Gradient functions**: `gradient_nonuniform()` for non-uniform grids, `gradient()` auto-dispatch wrapper
- 9 new R-validated tests (conformal, cross-validation, explainability consistency, elastic changepoint)
- Inline documentation of variance convention choices at 4 key locations

### Changed

- **Breaking**: renamed `covariates` to `scalar_covariates` in all classification functions for consistency with `scalar_on_function`
- Split `explain.rs` (6516 lines, 44 public functions) into 10 focused submodules under `src/explain/` with zero downstream breakage
- Tightened R validation test tolerances (L2 norm, distance matrix, SRSF roundtrip, local polynomial)

## [0.8.2] - 2026-03-11

### Fixed

- **29 correctness bugs** from deep validation rounds 3-7:
  - Conformal prediction: Jackknife+ lower quantile uses floor per Barber et al. 2021; CV+ calls fit_predict once per fold
  - 2D integration weights use column-major layout matching FdMatrix
  - AIC/BIC use total EDF for multi-curve smoothing
  - `fregre_basis_cv` applies roughness penalty instead of ridge
  - `local_polynomial` degree=0 delegates to Nadaraya-Watson
  - `compute_coefficient_se` uses covariance diagonal, not L2 norm
  - Logistic and generic SHAP `base_value` corrected
  - QDA covariance uses Bessel's correction (n-1 divisor)
  - CV passes covariates through to LDA/QDA/kNN; fixes double remap_labels
  - Hilbert transform branches on odd/even signal length
  - Equivalence test p-value divides by nb (was 2*nb)
  - Karcher mean resets convergence flag before fine iterations
  - Soft-DTW self-distance computes diagonal explicitly
  - Edge case guards for `deriv_1d`, `deriv_2d`, `compute_step_sizes`, `create_folds`

## [0.8.1] - 2026-03-11

### Added

- **Conformal prediction module** (`conformal`): split conformal inference for regression (`conformal_fregre_lm`, `conformal_elastic_regression`) and classification (LDA, kNN, elastic logistic) with Adaptive Prediction Sets scoring; calibration utilities
- **`outliers_threshold_lrt_with_dist`**: returns full bootstrap null distribution alongside threshold for per-curve p-value computation
- **Generic explainability framework** (`explain_generic`): `FpcPredictor` trait unifying regression, binary, and multiclass models; 15 model-agnostic functions (PDP, SHAP, ALE, LIME, permutation importance, Sobol, Friedman H, anchors, counterfactuals, prototype/criticism, saliency, VIF, domain selection, stability)
- Cross-validation fold utilities (`cv` module)
- `ClassifFit` struct with `FpcPredictor` impl for LDA/QDA/kNN classifiers

### Fixed

- Changepoint p-values always returning 1.0: normalization mismatch between observed CUSUM statistic and Brownian bridge simulation
- Panic on extreme `trim` values in outlier detection: underflow and OOB now clamped safely

## [0.8.0] - 2026-03-10

### Added

- **Elastic FPCA**: vertical, horizontal, and joint functional PCA after SRSF alignment
- **Elastic regression**: alignment-integrated scalar-on-function regression, PCR, and logistic classification
- **Elastic changepoint detection**: amplitude and phase changepoint tests with permutation inference
- **Elastic attribution**: amplitude vs phase importance decomposition for elastic models
- **Smooth basis**: B-spline and Fourier basis representation with smoothing penalty and GCV selection
- **14 new explainability features** (total: 28): LOO-CV/PRESS diagnostics, Sobol indices, calibration diagnostics (Brier, log loss, Hosmer-Lemeshow), functional saliency maps, domain selection, conditional permutation importance, counterfactual explanations, prototype/criticism selection (MMD), LIME, ECE/MCE/ACE, regression depth diagnostics, stability/robustness analysis, anchor explanations
- 26 runnable examples with comprehensive documentation

### Changed

- Refactored all complexity hotspots: max cyclomatic 11 (from 27), max cognitive 17 (from 73)

## [0.7.2] - 2026-03-06

### Added

- 22 new R-validated tests covering irregular functional data, detrending, seasonal analysis
- `irreg_fdata` module for irregular/sparse functional data
- Seeded random projections (`random_projection_1d_seeded`, `random_tukey_1d_seeded`) for reproducible depth ordering
- Comprehensive `VALIDATION.md` documenting observed accuracy for every validated metric

### Changed

- **Breaking**: `functional_spatial_1d()` gains a third parameter `argvals: Option<&[f64]>` (pass `None` for previous behavior)

### Fixed

- **Simpson's 1/3 integration** replaces trapezoidal rule in `simpsons_weights()` and cumulative integration, reducing inner product and norm errors by 3+ orders of magnitude
- **5-point central difference gradient** (O(h^4)) replaces 3-point stencil in `gradient_uniform()`, improving SRSF round-trip fidelity
- Functional spatial depth now uses L2 integration weights via Simpson's rule
- Modified epigraph index matches R's `roahd::MEI` using `<=` comparison
- Bessel's correction (n-1 divisor) in tolerance band variance estimation
- REML divisor (n-p) in FAMM variance component updates

### Performance

- Tri-cube kernel added to smoothing; LOESS now uses tri-cube by default (matching R's `loess()`)

## [0.7.1] - 2026-03-06

### Fixed

- **TSRVF tangent vector smoothing**: DP alignment kinks propagated into SRSF and dominated tangent vectors. Added Nadaraya-Watson smoothing (Gaussian kernel, bandwidth = 2 grid spacings) to aligned SRSFs and mean SRSF in `tsrvf_from_alignment`
- Fixed Karcher mean premature convergence after 2 iterations
- Fixed `tsrvf_inverse` using mean initial value for all curves

## [0.7.0] - 2026-03-05

### Added

- **Scalar-on-function regression** (`scalar_on_function`): FPC-based linear model (`fregre_lm`), nonparametric kernel regression (`fregre_np_mixed`), functional logistic regression, cross-validated component selection (`fregre_cv`)
- **Function-on-scalar regression** (`function_on_scalar`): penalized pointwise OLS (`fosr`), FPC-based FOSR (`fosr_fpc`) matching R's `fda.usc`, functional ANOVA with permutation tests
- **Gaussian mixture model clustering** (`gmm`): EM algorithm with full/diagonal/spherical covariance, automatic K selection via BIC/ICL, prediction for new observations
- **Functional classification** (`classification`): LDA, QDA, k-NN, kernel, and DD-classifier with cross-validation support and mixed scalar/functional predictors
- **Functional mixed effects models** (`famm`): FPCA-based functional mixed model with iterative GLS + REML variance estimation, subject-level random effects, prediction, and permutation hypothesis tests
- 5 new runnable examples covering all new modules

### Changed

- Reduced max cognitive complexity from 82 to 29; max cyclomatic from 22 to 11
- FOSR FPC implementation now matches R reference (`fda.usc::fregre.pc`)
- FAMM variance estimation uses iterative REML, closing gap with R's `lmer`

## [0.6.2] - 2026-03-05

### Added

- **Landmark registration** (`landmark`): align functional data using known landmark features (peaks, valleys, zero-crossings) with monotone cubic Hermite interpolation (Fritsch-Carlson)
- **TSRVF transform**: transported square-root velocity function for projecting elastically-aligned curves into tangent space; `tsrvf_transform`, `tsrvf_from_alignment`, `tsrvf_inverse`
- **Warping utilities** (`warping`): `gam_to_psi`/`psi_to_gam`, Karcher mean on the sphere, gamma inversion, geodesic shooting
- **Constrained elastic alignment** (`elastic_align_pair_constrained`): landmark-constrained DP alignment
- ~100 new tests (edge cases + R validation)

### Changed

- Reduced max cognitive complexity from 61 to 15 across alignment, metric, and landmark modules

## [0.6.1] - 2026-03-04

### Added

- **Functional equivalence testing** (TOST): `equivalence_test` and `equivalence_test_one_sample` with multiplier and percentile bootstrap methods, sup-norm test statistic
- R cross-validation scripts and JSON fixtures for alignment, tolerance bands, and equivalence tests
- 17 new integration tests validated against R (total: 54)

### Fixed

- **Elastic alignment rewrite**: DP optimizer now matches R's fdasrvf with 35 coprime-pair neighborhood, slope-corrected edge weights, full m*m cost table, and SRSF L2 normalization. Pairwise elastic distance now exact-matches R
- **Karcher mean**: closest-observed-SRSF template selection, SqrtMeanInverse pre-centering and post-convergence centering. Relative L2 error reduced from 13.2% to 1.8%

## [0.6.0] - 2026-03-04

### Added

- **Elastic alignment module** (`alignment`): SRSF transforms (`srsf_transform`, `srsf_inverse`), pairwise alignment via DP (`elastic_align_pair`), Fisher-Rao distance (`elastic_distance`), `align_to_target` (parallelized), distance matrices, Karcher mean with convergence tracking, warping utilities (`reparameterize_curve`, `compose_warps`)
- **Tolerance bands module** (`tolerance`): `fpca_tolerance_band`, `conformal_prediction_band`, `exponential_family_tolerance_band`, `scb_mean_degras`, `elastic_tolerance_band`
- 2 new examples: tolerance bands and elastic alignment

## [0.5.0] - 2026-03-03

### Added

- Criterion benchmarks for `kfsd_1d`, `kmeans_fd`, `fuzzy_cmeans_fd`, `silhouette_score`, `calinski_harabasz`, `norm_lp_irreg`

### Changed

- `IrregFdata` is now the primary API for irregular functional data

### Performance

- **depth.rs**: KFSD kernel matrix replaced `Vec<Vec<f64>>` with `FdMatrix`; random projection depth flattened to stride-based access
- **irreg_fdata.rs**: Lp norm specialization for p=1 and p=2 avoids `powf` (50-100x faster)
- **clustering.rs**: complete flat-buffer rewrite; all 9 internal helpers converted from `&[Vec<f64>]` to `(curves: &[f64], n, m)`; cluster centers stored as flat `Vec<f64>`; `compute_fuzzy_membership_into` writes into caller-provided buffer
- **metric.rs**: extracted `self_distance_matrix` / `cross_distance_matrix` helpers; flat upper-triangle buffers replace `Vec<(usize, usize, f64)>` tuples; Lp distance inlined to preserve auto-vectorization; DTW precomputed band bounds
- **Overall**: ~8x faster for `norm_lp_irreg` p=1 vs p=3; 18% faster `modified_band_1d`; 16% faster `random_projection_1d`

## [0.4.0] - 2026-02-19

### Changed

- **Breaking: FdMatrix API migration** — All 12 public modules now accept `&FdMatrix` instead of `(&[f64], n: usize, m: usize)`. The new `FdMatrix` type wraps column-major `Vec<f64>` with safe `(i, j)` indexing, zero-copy column access, nalgebra interop, and `Send + Sync` for rayon parallelism
- Eliminated all complexity violations (max cyclomatic: 10, max cognitive: 15)
- Replaced 11 risky `.unwrap()` calls with safe alternatives

## [0.3.2] - 2026-02-17

### Added

- **R validation suite**: 44 integration tests validating against R reference packages (fda, fda.usc, roahd, cluster, fpc, dtw, pls, glmnet, KernSmooth, FNN, lomb, pracma) across 12 modules
- **Streaming depth module**: online depth computation
- 14 documented examples covering the full API
- 54 new tests (line coverage 78% to 94%)

### Changed

- Eliminated all 16 remaining library-code complexity violations by extracting ~60 helpers
- Consolidated two READMEs into single root README

## [0.3.0] - 2026-01-05

### Added

- **Seasonal Analysis Methods**
  - `autoperiod()`: Hybrid FFT + ACF period detection with gradient ascent refinement (Vlachos et al. 2005)
  - `cfd_autoperiod()`: Differencing-based detrending with density clustering (Puech et al. 2020)
  - `sazed()`: Parameter-free ensemble period detection combining 5 methods
  - All methods return confidence scores for detected periods

- **WASM Compatibility**
  - Conditional compilation for `wasm32-unknown-unknown` target
  - New feature flags: `parallel`, `linalg`, `js`
  - Sequential fallbacks when `parallel` feature is disabled
  - CI workflow for WASM build verification

### Changed

- `rayon` dependency is now optional (enabled by `parallel` feature, on by default)
- `faer` and `anofox-regression` dependencies are now optional (enabled by `linalg` feature)
- Parallel iteration now uses macros (`iter_maybe_parallel!`, `slice_maybe_parallel!`) for conditional compilation

### Fixed

- SAZED algorithm optimized to reduce false positive rate from 64% to 3%

## [0.2.0] - 2026-01-03

### Changed

- Improved test coverage to 84%+
- Added pre-commit hooks for cargo fmt and clippy
- Refactored seasonal analysis code to remove duplication

## [0.1.0] - 2025-12-01

### Added

- Initial release
- Functional data operations (mean, centering, derivatives, Lp norms, geometric median)
- Depth measures (Fraiman-Muniz, modal, band, modified band, random projection, etc.)
- Distance metrics (Lp, Hausdorff, DTW, Fourier semimetric)
- Basis representations (B-splines, Fourier, P-splines)
- Clustering (K-means, fuzzy c-means)
- Smoothing (Nadaraya-Watson, local linear, local polynomial, k-NN)
- Regression (functional PCA, PLS, ridge)
- Outlier detection (LRT-based)
- Seasonal analysis (FFT, ACF period detection, seasonal strength)
