//! Functional Cox regression on FPC scores.

use super::cox_likelihood::{column_scales, log_partial_likelihood, PartialLikelihood, TimeOrder};
use super::{clear_rounding_scores, recover_beta_t, validate_fregre_inputs};
use crate::cv::create_stratified_folds;
use crate::distributions::chi2_sf;
use crate::error::FdarError;
use crate::grid::validate_argvals;
use crate::iter_maybe_parallel;
use crate::linalg::{check_finite_input, check_finite_regression, cholesky_forward_back};
use crate::matrix::FdMatrix;
use crate::new_data::{check_covariates, check_grid_length};
use crate::regression::{fdata_to_pc, FpcaResult};
#[cfg(feature = "parallel")]
use rayon::iter::ParallelIterator;

/// How [`fregre_cox`] treats events at the same time.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum CoxTies {
    /// Efron (1977), the default of `coxph` in R. More accurate with many ties.
    #[default]
    Efron,
    /// Breslow (1974): each event of a time has the whole risk set.
    Breslow,
}

/// Test of the hypothesis that all coefficients of a Cox model are 0.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CoxTest {
    /// Test statistic.
    pub statistic: f64,
    /// Degrees of freedom: the number of coefficients.
    pub df: usize,
    /// p-value from the χ² distribution.
    pub p_value: f64,
}

impl CoxTest {
    fn new(statistic: f64, df: usize) -> Self {
        Self {
            statistic,
            df,
            p_value: chi2_sf(statistic, df as f64),
        }
    }
}

/// Result of [`fregre_cox`].
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub struct FregreCoxResult {
    /// Coefficient function β(s) (length m).
    pub beta_t: Vec<f64>,
    /// Pointwise standard errors of β(s) (length m), for fixed principal components.
    pub beta_se: Vec<f64>,
    /// Coefficients γ of the scalar covariates (length p).
    pub gamma: Vec<f64>,
    /// All coefficients: FPC scores, scalar covariates (length ncomp + p). There is no intercept.
    pub coefficients: Vec<f64>,
    /// Covariance matrix of `coefficients`, the inverse of the information matrix.
    pub covariance: FdMatrix,
    /// Standard errors of `coefficients`.
    pub std_errors: Vec<f64>,
    /// Log partial likelihood with all coefficients 0.
    pub log_likelihood_null: f64,
    /// Maximum of the log partial likelihood.
    pub log_likelihood: f64,
    /// Likelihood ratio test of all coefficients.
    pub likelihood_ratio_test: CoxTest,
    /// Wald test of all coefficients.
    pub wald_test: CoxTest,
    /// Score test of all coefficients. Without ties and with one binary predictor it is the log-rank test.
    pub score_test: CoxTest,
    /// Times with at least one event, in increasing order.
    pub event_times: Vec<f64>,
    /// Baseline cumulative hazard H₀ at `event_times`, for the mean curve and covariates 0. It can be 0 or infinite
    /// if covariates 0 are far away from the data.
    pub baseline_cumulative_hazard: Vec<f64>,
    /// Logarithm of `baseline_cumulative_hazard`, which is always finite.
    pub log_baseline_cumulative_hazard: Vec<f64>,
    /// Linear predictors `∫ β(s) (X(s) − μ(s)) ds + γᵀz` (length n).
    pub linear_predictors: Vec<f64>,
    /// Harrell's concordance index of the linear predictors. NaN if no two curves can be compared, that is, if nobody
    /// was observed longer than any event.
    pub concordance: f64,
    /// Number of events.
    pub n_events: usize,
    /// Number of Newton steps. There is no result without convergence.
    pub iterations: usize,
    /// Treatment of events at the same time.
    pub ties: CoxTies,
    /// Number of FPC components used.
    pub ncomp: usize,
    /// FPCA result (for projecting new data).
    pub fpca: FpcaResult,
    /// Evaluation points of the curves (length m).
    pub argvals: Vec<f64>,
}

fn check_survival(
    data: &FdMatrix,
    times: &[f64],
    events: &[bool],
    scalar_covariates: Option<&FdMatrix>,
) -> Result<(), FdarError> {
    let (n, m) = data.shape();
    for (parameter, len) in [("times", times.len()), ("events", events.len())] {
        if len != n {
            return Err(FdarError::InvalidDimension {
                parameter,
                expected: format!("{n}"),
                actual: format!("{len}"),
            });
        }
    }
    validate_fregre_inputs(n, m, times, scalar_covariates)?;
    check_times(times)?;
    check_finite_regression(data, times, scalar_covariates)?;
    if !events.contains(&true) {
        return Err(FdarError::InvalidParameter {
            parameter: "events",
            message: "must have at least one event".to_string(),
        });
    }
    Ok(())
}

fn check_times(times: &[f64]) -> Result<(), FdarError> {
    check_finite_input(times, "times")?;
    match times.iter().find(|&&t| t < 0.0) {
        Some(t) => Err(FdarError::InvalidParameter {
            parameter: "times",
            message: format!("must not be negative, got {t}"),
        }),
        None => Ok(()),
    }
}

/// Columns: scores, covariates.
fn predictors(scores: &FdMatrix, ncomp: usize, covariates: Option<&FdMatrix>) -> FdMatrix {
    let n = scores.nrows();
    let n_covariates = covariates.map_or(0, FdMatrix::ncols);
    let mut design = FdMatrix::zeros(n, ncomp + n_covariates);
    for k in 0..ncomp {
        design.column_mut(k).copy_from_slice(scores.column(k));
    }
    for j in 0..n_covariates {
        if let Some(z) = covariates {
            design.column_mut(ncomp + j).copy_from_slice(z.column(j));
        }
    }
    design
}

fn linear_predictors(design: &FdMatrix, coefficients: &[f64]) -> Vec<f64> {
    let mut eta = vec![0.0; design.nrows()];
    for (j, b) in coefficients.iter().enumerate() {
        for (e, x) in eta.iter_mut().zip(design.column(j)) {
            *e += b * x;
        }
    }
    eta
}

/// Maximum of the partial likelihood in the units of the design.
struct CoxFit {
    coefficients: Vec<f64>,
    covariance: FdMatrix,
    log_likelihood_null: f64,
    log_likelihood: f64,
    wald: f64,
    score: f64,
    /// Increments of the baseline hazard at the event times, for a design of 0.
    log_hazard: Vec<f64>,
    iterations: usize,
}

fn fit_scores(
    time_order: &TimeOrder,
    design: &FdMatrix,
    ties: CoxTies,
) -> Result<CoxFit, FdarError> {
    let q = design.ncols();
    let scales = column_scales(time_order, design)?;
    let likelihood = PartialLikelihood::new(time_order, ties, q, |i, j| {
        (design[(i, j)] - scales[j].0) / scales[j].1
    });
    let maximum = likelihood.maximize()?;
    let (null, last) = (&maximum.null, &maximum.at_maximum);

    let l = super::cholesky_factor(&last.information, q)?;
    let mut covariance = FdMatrix::zeros(q, q);
    for j in 0..q {
        let mut unit = vec![0.0; q];
        unit[j] = 1.0;
        for (i, v) in cholesky_forward_back(&l, &unit, q).iter().enumerate() {
            covariance[(i, j)] = v / (scales[i].1 * scales[j].1);
        }
    }
    let b = &maximum.b;
    let quadratic_form = |r: usize| -> f64 {
        let row = &last.information[r * q..(r + 1) * q];
        b[r] * row.iter().zip(b).map(|(v, b)| v * b).sum::<f64>()
    };
    let null_l = super::cholesky_factor(&null.information, q)?;
    let score_step = cholesky_forward_back(&null_l, &null.gradient, q);
    let coefficients: Vec<f64> = b.iter().zip(&scales).map(|(b, s)| b / s.1).collect();
    let at_means: f64 = coefficients.iter().zip(&scales).map(|(b, s)| b * s.0).sum();
    Ok(CoxFit {
        covariance,
        log_likelihood_null: null.log_likelihood,
        log_likelihood: last.log_likelihood,
        wald: (0..q).map(quadratic_form).sum(),
        score: score_step
            .iter()
            .zip(&null.gradient)
            .map(|(s, g)| s * g)
            .sum(),
        log_hazard: last.log_hazard.iter().map(|h| h - at_means).collect(),
        iterations: maximum.iterations,
        coefficients,
    })
}

/// Logarithms of the cumulative sums of `exp(values)`.
fn log_cumulative_sums(values: &[f64]) -> Vec<f64> {
    let mut total = f64::NEG_INFINITY;
    values
        .iter()
        .map(|&v| {
            let (low, high) = if total < v { (total, v) } else { (v, total) };
            total = high + (low - high).exp().ln_1p();
            total
        })
        .collect()
}

/// The survival data of a fit.
struct Survival<'a> {
    times: &'a [f64],
    events: &'a [bool],
    argvals: &'a [f64],
    ties: CoxTies,
}

impl Survival<'_> {
    /// Cross-validated partial likelihoods for 1, 2, ... components from one fold, up to the first number for which
    /// there is no maximum.
    fn fold_criteria(
        &self,
        data: &FdMatrix,
        covariates: Option<&FdMatrix>,
        train: &[usize],
        max_ncomp: usize,
    ) -> Result<Vec<f64>, FdarError> {
        let times: Vec<f64> = train.iter().map(|&i| self.times[i]).collect();
        let events: Vec<bool> = train.iter().map(|&i| self.events[i]).collect();
        let train_order = TimeOrder::new(&times, &events);
        let all_order = TimeOrder::new(self.times, self.events);
        let train_covariates = covariates.map(|z| z.select_rows(train));
        let fpca = fdata_to_pc(&data.select_rows(train), max_ncomp, self.argvals)?;
        let all_scores = fpca.project(data)?;
        let max_ncomp = max_ncomp.min(fpca.scores.ncols());

        let mut criteria = Vec::new();
        for k in 1..=max_ncomp {
            let mut design = predictors(&fpca.scores, k, train_covariates.as_ref());
            clear_rounding_scores(&mut design, 0, &fpca, k);
            let Ok(fit) = fit_scores(&train_order, &design, self.ties) else {
                break;
            };
            let eta = linear_predictors(&predictors(&all_scores, k, covariates), &fit.coefficients);
            criteria.push(log_partial_likelihood(&all_order, self.ties, &eta) - fit.log_likelihood);
        }
        Ok(criteria)
    }

    /// Number of components with the largest cross-validated partial likelihood.
    fn select_ncomp(
        &self,
        data: &FdMatrix,
        covariates: Option<&FdMatrix>,
    ) -> Result<usize, FdarError> {
        const N_FOLDS: usize = 5;
        let (n, m) = data.shape();
        let labels: Vec<usize> = self.events.iter().map(|&e| usize::from(e)).collect();
        let folds = create_stratified_folds(n, &labels, N_FOLDS, 42);
        let max_ncomp = m.min(n - 1).min(20);
        let criteria: Vec<Vec<f64>> = iter_maybe_parallel!(0..N_FOLDS)
            .map(|fold| {
                let train: Vec<usize> = (0..n).filter(|&i| folds[i] != fold).collect();
                self.fold_criteria(data, covariates, &train, max_ncomp)
            })
            .collect::<Result<_, _>>()?;
        let usable = criteria.iter().map(Vec::len).min().unwrap_or(0);
        let mut best = (0, f64::NEG_INFINITY);
        for k in 0..usable {
            let total: f64 = criteria.iter().map(|c| c[k]).sum();
            if total > best.1 {
                best = (k + 1, total);
            }
        }
        if best.0 == 0 {
            return Err(FdarError::ComputationFailed {
                operation: "fregre_cox",
                detail: "cannot select ncomp by cross-validation: without the curves of a fold, the partial \
                         likelihood has no maximum even with one component; give ncomp"
                    .to_string(),
            });
        }
        Ok(best.0)
    }
}

/// Functional Cox regression: proportional hazards for right-censored times given a curve and scalar covariates.
///
/// The hazard is `h(t | X, z) = h₀(t) exp(∫ β(s) (X(s) − μ(s)) ds + γᵀz)` with the mean curve μ and any baseline
/// hazard h₀. β is a combination of the first `ncomp` functional principal components. The coefficients maximize the
/// partial likelihood (Cox 1972); Newton's method runs until the linear predictors change by less than 1e-9 of their
/// range. For the same scores the results agree with those of `coxph` in the R package survival.
///
/// # Events and times
///
/// `events[i]` is true if the event of curve i was observed at `times[i]`, and false if the curve was only known to be
/// without the event until then (censored). A curve censored at the time of an event is still in its risk set. Times
/// are tied only if they are equal; `coxph` also ties times that differ by rounding errors.
///
/// # Coefficients that are not finite
///
/// If in every risk set the event has the largest value of some combination of scores and covariates, the likelihood
/// increases for ever in this direction and has no maximum. An example is a binary covariate that is 1 for every
/// event. This is an error here, while `coxph` returns large coefficients with a warning. It happens mostly with few
/// events: use fewer components or covariates then. The check allows for differences of 1e-9 of the range of the
/// combination, so a value more than about 1e9 times as large as the others can also give this error.
///
/// # Standard errors
///
/// They come from the information matrix, for given principal components: that these are estimated is not included.
///
/// # Arguments
/// * `data` - Curves (n × m)
/// * `times` - Time of the event or of censoring (length n), 0 or larger
/// * `events` - Whether the event was observed (length n)
/// * `argvals` - Evaluation points of the curves (length m)
/// * `scalar_covariates` - Optional scalar covariates (n × p), without a constant column
/// * `ncomp` - Number of components. With 0 it is the number from 1 to 20 with the largest cross-validated partial
///   likelihood (Verweij & van Houwelingen 1993) in 5 folds with the same share of events. More than n − 1 or m are
///   reduced to these numbers
/// * `ties` - Treatment of events at the same time
///
/// # Errors
///
/// * [`FdarError::InvalidDimension`] if there are fewer than 3 curves, no points, or the sizes do not match.
/// * [`FdarError::InvalidParameter`] if a value is NaN or infinite, a time is negative, there are no events, or
///   `argvals` is not strictly increasing.
/// * [`FdarError::ComputationFailed`] if a coefficient is infinite, see above, or if the events do not determine the
///   coefficients: collinear scores and covariates, more components than the curves have, or a single event at the
///   last time.
///
/// # Examples
///
/// ```
/// use fdars_core::matrix::FdMatrix;
/// use fdars_core::scalar_on_function::{fregre_cox, CoxTies};
///
/// // Constant curves 1, 0, 1, 0 with events at the times 1, 2, 3, 4.
/// let data = FdMatrix::from_column_major([1.0, 0.0, 1.0, 0.0].repeat(3), 4, 3).unwrap();
/// let times = [1.0, 2.0, 3.0, 4.0];
/// let fit = fregre_cox(&data, &times, &[true; 4], &[0.0, 0.5, 1.0], None, 1, CoxTies::Efron).unwrap();
///
/// // The partial likelihood r/(2r + 2) * 1/(r + 2) * r/(r + 1) of the hazard ratio r is largest for r^2 - r = 4.
/// let log_ratio = ((1.0 + 17.0_f64.sqrt()) / 2.0).ln();
/// assert!(fit.beta_t.iter().all(|b| (b - log_ratio).abs() < 1e-9));
/// // Of the 4 pairs of different curves, the event of the curve 1 comes first in 3. Pairs of equal curves count 1/2.
/// assert!((fit.concordance - 4.0 / 6.0).abs() < 1e-12);
/// ```
#[must_use = "expensive computation whose result should not be discarded"]
pub fn fregre_cox(
    data: &FdMatrix,
    times: &[f64],
    events: &[bool],
    argvals: &[f64],
    scalar_covariates: Option<&FdMatrix>,
    ncomp: usize,
    ties: CoxTies,
) -> Result<FregreCoxResult, FdarError> {
    let (n, m) = data.shape();
    check_survival(data, times, events, scalar_covariates)?;
    validate_argvals(argvals, m)?;
    let ncomp = if ncomp == 0 {
        let survival = Survival {
            times,
            events,
            argvals,
            ties,
        };
        survival.select_ncomp(data, scalar_covariates)?
    } else {
        ncomp.min(n - 1).min(m)
    };
    let fpca = fdata_to_pc(data, ncomp, argvals)?;
    let mut design = predictors(&fpca.scores, ncomp, scalar_covariates);
    clear_rounding_scores(&mut design, 0, &fpca, ncomp);
    let time_order = TimeOrder::new(times, events);
    let fit = fit_scores(&time_order, &design, ties)?;

    let q = design.ncols();
    let linear_predictors = linear_predictors(&design, &fit.coefficients);
    let log_baseline = log_cumulative_sums(&fit.log_hazard);
    Ok(FregreCoxResult {
        beta_t: recover_beta_t(&fit.coefficients[..ncomp], &fpca.rotation, m),
        beta_se: beta_standard_errors(&fit.covariance, &fpca.rotation, ncomp),
        gamma: fit.coefficients[ncomp..].to_vec(),
        std_errors: (0..q).map(|j| fit.covariance[(j, j)].sqrt()).collect(),
        likelihood_ratio_test: CoxTest::new(
            2.0 * (fit.log_likelihood - fit.log_likelihood_null),
            q,
        ),
        wald_test: CoxTest::new(fit.wald, q),
        score_test: CoxTest::new(fit.score, q),
        log_likelihood_null: fit.log_likelihood_null,
        log_likelihood: fit.log_likelihood,
        event_times: time_order.event_times(times),
        baseline_cumulative_hazard: log_baseline.iter().map(|h| h.exp()).collect(),
        log_baseline_cumulative_hazard: log_baseline,
        concordance: time_order.concordance(&linear_predictors),
        linear_predictors,
        n_events: events.iter().filter(|&&e| e).count(),
        iterations: fit.iterations,
        coefficients: fit.coefficients,
        covariance: fit.covariance,
        ties,
        ncomp,
        fpca,
        argvals: argvals.to_vec(),
    })
}

/// Standard errors of `Σ b_k φ_k(s)` with the covariance matrix of b. The scores are correlated within the risk sets,
/// so the covariances count.
fn beta_standard_errors(covariance: &FdMatrix, rotation: &FdMatrix, ncomp: usize) -> Vec<f64> {
    (0..rotation.nrows())
        .map(|j| {
            let mut variance = 0.0;
            for k in 0..ncomp {
                for l in 0..ncomp {
                    variance += rotation[(j, k)] * covariance[(k, l)] * rotation[(j, l)];
                }
            }
            variance.max(0.0).sqrt()
        })
        .collect()
}

/// Linear predictors `∫ β(s) (X(s) − μ(s)) ds + γᵀz` of new curves with a fit of [`fregre_cox`].
///
/// They are the logarithms of the hazards relative to the mean curve of the fit with covariates 0. `exp(a − b)` is the
/// hazard ratio of two curves with linear predictors a and b. For survival probabilities see
/// [`predict_fregre_cox_survival`].
///
/// # Errors
///
/// * [`FdarError::InvalidDimension`] if the curves are not on the grid of the fit, or `new_scalar` does not have one
///   row per curve and the covariates of the fit.
/// * [`FdarError::InvalidParameter`] if a value is NaN or infinite.
///
/// # Examples
///
/// ```
/// use fdars_core::matrix::FdMatrix;
/// use fdars_core::scalar_on_function::{fregre_cox, predict_fregre_cox, CoxTies};
///
/// // Constant curves; the hazard ratio of the curves 1 and 0 is r = (1 + sqrt(17)) / 2, see `fregre_cox`.
/// let data = FdMatrix::from_column_major([1.0, 0.0, 1.0, 0.0].repeat(3), 4, 3).unwrap();
/// let times = [1.0, 2.0, 3.0, 4.0];
/// let fit = fregre_cox(&data, &times, &[true; 4], &[0.0, 0.5, 1.0], None, 1, CoxTies::Efron).unwrap();
///
/// let new = FdMatrix::from_column_major([3.0, 1.0].repeat(3), 2, 3).unwrap();
/// let eta = predict_fregre_cox(&fit, &new, None).unwrap();
/// let ratio = (1.0 + 17.0_f64.sqrt()) / 2.0;
/// assert!(((eta[0] - eta[1]).exp() - ratio * ratio).abs() < 1e-8);
/// ```
#[must_use = "prediction result should not be discarded"]
pub fn predict_fregre_cox(
    fit: &FregreCoxResult,
    new_data: &FdMatrix,
    new_scalar: Option<&FdMatrix>,
) -> Result<Vec<f64>, FdarError> {
    check_grid_length(new_data, fit.argvals.len(), "new_data")?;
    check_covariates(new_scalar, new_data.nrows(), fit.gamma.len(), "new_scalar")?;
    check_finite_input(new_data.as_slice(), "new_data")?;
    if let Some(z) = new_scalar {
        check_finite_input(z.as_slice(), "new_scalar")?;
    }
    let scores = fit.fpca.project(new_data)?;
    let design = predictors(&scores, fit.ncomp, new_scalar);
    Ok(linear_predictors(&design, &fit.coefficients))
}

/// Survival probabilities `P(T > t)` of new curves at the given times with a fit of [`fregre_cox`].
///
/// Returns one row per curve and one column per time. The probability is `exp(−H₀(t) exp(η))` with the linear predictor
/// η of [`predict_fregre_cox`] and the cumulative hazard H₀ of the fit, which is the estimator of Breslow or, with
/// [`CoxTies::Efron`], the one of Efron. This is the default of `survfit` for a model of `coxph` in R; the product
/// estimator of Kalbfleisch and Prentice gives slightly smaller values.
///
/// The curves are step functions: 1 before the first event, and at the time of an event already the lower value. After
/// the last event they are constant, but the data say nothing about times after the longest observed one.
///
/// # Errors
///
/// As [`predict_fregre_cox`], and [`FdarError::InvalidParameter`] if a time is negative, NaN or infinite. The times may
/// have any order.
///
/// # Examples
///
/// ```
/// use fdars_core::matrix::FdMatrix;
/// use fdars_core::scalar_on_function::{fregre_cox, predict_fregre_cox_survival, CoxTies};
///
/// // Constant curves; the hazard ratio of the curves 1 and 0 is r = (1 + sqrt(17)) / 2, see `fregre_cox`.
/// let data = FdMatrix::from_column_major([1.0, 0.0, 1.0, 0.0].repeat(3), 4, 3).unwrap();
/// let times = [1.0, 2.0, 3.0, 4.0];
/// let fit = fregre_cox(&data, &times, &[true; 4], &[0.0, 0.5, 1.0], None, 1, CoxTies::Efron).unwrap();
///
/// // For the curve 0 the hazard increases by 1/(2r + 2) at time 1 and by 1/(r + 2) at time 2.
/// let new = FdMatrix::zeros(1, 3);
/// let s = predict_fregre_cox_survival(&fit, &new, None, &[0.5, 1.0, 2.7]).unwrap();
/// let r = (1.0 + 17.0_f64.sqrt()) / 2.0;
/// assert_eq!(s[(0, 0)], 1.0);
/// assert!((s[(0, 1)] - (-1.0 / (2.0 * r + 2.0)).exp()).abs() < 1e-9);
/// assert!((s[(0, 2)] - (-1.0 / (2.0 * r + 2.0) - 1.0 / (r + 2.0)).exp()).abs() < 1e-9);
/// ```
#[must_use = "prediction result should not be discarded"]
pub fn predict_fregre_cox_survival(
    fit: &FregreCoxResult,
    new_data: &FdMatrix,
    new_scalar: Option<&FdMatrix>,
    times: &[f64],
) -> Result<FdMatrix, FdarError> {
    let eta = predict_fregre_cox(fit, new_data, new_scalar)?;
    check_times(times)?;
    let mut survival = FdMatrix::zeros(eta.len(), times.len());
    for (j, &t) in times.iter().enumerate() {
        let n_before = fit.event_times.partition_point(|&e| e <= t);
        let log_hazard = match n_before {
            0 => f64::NEG_INFINITY,
            k => fit.log_baseline_cumulative_hazard[k - 1],
        };
        for (s, e) in survival.column_mut(j).iter_mut().zip(&eta) {
            *s = (-(e + log_hazard).exp()).exp();
        }
    }
    Ok(survival)
}
