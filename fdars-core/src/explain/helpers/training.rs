//! Which of the given curves are the training curves of a fit, and predictions for any curves.
//!
//! A fit stores its scores, so a curve is recognised by them, also without its covariates. The
//! stored fitted values are used for the training curves only, which keeps their exact bits.

use super::logistic::check_binary_labels;
use super::projection::{compute_column_means, compute_score_variance};
use crate::error::FdarError;
use crate::matrix::FdMatrix;
use crate::new_data::check_covariates;
use crate::scalar_on_function::{
    logistic_log_likelihood, sigmoid, FregreLmResult, FunctionalLogisticResult,
};

/// Tolerance for the use of a stored value. Projected and stored scores of the training curves
/// differ by about 1e-15 of the largest score.
const SAME_VALUE: f64 = 1e-10;

/// Tolerance of the functions that need the training curves: loose enough for curves that were
/// stored in single precision in between, which change the results by as little.
const SAME_CURVES: f64 = 1e-6;

/// Rounding of a linear predictor, relative to the sum of its absolute terms.
const ROUNDING: f64 = 1e-12;

/// Recognises training curves by their scores. Curve `i` is compared with training curve `i`.
struct TrainingScores<'a> {
    stored: &'a FdMatrix,
    ncomp: usize,
    tol: f64,
}

impl<'a> TrainingScores<'a> {
    fn new(stored: &'a FdMatrix, ncomp: usize, rel_tol: f64) -> Self {
        let ncomp = ncomp.min(stored.ncols());
        let largest = (0..ncomp)
            .flat_map(|k| stored.column(k))
            .fold(0.0_f64, |m, s| m.max(s.abs()));
        Self {
            stored,
            ncomp,
            tol: rel_tol * largest,
        }
    }

    /// NaN scores never match.
    fn contains(&self, scores: &FdMatrix, i: usize) -> bool {
        i < self.stored.nrows()
            && (0..self.ncomp).all(|k| (scores[(i, k)] - self.stored[(i, k)]).abs() <= self.tol)
    }
}

/// Variance of the scores of any curves: of the stored scores, whose mean is 0, for the training
/// curves, otherwise of the projected scores around their mean.
pub(crate) fn score_variance_of_curves(
    stored: &FdMatrix,
    scores: &FdMatrix,
    ncomp: usize,
) -> Vec<f64> {
    let n = scores.nrows();
    let training = TrainingScores::new(stored, ncomp, SAME_VALUE);
    if n == stored.nrows() && (0..n).all(|i| training.contains(scores, i)) {
        return compute_score_variance(stored, n, ncomp);
    }
    let means = compute_column_means(scores, ncomp);
    (0..ncomp)
        .map(|k| {
            let ss: f64 = scores
                .column(k)
                .iter()
                .map(|s| (s - means[k]).powi(2))
                .sum();
            ss / (n - 1) as f64
        })
        .collect()
}

/// Linear predictor of curve `i`, summed in the order of the fits, and the sum of its absolute
/// terms.
fn linear_predictor(
    coefficients: &[f64],
    gamma: &[f64],
    scores: &FdMatrix,
    ncomp: usize,
    scalar_covariates: Option<&FdMatrix>,
    i: usize,
) -> (f64, f64) {
    let mut eta = coefficients[0];
    let mut size = eta.abs();
    for k in 0..ncomp {
        let term = coefficients[1 + k] * scores[(i, k)];
        eta += term;
        size += term.abs();
    }
    if let Some(z) = scalar_covariates {
        for (j, g) in gamma.iter().enumerate() {
            let term = g * z[(i, j)];
            eta += term;
            size += term.abs();
        }
    }
    (eta, size)
}

/// Predictions of a linear model for any curves. See [`LinearPredictions::get`].
pub(crate) struct LinearPredictions<'a> {
    fit: &'a FregreLmResult,
    scores: &'a FdMatrix,
    scalar_covariates: Option<&'a FdMatrix>,
    training: TrainingScores<'a>,
    spread: f64,
}

impl<'a> LinearPredictions<'a> {
    /// `scores` are the projected scores of the curves. The covariates, if given, have the shape
    /// of the model.
    pub(crate) fn new(
        fit: &'a FregreLmResult,
        scores: &'a FdMatrix,
        scalar_covariates: Option<&'a FdMatrix>,
    ) -> Self {
        Self::with_tolerance(fit, scores, scalar_covariates, SAME_VALUE)
    }

    fn with_tolerance(
        fit: &'a FregreLmResult,
        scores: &'a FdMatrix,
        scalar_covariates: Option<&'a FdMatrix>,
        rel_tol: f64,
    ) -> Self {
        Self {
            fit,
            scores,
            scalar_covariates,
            training: TrainingScores::new(&fit.fpca.scores, fit.ncomp, rel_tol),
            spread: rel_tol * spread(&fit.fitted_values),
        }
    }

    /// Whether the covariates of curve `i` give the fitted value of training curve `i`.
    fn same_covariates(&self, i: usize, fitted: f64) -> bool {
        if self.fit.gamma.is_empty() || self.scalar_covariates.is_none() {
            return true;
        }
        let (eta, size) = linear_predictor(
            &self.fit.coefficients,
            &self.fit.gamma,
            &self.fit.fpca.scores,
            self.fit.ncomp,
            self.scalar_covariates,
            i,
        );
        (eta - fitted).abs() <= self.spread + ROUNDING * size
    }

    /// Stored fitted value if curve `i` is training curve `i` with its covariates.
    fn stored(&self, i: usize) -> Option<f64> {
        let fitted = *self.fit.fitted_values.get(i)?;
        (self.training.contains(self.scores, i) && self.same_covariates(i, fitted))
            .then_some(fitted)
    }

    /// Prediction for curve `i`: the stored fitted value for a training curve, otherwise computed.
    ///
    /// Without the covariates of a model that has them, only the training curves have a prediction,
    /// and other curves are an error.
    pub(crate) fn get(&self, i: usize) -> Result<f64, FdarError> {
        if let Some(fitted) = self.stored(i) {
            return Ok(fitted);
        }
        let gamma = &self.fit.gamma;
        check_covariates(
            self.scalar_covariates,
            self.scores.nrows(),
            gamma.len(),
            "scalar_covariates",
        )?;
        let (yhat, _) = linear_predictor(
            &self.fit.coefficients,
            gamma,
            self.scores,
            self.fit.ncomp,
            self.scalar_covariates,
            i,
        );
        Ok(yhat)
    }

    /// Predictions for all curves.
    pub(crate) fn all(&self) -> Result<Vec<f64>, FdarError> {
        (0..self.scores.nrows()).map(|i| self.get(i)).collect()
    }
}

/// Probabilities of a logistic model for any curves, with the covariates of the model.
pub(crate) struct LogisticPredictions<'a> {
    fit: &'a FunctionalLogisticResult,
    scores: &'a FdMatrix,
    scalar_covariates: Option<&'a FdMatrix>,
    training: TrainingScores<'a>,
}

impl<'a> LogisticPredictions<'a> {
    /// `scores` are the projected scores of the curves. The covariates have the shape of the
    /// model.
    pub(crate) fn new(
        fit: &'a FunctionalLogisticResult,
        scores: &'a FdMatrix,
        scalar_covariates: Option<&'a FdMatrix>,
    ) -> Self {
        Self {
            fit,
            scores,
            scalar_covariates,
            training: TrainingScores::new(&fit.fpca.scores, fit.ncomp, SAME_VALUE),
        }
    }

    fn predict(&self, scores: &FdMatrix, i: usize) -> (f64, f64) {
        let (eta, size) = linear_predictor(
            &self.fit.coefficients,
            &self.fit.gamma,
            scores,
            self.fit.ncomp,
            self.scalar_covariates,
            i,
        );
        (sigmoid(eta), size)
    }

    fn stored(&self, i: usize) -> Option<f64> {
        let probability = *self.fit.probabilities.get(i)?;
        if !self.training.contains(self.scores, i) {
            return None;
        }
        let (p, size) = self.predict(&self.fit.fpca.scores, i);
        ((p - probability).abs() <= SAME_VALUE + ROUNDING * size).then_some(probability)
    }

    /// Probability for curve `i`: the stored one for a training curve, otherwise computed.
    pub(crate) fn get(&self, i: usize) -> f64 {
        self.stored(i)
            .unwrap_or_else(|| self.predict(self.scores, i).0)
    }
}

/// Largest distance from the mean.
fn spread(v: &[f64]) -> f64 {
    let mean = v.iter().sum::<f64>() / v.len() as f64;
    v.iter().fold(0.0_f64, |m, x| m.max((x - mean).abs()))
}

/// Require the training curves of `fit`, in their order and with their covariates, for diagnostics
/// that belong to them, such as leverages and residuals.
///
/// Detects another number of curves, other scores and covariates with other predictions.
/// `scores` are the projected scores of the curves.
pub(crate) fn check_training_curves(
    fit: &FregreLmResult,
    scores: &FdMatrix,
    scalar_covariates: Option<&FdMatrix>,
) -> Result<(), FdarError> {
    check_training_curves_named(fit, scores, scalar_covariates, "data", "scalar_covariates")
}

/// [`check_training_curves`] with the parameter names of the curves and covariates for the errors.
pub(crate) fn check_training_curves_named(
    fit: &FregreLmResult,
    scores: &FdMatrix,
    scalar_covariates: Option<&FdMatrix>,
    data_name: &'static str,
    covariates_name: &'static str,
) -> Result<(), FdarError> {
    let (n, n_train) = (scores.nrows(), fit.fitted_values.len());
    if n != n_train {
        return Err(FdarError::InvalidDimension {
            parameter: data_name,
            expected: format!("{n_train} rows (the training curves of the fit)"),
            actual: format!("{n}"),
        });
    }
    let p = LinearPredictions::with_tolerance(fit, scores, scalar_covariates, SAME_CURVES);
    for (i, &fitted) in fit.fitted_values.iter().enumerate() {
        let parameter = if !p.training.contains(scores, i) {
            data_name
        } else if !p.same_covariates(i, fitted) {
            covariates_name
        } else {
            continue;
        };
        return Err(FdarError::InvalidParameter {
            parameter,
            message: format!(
                "row {i} is not that of training curve {i}; the diagnostics need the data of the fit, in the same order"
            ),
        });
    }
    Ok(())
}

/// Require the responses of the training curves, which are the fitted values plus the residuals.
pub(crate) fn check_training_response(fit: &FregreLmResult, y: &[f64]) -> Result<(), FdarError> {
    let tol = SAME_CURVES * spread(y);
    let differs = |i: usize| {
        let fitted = fit.fitted_values[i];
        let diff = (y[i] - fitted - fit.residuals[i]).abs();
        let same = diff <= tol + ROUNDING * (y[i].abs() + fitted.abs());
        !same
    };
    match (0..y.len()).find(|&i| differs(i)) {
        None => Ok(()),
        Some(i) => Err(FdarError::InvalidParameter {
            parameter: "y",
            message: format!(
                "y[{i}] = {} is not the response of training curve {i}, {}",
                y[i],
                fit.fitted_values[i] + fit.residuals[i]
            ),
        }),
    }
}

/// Require the labels of the training curves of a logistic fit, by their log-likelihood.
///
/// Labels in another order have another log-likelihood, unless only curves with the same
/// probability changed places, which has no effect on the calibration.
pub(crate) fn check_training_labels(
    fit: &FunctionalLogisticResult,
    y: &[f64],
) -> Result<(), FdarError> {
    check_binary_labels(y)?;
    let expected = fit.log_likelihood;
    let actual = logistic_log_likelihood(&fit.probabilities, y);
    if (actual - expected).abs() <= SAME_VALUE * (1.0 + expected.abs()) {
        return Ok(());
    }
    Err(FdarError::InvalidParameter {
        parameter: "y",
        message: format!(
            "must be the labels of the fit, in the same order: their log-likelihood is {expected}, that of y is {actual}"
        ),
    })
}
