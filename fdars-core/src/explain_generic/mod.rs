//! Generic explainability for any FPC-based model.
//!
//! Provides the [`FpcPredictor`] trait and generic functions that work with
//! any model that implements it — including linear regression, logistic regression,
//! and classification models (LDA, QDA, kNN, naive Bayes, support vector machine).
//!
//! The generic functions delegate to internal helpers from [`crate::explain`].

use crate::error::FdarError;
use crate::explain::{check_binary_labels, project_scores};
use crate::fit_grid::on_known_grid;
use crate::linalg::check_finite_input;
use crate::matrix::FdMatrix;
use crate::new_data::{check_covariate_rows, check_covariates, check_grid_length};
use crate::scalar_on_function::{sigmoid, FregreLmResult, FunctionalLogisticResult};

pub mod ale;
pub mod anchor;
pub mod counterfactual;
pub mod friedman;
pub mod importance;
pub mod lime;
pub mod pdp;
pub mod prototype;
pub mod saliency;
pub mod shap;
pub mod sobol;
pub mod stability;

#[cfg(test)]
mod tests;

// Re-export all public items from submodules
pub use ale::generic_ale;
pub use anchor::generic_anchor;
pub use counterfactual::generic_counterfactual;
pub use friedman::generic_friedman_h;
pub use importance::{
    generic_conditional_permutation_importance, generic_permutation_importance,
    generic_permutation_importance_with_covariates,
};
pub use lime::generic_lime;
pub use pdp::generic_pdp;
pub use prototype::generic_prototype_criticism;
pub use saliency::{generic_domain_selection, generic_saliency};
pub use shap::{generic_exact_shap_values, generic_shap_values, ExactShapValues};
pub use sobol::generic_sobol_indices;
pub use stability::{generic_stability, generic_stability_with_argvals, generic_vif};

// ---------------------------------------------------------------------------
// TaskType + FpcPredictor trait
// ---------------------------------------------------------------------------

/// The type of prediction task a model solves.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum TaskType {
    /// A number.
    Regression,
    /// The classes 0 and 1.
    BinaryClassification,
    /// The classes `0..g` for the given number `g` of classes.
    MulticlassClassification(usize),
}

/// Trait abstracting over any FPC-based model for generic explainability.
///
/// Implement this for a model that projects functional data onto FPC scores
/// and produces a scalar prediction (value, probability, or class label).
pub trait FpcPredictor: Send + Sync {
    /// Mean function from FPCA (length m).
    fn fpca_mean(&self) -> &[f64];

    /// Rotation matrix from FPCA (m × ncomp).
    fn fpca_rotation(&self) -> &FdMatrix;

    /// Number of FPC components used.
    fn ncomp(&self) -> usize;

    /// Training FPC scores matrix (n × ncomp).
    fn training_scores(&self) -> &FdMatrix;

    /// What kind of prediction task this model solves.
    fn task_type(&self) -> TaskType;

    /// Integration weights from FPCA (length m).
    fn fpca_weights(&self) -> &[f64];

    /// Evaluation grid of the fit (length m), or `None` if the model does not know it.
    ///
    /// Functions that sum over the domain, such as [`generic_domain_selection`], treat
    /// `None` as a uniform grid.
    fn argvals(&self) -> Option<&[f64]> {
        None
    }

    /// Number of scalar covariates the model was fitted with, or `None` if the model does not
    /// know it or does not use covariates in [`predict_from_scores`](Self::predict_from_scores).
    ///
    /// With `Some(p)`, functions that take covariates require `p` columns.
    fn n_scalar_covariates(&self) -> Option<usize> {
        None
    }

    /// Whether the model has no prediction without its scalar covariates (default: `false`).
    ///
    /// A linear predictor can leave the covariate terms out. A classifier with covariates among
    /// its features cannot, so functions that evaluate the model return an error if the covariates
    /// are missing.
    ///
    /// # Examples
    ///
    /// ```
    /// use fdars_core::classification::fclassif_lda_fit;
    /// use fdars_core::explain_generic::FpcPredictor;
    /// use fdars_core::matrix::FdMatrix;
    ///
    /// let data = FdMatrix::from_column_major([0.0, 1.0, 2.0, 3.0].repeat(4), 4, 4).unwrap();
    /// let z = FdMatrix::from_column_major(vec![0.4, 0.1, 0.9, 0.7], 4, 1).unwrap();
    /// let y = [0, 0, 1, 1];
    /// assert!(!fclassif_lda_fit(&data, &y, None, 1).unwrap().requires_scalar_covariates());
    /// assert!(fclassif_lda_fit(&data, &y, Some(&z), 1).unwrap().requires_scalar_covariates());
    /// ```
    fn requires_scalar_covariates(&self) -> bool {
        false
    }

    /// Predict from FPC scores + optional scalar covariates → single f64.
    ///
    /// - **Regression**: predicted value
    /// - **Binary classification**: P(Y=1)
    /// - **Multiclass**: predicted class label as f64
    ///
    /// `None` for `scalar_covariates` leaves the covariate terms out, which the explainability
    /// functions use on purpose; it gives NaN if the model
    /// [needs its covariates](Self::requires_scalar_covariates). For the models of this crate,
    /// scores that do not have [`ncomp`](Self::ncomp) values, or covariates of the wrong length,
    /// give NaN. Use [`try_predict_from_scores`](Self::try_predict_from_scores) to get an error in
    /// all of these cases.
    fn predict_from_scores(&self, scores: &[f64], scalar_covariates: Option<&[f64]>) -> f64;

    /// Fallible counterpart of [`predict_from_scores`](Self::predict_from_scores).
    ///
    /// # Errors
    ///
    /// Returns [`FdarError::InvalidDimension`] if `scores` does not have
    /// [`ncomp`](Self::ncomp) values, or if
    /// [`n_scalar_covariates`](Self::n_scalar_covariates) is `Some(p)` and `scalar_covariates`
    /// does not have `p` values (`None` is accepted only for `p == 0`).
    fn try_predict_from_scores(
        &self,
        scores: &[f64],
        scalar_covariates: Option<&[f64]>,
    ) -> Result<f64, FdarError> {
        if scores.len() != self.ncomp() {
            return Err(FdarError::InvalidDimension {
                parameter: "scores",
                expected: format!("{} (number of components)", self.ncomp()),
                actual: format!("{}", scores.len()),
            });
        }
        if let Some(p) = self.n_scalar_covariates() {
            if scalar_covariates.map_or(0, <[f64]>::len) != p {
                return Err(FdarError::InvalidDimension {
                    parameter: "scalar_covariates",
                    expected: format!("{p} (model scalar covariates)"),
                    actual: scalar_covariates.map_or("None".to_string(), |z| z.len().to_string()),
                });
            }
        }
        Ok(self.predict_from_scores(scores, scalar_covariates))
    }

    /// Project functional data to FPC scores.
    ///
    /// If `data` does not have the training grid length, all scores are NaN. Use
    /// [`try_project`](Self::try_project) to get an error instead.
    fn project(&self, data: &FdMatrix) -> FdMatrix {
        project_scores(
            data,
            self.fpca_mean(),
            self.fpca_rotation(),
            self.ncomp(),
            self.fpca_weights(),
        )
    }

    /// Fallible counterpart of [`project`](Self::project).
    ///
    /// # Errors
    ///
    /// Returns [`FdarError::InvalidDimension`] if `data` does not have the training grid length.
    fn try_project(&self, data: &FdMatrix) -> Result<FdMatrix, FdarError> {
        check_grid_length(data, self.fpca_mean().len(), "data")?;
        Ok(self.project(data))
    }

    /// [`try_project`](Self::try_project) for curves observed at the points `new_argvals`.
    ///
    /// On the grid of the fit the scores are those of `try_project`, bit for bit. Curves on another grid
    /// that covers it are interpolated linearly at its points; see [`fit_grid`](crate::fit_grid) for the
    /// accuracy.
    ///
    /// # Errors
    ///
    /// As [`curves_on_fit_grid`](crate::fit_grid::curves_on_fit_grid), and if the model does not know its
    /// grid ([`argvals`](Self::argvals) is `None` or empty).
    ///
    /// # Examples
    ///
    /// Classes of new curves at other points than the training curves.
    ///
    /// ```
    /// use fdars_core::classification::fclassif_lda_fit_with_argvals;
    /// use fdars_core::explain_generic::FpcPredictor;
    /// use fdars_core::matrix::FdMatrix;
    ///
    /// // Curves c * t on [0, 4]; class 1 has the larger c.
    /// let t = [0.0, 1.0, 2.0, 3.0, 4.0];
    /// let line = |c: &[f64], t: &[f64]| {
    ///     let values = t.iter().flat_map(|t| c.iter().map(move |c| c * t)).collect();
    ///     FdMatrix::from_column_major(values, c.len(), t.len()).unwrap()
    /// };
    /// let x = line(&[1.0, 1.2, 1.4, 2.0, 2.2, 2.4], &t);
    /// let fit = fclassif_lda_fit_with_argvals(&x, &[0, 0, 0, 1, 1, 1], &t, None, 1).unwrap();
    ///
    /// let t_new = [0.0, 0.1, 0.7, 2.5, 4.0];
    /// let scores = fit.project_with_argvals(&line(&[1.1, 2.3], &t_new), &t_new).unwrap();
    /// assert!(fit.predict_from_scores(&scores.row(0), None) < 0.5);
    /// assert!(fit.predict_from_scores(&scores.row(1), None) > 0.5);
    /// ```
    fn project_with_argvals(
        &self,
        data: &FdMatrix,
        new_argvals: &[f64],
    ) -> Result<FdMatrix, FdarError> {
        let x = on_known_grid(data, new_argvals, self.argvals())?;
        self.try_project(&x)
    }
}

/// Check covariates that explain predictions of `model` for `n` curves. `None` is valid: the
/// covariate terms are then left out.
pub(crate) fn check_model_covariates(
    model: &dyn FpcPredictor,
    scalar_covariates: Option<&FdMatrix>,
    n: usize,
) -> Result<(), FdarError> {
    match model.n_scalar_covariates() {
        Some(p) if scalar_covariates.is_some() => {
            check_covariates(scalar_covariates, n, p, "scalar_covariates")
        }
        _ => check_covariate_rows(scalar_covariates, n, "scalar_covariates"),
    }
}

/// [`check_model_covariates`] for functions that evaluate the model: `None` is an error if the
/// model has no prediction without covariates.
fn check_prediction_covariates(
    model: &dyn FpcPredictor,
    scalar_covariates: Option<&FdMatrix>,
    n: usize,
) -> Result<(), FdarError> {
    if model.requires_scalar_covariates() && scalar_covariates.is_none() {
        let p = model.n_scalar_covariates().unwrap_or(1);
        return check_covariates(None, n, p, "scalar_covariates");
    }
    check_model_covariates(model, scalar_covariates, n)
}

/// Check covariates for functions that compare predictions with responses: they need all covariates
/// the model is known to have.
fn check_metric_covariates(
    model: &dyn FpcPredictor,
    scalar_covariates: Option<&FdMatrix>,
    n: usize,
) -> Result<(), FdarError> {
    match model.n_scalar_covariates() {
        Some(p) => check_covariates(scalar_covariates, n, p, "scalar_covariates"),
        None => check_prediction_covariates(model, scalar_covariates, n),
    }
}

/// Require finite input for a function that turns predictions into classes. A NaN prediction would
/// be counted as class 0. Regression passes NaN on.
fn check_class_input(
    model: &dyn FpcPredictor,
    data: &FdMatrix,
    scalar_covariates: Option<&FdMatrix>,
) -> Result<(), FdarError> {
    if model.task_type() == TaskType::Regression {
        return Ok(());
    }
    check_finite_input(data.as_slice(), "data")?;
    scalar_covariates.map_or(Ok(()), |z| {
        check_finite_input(z.as_slice(), "scalar_covariates")
    })
}

/// [`check_class_input`], and the labels of the classes: any other label would count as a wrong
/// prediction.
fn check_class_labels(
    model: &dyn FpcPredictor,
    data: &FdMatrix,
    scalar_covariates: Option<&FdMatrix>,
    y: &[f64],
) -> Result<(), FdarError> {
    check_class_input(model, data, scalar_covariates)?;
    let classes = match model.task_type() {
        TaskType::Regression => return Ok(()),
        TaskType::BinaryClassification => return check_binary_labels(y),
        TaskType::MulticlassClassification(g) => 0..g,
    };
    let is_class = |v: f64| v.fract() == 0.0 && v >= 0.0 && v < classes.end as f64;
    match y.iter().position(|&v| !is_class(v)) {
        None => Ok(()),
        Some(i) => Err(FdarError::InvalidParameter {
            parameter: "y",
            message: format!(
                "labels must be the classes 0 to {} of the model, got {} at index {i}",
                classes.end.saturating_sub(1),
                y[i]
            ),
        }),
    }
}

/// Class 0 or 1 of a probability, NaN if it is NaN.
fn binary_class(probability: f64) -> f64 {
    if probability.is_nan() {
        f64::NAN
    } else if probability >= 0.5 {
        1.0
    } else {
        0.0
    }
}

/// Covariates of curve `i`, for [`FpcPredictor::predict_from_scores`].
fn covariate_row(scalar_covariates: Option<&FdMatrix>, i: usize) -> Option<Vec<f64>> {
    scalar_covariates.map(|z| z.row(i))
}

/// Whether scores and covariates have the lengths of a model with `ncomp` components and `p`
/// covariates (no covariates: their terms are left out).
fn lengths_match(scores: &[f64], ncomp: usize, z: Option<&[f64]>, p: usize) -> bool {
    scores.len() == ncomp && z.map_or(true, |z| z.len() == p)
}

// ---------------------------------------------------------------------------
// Implement FpcPredictor for FregreLmResult
// ---------------------------------------------------------------------------

impl FpcPredictor for FregreLmResult {
    fn fpca_mean(&self) -> &[f64] {
        &self.fpca.mean
    }

    fn fpca_rotation(&self) -> &FdMatrix {
        &self.fpca.rotation
    }

    fn ncomp(&self) -> usize {
        self.ncomp
    }

    fn training_scores(&self) -> &FdMatrix {
        &self.fpca.scores
    }

    fn task_type(&self) -> TaskType {
        TaskType::Regression
    }

    fn fpca_weights(&self) -> &[f64] {
        &self.fpca.weights
    }

    fn argvals(&self) -> Option<&[f64]> {
        Some(&self.argvals)
    }

    fn n_scalar_covariates(&self) -> Option<usize> {
        Some(self.gamma.len())
    }

    fn predict_from_scores(&self, scores: &[f64], scalar_covariates: Option<&[f64]>) -> f64 {
        let ncomp = self.ncomp;
        if !lengths_match(scores, ncomp, scalar_covariates, self.gamma.len()) {
            return f64::NAN;
        }
        let mut yhat = self.coefficients[0]; // intercept
        for k in 0..ncomp {
            yhat += self.coefficients[1 + k] * scores[k];
        }
        if let Some(sc) = scalar_covariates {
            for j in 0..self.gamma.len() {
                yhat += self.gamma[j] * sc[j];
            }
        }
        yhat
    }
}

// ---------------------------------------------------------------------------
// Implement FpcPredictor for FunctionalLogisticResult
// ---------------------------------------------------------------------------

impl FpcPredictor for FunctionalLogisticResult {
    fn fpca_mean(&self) -> &[f64] {
        &self.fpca.mean
    }

    fn fpca_rotation(&self) -> &FdMatrix {
        &self.fpca.rotation
    }

    fn ncomp(&self) -> usize {
        self.ncomp
    }

    fn training_scores(&self) -> &FdMatrix {
        &self.fpca.scores
    }

    fn task_type(&self) -> TaskType {
        TaskType::BinaryClassification
    }

    fn fpca_weights(&self) -> &[f64] {
        &self.fpca.weights
    }

    fn argvals(&self) -> Option<&[f64]> {
        Some(&self.argvals)
    }

    fn n_scalar_covariates(&self) -> Option<usize> {
        Some(self.gamma.len())
    }

    fn predict_from_scores(&self, scores: &[f64], scalar_covariates: Option<&[f64]>) -> f64 {
        let ncomp = self.ncomp;
        if !lengths_match(scores, ncomp, scalar_covariates, self.gamma.len()) {
            return f64::NAN;
        }
        let mut eta = self.intercept;
        for k in 0..ncomp {
            eta += self.coefficients[1 + k] * scores[k];
        }
        if let Some(sc) = scalar_covariates {
            for j in 0..self.gamma.len() {
                eta += self.gamma[j] * sc[j];
            }
        }
        sigmoid(eta)
    }
}

// ---------------------------------------------------------------------------
// Shared helpers used across submodules
// ---------------------------------------------------------------------------

/// Compute the baseline metric for a model on training data.
pub(super) fn compute_baseline_metric(
    model: &dyn FpcPredictor,
    scores: &FdMatrix,
    scalar_covariates: Option<&FdMatrix>,
    y: &[f64],
    n: usize,
) -> f64 {
    match model.task_type() {
        TaskType::Regression => {
            // R²
            let y_mean: f64 = y.iter().sum::<f64>() / n as f64;
            let ss_tot: f64 = y.iter().map(|&yi| (yi - y_mean).powi(2)).sum();
            if crate::linalg::is_constant(ss_tot, crate::linalg::sum_of_squares(y)) {
                return 0.0;
            }
            let ss_res: f64 = (0..n)
                .map(|i| {
                    let s: Vec<f64> = (0..model.ncomp()).map(|k| scores[(i, k)]).collect();
                    let z = covariate_row(scalar_covariates, i);
                    let pred = model.predict_from_scores(&s, z.as_deref());
                    (y[i] - pred).powi(2)
                })
                .sum();
            1.0 - ss_res / ss_tot
        }
        TaskType::BinaryClassification => {
            let correct: usize = (0..n)
                .filter(|&i| {
                    let s: Vec<f64> = (0..model.ncomp()).map(|k| scores[(i, k)]).collect();
                    let z = covariate_row(scalar_covariates, i);
                    let pred = model.predict_from_scores(&s, z.as_deref());
                    (binary_class(pred) - y[i]).abs() < 1e-10
                })
                .count();
            correct as f64 / n as f64
        }
        TaskType::MulticlassClassification(_) => {
            let correct: usize = (0..n)
                .filter(|&i| {
                    let s: Vec<f64> = (0..model.ncomp()).map(|k| scores[(i, k)]).collect();
                    let z = covariate_row(scalar_covariates, i);
                    let pred = model.predict_from_scores(&s, z.as_deref());
                    (pred.round() - y[i]).abs() < 1e-10
                })
                .count();
            correct as f64 / n as f64
        }
    }
}

/// Compute the metric for permuted scores.
pub(super) fn compute_metric_from_score_matrix(
    model: &dyn FpcPredictor,
    score_mat: &FdMatrix,
    scalar_covariates: Option<&FdMatrix>,
    y: &[f64],
    n: usize,
) -> f64 {
    let ncomp = model.ncomp();
    match model.task_type() {
        TaskType::Regression => {
            let y_mean: f64 = y.iter().sum::<f64>() / n as f64;
            let ss_tot: f64 = y.iter().map(|&yi| (yi - y_mean).powi(2)).sum();
            if crate::linalg::is_constant(ss_tot, crate::linalg::sum_of_squares(y)) {
                return 0.0;
            }
            let ss_res: f64 = (0..n)
                .map(|i| {
                    let s: Vec<f64> = (0..ncomp).map(|k| score_mat[(i, k)]).collect();
                    let z = covariate_row(scalar_covariates, i);
                    let pred = model.predict_from_scores(&s, z.as_deref());
                    (y[i] - pred).powi(2)
                })
                .sum();
            1.0 - ss_res / ss_tot
        }
        TaskType::BinaryClassification => {
            let correct: usize = (0..n)
                .filter(|&i| {
                    let s: Vec<f64> = (0..ncomp).map(|k| score_mat[(i, k)]).collect();
                    let z = covariate_row(scalar_covariates, i);
                    let pred = model.predict_from_scores(&s, z.as_deref());
                    (binary_class(pred) - y[i]).abs() < 1e-10
                })
                .count();
            correct as f64 / n as f64
        }
        TaskType::MulticlassClassification(_) => {
            let correct: usize = (0..n)
                .filter(|&i| {
                    let s: Vec<f64> = (0..ncomp).map(|k| score_mat[(i, k)]).collect();
                    let z = covariate_row(scalar_covariates, i);
                    let pred = model.predict_from_scores(&s, z.as_deref());
                    (pred.round() - y[i]).abs() < 1e-10
                })
                .count();
            correct as f64 / n as f64
        }
    }
}
