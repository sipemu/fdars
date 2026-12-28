//! Functional classification with mixed scalar/functional predictors.
//!
//! Implements supervised classification for functional data using:
//! - [`fclassif_lda`] / [`fclassif_qda`] — FPC + LDA/QDA pipeline
//! - [`fclassif_knn`] — FPC + k-NN classifier
//! - [`fclassif_kernel`] — Nonparametric kernel classifier with mixed predictors
//! - [`fclassif_dd`] — Depth-based DD-classifier
//! - [`fclassif_naive_bayes`] — FPC + naive Bayes with normal or kernel densities
//! - [`fclassif_svm`] — FPC + support vector machine with linear or radial kernel
//! - [`fclassif_cv`] — Cross-validated error rate
//!
//! ## Parameter ordering convention
//! All classifiers: `(data, y, [argvals,] [scalar_covariates,] method-params)`
//!
//! ## Evaluation grid
//! The FPC-based classifiers without an `argvals` argument assume a uniform grid on `[0, 1]`;
//! use their `*_with_argvals` counterparts for any other grid.

use crate::error::FdarError;
use crate::grid::validate_argvals;
use crate::linalg::{check_finite_input, cholesky_d, rounding_level, varies};
use crate::matrix::FdMatrix;
use crate::new_data::check_covariate_rows;
use crate::regression::{fdata_to_pc, FpcaResult};

pub mod cv;
pub mod dd;
pub mod fit;
pub mod kernel;
pub mod knn;
pub mod lda;
pub mod naive_bayes;
pub mod qda;
mod smo;
pub mod svm;

#[cfg(test)]
mod tests;

// ---------------------------------------------------------------------------
// Shared types
// ---------------------------------------------------------------------------

/// Classification result.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub struct ClassifResult {
    /// Predicted class labels (length n)
    pub predicted: Vec<usize>,
    /// Posterior/membership probabilities (n x G) — if available
    pub probabilities: Option<FdMatrix>,
    /// Training accuracy
    pub accuracy: f64,
    /// Confusion matrix (G x G): row = true, col = predicted
    pub confusion: Vec<Vec<usize>>,
    /// Number of classes
    pub n_classes: usize,
    /// Number of FPC components used
    pub ncomp: usize,
}

/// Cross-validation result.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct ClassifCvResult {
    /// Mean error rate across folds
    pub error_rate: f64,
    /// Per-fold error rates
    pub fold_errors: Vec<f64>,
    /// Largest number of components used in a fold: the requested number, or fewer if the training curves
    /// or points are fewer. The requested number for methods without components.
    pub best_ncomp: usize,
}

// ---------------------------------------------------------------------------
// Utility helpers
// ---------------------------------------------------------------------------

/// Count distinct classes and remap labels to 0..G-1.
pub(crate) fn remap_labels(y: &[usize]) -> (Vec<usize>, usize) {
    let mut labels: Vec<usize> = y.to_vec();
    let mut unique: Vec<usize> = y.to_vec();
    unique.sort_unstable();
    unique.dedup();
    let g = unique.len();
    for label in &mut labels {
        *label = unique.iter().position(|&u| u == *label).unwrap_or(0);
    }
    (labels, g)
}

/// Build confusion matrix (G x G).
fn confusion_matrix(true_labels: &[usize], pred_labels: &[usize], g: usize) -> Vec<Vec<usize>> {
    let mut cm = vec![vec![0usize; g]; g];
    for (&t, &p) in true_labels.iter().zip(pred_labels.iter()) {
        if t < g && p < g {
            cm[t][p] += 1;
        }
    }
    cm
}

/// Compute per-class means, counts, and priors from labeled features.
pub(crate) fn class_means_and_priors(
    features: &FdMatrix,
    labels: &[usize],
    g: usize,
) -> (Vec<Vec<f64>>, Vec<usize>, Vec<f64>) {
    let n = features.nrows();
    let d = features.ncols();
    let mut counts = vec![0usize; g];
    let mut class_means = vec![vec![0.0; d]; g];
    for i in 0..n {
        let c = labels[i];
        counts[c] += 1;
        for j in 0..d {
            class_means[c][j] += features[(i, j)];
        }
    }
    for c in 0..g {
        if counts[c] > 0 {
            for j in 0..d {
                class_means[c][j] /= counts[c] as f64;
            }
        }
    }
    let priors: Vec<f64> = counts.iter().map(|&c| c as f64 / n as f64).collect();
    (class_means, counts, priors)
}

/// Accuracy from labels.
fn compute_accuracy(true_labels: &[usize], pred_labels: &[usize]) -> f64 {
    let n = true_labels.len();
    if n == 0 {
        return 0.0;
    }
    let correct = true_labels
        .iter()
        .zip(pred_labels.iter())
        .filter(|(&t, &p)| t == p)
        .count();
    correct as f64 / n as f64
}

/// Require covariates, if present, to be finite with one row per curve.
fn check_class_covariates(scalar_covariates: Option<&FdMatrix>, n: usize) -> Result<(), FdarError> {
    check_covariate_rows(scalar_covariates, n, "scalar_covariates")?;
    scalar_covariates.map_or(Ok(()), |z| {
        check_finite_input(z.as_slice(), "scalar_covariates")
    })
}

/// Reject distances between curves that are NaN: they have no order, so the class would be
/// arbitrary. Infinite distances are valid.
fn check_distances(distances: &[f64], parameter: &'static str) -> Result<(), FdarError> {
    match distances.iter().position(|d| d.is_nan()) {
        None => Ok(()),
        Some(i) => Err(FdarError::InvalidParameter {
            parameter,
            message: format!("distances must not be NaN, got NaN at index {i}"),
        }),
    }
}

/// Reject negative distances `dist(i, j)` between two of `n` curves. The diagonal does not enter
/// leave-one-out predictions.
fn check_not_negative(
    n: usize,
    dist: impl Fn(usize, usize) -> f64,
    parameter: &'static str,
) -> Result<(), FdarError> {
    let mut pairs = (0..n * n).map(|k| (k / n, k % n));
    match pairs.find(|&(i, j)| i != j && dist(i, j) < 0.0) {
        None => Ok(()),
        Some((i, j)) => Err(FdarError::InvalidParameter {
            parameter,
            message: format!("must not contain negative distances, found one at ({i}, {j})"),
        }),
    }
}

/// Error for a curve that is infinitely far from all curves that could decide its class.
fn no_neighbours(operation: &'static str, curve: usize) -> FdarError {
    FdarError::ComputationFailed {
        operation,
        detail: format!(
            "curve {curve} has no other curve at a finite distance, so it has no class"
        ),
    }
}

/// Number of scalar covariates.
fn covariate_count(scalar_covariates: Option<&FdMatrix>) -> usize {
    scalar_covariates.map_or(0, FdMatrix::ncols)
}

/// Ridges for the covariance of the features: 1e-6 of the size of the feature, so that the classes do
/// not depend on the units (GH #160).
///
/// The scores have the same units and share the largest variance. The last `n_covariates` features have
/// units of their own. Their ridge is at most 1e-6, so that collinear covariates with large values are
/// still an error; for covariates with a variance above 1 it is negligible. `mean` and `weights` are
/// those of the FPCA: for curves that differ only by rounding errors, the size is that of the mean
/// curve.
fn feature_ridges(
    features: &FdMatrix,
    n_covariates: usize,
    mean: &[f64],
    weights: &[f64],
) -> Vec<f64> {
    let n = features.nrows() as f64;
    let n_scores = features.ncols() - n_covariates;
    let mean_square = |j: usize| features.column(j).iter().map(|v| v * v).sum::<f64>() / n;
    let level: f64 = mean.iter().zip(weights).map(|(v, w)| v * v * w).sum();
    let largest = (0..n_scores).map(mean_square).fold(0.0, f64::max);
    let scores = if largest > 1e-28 * level {
        largest
    } else {
        level
    };
    let mut sizes = vec![scores; n_scores];
    for j in n_scores..features.ncols() {
        let column = features.column(j);
        let center = column.iter().sum::<f64>() / n;
        let variance = column.iter().map(|v| (v - center).powi(2)).sum::<f64>() / n;
        let raw = mean_square(j);
        let size = if varies(variance, raw) { variance } else { raw };
        sizes.push(size.min(1.0));
    }
    let ridge = |size: f64| 1e-6 * if size > 0.0 { size } else { 1.0 };
    sizes.into_iter().map(ridge).collect()
}

/// Cholesky factor of a covariance matrix with a ridge from [`feature_ridges`].
///
/// A pivot that is only a rounding error is an error, whatever its sign.
fn factor_covariance(cov: &[f64], d: usize) -> Result<Vec<f64>, FdarError> {
    let chol = cholesky_d(cov, d)?;
    match (0..d).find(|&j| chol[j * d + j].powi(2) <= rounding_level(d) * cov[j * d + j]) {
        None => Ok(chol),
        Some(j) => Err(FdarError::ComputationFailed {
            operation: "covariance of the features",
            detail: format!("singular at feature {j}; check for collinear covariates"),
        }),
    }
}

/// Append scalar covariates to FPC scores to form the feature matrix.
pub(crate) fn append_scalar_covariates(
    scores: &FdMatrix,
    scalar_covariates: Option<&FdMatrix>,
) -> FdMatrix {
    let Some(cov) = scalar_covariates else {
        return scores.clone();
    };
    let d_pc = scores.ncols();
    let mut features = FdMatrix::zeros(scores.nrows(), d_pc + cov.ncols());
    for j in 0..d_pc {
        features.column_mut(j).copy_from_slice(scores.column(j));
    }
    for j in 0..cov.ncols() {
        features.column_mut(d_pc + j).copy_from_slice(cov.column(j));
    }
    features
}

/// Extract FPC scores and append optional scalar covariates.
pub(crate) fn build_feature_matrix(
    data: &FdMatrix,
    argvals: &[f64],
    scalar_covariates: Option<&FdMatrix>,
    ncomp: usize,
) -> Result<(FdMatrix, Vec<f64>, FdMatrix, Vec<f64>), FdarError> {
    validate_argvals(argvals, data.ncols())?;
    check_class_covariates(scalar_covariates, data.nrows())?;
    let fpca = fdata_to_pc(data, ncomp, argvals)?;
    let features = append_scalar_covariates(&fpca.scores, scalar_covariates);
    Ok((features, fpca.mean, fpca.rotation, fpca.weights))
}

/// Features and classes of the training curves for the classifiers that need no covariance matrix.
struct TrainingFeatures {
    /// Scores, followed by the covariates.
    features: FdMatrix,
    /// Classes 0..G-1.
    labels: Vec<usize>,
    n_classes: usize,
    n_covariates: usize,
    /// Per feature, the variance up to which its values are equal except for rounding errors.
    rounding_variances: Vec<f64>,
}

impl TrainingFeatures {
    /// Check the input of a classifier and compute its features.
    fn new(
        data: &FdMatrix,
        y: &[usize],
        argvals: &[f64],
        scalar_covariates: Option<&FdMatrix>,
        ncomp: usize,
    ) -> Result<(Self, FpcaResult), FdarError> {
        let n = data.nrows();
        if n == 0 || y.len() != n {
            return Err(FdarError::InvalidDimension {
                parameter: "data/y",
                expected: "n > 0 and y.len() == n".to_string(),
                actual: format!("n={}, y.len()={}", n, y.len()),
            });
        }
        if ncomp == 0 {
            return Err(FdarError::InvalidParameter {
                parameter: "ncomp",
                message: "must be > 0".to_string(),
            });
        }
        let (labels, n_classes) = remap_labels(y);
        if n_classes < 2 {
            return Err(FdarError::InvalidParameter {
                parameter: "y",
                message: format!("need at least 2 classes, got {n_classes}"),
            });
        }
        validate_argvals(argvals, data.ncols())?;
        check_class_covariates(scalar_covariates, n)?;
        let fpca = fdata_to_pc(data, ncomp, argvals)?;
        let training = Self::from_scores(&fpca, scalar_covariates, labels, n_classes)?;
        Ok((training, fpca))
    }

    fn from_scores(
        fpca: &FpcaResult,
        scalar_covariates: Option<&FdMatrix>,
        labels: Vec<usize>,
        n_classes: usize,
    ) -> Result<Self, FdarError> {
        let features = append_scalar_covariates(&fpca.scores, scalar_covariates);
        let n_scores = fpca.scores.ncols();
        let mean_square = |j: usize| {
            let squares = features.column(j).iter().map(|v| v * v);
            squares.sum::<f64>() / features.nrows() as f64
        };
        let level: f64 = fpca
            .mean
            .iter()
            .zip(&fpca.weights)
            .map(|(v, w)| v * v * w)
            .sum();
        let largest = (0..n_scores).map(mean_square).fold(0.0, f64::max);
        let rounding_variances = (0..features.ncols())
            .map(|j| {
                if j < n_scores {
                    (1e-20 * largest).max(1e-28 * level)
                } else {
                    1e-24 * mean_square(j)
                }
            })
            .collect();
        let training = Self {
            n_covariates: features.ncols() - n_scores,
            features,
            labels,
            n_classes,
            rounding_variances,
        };
        match (0..training.features.ncols()).find(|&j| !training.variance(j).is_finite()) {
            None => Ok(training),
            Some(j) => Err(FdarError::InvalidParameter {
                parameter: if j < n_scores {
                    "data"
                } else {
                    "scalar_covariates"
                },
                message: "values are too large: their squares overflow".to_string(),
            }),
        }
    }

    /// Mean of feature `j`.
    fn mean(&self, j: usize) -> f64 {
        self.features.column(j).iter().sum::<f64>() / self.labels.len() as f64
    }

    /// Variance of feature `j` over all curves (divisor n − 1).
    fn variance(&self, j: usize) -> f64 {
        let mean = self.mean(j);
        let squares = self.features.column(j).iter().map(|v| (v - mean).powi(2));
        squares.sum::<f64>() / self.labels.len().saturating_sub(1).max(1) as f64
    }

    /// The fit of a classifier with these features.
    fn into_fit(
        self,
        fpca: FpcaResult,
        argvals: &[f64],
        method: ClassifMethod,
        predicted: Vec<usize>,
        probabilities: Option<FdMatrix>,
    ) -> ClassifFit {
        let ncomp = fpca.scores.ncols();
        ClassifFit {
            result: ClassifResult {
                accuracy: compute_accuracy(&self.labels, &predicted),
                confusion: confusion_matrix(&self.labels, &predicted, self.n_classes),
                predicted,
                probabilities,
                n_classes: self.n_classes,
                ncomp,
            },
            fpca_mean: fpca.mean,
            fpca_rotation: fpca.rotation,
            fpca_scores: fpca.scores,
            ncomp,
            method,
            fpca_int_weights: fpca.weights,
            argvals: argvals.to_vec(),
            n_scalar_covariates: self.n_covariates,
        }
    }
}

// ---------------------------------------------------------------------------
// Re-exports — preserves the external API
// ---------------------------------------------------------------------------

pub use cv::fclassif_cv;
pub use dd::fclassif_dd;
pub(crate) use fit::classif_predict_probs;
pub use fit::{
    fclassif_cv_with_config, fclassif_knn_fit, fclassif_knn_fit_with_argvals, fclassif_lda_fit,
    fclassif_lda_fit_with_argvals, fclassif_qda_fit, fclassif_qda_fit_with_argvals,
    ClassifCvConfig, ClassifFit, ClassifMethod,
};
pub use kernel::{fclassif_kernel, kernel_classify_from_distances};
pub use knn::{fclassif_knn, fclassif_knn_with_argvals, knn_classify_from_distances};
pub use lda::{fclassif_lda, fclassif_lda_with_argvals};
pub use naive_bayes::{
    fclassif_naive_bayes, fclassif_naive_bayes_fit, fclassif_naive_bayes_fit_with_argvals,
    fclassif_naive_bayes_with_argvals, NaiveBayesDensity, NaiveBayesModel,
};
pub use qda::{fclassif_qda, fclassif_qda_with_argvals};
pub use svm::{
    fclassif_svm, fclassif_svm_fit, fclassif_svm_fit_with_argvals, fclassif_svm_with_argvals,
    SvmConfig, SvmKernel, SvmMachine, SvmModel, SvmScaling,
};
