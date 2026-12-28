//! ClassifFit: fitted classification model with explainability support.

use crate::error::FdarError;
use crate::explain_generic::{FpcPredictor, TaskType};
use crate::grid::unit_grid;
use crate::matrix::FdMatrix;

use super::cv::cross_validate;
use super::knn::knn_predict_loo;
use super::lda::{lda_params, lda_predict};
use super::naive_bayes::{NaiveBayesDensity, NaiveBayesModel};
use super::qda::{build_qda_params, qda_predict};
use super::svm::{SvmConfig, SvmModel};
use super::{
    append_scalar_covariates, build_feature_matrix, check_class_covariates, compute_accuracy,
    confusion_matrix, covariate_count, factor_covariance, feature_ridges, remap_labels,
    ClassifCvResult, ClassifResult,
};
use crate::linalg::mahalanobis_sq;

/// Classification method with stored parameters for prediction.
///
/// The features are the FPC scores, followed by the scalar covariates if the classifier was fitted
/// with any. Class means, covariance factors and `training_scores` have one entry per feature.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum ClassifMethod {
    /// Linear Discriminant Analysis.
    Lda {
        class_means: Vec<Vec<f64>>,
        cov_chol: Vec<f64>,
        priors: Vec<f64>,
        n_classes: usize,
    },
    /// Quadratic Discriminant Analysis.
    Qda {
        class_means: Vec<Vec<f64>>,
        class_chols: Vec<Vec<f64>>,
        class_log_dets: Vec<f64>,
        priors: Vec<f64>,
        n_classes: usize,
    },
    /// k-Nearest Neighbors.
    Knn {
        training_scores: FdMatrix,
        training_labels: Vec<usize>,
        k: usize,
        n_classes: usize,
    },
    /// Naive Bayes.
    NaiveBayes(NaiveBayesModel),
    /// Support vector machine.
    Svm(SvmModel),
}

/// A fitted classification model that retains FPCA components for explainability.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub struct ClassifFit {
    /// Classification result (predicted labels, accuracy, confusion matrix).
    pub result: ClassifResult,
    /// FPCA mean function (length m).
    pub fpca_mean: Vec<f64>,
    /// FPCA rotation matrix (m × ncomp).
    pub fpca_rotation: FdMatrix,
    /// FPCA scores (n × ncomp).
    pub fpca_scores: FdMatrix,
    /// Number of FPC components used.
    pub ncomp: usize,
    /// The classification method with stored parameters.
    pub method: ClassifMethod,
    /// Integration weights from FPCA (length m).
    pub fpca_int_weights: Vec<f64>,
    /// Evaluation grid of the fit (length m; empty if deserialized from a version without it).
    #[cfg_attr(feature = "serde", serde(default))]
    pub argvals: Vec<f64>,
    /// Number of scalar covariates of the fit. They are features of the classifier after the FPC
    /// scores, and every prediction needs them (0 if deserialized from a version without it, which
    /// ignored covariates).
    #[cfg_attr(feature = "serde", serde(default))]
    pub n_scalar_covariates: usize,
}

/// FPC + LDA classification, retaining FPCA and LDA parameters for explainability.
///
/// `scalar_covariates` are features next to the FPC scores, as in
/// [`fclassif_lda`](super::fclassif_lda). Predictions and explanations of the fit then need them.
///
/// The curves are assumed to be observed on a uniform grid on `[0, 1]`; use
/// [`fclassif_lda_fit_with_argvals`] for any other grid. A non-uniform grid changes the components.
///
/// # Errors
///
/// Returns [`FdarError::InvalidDimension`] if `data` has zero rows, `y.len() != n`, or
/// `scalar_covariates` does not have one row per curve.
/// Returns [`FdarError::InvalidParameter`] if `scalar_covariates` has NaN or infinite values.
/// Returns [`FdarError::InvalidParameter`] if `ncomp` is zero.
/// Returns [`FdarError::InvalidParameter`] if `y` contains fewer than 2 distinct classes.
/// Returns [`FdarError::ComputationFailed`] if the SVD decomposition in FPCA fails.
/// Returns [`FdarError::ComputationFailed`] if the pooled covariance Cholesky factorization fails.
///
/// # Examples
///
/// ```
/// use fdars_core::classification::fclassif_lda_fit;
/// use fdars_core::explain_generic::{generic_pdp, FpcPredictor};
/// use fdars_core::matrix::FdMatrix;
///
/// // Constant curves; the covariate separates the classes.
/// let levels = [0.0, 1.0, 2.0, 0.5, 1.5, 2.5];
/// let data = FdMatrix::from_column_major(levels.repeat(4), 6, 4).unwrap();
/// let z = FdMatrix::from_column_major(vec![0.1, 0.3, 0.2, 5.1, 5.3, 5.0], 6, 1).unwrap();
/// let fit = fclassif_lda_fit(&data, &[0, 0, 0, 1, 1, 1], Some(&z), 1).unwrap();
///
/// // The same curve is in class 0 or 1, depending on its covariate.
/// let scores = fit.project(&data).row(0);
/// assert!(fit.predict_from_scores(&scores, Some(&[0.2])) < 0.5);
/// assert!(fit.predict_from_scores(&scores, Some(&[5.2])) > 0.5);
/// assert!(fit.predict_from_scores(&scores, None).is_nan());
/// assert!(generic_pdp(&fit, &data, Some(&z), 0, 5).is_ok());
/// assert!(generic_pdp(&fit, &data, None, 0, 5).is_err());
/// ```
#[must_use = "expensive computation whose result should not be discarded"]
pub fn fclassif_lda_fit(
    data: &FdMatrix,
    y: &[usize],
    scalar_covariates: Option<&FdMatrix>,
    ncomp: usize,
) -> Result<ClassifFit, FdarError> {
    fclassif_lda_fit_with_argvals(data, y, &unit_grid(data.ncols()), scalar_covariates, ncomp)
}

/// [`fclassif_lda_fit`] for curves observed on the grid `argvals`.
///
/// `argvals` are the m evaluation points; the other arguments are those of [`fclassif_lda_fit`],
/// which this function reproduces bit for bit on the uniform grid on `[0, 1]`.
///
/// # Errors
///
/// In addition to the errors of [`fclassif_lda_fit`], returns [`FdarError::InvalidDimension`] if
/// `argvals.len() != m` and [`FdarError::InvalidParameter`] if `argvals` is not finite and
/// strictly increasing.
#[must_use = "expensive computation whose result should not be discarded"]
pub fn fclassif_lda_fit_with_argvals(
    data: &FdMatrix,
    y: &[usize],
    argvals: &[f64],
    scalar_covariates: Option<&FdMatrix>,
    ncomp: usize,
) -> Result<ClassifFit, FdarError> {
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

    let (labels, g) = remap_labels(y);
    if g < 2 {
        return Err(FdarError::InvalidParameter {
            parameter: "y",
            message: format!("need at least 2 classes, got {g}"),
        });
    }

    check_class_covariates(scalar_covariates, n)?;
    let (scores, mean, rotation, int_weights) = build_feature_matrix(data, argvals, None, ncomp)?;
    let features = append_scalar_covariates(&scores, scalar_covariates);
    let d = features.ncols();
    let ridges = feature_ridges(
        &features,
        covariate_count(scalar_covariates),
        &mean,
        &int_weights,
    );
    let (class_means, cov, priors) = lda_params(&features, &labels, g, &ridges);
    let chol = factor_covariance(&cov, d)?;

    let predicted = lda_predict(&features, &class_means, &chol, &priors, g);
    let accuracy = compute_accuracy(&labels, &predicted);
    let confusion = confusion_matrix(&labels, &predicted, g);

    Ok(ClassifFit {
        result: ClassifResult {
            predicted,
            probabilities: None,
            accuracy,
            confusion,
            n_classes: g,
            ncomp: scores.ncols(),
        },
        fpca_mean: mean.clone(),
        fpca_rotation: rotation,
        ncomp: scores.ncols(),
        fpca_scores: scores,
        method: ClassifMethod::Lda {
            class_means,
            cov_chol: chol,
            priors,
            n_classes: g,
        },
        fpca_int_weights: int_weights,
        argvals: argvals.to_vec(),
        n_scalar_covariates: scalar_covariates.map_or(0, FdMatrix::ncols),
    })
}

/// FPC + QDA classification, retaining FPCA and QDA parameters for explainability.
///
/// `scalar_covariates` are features next to the FPC scores, as in
/// [`fclassif_qda`](super::fclassif_qda). Predictions and explanations of the fit then need them.
///
/// The curves are assumed to be observed on a uniform grid on `[0, 1]`; use
/// [`fclassif_qda_fit_with_argvals`] for any other grid. A non-uniform grid changes the components.
///
/// # Errors
///
/// Returns [`FdarError::InvalidDimension`] if `data` has zero rows, `y.len() != n`, or
/// `scalar_covariates` does not have one row per curve.
/// Returns [`FdarError::InvalidParameter`] if `scalar_covariates` has NaN or infinite values.
/// Returns [`FdarError::InvalidParameter`] if `ncomp` is zero.
/// Returns [`FdarError::InvalidParameter`] if `y` contains fewer than 2 distinct classes.
/// Returns [`FdarError::ComputationFailed`] if the SVD decomposition in FPCA fails.
/// Returns [`FdarError::ComputationFailed`] if a per-class covariance Cholesky factorization fails.
#[must_use = "expensive computation whose result should not be discarded"]
pub fn fclassif_qda_fit(
    data: &FdMatrix,
    y: &[usize],
    scalar_covariates: Option<&FdMatrix>,
    ncomp: usize,
) -> Result<ClassifFit, FdarError> {
    fclassif_qda_fit_with_argvals(data, y, &unit_grid(data.ncols()), scalar_covariates, ncomp)
}

/// [`fclassif_qda_fit`] for curves observed on the grid `argvals`.
///
/// `argvals` are the m evaluation points; the other arguments are those of [`fclassif_qda_fit`],
/// which this function reproduces bit for bit on the uniform grid on `[0, 1]`.
///
/// # Errors
///
/// In addition to the errors of [`fclassif_qda_fit`], returns [`FdarError::InvalidDimension`] if
/// `argvals.len() != m` and [`FdarError::InvalidParameter`] if `argvals` is not finite and
/// strictly increasing.
#[must_use = "expensive computation whose result should not be discarded"]
pub fn fclassif_qda_fit_with_argvals(
    data: &FdMatrix,
    y: &[usize],
    argvals: &[f64],
    scalar_covariates: Option<&FdMatrix>,
    ncomp: usize,
) -> Result<ClassifFit, FdarError> {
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

    let (labels, g) = remap_labels(y);
    if g < 2 {
        return Err(FdarError::InvalidParameter {
            parameter: "y",
            message: format!("need at least 2 classes, got {g}"),
        });
    }

    check_class_covariates(scalar_covariates, n)?;
    let (scores, mean, rotation, int_weights) = build_feature_matrix(data, argvals, None, ncomp)?;
    let features = append_scalar_covariates(&scores, scalar_covariates);
    let ridges = feature_ridges(
        &features,
        covariate_count(scalar_covariates),
        &mean,
        &int_weights,
    );
    let (class_means, class_chols, class_log_dets, priors) =
        build_qda_params(&features, &labels, g, &ridges)?;

    let predicted = qda_predict(
        &features,
        &class_means,
        &class_chols,
        &class_log_dets,
        &priors,
        g,
    );
    let accuracy = compute_accuracy(&labels, &predicted);
    let confusion = confusion_matrix(&labels, &predicted, g);

    Ok(ClassifFit {
        result: ClassifResult {
            predicted,
            probabilities: None,
            accuracy,
            confusion,
            n_classes: g,
            ncomp: scores.ncols(),
        },
        fpca_mean: mean.clone(),
        fpca_rotation: rotation,
        ncomp: scores.ncols(),
        fpca_scores: scores,
        method: ClassifMethod::Qda {
            class_means,
            class_chols,
            class_log_dets,
            priors,
            n_classes: g,
        },
        fpca_int_weights: int_weights,
        argvals: argvals.to_vec(),
        n_scalar_covariates: scalar_covariates.map_or(0, FdMatrix::ncols),
    })
}

/// FPC + k-NN classification, retaining FPCA and training data for explainability.
///
/// `scalar_covariates` are features next to the FPC scores, as in
/// [`fclassif_knn`](super::fclassif_knn). Predictions and explanations of the fit then need them.
///
/// The curves are assumed to be observed on a uniform grid on `[0, 1]`; use
/// [`fclassif_knn_fit_with_argvals`] for any other grid. A non-uniform grid changes the components.
///
/// # Errors
///
/// Returns [`FdarError::InvalidDimension`] if `data` has zero rows, `y.len() != n`, or
/// `scalar_covariates` does not have one row per curve.
/// Returns [`FdarError::InvalidParameter`] if `scalar_covariates` has NaN or infinite values.
/// Returns [`FdarError::InvalidParameter`] if `ncomp` is zero.
/// Returns [`FdarError::InvalidParameter`] if `k_nn` is zero.
/// Returns [`FdarError::InvalidParameter`] if `y` contains fewer than 2 distinct classes.
/// Returns [`FdarError::ComputationFailed`] if the SVD decomposition in FPCA fails.
#[must_use = "expensive computation whose result should not be discarded"]
pub fn fclassif_knn_fit(
    data: &FdMatrix,
    y: &[usize],
    scalar_covariates: Option<&FdMatrix>,
    ncomp: usize,
    k_nn: usize,
) -> Result<ClassifFit, FdarError> {
    fclassif_knn_fit_with_argvals(
        data,
        y,
        &unit_grid(data.ncols()),
        scalar_covariates,
        ncomp,
        k_nn,
    )
}

/// [`fclassif_knn_fit`] for curves observed on the grid `argvals`.
///
/// `argvals` are the m evaluation points; the other arguments are those of [`fclassif_knn_fit`],
/// which this function reproduces bit for bit on the uniform grid on `[0, 1]`.
///
/// # Errors
///
/// In addition to the errors of [`fclassif_knn_fit`], returns [`FdarError::InvalidDimension`] if
/// `argvals.len() != m` and [`FdarError::InvalidParameter`] if `argvals` is not finite and
/// strictly increasing.
#[must_use = "expensive computation whose result should not be discarded"]
pub fn fclassif_knn_fit_with_argvals(
    data: &FdMatrix,
    y: &[usize],
    argvals: &[f64],
    scalar_covariates: Option<&FdMatrix>,
    ncomp: usize,
    k_nn: usize,
) -> Result<ClassifFit, FdarError> {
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
    if k_nn == 0 {
        return Err(FdarError::InvalidParameter {
            parameter: "k_nn",
            message: "must be > 0".to_string(),
        });
    }

    let (labels, g) = remap_labels(y);
    if g < 2 {
        return Err(FdarError::InvalidParameter {
            parameter: "y",
            message: format!("need at least 2 classes, got {g}"),
        });
    }

    check_class_covariates(scalar_covariates, n)?;
    let (scores, mean, rotation, int_weights) = build_feature_matrix(data, argvals, None, ncomp)?;
    let features = append_scalar_covariates(&scores, scalar_covariates);
    let d = features.ncols();

    let predicted = knn_predict_loo(&features, &labels, g, d, k_nn);
    let accuracy = compute_accuracy(&labels, &predicted);
    let confusion = confusion_matrix(&labels, &predicted, g);

    Ok(ClassifFit {
        result: ClassifResult {
            predicted,
            probabilities: None,
            accuracy,
            confusion,
            n_classes: g,
            ncomp: scores.ncols(),
        },
        fpca_mean: mean.clone(),
        fpca_rotation: rotation,
        ncomp: scores.ncols(),
        fpca_scores: scores,
        method: ClassifMethod::Knn {
            training_scores: features,
            training_labels: labels,
            k: k_nn,
            n_classes: g,
        },
        fpca_int_weights: int_weights,
        argvals: argvals.to_vec(),
        n_scalar_covariates: scalar_covariates.map_or(0, FdMatrix::ncols),
    })
}

// ---------------------------------------------------------------------------
// FpcPredictor impl for ClassifFit
// ---------------------------------------------------------------------------

impl FpcPredictor for ClassifFit {
    fn fpca_mean(&self) -> &[f64] {
        &self.fpca_mean
    }

    fn fpca_rotation(&self) -> &FdMatrix {
        &self.fpca_rotation
    }

    fn ncomp(&self) -> usize {
        self.ncomp
    }

    fn training_scores(&self) -> &FdMatrix {
        &self.fpca_scores
    }

    fn fpca_weights(&self) -> &[f64] {
        &self.fpca_int_weights
    }

    fn argvals(&self) -> Option<&[f64]> {
        (!self.argvals.is_empty()).then_some(self.argvals.as_slice())
    }

    fn task_type(&self) -> TaskType {
        match self.method.n_classes() {
            2 => TaskType::BinaryClassification,
            g => TaskType::MulticlassClassification(g),
        }
    }

    fn n_scalar_covariates(&self) -> Option<usize> {
        (self.n_scalar_covariates > 0).then_some(self.n_scalar_covariates)
    }

    fn requires_scalar_covariates(&self) -> bool {
        self.n_scalar_covariates > 0
    }

    /// Covariates are features of the classifier like the scores, so a classifier fitted with
    /// covariates gives NaN without them. A classifier fitted without covariates ignores them.
    /// Scores or covariates that are not finite give NaN.
    fn predict_from_scores(&self, scores: &[f64], scalar_covariates: Option<&[f64]>) -> f64 {
        let p = self.n_scalar_covariates;
        let covariates = if p > 0 { scalar_covariates } else { None };
        let features = [scores, covariates.unwrap_or(&[])].concat();
        let features = features.as_slice();
        let d = features.len();
        if d != self.method.n_features()
            || d != scores.len() + p
            || features.iter().any(|v| !v.is_finite())
        {
            return f64::NAN;
        }
        match &self.method {
            ClassifMethod::Lda {
                class_means,
                cov_chol,
                priors,
                n_classes,
            } => discriminant_predict(*n_classes, |c| {
                priors[c].max(1e-15).ln()
                    - 0.5 * mahalanobis_sq(features, &class_means[c], cov_chol, d)
            }),
            ClassifMethod::Qda {
                class_means,
                class_chols,
                class_log_dets,
                priors,
                n_classes,
            } => discriminant_predict(*n_classes, |c| {
                priors[c].max(1e-15).ln()
                    - 0.5
                        * (class_log_dets[c]
                            + mahalanobis_sq(features, &class_means[c], &class_chols[c], d))
            }),
            ClassifMethod::Knn {
                training_scores,
                training_labels,
                k,
                n_classes,
            } => knn_predict_one(features, training_scores, training_labels, *k, *n_classes),
            ClassifMethod::NaiveBayes(model) => probability_or_class(&model.posterior(features)),
            ClassifMethod::Svm(model) => probability_or_class(&model.vote_shares(features)),
        }
    }
}

impl ClassifMethod {
    fn n_classes(&self) -> usize {
        match self {
            Self::Lda { n_classes, .. }
            | Self::Qda { n_classes, .. }
            | Self::Knn { n_classes, .. } => *n_classes,
            Self::NaiveBayes(model) => model.priors.len(),
            Self::Svm(model) => model.n_classes,
        }
    }

    /// Number of features per observation (scores and covariates) that the classifier was trained on.
    fn n_features(&self) -> usize {
        match self {
            Self::Lda { class_means, .. } | Self::Qda { class_means, .. } => {
                class_means.first().map_or(0, Vec::len)
            }
            Self::Knn {
                training_scores, ..
            } => training_scores.ncols(),
            Self::NaiveBayes(model) => model.n_features(),
            Self::Svm(model) => model.n_features(),
        }
    }
}

/// Prediction from the probabilities (or shares of votes) of the classes: that of class 1 of two, otherwise the class
/// with the largest one, the first of several.
fn probability_or_class(shares: &[f64]) -> f64 {
    if shares.len() == 2 {
        return shares[1];
    }
    first_largest(shares) as f64
}

/// Index of the largest value, the first one of several.
pub(super) fn first_largest(values: &[f64]) -> usize {
    (1..values.len()).fold(0, |best, c| if values[c] > values[best] { c } else { best })
}

/// Turn per-class discriminant scores into a single prediction.
///
/// Binary (`g == 2`): `P(Y=1)` via a max-shifted softmax of the two scores.
/// Multiclass: the arg-max class index as `f64` (first maximum wins).
fn discriminant_predict(g: usize, score: impl Fn(usize) -> f64) -> f64 {
    if g == 2 {
        let score0 = score(0);
        let score1 = score(1);
        let max_s = score0.max(score1);
        let exp0 = (score0 - max_s).exp();
        let exp1 = (score1 - max_s).exp();
        return exp1 / (exp0 + exp1);
    }
    let mut best_class = 0;
    let mut best_score = f64::NEG_INFINITY;
    for c in 0..g {
        let s = score(c);
        if s > best_score {
            best_score = s;
            best_class = c;
        }
    }
    best_class as f64
}

/// k-NN prediction for one score vector: proportion of class-1 votes when
/// binary, otherwise the majority-vote class index as `f64`.
fn knn_predict_one(
    scores: &[f64],
    training_scores: &FdMatrix,
    training_labels: &[usize],
    k: usize,
    g: usize,
) -> f64 {
    let n_train = training_scores.nrows();
    let d = scores.len();
    let k_nn = k.min(n_train);

    let mut dists: Vec<(f64, usize)> = (0..n_train)
        .map(|j| {
            let d_sq: f64 = (0..d)
                .map(|c| (scores[c] - training_scores[(j, c)]).powi(2))
                .sum();
            (d_sq, training_labels[j])
        })
        .collect();
    dists.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));

    let mut votes = vec![0usize; g];
    for &(_, label) in dists.iter().take(k_nn) {
        if label < g {
            votes[label] += 1;
        }
    }

    if g == 2 {
        // Return proportion voting for class 1 as probability
        votes[1] as f64 / k_nn as f64
    } else {
        // Return majority vote class as f64
        votes
            .iter()
            .enumerate()
            .max_by_key(|&(_, &v)| v)
            .map_or(0.0, |(c, _)| c as f64)
    }
}

// ---------------------------------------------------------------------------
// Private helpers
// ---------------------------------------------------------------------------

/// Extract row `i` of a score matrix as an owned Vec (d-dimensional score vector).
fn extract_score_row(scores: &FdMatrix, i: usize, d: usize) -> Vec<f64> {
    (0..d).map(|j| scores[(i, j)]).collect()
}

// ---------------------------------------------------------------------------
// Class probability vectors (for conformal prediction sets)
// ---------------------------------------------------------------------------

/// Compute full class probability vectors for each observation from its features: the FPC scores,
/// followed by the covariates of the fit.
///
/// Returns `n × g` probability vectors suitable for conformal classification.
/// For each observation, the probabilities sum to 1.
pub(crate) fn classif_predict_probs(fit: &ClassifFit, features: &FdMatrix) -> Vec<Vec<f64>> {
    let n = features.nrows();
    let d = features.ncols();
    match &fit.method {
        ClassifMethod::Lda {
            class_means,
            cov_chol,
            priors,
            n_classes,
        } => {
            let g = *n_classes;
            (0..n)
                .map(|i| {
                    let x: Vec<f64> = extract_score_row(features, i, d);
                    let disc: Vec<f64> = (0..g)
                        .map(|c| {
                            priors[c].max(1e-15).ln()
                                - 0.5 * mahalanobis_sq(&x, &class_means[c], cov_chol, d)
                        })
                        .collect();
                    softmax(&disc)
                })
                .collect()
        }
        ClassifMethod::Qda {
            class_means,
            class_chols,
            class_log_dets,
            priors,
            n_classes,
        } => {
            let g = *n_classes;
            (0..n)
                .map(|i| {
                    let x: Vec<f64> = extract_score_row(features, i, d);
                    let disc: Vec<f64> = (0..g)
                        .map(|c| {
                            priors[c].max(1e-15).ln()
                                - 0.5
                                    * (class_log_dets[c]
                                        + mahalanobis_sq(&x, &class_means[c], &class_chols[c], d))
                        })
                        .collect();
                    softmax(&disc)
                })
                .collect()
        }
        ClassifMethod::Knn {
            training_scores,
            training_labels,
            k,
            n_classes,
        } => {
            let g = *n_classes;
            let n_train = training_scores.nrows();
            let k_nn = (*k).min(n_train);
            (0..n)
                .map(|i| {
                    let x: Vec<f64> = extract_score_row(features, i, d);
                    let mut dists: Vec<(f64, usize)> = (0..n_train)
                        .map(|j| {
                            let d_sq: f64 = (0..d)
                                .map(|c| (x[c] - training_scores[(j, c)]).powi(2))
                                .sum();
                            (d_sq, training_labels[j])
                        })
                        .collect();
                    dists
                        .sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
                    let mut votes = vec![0usize; g];
                    for &(_, label) in dists.iter().take(k_nn) {
                        if label < g {
                            votes[label] += 1;
                        }
                    }
                    votes.iter().map(|&v| v as f64 / k_nn as f64).collect()
                })
                .collect()
        }
        ClassifMethod::NaiveBayes(model) => {
            (0..n).map(|i| model.posterior(&features.row(i))).collect()
        }
        // Shares of the votes, as for k-NN.
        ClassifMethod::Svm(model) => (0..n)
            .map(|i| model.vote_shares(&features.row(i)))
            .collect(),
    }
}

/// Softmax of a vector of log-scores → probabilities.
pub(super) fn softmax(scores: &[f64]) -> Vec<f64> {
    let max_s = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let exps: Vec<f64> = scores.iter().map(|&s| (s - max_s).exp()).collect();
    let sum: f64 = exps.iter().sum();
    exps.iter().map(|&e| e / sum).collect()
}

// ---------------------------------------------------------------------------
// ─── Config-based API ───────────────────────────────────────────────────────

/// Configuration for [`fclassif_cv_with_config`].
///
/// Construct via `ClassifCvConfig::default()`, then assign the fields you need (e.g. `let mut c = ClassifCvConfig::default(); c.field = …;`). This struct is `#[non_exhaustive]`, so external crates cannot build it with a struct literal — not even functional-update `..Default::default()` form.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct ClassifCvConfig {
    /// Classification method name (one of "lda", "qda", "knn", "kernel", "dd", "naive_bayes", "svm").
    pub method: String,
    /// Number of FPC components (ignored by "kernel" and "dd").
    pub ncomp: usize,
    /// Number of cross-validation folds.
    pub nfold: usize,
    /// Random seed for fold assignment.
    pub seed: u64,
    /// Densities for "naive_bayes" (default: normal).
    pub naive_bayes: NaiveBayesDensity,
    /// Options for "svm" (default: those of [`SvmConfig`]). Features are scaled with the training curves of a fold.
    pub svm: SvmConfig,
}

impl Default for ClassifCvConfig {
    fn default() -> Self {
        Self {
            method: "lda".to_string(),
            ncomp: 3,
            nfold: 5,
            seed: 42,
            naive_bayes: NaiveBayesDensity::Gaussian,
            svm: SvmConfig::default(),
        }
    }
}

/// Cross-validated classification using a configuration struct.
///
/// Equivalent to [`fclassif_cv`](super::fclassif_cv) but bundles method parameters in [`ClassifCvConfig`], which also
/// has options for "naive_bayes" and "svm".
///
/// # Errors
///
/// Returns [`FdarError::InvalidParameter`] if `config.method` is not one of the names in
/// [`ClassifCvConfig`], `config.ncomp` is zero for a method that uses it, or the method is "svm" and a number in
/// `config.svm` is not positive.
/// Returns [`FdarError::ComputationFailed`] if the fit of a fold fails.
/// Returns [`FdarError::InvalidParameter`] if `config.nfold < 2` or `config.nfold > n`.
/// Returns [`FdarError::InvalidParameter`] if `y` contains fewer than 2 distinct classes.
/// Returns an error if `argvals` does not match the columns of `data` or is not finite and
/// strictly increasing, if `y` or `scalar_covariates` does not have one entry or row per curve, or
/// if `data` or `scalar_covariates` has NaN or infinite values.
///
/// # Examples
///
/// Class 1 lies between the curves of class 0. A linear boundary fails, a radial kernel does not.
///
/// ```
/// use fdars_core::classification::{fclassif_cv_with_config, ClassifCvConfig, SvmKernel};
/// use fdars_core::matrix::FdMatrix;
///
/// let levels: Vec<f64> = (0..30).map(|i| i as f64).collect();
/// let y: Vec<usize> = (0..30).map(|i| usize::from((10..20).contains(&i))).collect();
/// let data = FdMatrix::from_column_major(levels.repeat(3), 30, 3).unwrap();
/// let t = [0.0, 0.5, 1.0];
/// let mut config = ClassifCvConfig::default();
/// config.method = "svm".to_string();
/// config.ncomp = 1;
/// config.svm.cost = 100.0;
/// assert!(fclassif_cv_with_config(&data, &t, &y, None, &config).unwrap().error_rate < 0.15);
/// config.svm.kernel = SvmKernel::Linear;
/// assert!(fclassif_cv_with_config(&data, &t, &y, None, &config).unwrap().error_rate > 0.25);
/// ```
#[must_use = "expensive computation whose result should not be discarded"]
pub fn fclassif_cv_with_config(
    data: &FdMatrix,
    argvals: &[f64],
    y: &[usize],
    scalar_covariates: Option<&FdMatrix>,
    config: &ClassifCvConfig,
) -> Result<ClassifCvResult, FdarError> {
    cross_validate(data, argvals, y, scalar_covariates, config)
}
