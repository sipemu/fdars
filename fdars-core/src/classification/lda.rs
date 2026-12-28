//! LDA: Linear Discriminant Analysis internals.

use crate::error::FdarError;
use crate::grid::unit_grid;
use crate::linalg::mahalanobis_sq;
use crate::matrix::FdMatrix;

use super::{
    build_feature_matrix, class_means_and_priors, compute_accuracy, confusion_matrix,
    covariate_count, factor_covariance, feature_ridges, remap_labels, ClassifResult,
};

/// Compute pooled within-class covariance (symmetric, regularized). Classes without members take no degree
/// of freedom.
fn pooled_within_cov(
    features: &FdMatrix,
    labels: &[usize],
    class_means: &[Vec<f64>],
    g: usize,
    ridges: &[f64],
) -> Vec<f64> {
    let n = features.nrows();
    let d = features.ncols();
    let mut cov = vec![0.0; d * d];
    for i in 0..n {
        let c = labels[i];
        for r in 0..d {
            let dr = features[(i, r)] - class_means[c][r];
            for s in r..d {
                let val = dr * (features[(i, s)] - class_means[c][s]);
                cov[r * d + s] += val;
                if r != s {
                    cov[s * d + r] += val;
                }
            }
        }
    }
    let present = (0..g).filter(|c| labels.contains(c)).count();
    let scale = (n - present).max(1) as f64;
    for v in &mut cov {
        *v /= scale;
    }
    for j in 0..d {
        cov[j * d + j] += ridges[j];
    }
    cov
}

/// Compute per-class means and pooled within-class covariance with `ridges` on its diagonal.
pub(crate) fn lda_params(
    features: &FdMatrix,
    labels: &[usize],
    g: usize,
    ridges: &[f64],
) -> (Vec<Vec<f64>>, Vec<f64>, Vec<f64>) {
    let (class_means, _counts, priors) = class_means_and_priors(features, labels, g);
    let cov = pooled_within_cov(features, labels, &class_means, g, ridges);
    (class_means, cov, priors)
}

/// LDA prediction: assign to class minimizing Mahalanobis distance (with prior). A class with prior 0 has
/// no mean and is never predicted.
pub(crate) fn lda_predict(
    features: &FdMatrix,
    class_means: &[Vec<f64>],
    cov_chol: &[f64],
    priors: &[f64],
    g: usize,
) -> Vec<usize> {
    let n = features.nrows();
    let d = features.ncols();

    (0..n)
        .map(|i| {
            let xi: Vec<f64> = (0..d).map(|j| features[(i, j)]).collect();
            let mut best_class = 0;
            let mut best_score = f64::NEG_INFINITY;
            for c in (0..g).filter(|&c| priors[c] > 0.0) {
                let maha = mahalanobis_sq(&xi, &class_means[c], cov_chol, d);
                let score = priors[c].max(1e-15).ln() - 0.5 * maha;
                if score > best_score {
                    best_score = score;
                    best_class = c;
                }
            }
            best_class
        })
        .collect()
}

/// FPC + LDA classification.
///
/// The curves are assumed to be observed on a uniform grid on `[0, 1]`; use
/// [`fclassif_lda_with_argvals`] for any other grid. A non-uniform grid changes the components.
///
/// # Arguments
/// * `data` — Functional data (n × m)
/// * `y` — Class labels (length n)
/// * `scalar_covariates` — Optional scalar covariates (n × p)
/// * `ncomp` — Number of FPC components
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
/// use fdars_core::matrix::FdMatrix;
/// use fdars_core::classification::lda::fclassif_lda;
///
/// let data = FdMatrix::from_column_major(
///     (0..100).map(|i| (i as f64 * 0.1).sin()).collect(),
///     10, 10,
/// ).unwrap();
/// let y = vec![0, 0, 0, 0, 0, 1, 1, 1, 1, 1];
/// let result = fclassif_lda(&data, &y, None, 3).unwrap();
/// assert_eq!(result.predicted.len(), 10);
/// assert_eq!(result.n_classes, 2);
/// ```
#[must_use = "expensive computation whose result should not be discarded"]
pub fn fclassif_lda(
    data: &FdMatrix,
    y: &[usize],
    scalar_covariates: Option<&FdMatrix>,
    ncomp: usize,
) -> Result<ClassifResult, FdarError> {
    fclassif_lda_with_argvals(data, y, &unit_grid(data.ncols()), scalar_covariates, ncomp)
}

/// [`fclassif_lda`] for curves observed on the grid `argvals`.
///
/// `argvals` are the m evaluation points; the other arguments are those of [`fclassif_lda`],
/// which this function reproduces bit for bit on the uniform grid on `[0, 1]`.
///
/// # Errors
///
/// In addition to the errors of [`fclassif_lda`], returns [`FdarError::InvalidDimension`] if
/// `argvals.len() != m` and [`FdarError::InvalidParameter`] if `argvals` is not finite and
/// strictly increasing.
#[must_use = "expensive computation whose result should not be discarded"]
pub fn fclassif_lda_with_argvals(
    data: &FdMatrix,
    y: &[usize],
    argvals: &[f64],
    scalar_covariates: Option<&FdMatrix>,
    ncomp: usize,
) -> Result<ClassifResult, FdarError> {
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

    let (features, mean, _rotation, weights) =
        build_feature_matrix(data, argvals, scalar_covariates, ncomp)?;
    let d = features.ncols();
    let ridges = feature_ridges(
        &features,
        covariate_count(scalar_covariates),
        &mean,
        &weights,
    );
    let (class_means, cov, priors) = lda_params(&features, &labels, g, &ridges);
    let chol = factor_covariance(&cov, d)?;

    let predicted = lda_predict(&features, &class_means, &chol, &priors, g);
    let accuracy = compute_accuracy(&labels, &predicted);
    let confusion = confusion_matrix(&labels, &predicted, g);

    Ok(ClassifResult {
        predicted,
        probabilities: None,
        accuracy,
        confusion,
        n_classes: g,
        ncomp: d - covariate_count(scalar_covariates),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Sum of squares 2 + 8 = 10 and 5 - 2 degrees of freedom, wherever the empty class is.
    #[test]
    fn an_empty_class_takes_no_degree_of_freedom() {
        let x = FdMatrix::from_column_major(vec![0.0, 2.0, 10.0, 12.0, 14.0], 5, 1).unwrap();
        for (labels, g) in [
            ([0, 0, 1, 1, 1], 2),
            ([0, 0, 1, 1, 1], 3),
            ([1, 1, 2, 2, 2], 3),
            ([0, 0, 2, 2, 2], 3),
        ] {
            let (means, cov, priors) = lda_params(&x, &labels, g, &[0.0]);
            assert!((cov[0] - 10.0 / 3.0).abs() < 1e-14, "{labels:?}");
            let chol = [cov[0].sqrt()];
            assert_eq!(lda_predict(&x, &means, &chol, &priors, g), labels);
        }
    }
}
