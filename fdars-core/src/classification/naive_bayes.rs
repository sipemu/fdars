//! Naive Bayes classifier on FPC scores and scalar covariates.

use crate::error::FdarError;
use crate::grid::unit_grid;
use crate::iter_maybe_parallel;
use crate::matrix::FdMatrix;
#[cfg(feature = "parallel")]
use rayon::iter::ParallelIterator;

use super::cv::extract_class_data;
use super::fit::{first_largest, softmax, ClassifFit, ClassifMethod};
use super::{class_means_and_priors, ClassifResult, TrainingFeatures};

/// Densities of the features within a class, for [`fclassif_naive_bayes`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum NaiveBayesDensity {
    /// Normal densities with mean and standard deviation of the class.
    #[default]
    Gaussian,
    /// Kernel density estimates with a Gaussian kernel. The bandwidth is that of `bw.nrd0` in R, `0.9 n^(-1/5)` times
    /// the smaller one of the standard deviation and the interquartile range divided by 1.34, for the n curves of the
    /// class. If the interquartile range is 0, it is not used.
    Kernel,
}

/// Fitted naive Bayes classifier. The features are the FPC scores, followed by the scalar covariates.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub struct NaiveBayesModel {
    /// Kind of the densities.
    pub density: NaiveBayesDensity,
    /// Shares of the classes in the training curves.
    pub priors: Vec<f64>,
    /// Mean of every feature, per class.
    pub class_means: Vec<Vec<f64>>,
    /// Standard deviation of every feature, per class, after the rules of [`fclassif_naive_bayes`] for a variance of 0.
    /// It is 0 for a feature that is the same for all training curves; such a feature is ignored.
    pub class_sds: Vec<Vec<f64>>,
    /// Bandwidths of the kernel densities, per class and feature (empty for normal densities).
    pub bandwidths: Vec<Vec<f64>>,
    /// Features of the training curves for the kernel densities, one matrix per class (empty for normal densities).
    pub class_features: Vec<FdMatrix>,
}

impl NaiveBayesModel {
    pub(super) fn train(training: &TrainingFeatures, density: NaiveBayesDensity) -> Self {
        let TrainingFeatures {
            features,
            labels,
            n_classes: g,
            ..
        } = training;
        let (class_means, counts, priors) = class_means_and_priors(features, labels, *g);
        let class_sds = class_standard_deviations(training, &class_means, &counts);
        let (bandwidths, class_features) = match density {
            NaiveBayesDensity::Gaussian => (Vec::new(), Vec::new()),
            NaiveBayesDensity::Kernel => {
                let rows = |c: usize| (0..labels.len()).filter(move |&i| labels[i] == c);
                let of_class: Vec<FdMatrix> = (0..*g)
                    .map(|c| extract_class_data(features, &rows(c).collect::<Vec<_>>()))
                    .collect();
                let bandwidths = of_class.iter().zip(&class_sds).map(|(x, sds)| {
                    let feature = |j: usize| bandwidth(x.column(j), sds[j]);
                    (0..sds.len()).map(feature).collect()
                });
                (bandwidths.collect(), of_class)
            }
        };
        Self {
            density,
            priors,
            class_means,
            class_sds,
            bandwidths,
            class_features,
        }
    }

    /// Posterior probabilities of the classes for one curve, given its FPC scores followed by its covariates.
    ///
    /// They are computed from the logarithms of the densities, so they are finite and sum to 1 also far away from all
    /// training curves. All are NaN if `features` has another length than the features of the fit or a value that is
    /// not finite.
    ///
    /// # Examples
    ///
    /// ```
    /// use fdars_core::classification::{fclassif_naive_bayes_fit, ClassifMethod, NaiveBayesDensity};
    /// use fdars_core::explain_generic::FpcPredictor;
    /// use fdars_core::matrix::FdMatrix;
    ///
    /// // Constant curves in three classes with means 0, 4 and 8 and the same variance.
    /// let levels = [-1.0, 0.0, 1.0, 3.0, 4.0, 5.0, 7.0, 8.0, 9.0];
    /// let data = FdMatrix::from_column_major(levels.repeat(3), 9, 3).unwrap();
    /// let y = [0, 0, 0, 1, 1, 1, 2, 2, 2];
    /// let fit = fclassif_naive_bayes_fit(&data, &y, None, 1, NaiveBayesDensity::Gaussian).unwrap();
    ///
    /// // A new curve in the middle of the first two classes.
    /// let new = FdMatrix::from_column_major(vec![2.0; 3], 1, 3).unwrap();
    /// let scores = fit.try_project(&new).unwrap().row(0);
    /// let ClassifMethod::NaiveBayes(model) = &fit.method else { unreachable!() };
    /// let p = model.posterior(&scores);
    /// assert!((p[0] - p[1]).abs() < 1e-9);
    /// // Densities at distances 2 and 6: the ratio is exp(-(36 - 4) / 2).
    /// assert!((p[2] / p[0] - (-16.0_f64).exp()).abs() < 1e-12);
    /// ```
    #[must_use]
    pub fn posterior(&self, features: &[f64]) -> Vec<f64> {
        let g = self.priors.len();
        if features.len() != self.n_features() || features.iter().any(|v| !v.is_finite()) {
            return vec![f64::NAN; g];
        }
        let log_joint = |c: usize| {
            let densities = features
                .iter()
                .enumerate()
                .filter(|&(j, _)| self.class_sds[c][j] > 0.0);
            self.priors[c].ln()
                + densities
                    .map(|(j, &v)| self.log_density(c, j, v))
                    .sum::<f64>()
        };
        softmax(&(0..g).map(log_joint).collect::<Vec<_>>())
    }

    /// Logarithm of the density of feature `j` in class `c` at `v`, without the constant of the normal density.
    fn log_density(&self, c: usize, j: usize, v: f64) -> f64 {
        // The limit keeps the squares finite.
        let half_square = |center: f64, sd: f64| 0.5 * ((v - center) / sd).abs().min(1e150).powi(2);
        if self.density == NaiveBayesDensity::Gaussian {
            let sd = self.class_sds[c][j];
            return -sd.ln() - half_square(self.class_means[c][j], sd);
        }
        let h = self.bandwidths[c][j];
        let values = self.class_features[c].column(j);
        let squares = || values.iter().map(|&x| half_square(x, h));
        let nearest = squares().fold(f64::INFINITY, f64::min);
        let sum: f64 = squares().map(|s| (nearest - s).exp()).sum();
        (sum / values.len() as f64).ln() - nearest - h.ln()
    }

    pub(super) fn n_features(&self) -> usize {
        self.class_means.first().map_or(0, Vec::len)
    }

    /// Most probable class for every row of features, the first one of several.
    pub(super) fn classify_rows(&self, features: &FdMatrix) -> Vec<usize> {
        iter_maybe_parallel!(0..features.nrows())
            .map(|i| first_largest(&self.posterior(&features.row(i))))
            .collect()
    }

    /// Posterior probabilities for every row of features (n × G).
    pub(super) fn posteriors(&self, features: &FdMatrix) -> FdMatrix {
        let rows: Vec<Vec<f64>> = iter_maybe_parallel!(0..features.nrows())
            .map(|i| self.posterior(&features.row(i)))
            .collect();
        let mut out = FdMatrix::zeros(rows.len(), self.priors.len());
        for (i, row) in rows.iter().enumerate() {
            for (c, &p) in row.iter().enumerate() {
                out[(i, c)] = p;
            }
        }
        out
    }
}

/// Standard deviations per class and feature. The rules for a variance of 0 are those of [`fclassif_naive_bayes`].
fn class_standard_deviations(
    training: &TrainingFeatures,
    class_means: &[Vec<f64>],
    counts: &[usize],
) -> Vec<Vec<f64>> {
    let g = counts.len();
    let d = training.features.ncols();
    let mut sds = vec![vec![0.0; d]; g];
    for j in 0..d {
        let limit = training.rounding_variances[j];
        let mut squares = vec![0.0; g];
        for (&v, &c) in training.features.column(j).iter().zip(&training.labels) {
            squares[c] += (v - class_means[c][j]).powi(2);
        }
        let within =
            squares.iter().sum::<f64>() / training.labels.len().saturating_sub(g).max(1) as f64;
        let total = training.variance(j);
        let substitute = if total <= limit {
            0.0
        } else if within > limit {
            within
        } else {
            1e-6 * total
        };
        for c in 0..g {
            let variance = squares[c] / counts[c].saturating_sub(1).max(1) as f64;
            let own = total > limit && variance > limit;
            sds[c][j] = if own { variance } else { substitute }.sqrt();
        }
    }
    sds
}

/// Bandwidth of `bw.nrd0` in R for a sample with standard deviation `sd` (or its substitute).
fn bandwidth(values: &[f64], sd: f64) -> f64 {
    let mut sorted = values.to_vec();
    crate::helpers::sort_nan_safe(&mut sorted);
    // Quantiles of type 7 in R.
    let quantile = |p: f64| {
        let at = p * (sorted.len() - 1) as f64;
        let low = at.floor() as usize;
        let high = (low + 1).min(sorted.len() - 1);
        sorted[low] + (at - low as f64) * (sorted[high] - sorted[low])
    };
    let spread = (quantile(0.75) - quantile(0.25)) / 1.34;
    // An interquartile range that is only a rounding error would give a density without mass between the curves.
    let spread = if spread > 1e-10 * sd {
        spread.min(sd)
    } else {
        sd
    };
    0.9 * spread * (values.len() as f64).powf(-0.2)
}

/// Naive Bayes classification on FPC scores and scalar covariates.
///
/// Within a class the features (scores and covariates) are treated as independent. The posterior probability of a class
/// is proportional to its share of the training curves times the product of the densities of the features. The curve
/// goes to the class with the largest one, the first of several. The probabilities of the training curves are in
/// [`ClassifResult::probabilities`].
///
/// The scores of all curves together are uncorrelated, but not those within a class, so the probabilities can be too
/// close to 0 or 1. With as many components, [`fclassif_qda`](super::fclassif_qda) uses the correlations.
///
/// With [`NaiveBayesDensity::Kernel`] the density at a training curve contains the curve itself, so the accuracy for the
/// training curves is too good. Use [`fclassif_cv_with_config`](super::fclassif_cv_with_config) for an honest one.
///
/// The curves are assumed to be observed on a uniform grid on `[0, 1]`; use [`fclassif_naive_bayes_with_argvals`] for
/// any other grid. A non-uniform grid changes the components.
///
/// # Features without variance
///
/// The variance of a feature in a class has the divisor n − 1. If it is 0 up to rounding errors, or if the class has a
/// single curve, it is replaced by the variance within all classes together, as in LDA. If this is 0, too, the values
/// of the feature tell the classes apart, and 1e-6 times the variance of all curves is used, so that practically the
/// nearest class mean decides. A feature that is the same for all curves is ignored.
///
/// `naiveBayes` of the R package e1071 uses a standard deviation of 0.001 instead of 0, whatever the units, and has no
/// probabilities if a class has a single curve. It also replaces densities of 0 by 0.001, so its probabilities can be
/// wrong for curves far away from a class.
///
/// # Arguments
/// * `data` — Functional data (n × m)
/// * `y` — Class labels. The classes of the result are numbered 0, 1, … in the order of the labels
/// * `scalar_covariates` — Optional scalar covariates (n × p)
/// * `ncomp` — Number of FPC components
/// * `density` — Kind of the densities
///
/// # Errors
///
/// Returns [`FdarError::InvalidDimension`] if `data` has zero rows, `y.len() != n`, or
/// `scalar_covariates` does not have one row per curve.
/// Returns [`FdarError::InvalidParameter`] if `data` or `scalar_covariates` has NaN or infinite values.
/// Returns [`FdarError::InvalidParameter`] if `ncomp` is zero.
/// Returns [`FdarError::InvalidParameter`] if `y` contains fewer than 2 distinct classes.
/// Returns [`FdarError::ComputationFailed`] if the SVD decomposition in FPCA fails.
///
/// # Examples
///
/// ```
/// use fdars_core::classification::{fclassif_naive_bayes, NaiveBayesDensity};
/// use fdars_core::matrix::FdMatrix;
///
/// // Constant curves with the levels -1, 0, 1 and 3, 4, 5.
/// let data = FdMatrix::from_column_major([-1.0, 0.0, 1.0, 3.0, 4.0, 5.0].repeat(3), 6, 3).unwrap();
/// let y = [0, 0, 0, 1, 1, 1];
/// let r = fclassif_naive_bayes(&data, &y, None, 1, NaiveBayesDensity::Gaussian).unwrap();
/// assert_eq!(r.predicted, y);
///
/// // Both classes have variance 1. The curve with level 1 is at distances 1 and 3 from the means.
/// let p = r.probabilities.unwrap();
/// let odds: f64 = p[(2, 1)] / p[(2, 0)];
/// assert!((odds - (-4.0_f64).exp()).abs() < 1e-12);
/// ```
#[must_use = "expensive computation whose result should not be discarded"]
pub fn fclassif_naive_bayes(
    data: &FdMatrix,
    y: &[usize],
    scalar_covariates: Option<&FdMatrix>,
    ncomp: usize,
    density: NaiveBayesDensity,
) -> Result<ClassifResult, FdarError> {
    fclassif_naive_bayes_fit(data, y, scalar_covariates, ncomp, density).map(|fit| fit.result)
}

/// [`fclassif_naive_bayes`] for curves observed on the grid `argvals`.
///
/// `argvals` are the m evaluation points; the other arguments are those of [`fclassif_naive_bayes`],
/// which this function reproduces bit for bit on the uniform grid on `[0, 1]`.
///
/// # Errors
///
/// In addition to the errors of [`fclassif_naive_bayes`], returns [`FdarError::InvalidDimension`] if
/// `argvals.len() != m` and [`FdarError::InvalidParameter`] if `argvals` is not finite and
/// strictly increasing.
///
/// # Examples
///
/// ```
/// use fdars_core::classification::{fclassif_naive_bayes_with_argvals, NaiveBayesDensity};
/// use fdars_core::matrix::FdMatrix;
///
/// // Constant curves with the levels -1, 0, 1 and 3, 4, 5.
/// let data = FdMatrix::from_column_major([-1.0, 0.0, 1.0, 3.0, 4.0, 5.0].repeat(3), 6, 3).unwrap();
/// let (y, t) = ([7, 7, 7, 9, 9, 9], [0.0, 1.0, 5.0]);
/// let r = fclassif_naive_bayes_with_argvals(&data, &y, &t, None, 1, NaiveBayesDensity::Kernel).unwrap();
/// assert_eq!(r.predicted, [0, 0, 0, 1, 1, 1]);
/// ```
#[must_use = "expensive computation whose result should not be discarded"]
pub fn fclassif_naive_bayes_with_argvals(
    data: &FdMatrix,
    y: &[usize],
    argvals: &[f64],
    scalar_covariates: Option<&FdMatrix>,
    ncomp: usize,
    density: NaiveBayesDensity,
) -> Result<ClassifResult, FdarError> {
    fclassif_naive_bayes_fit_with_argvals(data, y, argvals, scalar_covariates, ncomp, density)
        .map(|fit| fit.result)
}

/// [`fclassif_naive_bayes`], retaining the FPCA and the densities for new curves and explanations.
///
/// [`predict_from_scores`](crate::explain_generic::FpcPredictor::predict_from_scores) gives the posterior probability of
/// class 1 of two, or the class of more than two. [`NaiveBayesModel::posterior`] gives the probabilities of all classes.
///
/// The curves are assumed to be observed on a uniform grid on `[0, 1]`; use
/// [`fclassif_naive_bayes_fit_with_argvals`] for any other grid. A non-uniform grid changes the components.
///
/// # Errors
///
/// Those of [`fclassif_naive_bayes`].
///
/// # Examples
///
/// ```
/// use fdars_core::classification::{fclassif_naive_bayes_fit, NaiveBayesDensity};
/// use fdars_core::explain_generic::FpcPredictor;
/// use fdars_core::matrix::FdMatrix;
///
/// // Constant curves with the levels -1, 0, 1 and 3, 4, 5.
/// let data = FdMatrix::from_column_major([-1.0, 0.0, 1.0, 3.0, 4.0, 5.0].repeat(3), 6, 3).unwrap();
/// let y = [0, 0, 0, 1, 1, 1];
/// let fit = fclassif_naive_bayes_fit(&data, &y, None, 1, NaiveBayesDensity::Gaussian).unwrap();
///
/// // New curves with levels 1.5 and 2.5, at distances 1.5 and 2.5 from the two means.
/// let new = FdMatrix::from_column_major([1.5, 2.5].repeat(3), 2, 3).unwrap();
/// let scores = fit.try_project(&new).unwrap();
/// let p: Vec<f64> = (0..2).map(|i| fit.predict_from_scores(&scores.row(i), None)).collect();
/// assert!((p[0] - 1.0 / (1.0 + 2.0_f64.exp())).abs() < 1e-9);
/// assert!((p[0] + p[1] - 1.0).abs() < 1e-9);
/// ```
#[must_use = "expensive computation whose result should not be discarded"]
pub fn fclassif_naive_bayes_fit(
    data: &FdMatrix,
    y: &[usize],
    scalar_covariates: Option<&FdMatrix>,
    ncomp: usize,
    density: NaiveBayesDensity,
) -> Result<ClassifFit, FdarError> {
    let argvals = unit_grid(data.ncols());
    fclassif_naive_bayes_fit_with_argvals(data, y, &argvals, scalar_covariates, ncomp, density)
}

/// [`fclassif_naive_bayes_fit`] for curves observed on the grid `argvals`.
///
/// `argvals` are the m evaluation points; the other arguments are those of [`fclassif_naive_bayes_fit`],
/// which this function reproduces bit for bit on the uniform grid on `[0, 1]`.
///
/// # Errors
///
/// In addition to the errors of [`fclassif_naive_bayes_fit`], returns [`FdarError::InvalidDimension`] if
/// `argvals.len() != m` and [`FdarError::InvalidParameter`] if `argvals` is not finite and
/// strictly increasing.
///
/// # Examples
///
/// ```
/// use fdars_core::classification::{fclassif_naive_bayes_fit_with_argvals, NaiveBayesDensity};
/// use fdars_core::explain_generic::FpcPredictor;
/// use fdars_core::matrix::FdMatrix;
///
/// // Constant curves with the levels -1, 0, 1 and 3, 4, 5; a new one in the middle, observed at other points.
/// let data = FdMatrix::from_column_major([-1.0, 0.0, 1.0, 3.0, 4.0, 5.0].repeat(3), 6, 3).unwrap();
/// let (y, t) = ([0, 0, 0, 1, 1, 1], [0.0, 1.0, 5.0]);
/// let fit =
///     fclassif_naive_bayes_fit_with_argvals(&data, &y, &t, None, 1, NaiveBayesDensity::Gaussian).unwrap();
/// let new = FdMatrix::from_column_major(vec![2.0; 4], 1, 4).unwrap();
/// let scores = fit.project_with_argvals(&new, &[0.0, 2.0, 3.0, 5.0]).unwrap();
/// assert!((fit.predict_from_scores(&scores.row(0), None) - 0.5).abs() < 1e-9);
/// ```
#[must_use = "expensive computation whose result should not be discarded"]
pub fn fclassif_naive_bayes_fit_with_argvals(
    data: &FdMatrix,
    y: &[usize],
    argvals: &[f64],
    scalar_covariates: Option<&FdMatrix>,
    ncomp: usize,
    density: NaiveBayesDensity,
) -> Result<ClassifFit, FdarError> {
    let (training, fpca) = TrainingFeatures::new(data, y, argvals, scalar_covariates, ncomp)?;
    let model = NaiveBayesModel::train(&training, density);
    let probabilities = model.posteriors(&training.features);
    let predicted = (0..data.nrows())
        .map(|i| first_largest(&probabilities.row(i)))
        .collect();
    let method = ClassifMethod::NaiveBayes(model);
    Ok(training.into_fit(fpca, argvals, method, predicted, Some(probabilities)))
}
