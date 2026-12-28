//! Support vector machine on FPC scores and scalar covariates.

use crate::error::FdarError;
use crate::grid::unit_grid;
use crate::iter_maybe_parallel;
use crate::matrix::FdMatrix;
#[cfg(feature = "parallel")]
use rayon::iter::ParallelIterator;

use super::fit::{first_largest, ClassifFit, ClassifMethod};
use super::smo::{kernel_value, solve};
use super::{ClassifResult, TrainingFeatures};

/// Kernel of [`fclassif_svm`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum SvmKernel {
    /// The scalar product `u'v`.
    Linear,
    /// The radial kernel `exp(-gamma |u - v|²)`.
    Rbf {
        /// A positive number, or `None` for 1 divided by the sum of the variances of the features. For features with
        /// unit variance this is 1 divided by their number, as in e1071.
        gamma: Option<f64>,
    },
}

/// Scaling of the features of [`fclassif_svm`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum SvmScaling {
    /// Every score and covariate is divided by its standard deviation (divisor n − 1), as `svm` in the R package e1071
    /// does by default. The result then does not depend on units, and later components count as much as the first.
    #[default]
    UnitVariance,
    /// Scores and covariates keep their units. The components count by their variance, so that distances of scores are
    /// those of the curves. `cost` and `gamma` then depend on the units of the curves, and covariates on their own.
    None,
}

/// Options of [`fclassif_svm`].
///
/// Construct via `SvmConfig::default()`, then assign the fields you need. This struct is `#[non_exhaustive]`, so
/// external crates cannot build it with a struct literal.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
#[non_exhaustive]
pub struct SvmConfig {
    /// Kernel (default: radial with the default `gamma`).
    pub kernel: SvmKernel,
    /// Cost C of a violation of the margin, the upper bound of the multipliers (default: 1).
    pub cost: f64,
    /// Scaling of the features (default: unit variance).
    pub scaling: SvmScaling,
    /// Largest accepted violation of the optimality conditions, in units of the decision value (default: 1e-6;
    /// e1071 uses 1e-3).
    pub tolerance: f64,
    /// Limit for the iterations per pair of classes (default: 10 million). Reaching it is an error.
    pub max_iterations: usize,
}

impl Default for SvmConfig {
    fn default() -> Self {
        Self {
            kernel: SvmKernel::Rbf { gamma: None },
            cost: 1.0,
            scaling: SvmScaling::UnitVariance,
            tolerance: 1e-6,
            max_iterations: 10_000_000,
        }
    }
}

impl SvmConfig {
    /// Require positive numbers.
    pub(super) fn validate(&self) -> Result<(), FdarError> {
        let gamma = match self.kernel {
            SvmKernel::Rbf { gamma: Some(gamma) } => gamma,
            _ => 1.0,
        };
        let numbers = [
            ("cost", self.cost),
            ("gamma", gamma),
            ("tolerance", self.tolerance),
        ];
        for (parameter, value) in numbers {
            if !(value > 0.0 && value.is_finite()) {
                return Err(FdarError::InvalidParameter {
                    parameter,
                    message: format!("must be positive and finite, got {value}"),
                });
            }
        }
        if self.max_iterations == 0 {
            return Err(FdarError::InvalidParameter {
                parameter: "max_iterations",
                message: "must be > 0".to_string(),
            });
        }
        Ok(())
    }
}

/// The machine that separates two classes, part of [`SvmModel`].
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub struct SvmMachine {
    /// The two classes. A positive decision value is a vote for the first one, which has the smaller number.
    pub classes: (usize, usize),
    /// Multiplier times ±1 for every support vector of the model, positive for curves of the first class. It is 0 for
    /// support vectors of other machines only.
    pub coefficients: Vec<f64>,
    /// Constant of the decision function (`-rho` in e1071).
    pub intercept: f64,
    /// Smallest value of the dual problem `a'Qa / 2 - Σ a_i`.
    pub objective: f64,
    /// Largest violation of the optimality conditions by the multipliers.
    pub violation: f64,
    /// Number of iterations.
    pub iterations: usize,
}

/// Fitted support vector machine. The features are the FPC scores, followed by the scalar covariates.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub struct SvmModel {
    /// Kernel, with the number used for `gamma`.
    pub kernel: SvmKernel,
    /// Cost C.
    pub cost: f64,
    /// Mean of every feature, which is subtracted (also without scaling, where it does not change the result).
    pub feature_center: Vec<f64>,
    /// Number by which every feature is divided. It is 0 for a feature that is the same for all training curves; such a
    /// feature is ignored.
    pub feature_scale: Vec<f64>,
    /// Centred and scaled features of the support vectors (one row each).
    pub support_vectors: FdMatrix,
    /// Training curves that are support vectors, in increasing order.
    pub support_indices: Vec<usize>,
    /// One machine per pair of classes, in the order (0, 1), (0, 2), …, (1, 2), ….
    pub machines: Vec<SvmMachine>,
    /// Number of classes.
    pub n_classes: usize,
}

impl SvmModel {
    pub(super) fn train(
        training: &TrainingFeatures,
        config: &SvmConfig,
    ) -> Result<Self, FdarError> {
        config.validate()?;
        let d = training.features.ncols();
        let n = training.labels.len();
        let g = training.n_classes;
        let varies = |j: usize| training.variance(j) > training.rounding_variances[j];
        let scale = |j: usize| match config.scaling {
            _ if !varies(j) => 0.0,
            SvmScaling::UnitVariance => training.variance(j).sqrt(),
            SvmScaling::None => 1.0,
        };
        let mut model = Self {
            kernel: config.kernel,
            cost: config.cost,
            feature_center: (0..d).map(|j| training.mean(j)).collect(),
            feature_scale: (0..d).map(scale).collect(),
            support_vectors: FdMatrix::zeros(0, d),
            support_indices: Vec::new(),
            machines: Vec::new(),
            n_classes: g,
        };
        if matches!(config.kernel, SvmKernel::Rbf { gamma: None }) {
            let variances = (0..d).filter(|&j| varies(j)).map(|j| match config.scaling {
                SvmScaling::UnitVariance => 1.0,
                SvmScaling::None => training.variance(j),
            });
            let sum: f64 = variances.sum();
            let gamma = if sum > 0.0 { 1.0 / sum } else { 1.0 };
            model.kernel = SvmKernel::Rbf { gamma: Some(gamma) };
        }

        let points: Vec<Vec<f64>> = (0..n)
            .map(|i| model.scaled(&training.features.row(i)))
            .collect();
        let mut of_curves: Vec<Vec<(usize, f64)>> = Vec::new();
        for a in 0..g {
            for b in a + 1..g {
                let (machine, multipliers) =
                    separate(&points, &training.labels, (a, b), &model, config)?;
                model.machines.push(machine);
                of_curves.push(multipliers);
            }
        }
        let mut used = vec![false; n];
        for &(i, _) in of_curves.iter().flatten() {
            used[i] = true;
        }
        model.support_indices = (0..n).filter(|&i| used[i]).collect();
        model.support_vectors = FdMatrix::zeros(model.support_indices.len(), d);
        for (row, &i) in model.support_indices.iter().enumerate() {
            for (j, &v) in points[i].iter().enumerate() {
                model.support_vectors[(row, j)] = v;
            }
        }
        for (machine, multipliers) in model.machines.iter_mut().zip(of_curves) {
            let mut all = vec![0.0; n];
            for (i, b) in multipliers {
                all[i] = b;
            }
            machine.coefficients = model.support_indices.iter().map(|&i| all[i]).collect();
        }
        Ok(model)
    }

    /// Centred and scaled features.
    fn scaled(&self, features: &[f64]) -> Vec<f64> {
        let center_and_scale = self.feature_center.iter().zip(&self.feature_scale);
        let scaled =
            features.iter().zip(center_and_scale).map(
                |(v, (c, s))| {
                    if *s > 0.0 {
                        (v - c) / s
                    } else {
                        0.0
                    }
                },
            );
        scaled.collect()
    }

    /// Decision values of all machines for one curve, given its FPC scores followed by its covariates.
    ///
    /// All are NaN if `features` has another length than the features of the fit or a value that is not finite.
    ///
    /// # Examples
    ///
    /// ```
    /// use fdars_core::classification::{fclassif_svm_fit, ClassifMethod, SvmConfig, SvmKernel, SvmScaling};
    /// use fdars_core::explain_generic::FpcPredictor;
    /// use fdars_core::matrix::FdMatrix;
    ///
    /// // Constant curves. The margin lies between the levels 1 and 3, so the decision value is 2 - level.
    /// let data = FdMatrix::from_column_major([0.0, 1.0, 3.0, 5.0].repeat(3), 4, 3).unwrap();
    /// let mut config = SvmConfig::default();
    /// config.kernel = SvmKernel::Linear;
    /// config.scaling = SvmScaling::None;
    /// let fit = fclassif_svm_fit(&data, &[0, 0, 1, 1], None, 1, &config).unwrap();
    ///
    /// let new = FdMatrix::from_column_major([1.5, 7.0].repeat(3), 2, 3).unwrap();
    /// let scores = fit.try_project(&new).unwrap();
    /// let ClassifMethod::Svm(model) = &fit.method else { unreachable!() };
    /// assert_eq!(model.support_indices, [1, 2]);
    /// assert!((model.decision_values(&scores.row(0))[0] - 0.5).abs() < 1e-5);
    /// assert!((model.decision_values(&scores.row(1))[0] + 5.0).abs() < 1e-5);
    /// ```
    #[must_use]
    pub fn decision_values(&self, features: &[f64]) -> Vec<f64> {
        if features.len() != self.n_features() || features.iter().any(|v| !v.is_finite()) {
            return vec![f64::NAN; self.machines.len()];
        }
        let point = self.scaled(features);
        let kernel_values: Vec<f64> = (0..self.support_vectors.nrows())
            .map(|i| kernel_value(self.kernel, &self.support_vectors.row(i), &point))
            .collect();
        let value = |m: &SvmMachine| {
            let terms = m.coefficients.iter().zip(&kernel_values);
            terms.map(|(b, k)| b * k).sum::<f64>() + m.intercept
        };
        self.machines.iter().map(value).collect()
    }

    /// Share of the machines that vote for each class.
    pub(super) fn vote_shares(&self, features: &[f64]) -> Vec<f64> {
        let mut votes = vec![0.0; self.n_classes];
        for (value, machine) in self.decision_values(features).iter().zip(&self.machines) {
            let (a, b) = machine.classes;
            votes[if *value > 0.0 { a } else { b }] += 1.0 / self.machines.len() as f64;
        }
        votes
    }

    /// Class with the most votes, the first one of several.
    pub(super) fn classify(&self, features: &[f64]) -> usize {
        // The shares are sums of the same number, so equal counts have equal shares.
        first_largest(&self.vote_shares(features))
    }

    pub(super) fn classify_rows(&self, features: &FdMatrix) -> Vec<usize> {
        iter_maybe_parallel!(0..features.nrows())
            .map(|i| self.classify(&features.row(i)))
            .collect()
    }

    pub(super) fn n_features(&self) -> usize {
        self.feature_center.len()
    }
}

/// Train the machine for two classes. Returns it without its coefficients, and the curves with their multipliers.
fn separate(
    points: &[Vec<f64>],
    labels: &[usize],
    classes: (usize, usize),
    model: &SvmModel,
    config: &SvmConfig,
) -> Result<(SvmMachine, Vec<(usize, f64)>), FdarError> {
    let members: Vec<usize> = (0..labels.len())
        .filter(|&i| labels[i] == classes.0 || labels[i] == classes.1)
        .collect();
    let of_members: Vec<Vec<f64>> = members.iter().map(|&i| points[i].clone()).collect();
    let sign = |&i: &usize| if labels[i] == classes.0 { 1.0 } else { -1.0 };
    let signs: Vec<f64> = members.iter().map(sign).collect();
    let solution = solve(
        &of_members,
        &signs,
        model.kernel,
        config.cost,
        config.tolerance,
        config.max_iterations,
    )?;
    let multipliers = members.into_iter().zip(solution.coefficients);
    let machine = SvmMachine {
        classes,
        coefficients: Vec::new(),
        intercept: solution.intercept,
        objective: solution.objective,
        violation: solution.violation,
        iterations: solution.iterations,
    };
    Ok((machine, multipliers.filter(|&(_, b)| b != 0.0).collect()))
}

/// Support vector machine on FPC scores and scalar covariates.
///
/// For two classes it minimizes `|w|² / 2 + C Σ max(0, 1 - y_i f(x_i))` for the decision function
/// `f(x) = <w, φ(x)> + b` of the features (scores and covariates), with a linear or radial kernel (C-classification).
/// With more classes, there is a machine for every pair, and a curve goes to the class with the most votes, as in
/// libsvm and e1071. Among classes with equally many votes the one with the smallest label is taken, whatever the order
/// of the curves. (libsvm takes the class that comes first in the data.)
///
/// The dual problem is solved by sequential minimal optimization with second-order selection (Fan, Chen & Lin 2005),
/// the method of libsvm. From time to time all multipliers between the bounds are moved together, without which very
/// many iterations are needed for a large cost. The solution fulfils the optimality conditions up to
/// `config.tolerance`, or up to rounding errors if these are larger (1e-14 times the largest sum `Σ |a_i K(x_i, x)|`,
/// relevant for very large costs).
///
/// # Scaling
///
/// By default every feature is divided by its standard deviation in the training curves, as in e1071. See
/// [`SvmScaling`] for the alternative. Scores that are only rounding errors are ignored.
///
/// # No probabilities
///
/// A support vector machine has no class probabilities, so [`ClassifResult::probabilities`] is `None`. For the
/// distance from the boundary see [`SvmModel::decision_values`].
///
/// The curves are assumed to be observed on a uniform grid on `[0, 1]`; use [`fclassif_svm_with_argvals`] for any other
/// grid. A non-uniform grid changes the components.
///
/// # Arguments
/// * `data` — Functional data (n × m)
/// * `y` — Class labels. The classes of the result are numbered 0, 1, … in the order of the labels
/// * `scalar_covariates` — Optional scalar covariates (n × p)
/// * `ncomp` — Number of FPC components
/// * `config` — Kernel, cost, scaling and tolerance
///
/// # Errors
///
/// Returns [`FdarError::InvalidDimension`] if `data` has zero rows, `y.len() != n`, or
/// `scalar_covariates` does not have one row per curve.
/// Returns [`FdarError::InvalidParameter`] if `data` or `scalar_covariates` has NaN or infinite values.
/// Returns [`FdarError::InvalidParameter`] if `ncomp` is zero, or if a number in `config` is not positive.
/// Returns [`FdarError::InvalidParameter`] if `y` contains fewer than 2 distinct classes.
/// Returns [`FdarError::ComputationFailed`] if the SVD decomposition in FPCA fails, or if the tolerance is not reached
/// within `config.max_iterations`.
///
/// # Examples
///
/// ```
/// use fdars_core::classification::{fclassif_svm, SvmConfig};
/// use fdars_core::matrix::FdMatrix;
///
/// // Constant curves. Class 1 lies between the curves of class 0, which only a nonlinear kernel can separate.
/// let levels = [-5.0, -4.0, -0.5, 0.5, 4.0, 5.0];
/// let data = FdMatrix::from_column_major(levels.repeat(3), 6, 3).unwrap();
/// let y = [0, 0, 1, 1, 0, 0];
/// let mut config = SvmConfig::default();
/// config.cost = 10.0;
/// assert_eq!(fclassif_svm(&data, &y, None, 1, &config).unwrap().predicted, y);
/// ```
#[must_use = "expensive computation whose result should not be discarded"]
pub fn fclassif_svm(
    data: &FdMatrix,
    y: &[usize],
    scalar_covariates: Option<&FdMatrix>,
    ncomp: usize,
    config: &SvmConfig,
) -> Result<ClassifResult, FdarError> {
    fclassif_svm_fit(data, y, scalar_covariates, ncomp, config).map(|fit| fit.result)
}

/// [`fclassif_svm`] for curves observed on the grid `argvals`.
///
/// `argvals` are the m evaluation points; the other arguments are those of [`fclassif_svm`],
/// which this function reproduces bit for bit on the uniform grid on `[0, 1]`.
///
/// # Errors
///
/// In addition to the errors of [`fclassif_svm`], returns [`FdarError::InvalidDimension`] if
/// `argvals.len() != m` and [`FdarError::InvalidParameter`] if `argvals` is not finite and
/// strictly increasing.
///
/// # Examples
///
/// ```
/// use fdars_core::classification::{fclassif_svm_with_argvals, SvmConfig};
/// use fdars_core::matrix::FdMatrix;
///
/// // Constant curves with three classes and labels with gaps.
/// let data = FdMatrix::from_column_major([0.0, 1.0, 5.0, 6.0, 10.0, 11.0].repeat(3), 6, 3).unwrap();
/// let y = [2, 2, 5, 5, 9, 9];
/// let r = fclassif_svm_with_argvals(&data, &y, &[0.0, 1.0, 5.0], None, 1, &SvmConfig::default()).unwrap();
/// assert_eq!(r.predicted, [0, 0, 1, 1, 2, 2]);
/// ```
#[must_use = "expensive computation whose result should not be discarded"]
pub fn fclassif_svm_with_argvals(
    data: &FdMatrix,
    y: &[usize],
    argvals: &[f64],
    scalar_covariates: Option<&FdMatrix>,
    ncomp: usize,
    config: &SvmConfig,
) -> Result<ClassifResult, FdarError> {
    fclassif_svm_fit_with_argvals(data, y, argvals, scalar_covariates, ncomp, config)
        .map(|fit| fit.result)
}

/// [`fclassif_svm`], retaining the FPCA and the machines for new curves and explanations.
///
/// [`predict_from_scores`](crate::explain_generic::FpcPredictor::predict_from_scores) gives the class. For two classes
/// this is the share of the votes for class 1, as for k-NN. There is only one vote, so the number is 0 or 1 and not a
/// probability, and explanations such as partial dependence show where the class changes.
///
/// The curves are assumed to be observed on a uniform grid on `[0, 1]`; use [`fclassif_svm_fit_with_argvals`] for any
/// other grid. A non-uniform grid changes the components.
///
/// # Errors
///
/// Those of [`fclassif_svm`].
///
/// # Examples
///
/// ```
/// use fdars_core::classification::{fclassif_svm_fit, SvmConfig, SvmKernel};
/// use fdars_core::explain_generic::FpcPredictor;
/// use fdars_core::matrix::FdMatrix;
///
/// // Constant curves. The boundary is in the middle of the levels 1 and 3.
/// let data = FdMatrix::from_column_major([0.0, 1.0, 3.0, 5.0].repeat(3), 4, 3).unwrap();
/// let mut config = SvmConfig::default();
/// config.kernel = SvmKernel::Linear;
/// config.cost = 100.0;
/// let fit = fclassif_svm_fit(&data, &[0, 0, 1, 1], None, 1, &config).unwrap();
///
/// let new = FdMatrix::from_column_major([1.9, 2.1].repeat(3), 2, 3).unwrap();
/// let scores = fit.try_project(&new).unwrap();
/// assert_eq!(fit.predict_from_scores(&scores.row(0), None), 0.0);
/// assert_eq!(fit.predict_from_scores(&scores.row(1), None), 1.0);
/// ```
#[must_use = "expensive computation whose result should not be discarded"]
pub fn fclassif_svm_fit(
    data: &FdMatrix,
    y: &[usize],
    scalar_covariates: Option<&FdMatrix>,
    ncomp: usize,
    config: &SvmConfig,
) -> Result<ClassifFit, FdarError> {
    let argvals = unit_grid(data.ncols());
    fclassif_svm_fit_with_argvals(data, y, &argvals, scalar_covariates, ncomp, config)
}

/// [`fclassif_svm_fit`] for curves observed on the grid `argvals`.
///
/// `argvals` are the m evaluation points; the other arguments are those of [`fclassif_svm_fit`],
/// which this function reproduces bit for bit on the uniform grid on `[0, 1]`.
///
/// # Errors
///
/// In addition to the errors of [`fclassif_svm_fit`], returns [`FdarError::InvalidDimension`] if
/// `argvals.len() != m` and [`FdarError::InvalidParameter`] if `argvals` is not finite and
/// strictly increasing.
///
/// # Examples
///
/// ```
/// use fdars_core::classification::{fclassif_svm_fit_with_argvals, SvmConfig};
/// use fdars_core::explain_generic::FpcPredictor;
/// use fdars_core::matrix::FdMatrix;
///
/// // Constant curves, and new ones observed at other points.
/// let data = FdMatrix::from_column_major([0.0, 1.0, 3.0, 4.0].repeat(3), 4, 3).unwrap();
/// let t = [0.0, 1.0, 5.0];
/// let fit = fclassif_svm_fit_with_argvals(&data, &[0, 0, 1, 1], &t, None, 1, &SvmConfig::default()).unwrap();
/// let new = FdMatrix::from_column_major([0.5, 3.5].repeat(4), 2, 4).unwrap();
/// let scores = fit.project_with_argvals(&new, &[0.0, 2.0, 3.0, 5.0]).unwrap();
/// assert_eq!(fit.predict_from_scores(&scores.row(0), None), 0.0);
/// assert_eq!(fit.predict_from_scores(&scores.row(1), None), 1.0);
/// ```
#[must_use = "expensive computation whose result should not be discarded"]
pub fn fclassif_svm_fit_with_argvals(
    data: &FdMatrix,
    y: &[usize],
    argvals: &[f64],
    scalar_covariates: Option<&FdMatrix>,
    ncomp: usize,
    config: &SvmConfig,
) -> Result<ClassifFit, FdarError> {
    config.validate()?;
    let (training, fpca) = TrainingFeatures::new(data, y, argvals, scalar_covariates, ncomp)?;
    let model = SvmModel::train(&training, config)?;
    let predicted = model.classify_rows(&training.features);
    let method = ClassifMethod::Svm(model);
    Ok(training.into_fit(fpca, argvals, method, predicted, None))
}
