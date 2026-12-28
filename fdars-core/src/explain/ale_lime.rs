//! ALE (Accumulated Local Effects) and LIME (Local Surrogate).

use crate::error::FdarError;
use crate::matrix::FdMatrix;
use crate::scalar_on_function::{FregreLmResult, FunctionalLogisticResult};

// ===========================================================================
// ALE (Accumulated Local Effects)
// ===========================================================================

/// Result of Accumulated Local Effects analysis.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct AleResult {
    /// Bin midpoints (length n_bins_actual).
    pub bin_midpoints: Vec<f64>,
    /// ALE values at `bin_midpoints`, centered to mean zero over the observations (length n_bins_actual). Value `b` is
    /// the mean of the effects accumulated up to the two edges of bin `b`. The effects at the edges are those of the R
    /// package ALEPlot, which interpolates linearly between them, for the same bins.
    pub ale_values: Vec<f64>,
    /// Bin edges (length n_bins_actual + 1).
    pub bin_edges: Vec<f64>,
    /// Number of observations in each bin (length n_bins_actual).
    pub bin_counts: Vec<usize>,
    /// Which FPC component was analyzed.
    pub component: usize,
}

/// ALE plot for an FPC component in a linear functional regression model.
///
/// ALE measures the average local effect of varying one FPC score on predictions,
/// avoiding the extrapolation issues of PDP.
///
/// # Errors
///
/// See [`crate::explain_generic::generic_ale`] for error conditions.
///
/// # Examples
///
/// ```
/// use fdars_core::explain::fpc_ale;
/// use fdars_core::scalar_on_function::fregre_lm;
/// use fdars_core::FdMatrix;
/// use std::f64::consts::TAU;
///
/// // Curves a sin(2 pi t) + b cos(2 pi t) and responses 2a - b, plus an alternating error of 0.05.
/// let n = 30;
/// let a: Vec<f64> = (0..n).map(|i| (1.3 * i as f64).sin()).collect();
/// let b: Vec<f64> = (0..n).map(|i| 0.5 * (2.1 * i as f64).cos()).collect();
/// let mut data = FdMatrix::zeros(n, 41);
/// for i in 0..n {
///     for j in 0..41 {
///         let (sin, cos) = (TAU * j as f64 / 40.0).sin_cos();
///         data[(i, j)] = a[i] * sin + b[i] * cos;
///     }
/// }
/// let y: Vec<f64> = (0..n).map(|i| 2.0 * a[i] - b[i] + 0.05 * (-1.0_f64).powi(i as i32)).collect();
/// let fit = fregre_lm(&data, &y, None, 2).unwrap();
/// let r = fpc_ale(&fit, &data, None, 0, 5).unwrap();
/// // The effect of a score in a linear model is a line, whose slope is the coefficient. The values
/// // belong to the midpoints of the bins.
/// let slope = (r.ale_values[4] - r.ale_values[0]) / (r.bin_midpoints[4] - r.bin_midpoints[0]);
/// assert!((slope - fit.coefficients[1]).abs() < 1e-9);
/// ```
#[must_use = "expensive computation whose result should not be discarded"]
pub fn fpc_ale(
    fit: &FregreLmResult,
    data: &FdMatrix,
    scalar_covariates: Option<&FdMatrix>,
    component: usize,
    n_bins: usize,
) -> Result<AleResult, FdarError> {
    crate::explain_generic::generic_ale(fit, data, scalar_covariates, component, n_bins)
}

/// ALE plot for an FPC component in a functional logistic regression model.
///
/// # Errors
///
/// See [`crate::explain_generic::generic_ale`] for error conditions.
#[must_use = "expensive computation whose result should not be discarded"]
pub fn fpc_ale_logistic(
    fit: &FunctionalLogisticResult,
    data: &FdMatrix,
    scalar_covariates: Option<&FdMatrix>,
    component: usize,
    n_bins: usize,
) -> Result<AleResult, FdarError> {
    crate::explain_generic::generic_ale(fit, data, scalar_covariates, component, n_bins)
}

// ===========================================================================
// LIME (Local Surrogate)
// ===========================================================================

/// Result of a LIME local surrogate explanation.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct LimeResult {
    /// Index of the observation being explained.
    pub observation: usize,
    /// Local FPC-level attributions, length ncomp.
    pub attributions: Vec<f64>,
    /// Local intercept.
    pub local_intercept: f64,
    /// Local R^2 (weighted).
    pub local_r_squared: f64,
    /// Kernel width used.
    pub kernel_width: f64,
}

/// LIME explanation for a linear functional regression model.
///
/// # Errors
///
/// See [`crate::explain_generic::generic_lime`] for error conditions.
///
/// # Examples
///
/// ```
/// use fdars_core::explain::lime_explanation;
/// use fdars_core::scalar_on_function::fregre_lm;
/// use fdars_core::FdMatrix;
/// use std::f64::consts::TAU;
///
/// // Curves a sin(2 pi t) + b cos(2 pi t) and responses 2a - b, plus an alternating error of 0.05.
/// let n = 30;
/// let a: Vec<f64> = (0..n).map(|i| (1.3 * i as f64).sin()).collect();
/// let b: Vec<f64> = (0..n).map(|i| 0.5 * (2.1 * i as f64).cos()).collect();
/// let mut data = FdMatrix::zeros(n, 41);
/// for i in 0..n {
///     for j in 0..41 {
///         let (sin, cos) = (TAU * j as f64 / 40.0).sin_cos();
///         data[(i, j)] = a[i] * sin + b[i] * cos;
///     }
/// }
/// let y: Vec<f64> = (0..n).map(|i| 2.0 * a[i] - b[i] + 0.05 * (-1.0_f64).powi(i as i32)).collect();
/// let fit = fregre_lm(&data, &y, None, 2).unwrap();
/// let r = lime_explanation(&fit, &data, None, 0, 500, 1.0, 42).unwrap();
/// // The local model of a linear model is the model itself.
/// assert!((r.attributions[0] - fit.coefficients[1]).abs() < 1e-6);
/// assert!((r.attributions[1] - fit.coefficients[2]).abs() < 1e-6);
/// assert!(r.local_r_squared > 0.999);
/// ```
#[must_use = "expensive computation whose result should not be discarded"]
pub fn lime_explanation(
    fit: &FregreLmResult,
    data: &FdMatrix,
    scalar_covariates: Option<&FdMatrix>,
    observation: usize,
    n_samples: usize,
    kernel_width: f64,
    seed: u64,
) -> Result<LimeResult, FdarError> {
    crate::explain_generic::generic_lime(
        fit,
        data,
        scalar_covariates,
        observation,
        n_samples,
        kernel_width,
        seed,
    )
}

/// LIME explanation for a functional logistic regression model.
///
/// # Errors
///
/// See [`crate::explain_generic::generic_lime`] for error conditions.
#[must_use = "expensive computation whose result should not be discarded"]
pub fn lime_explanation_logistic(
    fit: &FunctionalLogisticResult,
    data: &FdMatrix,
    scalar_covariates: Option<&FdMatrix>,
    observation: usize,
    n_samples: usize,
    kernel_width: f64,
    seed: u64,
) -> Result<LimeResult, FdarError> {
    crate::explain_generic::generic_lime(
        fit,
        data,
        scalar_covariates,
        observation,
        n_samples,
        kernel_width,
        seed,
    )
}
