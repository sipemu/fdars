//! Elastic regression models (alignment-integrated regression).
//!
//! These models from fdasrvf align curves during the regression fitting process,
//! jointly optimizing alignment and regression coefficients.
//!
//! Key capabilities:
//! - [`elastic_regression`] — Scalar-on-function regression with elastic alignment
//! - [`elastic_logistic`] — Binary classification with elastic alignment
//! - [`elastic_pcr`] — Principal component regression after elastic alignment
//! - [`scalar_on_shape()`] — Scalar-on-shape regression with optional single-index link
//!
//! # Prediction for new curves
//!
//! The fits of [`elastic_regression`], [`elastic_logistic`] and [`elastic_multinomial`] choose the warp
//! of a training curve with the help of its response, which a new curve does not have. As in
//! `elastic.prediction` of fdasrvf, a new curve gets the warp of the training curve with the closest
//! SRSF (the first one if several are equally close). The predictions for the training curves are
//! therefore the fitted values, unless identical curves have different responses. The fit comes close
//! to the responses whatever they are, so its residuals say little about the error for new curves; use
//! held-out curves or the [`conformal`](crate::conformal) functions for that.
//!
//! [`elastic_pcr`] aligns the curves without their responses, so [`predict_elastic_pcr`] aligns a new
//! curve exactly as the fit aligned the training curves.

pub mod logistic;
pub mod pcr;
pub mod regression;
pub mod scalar_on_shape;

#[cfg(test)]
mod tests;

// Re-export all public items
pub use logistic::{
    elastic_logistic, elastic_logistic_with_config, elastic_multinomial, predict_elastic_logistic,
    predict_elastic_multinomial, try_predict_elastic_logistic, try_predict_elastic_multinomial,
    ElasticLogisticResult, ElasticMultinomialResult,
};
pub use pcr::{
    elastic_pcr, elastic_pcr_with_config, predict_elastic_pcr, try_predict_elastic_pcr,
    ElasticPcrResult,
};
pub use regression::{
    elastic_regression, elastic_regression_with_config, predict_elastic_regression,
    try_predict_elastic_regression, ElasticRegressionResult,
};
pub use scalar_on_shape::{predict_scalar_on_shape, scalar_on_shape, ScalarOnShapeResult};

use crate::alignment::{reparameterize_curve_unchecked, srsf_transform};
use crate::error::FdarError;
use crate::grid::{uneven_cell_widths, validate_argvals, weighted_point_sum};
use crate::iter_maybe_parallel;
use crate::matrix::FdMatrix;
use crate::new_data::{check_curve_length, check_grid_length};
#[cfg(feature = "parallel")]
use rayon::iter::ParallelIterator;

// ─── Config Structs ─────────────────────────────────────────────────────────

/// Configuration for [`elastic_regression`] and [`elastic_logistic`].
///
/// Construct via `ElasticConfig::default()`, then assign the fields you need (e.g. `let mut c = ElasticConfig::default(); c.field = …;`). This struct is `#[non_exhaustive]`, so external crates cannot build it with a struct literal — not even functional-update `..Default::default()` form.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct ElasticConfig {
    /// Number of basis functions for the beta coefficient (for elastic_regression).
    pub ncomp_beta: usize,
    /// Penalty weight: on the roughness of β in [`elastic_regression`], on its size in [`elastic_logistic`].
    pub lambda: f64,
    /// Maximum iterations for iterative alignment.
    pub max_iter: usize,
    /// Convergence tolerance.
    pub tol: f64,
}

impl Default for ElasticConfig {
    fn default() -> Self {
        Self {
            ncomp_beta: 10,
            lambda: 0.0,
            max_iter: 20,
            tol: 1e-4,
        }
    }
}

/// Configuration for [`elastic_pcr`].
///
/// Construct via `ElasticPcrConfig::default()`, then assign the fields you need (e.g. `let mut c = ElasticPcrConfig::default(); c.field = …;`). This struct is `#[non_exhaustive]`, so external crates cannot build it with a struct literal — not even functional-update `..Default::default()` form.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct ElasticPcrConfig {
    /// Number of principal components to retain.
    pub ncomp: usize,
    /// PCA method (vertical, horizontal, or joint).
    pub pca_method: PcaMethod,
    /// Alignment penalty. Its effect grows with the number of points, see [`elastic_pcr`].
    pub lambda: f64,
    /// Maximum iterations for Karcher mean.
    pub max_iter: usize,
    /// Convergence tolerance for Karcher mean.
    pub tol: f64,
}

impl Default for ElasticPcrConfig {
    fn default() -> Self {
        Self {
            ncomp: 3,
            pca_method: PcaMethod::Vertical,
            lambda: 0.0,
            max_iter: 20,
            tol: 1e-4,
        }
    }
}

/// Configuration for [`scalar_on_shape()`].
///
/// Construct via `ScalarOnShapeConfig::default()`, then assign the fields you need (e.g. `let mut c = ScalarOnShapeConfig::default(); c.field = …;`). This struct is `#[non_exhaustive]`, so external crates cannot build it with a struct literal — not even functional-update `..Default::default()` form.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct ScalarOnShapeConfig {
    /// Number of Fourier basis functions for the beta representation.
    pub nbasis: usize,
    /// Roughness penalty weight for beta.
    pub lambda: f64,
    /// Penalty derivative order.
    pub lfd_order: usize,
    /// Index function method.
    pub index_method: IndexMethod,
    /// Polynomial degree for g (intercept link function).
    pub g_degree: usize,
    /// Maximum outer iterations (alternating beta, h, g).
    pub max_iter_outer: usize,
    /// Maximum inner iterations (beta estimation with alignment).
    pub max_iter_inner: usize,
    /// Convergence tolerance.
    pub tol: f64,
    /// DP alignment penalty.
    pub dp_lambda: f64,
}

impl Default for ScalarOnShapeConfig {
    fn default() -> Self {
        Self {
            nbasis: 11,
            lambda: 1e-3,
            lfd_order: 2,
            index_method: IndexMethod::Identity,
            g_degree: 2,
            max_iter_outer: 10,
            max_iter_inner: 15,
            tol: 1e-4,
            dp_lambda: 0.0,
        }
    }
}

// ─── Types ──────────────────────────────────────────────────────────────────

/// PCA method for elastic PCR.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum PcaMethod {
    Vertical,
    Horizontal,
    Joint,
}

/// Index function method for scalar-on-shape regression.
///
/// Controls the link between the shape score and the response variable.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum IndexMethod {
    /// Identity: h(z) = z (standard ScoSh).
    ///
    /// The index function `beta` has norm 1 and this link has no slope, so the shape effect has the size
    /// of the SRSFs, whatever the units of the response are. The fit is therefore only useful if the
    /// response has that size, and it changes with the units of the response. `Polynomial(1)` fits the
    /// slope (and an intercept) and does not depend on the units.
    Identity,
    /// Polynomial single-index: h(z) = sum of a_k z^k (SI-ScoSh).
    Polynomial(usize),
    /// Nadaraya-Watson kernel estimate with the given bandwidth.
    NadarayaWatson(f64),
}

// ─── Shared Helpers ────────────────────────────────────────────────────────

/// Apply warping functions to SRSFs, producing aligned SRSFs with sqrt(γ') factor.
pub(super) fn apply_warps_to_srsfs(
    q_all: &FdMatrix,
    gammas: &FdMatrix,
    argvals: &[f64],
) -> FdMatrix {
    let (n, m) = q_all.shape();
    let mut q_aligned = FdMatrix::zeros(n, m);
    for i in 0..n {
        let qi: Vec<f64> = (0..m).map(|j| q_all[(i, j)]).collect();
        let gam: Vec<f64> = (0..m).map(|j| gammas[(i, j)]).collect();
        let q_warped = reparameterize_curve_unchecked(&qi, argvals, &gam);
        let gam_deriv = crate::warp_grid::gradient_on_grid(&gam, argvals);
        for j in 0..m {
            q_aligned[(i, j)] = q_warped[j] * gam_deriv[j].max(0.0).sqrt();
        }
    }
    q_aligned
}

/// SRSFs of new curves, aligned with the warp of the training curve whose SRSF is closest.
///
/// This is the rule of `elastic.prediction` in fdasrvf 2.6.0. A curve without a finite distance to
/// any training curve (it has NaN or infinite values) gets NaN.
pub(super) fn align_new_curves(
    training_srsfs: Option<&FdMatrix>,
    gammas: &FdMatrix,
    new_data: &FdMatrix,
    argvals: &[f64],
) -> Result<FdMatrix, FdarError> {
    let m = gammas.ncols();
    check_grid_length(new_data, m, "new_data")?;
    check_curve_length(argvals.len(), m, "argvals")?;
    validate_argvals(argvals, m)?;
    let q_train = training_srsfs
        .filter(|q| q.shape() == gammas.shape())
        .ok_or_else(|| FdarError::InvalidParameter {
            parameter: "fit",
            message: "training_srsfs is missing or does not match gammas, so new curves cannot be \
                      aligned; refit the model (results saved before this field existed lack it)"
                .to_string(),
        })?;

    let q_new = srsf_transform(new_data, argvals);
    let widths = uneven_cell_widths(argvals);
    let nearest: Vec<Option<usize>> = iter_maybe_parallel!(0..q_new.nrows())
        .map(|i| nearest_row(q_train, &q_new.row(i), widths.as_deref()))
        .collect();

    let mut warps = FdMatrix::zeros(q_new.nrows(), m);
    for j in 0..m {
        for (i, k) in nearest.iter().enumerate() {
            warps[(i, j)] = k.map_or(f64::NAN, |k| gammas[(k, j)]);
        }
    }
    let mut q_aligned = apply_warps_to_srsfs(&q_new, &warps, argvals);
    for (i, _) in nearest.iter().enumerate().filter(|(_, k)| k.is_none()) {
        for j in 0..m {
            q_aligned[(i, j)] = f64::NAN;
        }
    }
    Ok(q_aligned)
}

/// First row of `rows` with the smallest L2 distance to `q`, or `None` if no distance is finite.
fn nearest_row(rows: &FdMatrix, q: &[f64], widths: Option<&[f64]>) -> Option<usize> {
    let mut best = None;
    let mut smallest = f64::INFINITY;
    for k in 0..rows.nrows() {
        let d = weighted_point_sum(q.len(), widths, |j| (rows[(k, j)] - q[j]).powi(2));
        if d < smallest {
            smallest = d;
            best = Some(k);
        }
    }
    best
}

/// Initialize warping functions to identity (γ_i(t) = t).
pub(super) fn init_identity_warps(n: usize, argvals: &[f64]) -> FdMatrix {
    let m = argvals.len();
    let mut gammas = FdMatrix::zeros(n, m);
    for i in 0..n {
        for j in 0..m {
            gammas[(i, j)] = argvals[j];
        }
    }
    gammas
}

/// Compute fitted values: ŷ_i = α + ∫ q_aligned_i · β · w dt.
pub(super) fn srsf_fitted_values(
    q_aligned: &FdMatrix,
    beta: &[f64],
    weights: &[f64],
    alpha: f64,
) -> Vec<f64> {
    let (n, m) = q_aligned.shape();
    let mut fitted = vec![0.0; n];
    for i in 0..n {
        fitted[i] = alpha;
        for j in 0..m {
            fitted[i] += q_aligned[(i, j)] * beta[j] * weights[j];
        }
    }
    fitted
}

/// Check relative convergence of β.
pub(super) fn beta_converged(beta_new: &[f64], beta_old: &[f64], tol: f64) -> bool {
    let diff: f64 = beta_new
        .iter()
        .zip(beta_old.iter())
        .map(|(&a, &b)| (a - b).powi(2))
        .sum::<f64>()
        .sqrt();
    let norm: f64 = beta_old
        .iter()
        .map(|&b| b * b)
        .sum::<f64>()
        .sqrt()
        .max(1e-10);
    diff / norm < tol
}
