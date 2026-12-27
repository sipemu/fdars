//! Elastic principal component regression.

use crate::alignment::{
    try_karcher_mean_with_template, KarcherMeanResult, KarcherTemplate, WarpOptimConfig,
};
use crate::elastic_fpca::{
    horiz_fpca, joint_fpca, joint_training_means, vert_fpca, HorizFpcaResult, JointFpcaResult,
    VertFpcaResult,
};
use crate::elastic_fpca_project::{horizontal_scores, vertical_scores, JointBasis};
use crate::error::FdarError;
use crate::grid::validate_argvals;
use crate::linalg::{check_finite, check_finite_input, svd_checked};
use crate::matrix::FdMatrix;
use crate::new_data::{check_curve_length, check_grid_length};
use nalgebra::{DMatrix, DVector};

use super::{ElasticPcrConfig, PcaMethod};

/// Result of elastic principal component regression.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct ElasticPcrResult {
    /// Intercept.
    pub alpha: f64,
    /// Regression coefficients on PC scores, length ncomp. 0 for a component whose scores are only
    /// rounding errors (the curves or warps vary in fewer directions than `ncomp`).
    pub coefficients: Vec<f64>,
    /// Fitted values, length n.
    pub fitted_values: Vec<f64>,
    /// Residual sum of squares.
    pub sse: f64,
    /// Coefficient of determination.
    pub r_squared: f64,
    /// PCA method used.
    pub pca_method: PcaMethod,
    /// Karcher mean result.
    pub karcher: KarcherMeanResult,
    /// Vertical FPCA result (stored when method is Vertical or Joint).
    pub vert_fpca: Option<VertFpcaResult>,
    /// Horizontal FPCA result (stored when method is Horizontal or Joint).
    pub horiz_fpca: Option<HorizFpcaResult>,
    /// Joint FPCA result (stored when method is Joint).
    pub joint_fpca: Option<JointFpcaResult>,
    /// Evaluation points of the curves, length m.
    pub argvals: Vec<f64>,
    /// Alignment penalty of the fit, which predictions use as well.
    pub lambda: f64,
    /// What the fit aligned the curves to. Predictions align new curves with it.
    pub template: KarcherTemplate,
}

/// Elastic principal component regression.
///
/// Performs Karcher mean alignment, then FPCA (vert/horiz/joint), then OLS
/// on the PC scores.
///
/// # Arguments
/// * `data` — Functional data (n × m)
/// * `y` — Scalar responses (length n)
/// * `argvals` — Evaluation points (length m)
/// * `ncomp` — Number of PCs to use
/// * `pca_method` — Which FPCA variant to use
/// * `lambda` — Alignment penalty (passed to karcher_mean), see below
/// * `max_iter` — Maximum iterations for karcher_mean
/// * `tol` — Convergence tolerance for karcher_mean
///
/// # `lambda` and the number of points
///
/// As in fdasrvf, the alignment divides the SRSFs by the root of the sum of their squares over the
/// points, while the penalty is an integral. The same `lambda` is therefore a stronger penalty on a finer
/// grid, and the results on two grids differ. For the same effect on another grid keep `lambda * (m - 1)`
/// constant: `lambda = 0.1` on 121 points corresponds to 0.067 on 181. This holds for all elastic
/// functions that pass their `lambda` to the alignment, but not for
/// [`elastic_logistic`](super::elastic_logistic()). With `lambda = 0` nothing has to be converted.
///
/// # Errors
///
/// Returns [`crate::FdarError::InvalidDimension`] if `n < 2`, `y.len() != n`,
/// `argvals.len() != m`, or `ncomp < 1`.
/// Returns [`crate::FdarError::InvalidParameter`] if a value is not finite or `argvals` is not strictly
/// increasing.
/// Returns [`crate::FdarError::ComputationFailed`] if the elastic FPCA step or OLS
/// on PC scores fails.
#[must_use = "expensive computation whose result should not be discarded"]
pub fn elastic_pcr(
    data: &FdMatrix,
    y: &[f64],
    argvals: &[f64],
    ncomp: usize,
    pca_method: PcaMethod,
    lambda: f64,
    max_iter: usize,
    tol: f64,
) -> Result<ElasticPcrResult, crate::FdarError> {
    let (n, m) = data.shape();
    if n < 2 || y.len() != n || ncomp < 1 {
        return Err(crate::FdarError::InvalidDimension {
            parameter: "data/y",
            expected: "n >= 2, y.len() == n, ncomp >= 1".to_string(),
            actual: format!("n={}, y.len()={}, ncomp={}", n, y.len(), ncomp),
        });
    }

    // The Karcher alignment can return finite curves for non-finite data.
    check_finite_input(data.as_slice(), "data")?;
    check_finite_input(y, "y")?;
    validate_argvals(argvals, m)?;

    // Karcher mean alignment
    let (km, template) = try_karcher_mean_with_template(data, argvals, max_iter, tol, lambda)?;

    // FPCA
    let mut stored_vert: Option<VertFpcaResult> = None;
    let mut stored_horiz: Option<HorizFpcaResult> = None;
    let mut stored_joint: Option<JointFpcaResult> = None;
    // The warps are points of the unit sphere: `Σ_j ψ_j²` is about m.
    let psi_norm = (argvals.len() as f64).sqrt();

    // `scale` is the size of the vectors behind the scores, for the size of their rounding errors.
    let (scores_mat, scale) = match pca_method {
        PcaMethod::Vertical => {
            let fpca = vert_fpca(&km, argvals, ncomp)?;
            let scores = fpca.scores.clone();
            let scale = fpca.mean_q.iter().map(|v| v * v).sum::<f64>().sqrt();
            stored_vert = Some(fpca);
            (scores, scale)
        }
        PcaMethod::Horizontal => {
            let fpca = horiz_fpca(&km, argvals, ncomp)?;
            let scores = fpca.scores.clone();
            stored_horiz = Some(fpca);
            (scores, psi_norm)
        }
        PcaMethod::Joint => {
            let fpca = joint_fpca(&km, argvals, ncomp, None)?;
            let scores = fpca.scores.clone();
            let scale = fpca.balance_c * psi_norm;
            stored_joint = Some(fpca);
            (scores, scale)
        }
    };

    let actual_ncomp = scores_mat.ncols();
    let (coefs, alpha, fitted_values, sse, r_squared) =
        ols_without_empty_components(&scores_mat, y, n, actual_ncomp, scale).ok_or_else(|| {
            crate::FdarError::ComputationFailed {
                operation: "OLS",
                detail: "OLS on PC scores failed; score matrix may be rank-deficient \
                    — try reducing ncomp"
                    .to_string(),
            }
        })?;

    Ok(ElasticPcrResult {
        alpha,
        coefficients: coefs,
        fitted_values,
        sse,
        r_squared,
        pca_method,
        karcher: km,
        vert_fpca: stored_vert,
        horiz_fpca: stored_horiz,
        joint_fpca: stored_joint,
        argvals: argvals.to_vec(),
        lambda,
        template,
    })
}

/// Elastic PCR using a configuration struct.
///
/// Equivalent to [`elastic_pcr`] but bundles method parameters in [`ElasticPcrConfig`].
#[must_use = "expensive computation whose result should not be discarded"]
pub fn elastic_pcr_with_config(
    data: &FdMatrix,
    y: &[f64],
    argvals: &[f64],
    config: &ElasticPcrConfig,
) -> Result<ElasticPcrResult, crate::FdarError> {
    elastic_pcr(
        data,
        y,
        argvals,
        config.ncomp,
        config.pca_method,
        config.lambda,
        config.max_iter,
        config.tol,
    )
}

/// Predict new responses using a fitted elastic principal component regression.
///
/// Aligns each new curve as the fit aligned the training curves (same target, penalty and centring,
/// see [`KarcherTemplate`]), computes its scores on the components of `fit` and applies the regression
/// coefficients. No response is needed, and the predictions for the training curves are the fitted
/// values up to rounding.
///
/// # Arguments
/// * `fit` — A fitted [`ElasticPcrResult`]
/// * `new_data` — New functional data (n_new × m)
/// * `argvals` — Evaluation points of the fit (length m)
///
/// # Invalid input
///
/// A curve with a NaN or infinite value gets NaN; the other predictions do not change.
/// If `new_data` does not have the training grid length, or `argvals` is not the training grid, every
/// prediction is NaN. Use [`try_predict_elastic_pcr`] to get an error instead.
///
/// # Examples
///
/// ```
/// use fdars_core::elastic_regression::{elastic_pcr, predict_elastic_pcr, PcaMethod};
/// use fdars_core::matrix::FdMatrix;
///
/// // One peak whose height is the response and whose position is random.
/// let t: Vec<f64> = (0..31).map(|j| j as f64 / 30.0).collect();
/// let peaks = |n: usize, first: usize| {
///     let mut x = FdMatrix::zeros(n, 31);
///     let y: Vec<f64> = (0..n).map(|i| 2.0 + (1.7 * (i + first) as f64).cos()).collect();
///     for i in 0..n {
///         let centre = 0.5 + 0.1 * (2.0 * (i + first) as f64).sin();
///         for j in 0..31 {
///             x[(i, j)] = y[i] * (-50.0 * (t[j] - centre).powi(2)).exp();
///         }
///     }
///     (x, y)
/// };
/// let (x, y) = peaks(20, 0);
/// let fit = elastic_pcr(&x, &y, &t, 2, PcaMethod::Vertical, 0.0, 10, 1e-4).unwrap();
///
/// // The training curves get back their fitted values.
/// let p = predict_elastic_pcr(&fit, &x, &t);
/// assert!(p.iter().zip(&fit.fitted_values).all(|(a, b)| (a - b).abs() < 1e-8));
///
/// // New curves; the responses are between 1 and 3.
/// let (x_new, y_new) = peaks(5, 100);
/// let p = fit.predict(&x_new, &t);
/// assert!(p.iter().zip(&y_new).all(|(a, b)| (a - b).abs() < 0.3));
/// ```
#[must_use = "prediction result should not be discarded"]
pub fn predict_elastic_pcr(
    fit: &ElasticPcrResult,
    new_data: &FdMatrix,
    argvals: &[f64],
) -> Vec<f64> {
    try_predict_elastic_pcr(fit, new_data, argvals)
        .unwrap_or_else(|_| vec![f64::NAN; new_data.nrows()])
}

/// Fallible counterpart of [`predict_elastic_pcr`].
///
/// On valid input it returns exactly the same predictions as [`predict_elastic_pcr`] (bit for bit).
/// A curve with a NaN or infinite value gets NaN here as well.
///
/// # Errors
///
/// Returns [`FdarError::InvalidDimension`] if `new_data` or `argvals` does not have the training grid
/// length, [`FdarError::InvalidParameter`] if `argvals` is not finite and strictly increasing or is not
/// the training grid. A `fit` whose public fields were changed is an error if the FPCA of its method
/// is missing, or `template` or `coefficients` have the wrong length.
#[must_use = "prediction result should not be discarded"]
pub fn try_predict_elastic_pcr(
    fit: &ElasticPcrResult,
    new_data: &FdMatrix,
    argvals: &[f64],
) -> Result<Vec<f64>, FdarError> {
    check_grid_length(new_data, fit.argvals.len(), "new_data")?;
    check_training_grid(argvals, &fit.argvals)?;
    if new_data.nrows() == 0 {
        return Ok(Vec::new());
    }
    let scores = new_scores(fit, new_data)?;
    check_curve_length(fit.coefficients.len(), scores.ncols(), "coefficients")?;
    Ok((0..scores.nrows())
        .map(|i| {
            let parts = fit.coefficients.iter().enumerate();
            parts.fold(fit.alpha, |s, (k, c)| s + c * scores[(i, k)])
        })
        .collect())
}

impl ElasticPcrResult {
    /// Predict responses for new data. Delegates to [`predict_elastic_pcr`].
    #[must_use = "prediction result should not be discarded"]
    pub fn predict(&self, new_data: &FdMatrix, argvals: &[f64]) -> Vec<f64> {
        predict_elastic_pcr(self, new_data, argvals)
    }

    /// Fallible counterpart of [`predict`](Self::predict). Delegates to [`try_predict_elastic_pcr`].
    ///
    /// # Errors
    ///
    /// As [`try_predict_elastic_pcr`].
    #[must_use = "prediction result should not be discarded"]
    pub fn try_predict(&self, new_data: &FdMatrix, argvals: &[f64]) -> Result<Vec<f64>, FdarError> {
        try_predict_elastic_pcr(self, new_data, argvals)
    }
}

// ─── Internal helpers ───────────────────────────────────────────────────────

/// Require the grid of the fit. SRSFs and warps are in units of the grid, so another one would give
/// wrong scores without any sign of it.
fn check_training_grid(argvals: &[f64], fitted: &[f64]) -> Result<(), FdarError> {
    let m = fitted.len();
    validate_argvals(argvals, m)?;
    let tolerance = 1e-8 * (fitted[m - 1] - fitted[0]).abs();
    let differs = |(a, b): (&f64, &f64)| (a - b).abs() > tolerance;
    match argvals.iter().zip(fitted).position(differs) {
        None => Ok(()),
        Some(j) => Err(FdarError::InvalidParameter {
            parameter: "argvals",
            message: format!(
                "must be the grid of the fit, got {} instead of {} at index {j}",
                argvals[j], fitted[j]
            ),
        }),
    }
}

/// Scores of new curves on the components of `fit` (n_new x ncomp).
fn new_scores(fit: &ElasticPcrResult, new_data: &FdMatrix) -> Result<FdMatrix, FdarError> {
    let argvals = &fit.argvals;
    fit.template.check(argvals.len())?;
    let cfg = WarpOptimConfig::classic_dp(fit.lambda);
    let (gammas, aligned) = fit.template.align(new_data, argvals, &cfg);
    let mut scores = match fit.pca_method {
        PcaMethod::Vertical => {
            let fpca = stored(fit.vert_fpca.as_ref(), "vert_fpca")?;
            vertical_scores(fpca, &aligned, argvals)
        }
        PcaMethod::Horizontal => {
            let fpca = stored(fit.horiz_fpca.as_ref(), "horiz_fpca")?;
            horizontal_scores(fpca, &gammas, argvals)
        }
        PcaMethod::Joint => {
            let fpca = stored(fit.joint_fpca.as_ref(), "joint_fpca")?;
            let (mean_q, mean_psi) = joint_training_means(&fit.karcher, argvals);
            let basis = JointBasis {
                mean_q: &mean_q,
                mean_psi: &mean_psi,
                balance_c: fpca.balance_c,
                vert_component: &fpca.vert_component,
                horiz_component: &fpca.horiz_component,
            };
            basis.scores(&aligned, &gammas, argvals)
        }
    };
    // The slope of a NaN warp counts as 0, which would give finite phase scores.
    for i in (0..scores.nrows()).filter(|&i| gammas[(i, 0)].is_nan()) {
        (0..scores.ncols()).for_each(|k| scores[(i, k)] = f64::NAN);
    }
    Ok(scores)
}

/// The FPCA of the method of the fit.
fn stored<'a, T>(fpca: Option<&'a T>, field: &str) -> Result<&'a T, FdarError> {
    fpca.ok_or_else(|| FdarError::ComputationFailed {
        operation: "elastic PCR prediction",
        detail: format!("the fit has no {field}"),
    })
}

/// Largest root mean square of the scores of a component, relative to the size of the decomposed vectors,
/// that is taken as rounding error.
const EMPTY_COMPONENT: f64 = 1e-10;

/// [`ols_on_scores`] on the components that have variance; the others get the coefficient 0.
///
/// With a large `lambda` the warps have fewer directions than `ncomp`. The scores of the remaining
/// components are rounding errors, for which least squares gives coefficients of 1e15 and more.
fn ols_without_empty_components(
    scores: &FdMatrix,
    y: &[f64],
    n: usize,
    ncomp: usize,
    scale: f64,
) -> Option<(Vec<f64>, f64, Vec<f64>, f64, f64)> {
    let rms = |k: usize| (scores.column(k).iter().map(|s| s * s).sum::<f64>() / n as f64).sqrt();
    let rms: Vec<f64> = (0..ncomp).map(rms).collect();
    let limit = EMPTY_COMPONENT * rms.iter().copied().fold(scale, f64::max);
    // A NaN stays, so that the regression reports it.
    let kept: Vec<usize> = (0..ncomp)
        .filter(|&k| rms[k] > limit || rms[k].is_nan())
        .collect();
    if kept.len() == ncomp {
        return ols_on_scores(scores, y, n, ncomp);
    }
    let mut used = FdMatrix::zeros(n, kept.len());
    for (c, &k) in kept.iter().enumerate() {
        used.column_mut(c).copy_from_slice(scores.column(k));
    }
    let (coefs, alpha, fitted, sse, r_squared) = ols_on_scores(&used, y, n, kept.len())?;
    let mut all = vec![0.0; ncomp];
    kept.iter().zip(&coefs).for_each(|(&k, &c)| all[k] = c);
    Some((all, alpha, fitted, sse, r_squared))
}

/// OLS regression on PC scores: returns (coefs, alpha, fitted, sse, r²).
fn ols_on_scores(
    scores_mat: &FdMatrix,
    y: &[f64],
    n: usize,
    ncomp: usize,
) -> Option<(Vec<f64>, f64, Vec<f64>, f64, f64)> {
    let y_mean: f64 = y.iter().sum::<f64>() / n as f64;
    let mut score_means = vec![0.0; ncomp];
    for k in 0..ncomp {
        for i in 0..n {
            score_means[k] += scores_mat[(i, k)];
        }
        score_means[k] /= n as f64;
    }

    let mut x_cen = DMatrix::zeros(n, ncomp);
    for i in 0..n {
        for k in 0..ncomp {
            x_cen[(i, k)] = scores_mat[(i, k)] - score_means[k];
        }
    }
    let y_cen: Vec<f64> = y.iter().map(|&yi| yi - y_mean).collect();
    let y_vec = DVector::from_vec(y_cen);

    let xtx = x_cen.transpose() * &x_cen;
    let xty = x_cen.transpose() * &y_vec;
    check_finite(xtx.as_slice(), ncomp, "OLS on PC scores").ok()?;
    let coefficients = if let Some(chol) = xtx.clone().cholesky() {
        chol.solve(&xty)
    } else {
        let svd = svd_checked(xtx, true, true, "OLS on PC scores").ok()?;
        svd.solve(&xty, 1e-10).ok()?
    };
    let coefs: Vec<f64> = coefficients.iter().copied().collect();

    let alpha = y_mean
        - coefs
            .iter()
            .zip(score_means.iter())
            .map(|(&c, &sm)| c * sm)
            .sum::<f64>();

    let mut fitted_values = vec![0.0; n];
    for i in 0..n {
        fitted_values[i] = alpha;
        for k in 0..ncomp {
            fitted_values[i] += coefs[k] * scores_mat[(i, k)];
        }
    }

    let sse: f64 = y
        .iter()
        .zip(fitted_values.iter())
        .map(|(&yi, &yh)| (yi - yh).powi(2))
        .sum();
    let ss_tot: f64 = y.iter().map(|&yi| (yi - y_mean).powi(2)).sum();
    let r_squared =
        crate::linalg::r_squared_unless_constant(sse, ss_tot, crate::linalg::sum_of_squares(y));

    Some((coefs, alpha, fitted_values, sse, r_squared))
}
