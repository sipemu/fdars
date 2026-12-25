//! Elastic principal component regression.

use crate::alignment::{try_karcher_mean, KarcherMeanResult};
use crate::elastic_fpca::{
    horiz_fpca, joint_fpca, vert_fpca, HorizFpcaResult, JointFpcaResult, VertFpcaResult,
};
use crate::grid::validate_argvals;
use crate::linalg::{check_finite, check_finite_input, svd_checked};
use crate::matrix::FdMatrix;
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
/// * `lambda` — Alignment penalty (passed to karcher_mean)
/// * `max_iter` — Maximum iterations for karcher_mean
/// * `tol` — Convergence tolerance for karcher_mean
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
    let km = try_karcher_mean(data, argvals, max_iter, tol, lambda)?;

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

// ─── Internal helpers ───────────────────────────────────────────────────────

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
    let r_squared = if ss_tot > 0.0 {
        1.0 - sse / ss_tot
    } else {
        0.0
    };

    Some((coefs, alpha, fitted_values, sse, r_squared))
}
