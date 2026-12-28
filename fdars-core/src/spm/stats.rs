//! Hotelling T-squared and SPE (Squared Prediction Error) statistics.
//!
//! These are the two fundamental monitoring statistics for functional
//! statistical process control: T-squared captures systematic variation
//! in the principal component subspace, while SPE captures residual
//! variation outside it.
//!
//! # Finite-sample distribution
//!
//! For finite calibration samples of size *n*, T² follows
//! `(n·ncomp/(n−ncomp))·F(ncomp, n−ncomp)` exactly under Gaussian scores.
//! The `χ²(ncomp)` limit is the large-sample limit as *n* → ∞.
//!
//! # Numerical stability
//!
//! If the ratio `max(eigenvalue)/min(eigenvalue)` exceeds ~10^6, the T²
//! statistic becomes numerically sensitive. Use [`hotelling_t2_regularized`]
//! in such cases.
//!
//! # Quadrature
//!
//! The Simpson's rule quadrature used for SPE integration has error
//! O(h^4 * max|f''''|) where h is the grid spacing, giving excellent
//! accuracy for smooth functional data. On a grid where a Simpson weight is not positive
//! (neighbouring steps that differ by a factor of 2 or more) the trapezoidal rule is used, with
//! error O(h^2 * max|f''|), so that the SPE is never negative.
//!
//! # References
//!
//! - Hotelling, H. (1947). Multivariate quality control. *Techniques of
//!   Statistical Analysis*, pp. 111–113.
//! - Bersimis, S., Psarakis, S. & Panaretos, J. (2007). Multivariate
//!   statistical process control charts: an overview. *Quality and
//!   Reliability Engineering International*, 23(5), 517–543. §2.1,
//!   pp. 519–522.
//!
//! # Assumptions
//!
//! The statistics in this module assume the FPCA scores are approximately
//! uncorrelated (diagonal covariance). This holds by construction when
//! eigenvalues come from PCA/SVD. For non-PCA score vectors, use the full
//! covariance Mahalanobis distance instead.

use crate::error::FdarError;
use crate::grid::{check_not_decreasing, fpca_weights};
use crate::matrix::FdMatrix;

/// Compute Hotelling T-squared statistic for each observation.
///
/// T-squared_i = sum_{l=1}^{L} scores_{i,l}^2 / eigenvalues_l
///
/// Under in-control conditions with Gaussian scores, T² follows
/// approximately a chi²(ncomp) distribution (Hotelling, 1947, pp. 111–113).
/// For finite calibration samples of size *n*, T² follows
/// `(n·ncomp/(n−ncomp))·F(ncomp, n−ncomp)` exactly under Gaussian scores.
/// The `χ²(ncomp)` limit is the large-sample limit as *n* → ∞.
///
/// Use [`t2_control_limit`](super::control::t2_control_limit) to obtain the
/// corresponding upper control limit.
///
/// # Numerical stability
///
/// If the ratio `max(eigenvalue)/min(eigenvalue)` exceeds ~10^6, the T²
/// statistic becomes numerically sensitive. Use [`hotelling_t2_regularized`]
/// in such cases.
///
/// # Arguments
/// * `scores` - FPC score matrix (n x ncomp)
/// * `eigenvalues` - Eigenvalues (length ncomp): sv_l^2 / (n-1)
///
/// # Example
///
/// ```
/// use fdars_core::matrix::FdMatrix;
/// use fdars_core::spm::stats::hotelling_t2;
/// let scores = FdMatrix::from_column_major(vec![1.0, 2.0, 3.0, 0.5, 1.0, 1.5], 3, 2).unwrap();
/// let eigenvalues = vec![2.0, 1.0];
/// let t2 = hotelling_t2(&scores, &eigenvalues).unwrap();
/// assert_eq!(t2.len(), 3);
/// assert!((t2[0] - 0.75).abs() < 1e-10); // 1²/2 + 0.5²/1
/// ```
///
/// # Errors
///
/// Returns [`FdarError::InvalidDimension`] if scores columns != eigenvalues length.
/// Returns [`FdarError::InvalidParameter`] if any eigenvalue is non-positive.
#[must_use = "statistic result should not be discarded"]
pub fn hotelling_t2(scores: &FdMatrix, eigenvalues: &[f64]) -> Result<Vec<f64>, FdarError> {
    let (n, ncomp) = scores.shape();
    if ncomp != eigenvalues.len() {
        return Err(FdarError::InvalidDimension {
            parameter: "eigenvalues",
            expected: format!("{ncomp} (matching scores columns)"),
            actual: format!("{}", eigenvalues.len()),
        });
    }
    for (l, &ev) in eigenvalues.iter().enumerate() {
        if ev <= 0.0 {
            return Err(FdarError::InvalidParameter {
                parameter: "eigenvalues",
                message: format!("eigenvalue[{l}] = {ev} must be positive"),
            });
        }
    }

    let t2: Vec<f64> = (0..n)
        .map(|i| {
            let mut sum = 0.0;
            for l in 0..ncomp {
                let s = scores[(i, l)];
                sum += s * s / eigenvalues[l];
            }
            sum
        })
        .collect();

    Ok(t2)
}

/// Compute Hotelling T-squared with eigenvalue regularization.
///
/// Like [`hotelling_t2`], but applies a floor to eigenvalues to prevent
/// numerical instability from near-zero values. Useful when some
/// eigenvalues are very small (< 1e-8) which would cause numerical
/// instability in standard T². The epsilon floor prevents division by
/// near-zero eigenvalues.
///
/// # Condition number
///
/// If the ratio `max(eigenvalue)/min(eigenvalue)` exceeds ~10^6, the
/// standard T² statistic becomes numerically sensitive. This function
/// clamps small eigenvalues to `epsilon`, effectively bounding the
/// condition number at `max(eigenvalue)/epsilon`.
///
/// Choosing epsilon: set epsilon approximately 1e-2 times the minimum
/// eigenvalue to regularize without substantially altering the statistic.
/// The default regularization in `spm_monitor` uses this approach. For
/// manual use, epsilon = 1e-6 is a safe general-purpose default that
/// handles eigenvalue ratios up to 1e6.
///
/// # Arguments
/// * `scores` - Score matrix (n x ncomp)
/// * `eigenvalues` - Eigenvalues (length ncomp)
/// * `epsilon` - Minimum eigenvalue floor (values below this are set to epsilon)
///
/// # Errors
///
/// Returns [`FdarError::InvalidDimension`] if shapes are inconsistent.
/// Returns [`FdarError::InvalidParameter`] if epsilon is non-positive.
#[must_use = "statistic result should not be discarded"]
pub fn hotelling_t2_regularized(
    scores: &FdMatrix,
    eigenvalues: &[f64],
    epsilon: f64,
) -> Result<Vec<f64>, FdarError> {
    if epsilon <= 0.0 {
        return Err(FdarError::InvalidParameter {
            parameter: "epsilon",
            message: format!("epsilon must be positive, got {epsilon}"),
        });
    }
    let (n, ncomp) = scores.shape();
    if ncomp != eigenvalues.len() {
        return Err(FdarError::InvalidDimension {
            parameter: "eigenvalues",
            expected: format!("{ncomp}"),
            actual: format!("{}", eigenvalues.len()),
        });
    }

    let mut t2 = vec![0.0; n];
    for i in 0..n {
        for l in 0..ncomp {
            let ev = eigenvalues[l].max(epsilon);
            t2[i] += scores[(i, l)] * scores[(i, l)] / ev;
        }
    }
    Ok(t2)
}

/// Compute SPE (Squared Prediction Error) for univariate functional data.
///
/// SPE_i = integral (x_centered_i(t) - x_reconstructed_i(t))^2 w(t) dt
///
/// Requires `argvals` to be sorted in ascending order with at least 3
/// points for Simpson's rule integration. Non-uniform spacing is handled
/// correctly by the quadrature weights; where one of them is not positive,
/// the trapezoidal rule is used.
///
/// # Quadrature accuracy
///
/// The Simpson's rule quadrature has error O(h^4 * max|f''''|) where h is
/// the grid spacing, giving excellent accuracy for smooth functional data
/// (Bersimis et al., 2007, §2.1, pp. 519–522).
///
/// # Arguments
/// * `centered` - Centered functional data (n x m)
/// * `reconstructed` - Reconstructed data from FPCA (n x m), already centered (mean subtracted)
/// * `argvals` - Grid points (length m)
///
/// # Example
///
/// ```
/// use fdars_core::matrix::FdMatrix;
/// use fdars_core::spm::stats::spe_univariate;
/// let centered = FdMatrix::from_column_major(vec![1.0, 0.0, 0.0, 1.0], 2, 2).unwrap();
/// let reconstructed = FdMatrix::from_column_major(vec![0.0; 4], 2, 2).unwrap();
/// let argvals = vec![0.0, 1.0];
/// let spe = spe_univariate(&centered, &reconstructed, &argvals).unwrap();
/// assert_eq!(spe.len(), 2);
/// assert!(spe[0] > 0.0);
/// ```
///
/// # Errors
///
/// Returns [`FdarError::InvalidDimension`] if shapes do not match.
#[must_use = "statistic result should not be discarded"]
pub fn spe_univariate(
    centered: &FdMatrix,
    reconstructed: &FdMatrix,
    argvals: &[f64],
) -> Result<Vec<f64>, FdarError> {
    let (n, m) = centered.shape();
    if reconstructed.shape() != (n, m) {
        return Err(FdarError::InvalidDimension {
            parameter: "reconstructed",
            expected: format!("{n}x{m}"),
            actual: format!("{}x{}", reconstructed.nrows(), reconstructed.ncols()),
        });
    }
    if argvals.len() != m {
        return Err(FdarError::InvalidDimension {
            parameter: "argvals",
            expected: format!("{m}"),
            actual: format!("{}", argvals.len()),
        });
    }

    let weights = spe_weights(argvals);

    let spe: Vec<f64> = (0..n)
        .map(|i| {
            let mut sum = 0.0;
            for j in 0..m {
                let diff = centered[(i, j)] - reconstructed[(i, j)];
                sum += diff * diff * weights[j];
            }
            sum
        })
        .collect();

    Ok(spe)
}

/// Integration weights of the SPE: Simpson's rule, or the trapezoidal rule where a repeated point gives
/// Simpson's rule an infinite weight.
pub(super) fn spe_weights(argvals: &[f64]) -> Vec<f64> {
    let weights = fpca_weights(argvals);
    let m = argvals.len();
    if weights.iter().all(|w| w.is_finite()) || check_not_decreasing(argvals, "argvals").is_err() {
        return weights;
    }
    (0..m)
        .map(|j| 0.5 * (argvals[(j + 1).min(m - 1)] - argvals[j.saturating_sub(1)]))
        .collect()
}

/// Compute SPE for multivariate functional data.
///
/// Sum of per-variable integrated squared differences, each variable using
/// its own grid-specific integration weights. Each entry in `argvals_list`
/// must be sorted in ascending order with at least 3 points for Simpson's
/// rule integration. Non-uniform spacing is handled correctly by the
/// quadrature weights. A grid with repeated points uses the trapezoidal rule where Simpson's rule has no
/// finite weights.
///
/// # Domains of different length
///
/// The integrals are not divided by the length of the domain, so a variable on `[0, 10]` counts ten times as
/// much as one with the same errors on `[0, 1]`. If the lengths only reflect the units, rescale
/// the grids to the same length: this makes all variables count alike.
///
/// # Quadrature accuracy
///
/// Each variable's contribution uses Simpson's rule with error
/// O(h^4 * max|f''''|) where h is the per-variable grid spacing.
///
/// # Arguments
/// * `standardized_vars` - Per-variable standardized centered data (each n x m_p)
/// * `reconstructed_vars` - Per-variable reconstructed data (each n x m_p)
/// * `argvals_list` - Per-variable grid points
///
/// # Errors
///
/// Returns [`FdarError::InvalidDimension`] if the number of variables is inconsistent
/// or any shapes do not match.
#[must_use = "statistic result should not be discarded"]
pub fn spe_multivariate(
    standardized_vars: &[&FdMatrix],
    reconstructed_vars: &[&FdMatrix],
    argvals_list: &[&[f64]],
) -> Result<Vec<f64>, FdarError> {
    let p = spe_mv_validate(standardized_vars, reconstructed_vars, argvals_list)?;

    if p == 0 {
        return Ok(Vec::new());
    }

    let n = standardized_vars[0].nrows();
    let mut spe = vec![0.0; n];

    for v in 0..p {
        let std_v = standardized_vars[v];
        let rec_v = reconstructed_vars[v];
        let argvals = argvals_list[v];

        let m_v = spe_mv_var_check(std_v, rec_v, argvals, n, v)?;
        let weights = spe_weights(argvals);
        let var_contributions = spe_mv_compute_var(std_v, rec_v, &weights, n, m_v);
        for i in 0..n {
            spe[i] += var_contributions[i];
        }
    }

    Ok(spe)
}

/// Validate top-level dimension consistency for `spe_multivariate`, returning `p`.
fn spe_mv_validate(
    standardized_vars: &[&FdMatrix],
    reconstructed_vars: &[&FdMatrix],
    argvals_list: &[&[f64]],
) -> Result<usize, FdarError> {
    let p = standardized_vars.len();
    if reconstructed_vars.len() != p || argvals_list.len() != p {
        return Err(FdarError::InvalidDimension {
            parameter: "variables",
            expected: format!("{p} variables for all arguments"),
            actual: format!(
                "std={}, recon={}, argvals={}",
                standardized_vars.len(),
                reconstructed_vars.len(),
                argvals_list.len()
            ),
        });
    }
    Ok(p)
}

/// Validate per-variable shape consistency, returning `m_v` (number of grid points).
fn spe_mv_var_check(
    std_v: &FdMatrix,
    rec_v: &FdMatrix,
    argvals: &[f64],
    n: usize,
    v: usize,
) -> Result<usize, FdarError> {
    if std_v.nrows() != n || rec_v.nrows() != n {
        return Err(FdarError::InvalidDimension {
            parameter: "variables",
            expected: format!("{n} rows for variable {v}"),
            actual: format!("std={}, recon={}", std_v.nrows(), rec_v.nrows()),
        });
    }
    let m_v = std_v.ncols();
    if rec_v.ncols() != m_v || argvals.len() != m_v {
        return Err(FdarError::InvalidDimension {
            parameter: "argvals_list",
            expected: format!("{m_v} for variable {v}"),
            actual: format!(
                "recon_cols={}, argvals_len={}",
                rec_v.ncols(),
                argvals.len()
            ),
        });
    }
    Ok(m_v)
}

/// Compute per-observation SPE contributions for one variable.
///
/// Returns a Vec of length `n` where each entry is the integrated squared
/// difference for that observation and variable.
fn spe_mv_compute_var(
    std_v: &FdMatrix,
    rec_v: &FdMatrix,
    weights: &[f64],
    n: usize,
    m_v: usize,
) -> Vec<f64> {
    let mut contributions = vec![0.0; n];
    for i in 0..n {
        let mut var_spe = 0.0;
        for j in 0..m_v {
            let diff = std_v[(i, j)] - rec_v[(i, j)];
            var_spe += diff * diff * weights[j];
        }
        contributions[i] = var_spe;
    }
    contributions
}
