//! Multivariate EWMA (MEWMA) monitoring for functional data.
//!
//! Extends the standard EWMA by computing a multivariate T^2-type statistic
//! on the EWMA-smoothed score vector, using either the asymptotic or
//! exact time-dependent covariance matrix.
//!
//! The exact time-dependent covariance is
//! `Sigma_Z(t) = (lambda / (2 - lambda)) [1 - (1 - lambda)^{2t}] * Lambda`,
//! where `Lambda = diag(eigenvalues)`, following Lowry et al. (1992), Eq. 4,
//! p. 48. The chi-squared UCL is approximate for MEWMA; Lowry et al. (1992,
//! §4) recommend Markov-chain-based ARL computation for exact UCL calibration.
//! For practical purposes, the chi-squared UCL is adequate when n > 50 and
//! ncomp <= 10.
//!
//! # Lambda selection guidance
//!
//! For MEWMA, `lambda = 0.1--0.2` is optimal for detecting shifts of
//! 0.5--1.5 sigma in the mean vector. For larger shifts (> 2 sigma), increase
//! lambda toward 0.5 or use standard T^2 monitoring. Very small lambda
//! (< 0.05) maximizes sensitivity to tiny persistent shifts but increases
//! detection delay for large abrupt shifts.
//!
//! # References
//!
//! - Lowry, C.A., Woodall, W.H., Champ, C.W. & Rigdon, S.E. (1992). A
//!   multivariate exponentially weighted moving average control chart.
//!   *Technometrics*, 34(1), 46--53.

use crate::error::FdarError;
use crate::matrix::FdMatrix;

use super::chi_squared::chi2_quantile;
use super::ewma::ewma_scores;
use super::phase::{center_data, centered_reconstruct, SpmChart};
use super::stats::{hotelling_t2, spe_univariate};

/// Configuration for MEWMA monitoring.
///
/// Construct via `MewmaConfig::default()`, then assign the fields you need (e.g. `let mut c = MewmaConfig::default(); c.field = …;`). This struct is `#[non_exhaustive]`, so external crates cannot build it with a struct literal — not even functional-update `..Default::default()` form.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct MewmaConfig {
    /// EWMA smoothing parameter in (0, 1] (default 0.2).
    ///
    /// Smoothing parameter. `lambda = 0.2` is recommended for detecting shifts
    /// of ~1 sigma in the mean vector. Smaller values (0.05--0.1) detect
    /// smaller persistent shifts but increase detection delay for large shifts.
    /// `lambda = 1.0` recovers the standard (non-smoothed) T^2 chart.
    pub lambda: f64,
    /// Number of principal components (default 5).
    pub ncomp: usize,
    /// Significance level (default 0.05).
    pub alpha: f64,
    /// Use asymptotic covariance (true) or exact time-dependent (false).
    /// Default: true.
    ///
    /// The asymptotic covariance `Sigma_Z = (lambda/(2-lambda)) * Lambda`
    /// over-estimates the true variance for the first ~ceil(1/lambda)
    /// observations. Setting this to `false` uses the exact time-dependent
    /// form `Sigma_Z(t) = (lambda/(2-lambda))[1-(1-lambda)^{2t}] * Lambda`
    /// (Lowry et al., 1992, Eq. 4, p. 48), which avoids early false alarms.
    pub asymptotic: bool,
}

impl Default for MewmaConfig {
    fn default() -> Self {
        Self {
            lambda: 0.2,
            ncomp: 5,
            alpha: 0.05,
            asymptotic: true,
        }
    }
}

/// Result of MEWMA monitoring.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct MewmaMonitorResult {
    /// EWMA-smoothed score matrix (n × ncomp).
    pub smoothed_scores: FdMatrix,
    /// MEWMA T² statistic for each observation.
    pub mewma_statistic: Vec<f64>,
    /// Upper control limit for T².
    pub ucl: f64,
    /// T² alarm flags.
    pub alarm: Vec<bool>,
    /// SPE values (reconstruction error from raw scores, not smoothed).
    pub spe: Vec<f64>,
    /// SPE control limit.
    pub spe_limit: f64,
    /// SPE alarm flags.
    pub spe_alarm: Vec<bool>,
}

/// Run MEWMA monitoring on sequential functional data.
///
/// 1. Projects data through the chart's FPCA
/// 2. Applies EWMA smoothing: Z_t = λξ_t + (1-λ)Z_{t-1}
/// 3. Computes covariance:
///    - Asymptotic: Σ_Z = (λ/(2-λ)) · diag(eigenvalues)
///    - Exact: Σ_Z(t) = (λ/(2-λ))(1-(1-λ)^{2t}) · diag(eigenvalues)
/// 4. MEWMA statistic: T_t = Z_t^T Σ_Z^{-1} Z_t
/// 5. UCL = chi2_quantile(1-α, ncomp)
///
/// **Note:** The exact time-dependent covariance (when `asymptotic = false`)
/// accounts for the startup transient where the EWMA statistic variance
/// grows from 0 toward its steady-state value. This avoids early false alarms
/// that can occur with the asymptotic approximation (Lowry et al., 1992).
///
/// # Arguments
/// * `chart` - Phase I SPM chart
/// * `sequential_data` - Sequential functional data (n × m), rows in time order
/// * `argvals` - Grid points (length m)
/// * `config` - MEWMA configuration
///
/// # Errors
///
/// Returns errors from projection, EWMA smoothing, or statistic computation.
///
/// # Example
/// ```
/// use fdars_core::matrix::FdMatrix;
/// use fdars_core::spm::phase::{spm_phase1, SpmConfig};
/// use fdars_core::spm::mewma::{spm_mewma_monitor, MewmaConfig};
/// let data = FdMatrix::from_column_major(
///     (0..200).map(|i| (i as f64 * 0.1).sin()).collect(), 20, 10
/// ).unwrap();
/// let argvals: Vec<f64> = (0..10).map(|i| i as f64 / 9.0).collect();
/// let chart = spm_phase1(&data, &argvals, &{ let mut cfg = SpmConfig::default(); cfg.ncomp = 2; cfg }).unwrap();
/// let new_data = FdMatrix::from_column_major(
///     (0..50).map(|i| (i as f64 * 0.1).sin()).collect(), 5, 10
/// ).unwrap();
/// let result = spm_mewma_monitor(&chart, &new_data, &argvals, &MewmaConfig::default()).unwrap();
/// assert_eq!(result.mewma_statistic.len(), 5);
/// ```
#[must_use = "monitoring result should not be discarded"]
pub fn spm_mewma_monitor(
    chart: &SpmChart,
    sequential_data: &FdMatrix,
    argvals: &[f64],
    config: &MewmaConfig,
) -> Result<MewmaMonitorResult, FdarError> {
    let ncomp = mewma_validate(chart, sequential_data, config)?;

    let n = sequential_data.nrows();

    // Project all observations
    let all_scores = chart.fpca.project(sequential_data)?;

    // Truncate to ncomp columns if needed
    let scores = if all_scores.ncols() > ncomp {
        let mut trunc = FdMatrix::zeros(n, ncomp);
        for i in 0..n {
            for k in 0..ncomp {
                trunc[(i, k)] = all_scores[(i, k)];
            }
        }
        trunc
    } else {
        all_scores
    };
    let actual_ncomp = scores.ncols();

    // EWMA smooth
    let smoothed = ewma_scores(&scores, config.lambda)?;

    // Compute MEWMA statistic
    let mewma_statistic = if config.asymptotic {
        // Asymptotic: Σ_Z^{-1} diag entry = (2-λ)/(λ * eigenvalue)
        let adj_eigenvalues: Vec<f64> = chart
            .eigenvalues
            .iter()
            .take(actual_ncomp)
            .map(|&ev| ev * config.lambda / (2.0 - config.lambda))
            .collect();
        hotelling_t2(&smoothed, &adj_eigenvalues)?
    } else {
        // Exact time-dependent covariance
        mewma_compute_exact_t2(&smoothed, &chart.eigenvalues, config.lambda, actual_ncomp)
    };

    // SPE from reconstruction error (uses raw scores, not smoothed)
    let centered = center_data(sequential_data, &chart.fpca.mean);
    let recon_centered = centered_reconstruct(&chart.fpca, &scores, actual_ncomp);
    let spe = spe_univariate(&centered, &recon_centered, argvals)?;

    // UCL from chi-squared
    let ucl = chi2_quantile(1.0 - config.alpha, actual_ncomp);
    let spe_limit = chart.spe_limit.ucl;

    // Alarms
    let alarm: Vec<bool> = mewma_statistic.iter().map(|&v| v > ucl).collect();
    let spe_alarm: Vec<bool> = spe.iter().map(|&v| v > spe_limit).collect();

    Ok(MewmaMonitorResult {
        smoothed_scores: smoothed,
        mewma_statistic,
        ucl,
        alarm,
        spe,
        spe_limit,
        spe_alarm,
    })
}

/// Validate inputs for MEWMA monitoring, returning the effective `ncomp`.
fn mewma_validate(
    chart: &SpmChart,
    sequential_data: &FdMatrix,
    config: &MewmaConfig,
) -> Result<usize, FdarError> {
    let m = chart.fpca.mean.len();
    if sequential_data.ncols() != m {
        return Err(FdarError::InvalidDimension {
            parameter: "sequential_data",
            expected: format!("{m} columns"),
            actual: format!("{} columns", sequential_data.ncols()),
        });
    }
    if !(config.lambda > 0.0 && config.lambda <= 1.0) {
        return Err(FdarError::InvalidParameter {
            parameter: "lambda",
            message: format!("lambda must be in (0, 1], got {}", config.lambda),
        });
    }
    let ncomp = chart.eigenvalues.len().min(config.ncomp);
    // Guard against non-positive eigenvalues
    for l in 0..ncomp {
        if chart.eigenvalues[l] <= 0.0 {
            return Err(FdarError::InvalidParameter {
                parameter: "eigenvalues",
                message: format!(
                    "eigenvalue[{l}] = {} must be positive for MEWMA covariance",
                    chart.eigenvalues[l]
                ),
            });
        }
    }
    Ok(ncomp)
}

/// Compute MEWMA T² with exact time-dependent covariance.
///
/// Uses `Σ_Z(t) = (λ/(2-λ))[1-(1-λ)^{2t}] · diag(eigenvalues)` (Lowry et al., 1992, Eq. 4).
fn mewma_compute_exact_t2(
    smoothed: &FdMatrix,
    eigenvalues: &[f64],
    lambda: f64,
    actual_ncomp: usize,
) -> Vec<f64> {
    let n = smoothed.nrows();
    let one_minus_lambda = 1.0 - lambda;
    let lambda_factor = lambda / (2.0 - lambda);
    let mut stats = Vec::with_capacity(n);
    for i in 0..n {
        let t = (i + 1) as f64;
        let time_factor = 1.0 - one_minus_lambda.powf(2.0 * t);
        let mut t2 = 0.0;
        for l in 0..actual_ncomp {
            let sigma_z_inv = 1.0 / (lambda_factor * time_factor * eigenvalues[l]);
            let z = smoothed[(i, l)];
            t2 += z * z * sigma_z_inv;
        }
        stats.push(t2);
    }
    stats
}
