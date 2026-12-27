//! Profile monitoring for functional data.
//!
//! Monitors the relationship between scalar predictors and functional
//! responses over time using Function-on-Scalar Regression (FOSR).
//! Detects changes in the coefficient functions beta(t) via FPCA and T-squared.
//!
//! # Mathematical framework
//!
//! The functional response model is y_i(t) = x_i^T beta(t) + epsilon_i(t),
//! where beta(t) = [beta_1(t), ..., beta_p(t)]^T are coefficient functions.
//! Rolling FOSR estimates beta(t) within each window, producing a sequence
//! of vectorized coefficient functions. FPCA extracts the dominant modes of
//! variation in the beta(t) sequence, and T-squared monitors for shifts
//! in the score distribution.
//!
//! Beta coefficients from rolling windows are vectorized column-major:
//! [beta_1(t_1), ..., beta_1(t_m), beta_2(t_1), ..., beta_2(t_m), ...]
//! to form the FPCA input matrix. This preserves the functional structure
//! within each predictor.
//!
//! **Note on overlapping windows:** When `step_size < window_size`, consecutive
//! windows share observations, inducing serial correlation in the beta(t) estimates.
//! The `effective_n_windows` field in [`ProfileChart`] provides a Bartlett-style
//! correction for the effective degrees of freedom. Specifically, for overlapping
//! windows with step_size < window_size, the effective number of independent
//! windows is reduced. The Bartlett correction n_eff = n_windows / (1 + 2|rho_1|)
//! accounts for AR(1) autocorrelation rho_1 in the windowed statistics, where
//! rho_1 is estimated from the lag-1 autocorrelation of the T-squared sequence
//! (Bartlett, 1946, section 3, pp. 31--33).
//!
//! # References
//!
//! - Bartlett, M.S. (1946). On the theoretical specification of sampling
//!   properties of autocorrelated time series. *Journal of the Royal
//!   Statistical Society B*, 8(1), 27--41, section 3, pp. 31--33.
//! - Ledolter, J. & Swersey, A.J. (2007). *Testing 1-2-3: Experimental
//!   design with applications in marketing and service operations*.
//!   Stanford University Press, Ch. 6 (profile monitoring).

use crate::error::FdarError;
use crate::function_on_scalar::{fosr, fosr_with_argvals, FosrResult};
use crate::grid::{relative_cell_widths, unit_grid};
use crate::matrix::FdMatrix;
use crate::regression::{fdata_to_pc, FpcaResult};
use crate::spm::control::{t2_control_limit, ControlLimit};
use crate::spm::stats::hotelling_t2;

/// Configuration for profile monitoring.
///
/// # Parameter guidance
///
/// - `window_size`: Must be >= p + 2 where p is the number of predictors.
///   Larger windows give more stable beta(t) estimates but reduce temporal resolution.
///   Typical: 20--50 for slowly varying processes. Recommended `window_size` is
///   5p to 10p where p is the number of predictors, to ensure stable FOSR
///   estimation within each window (the design matrix X^T X has condition number
///   roughly proportional to window_size / p).
/// - `step_size`: Controls window overlap. step_size = window_size gives no overlap
///   (independent windows); step_size = 1 gives maximum overlap (smoothest tracking
///   but highest autocorrelation). Typical: window_size/2 or window_size/4.
///
/// Construct via `ProfileMonitorConfig::default()`, then assign the fields you need (e.g. `let mut c = ProfileMonitorConfig::default(); c.field = …;`). This struct is `#[non_exhaustive]`, so external crates cannot build it with a struct literal — not even functional-update `..Default::default()` form.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct ProfileMonitorConfig {
    /// FOSR smoothing parameter (default 1e-4), for the penalty of the chart: that of
    /// [`fosr`] in [`profile_phase1`], that of [`fosr_with_argvals`] in
    /// [`profile_phase1_argvals_penalty`]. The two have different scales.
    pub fosr_lambda: f64,
    /// Number of principal components for beta-function FPCA (default 3).
    /// Typically 2--5 suffices since coefficient functions are smoother than
    /// raw data. Use `select_ncomp()` on the beta eigenvalues for data-driven
    /// selection.
    pub ncomp: usize,
    /// Significance level (default 0.05).
    pub alpha: f64,
    /// Window size for rolling FOSR (default 20).
    pub window_size: usize,
    /// Step size between windows (default 1).
    pub step_size: usize,
}

impl Default for ProfileMonitorConfig {
    fn default() -> Self {
        Self {
            fosr_lambda: 1e-4,
            ncomp: 3,
            alpha: 0.05,
            window_size: 20,
            step_size: 1,
        }
    }
}

/// Phase I profile monitoring chart.
///
/// When `effective_n_windows` is much smaller than the actual number of
/// windows, the chi-squared UCL may need adjustment. A practical approach:
/// multiply the UCL by `effective_n_windows / n_windows` to approximate a
/// Bonferroni-like correction.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct ProfileChart {
    /// FOSR result from the full reference data.
    pub reference_fosr: FosrResult,
    /// FPCA of the rolling beta coefficient functions.
    pub beta_fpca: FpcaResult,
    /// Eigenvalues: sv² / (n_windows - 1).
    pub eigenvalues: Vec<f64>,
    /// T-squared control limit for beta monitoring.
    pub t2_limit: ControlLimit,
    /// Lag-1 autocorrelation of the Phase I T-squared statistics from rolling windows.
    /// High values (> 0.5) indicate serial correlation from window overlap.
    ///
    /// Computed from the Phase I T-squared statistic sequence. Values |rho_1| > 0.3
    /// indicate substantial serial correlation; `effective_n_windows` will be
    /// notably reduced. The estimator uses the unbiased sample variance (n-1
    /// denominator) for both variance and covariance terms.
    pub lag1_autocorrelation: f64,
    /// Effective number of independent windows (Bartlett correction for overlap).
    /// When step_size < window_size, consecutive windows overlap and are
    /// correlated, reducing the effective degrees of freedom.
    ///
    /// Computed as n_eff = n_windows / (1 + 2|rho_1|), which is the Bartlett
    /// (1946, section 3) formula for AR(1) processes. For overlap fraction
    /// f = 1 - step_size/window_size, the lag-1 autocorrelation is approximately
    /// f, so n_eff ~ n_windows / (1 + 2f). This is conservative (underestimates
    /// n_eff) for non-AR(1) dependence structures.
    ///
    /// Use this to assess whether the chi-squared UCL is reliable. When
    /// `effective_n_windows` < 20, consider widening the control limit or
    /// using bootstrap limits instead.
    pub effective_n_windows: f64,
    /// Configuration used.
    pub config: ProfileMonitorConfig,
    /// Evaluation points of the response curves (length m).
    pub argvals: Vec<f64>,
    /// Whether the coefficient functions are fitted with [`fosr_with_argvals`], as in
    /// [`profile_phase1_argvals_penalty`], instead of [`fosr`]. [`profile_monitor`] does the same.
    pub argvals_penalty: bool,
}

/// Result of Phase II profile monitoring.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct ProfileMonitorResult {
    /// Per-window beta coefficient matrices (vectorized).
    pub betas: FdMatrix,
    /// T-squared values for each window.
    pub t2: Vec<f64>,
    /// T-squared alarm flags.
    pub t2_alarm: Vec<bool>,
    /// FPC scores for the beta functions.
    pub beta_scores: FdMatrix,
}

/// Build a Phase I profile monitoring chart.
///
/// 1. Fits FOSR on the full training data to get reference β(t)
/// 2. Rolls windows over the data, fitting FOSR per window
/// 3. Vectorizes the β(t) from each window
/// 4. Runs FPCA on the vectorized betas
/// 5. Computes T-squared control limits
///
/// When `step_size > window_size`, windows do not overlap and some observations
/// fall between windows (not monitored).
///
/// The regression is [`fosr`], whose penalty depends on the number and spacing of the points. With a
/// `fosr_lambda` that has an effect, use [`profile_phase1_argvals_penalty`].
///
/// # Arguments
/// * `y_curves` - Response functional data (n × m)
/// * `predictors` - Scalar predictors (n × p)
/// * `argvals` - Grid points (length m)
/// * `config` - Profile monitoring configuration
///
/// # Errors
///
/// Returns errors from FOSR or FPCA computation.
///
/// # Example
/// ```no_run
/// use fdars_core::matrix::FdMatrix;
/// use fdars_core::spm::profile::{profile_phase1, ProfileMonitorConfig};
/// let n = 50;
/// let m = 10;
/// let y = FdMatrix::from_column_major(
///     (0..n*m).map(|i| (i as f64 * 0.1).sin()).collect(), n, m
/// ).unwrap();
/// let pred = FdMatrix::from_column_major(
///     (0..n).map(|i| i as f64 / n as f64).collect(), n, 1
/// ).unwrap();
/// let argvals: Vec<f64> = (0..m).map(|i| i as f64 / (m-1) as f64).collect();
/// let mut config = ProfileMonitorConfig::default();
/// config.window_size = 10;
/// config.step_size = 5;
/// config.ncomp = 2;
/// let chart = profile_phase1(&y, &pred, &argvals, &config).unwrap();
/// assert!(chart.eigenvalues.len() >= 1);
/// ```
#[must_use = "expensive computation whose result should not be discarded"]
pub fn profile_phase1(
    y_curves: &FdMatrix,
    predictors: &FdMatrix,
    argvals: &[f64],
    config: &ProfileMonitorConfig,
) -> Result<ProfileChart, FdarError> {
    build_chart(y_curves, predictors, argvals, config, false)
}

/// [`profile_phase1`] with the roughness penalty of [`fosr_with_argvals`]: the integral of the squared
/// second derivative of the coefficient functions.
///
/// The penalty of [`profile_phase1`] uses differences between neighbouring points, whatever their
/// distance. With the one used here, the same `config.fosr_lambda` gives the same T² on a coarse, a fine
/// and an uneven grid, apart from the error of the integration.
///
/// `config.fosr_lambda` has another scale than in [`profile_phase1`]: on an evenly spaced grid with
/// step h, a value there corresponds to about `fosr_lambda * h⁴` here. See [`fosr_with_argvals`].
///
/// The chart records the penalty, and [`profile_monitor`] uses it with the grid of the chart. Pass
/// the same `config` there.
///
/// # Errors
///
/// In addition to the errors of [`profile_phase1`], returns [`FdarError::InvalidParameter`] if `argvals`
/// is not finite and strictly increasing or `config.fosr_lambda` is not finite.
///
/// # Example
///
/// ```
/// use fdars_core::matrix::FdMatrix;
/// use fdars_core::spm::{profile_monitor, profile_phase1_argvals_penalty, ProfileMonitorConfig};
///
/// let argvals: Vec<f64> = (0..20).map(|j| (j as f64 / 19.0).powi(2)).collect();
/// let z: Vec<f64> = (0..60).map(|i| ((i * 7) % 10) as f64).collect();
/// let mut y = FdMatrix::zeros(60, 20);
/// for i in 0..60 {
///     for j in 0..20 {
///         let slope = 1.0 + 0.3 * (i as f64 * 0.37).sin();
///         y[(i, j)] = z[i] * slope * argvals[j] + (i as f64 * 1.7).cos() * (3.0 * argvals[j]).sin();
///     }
/// }
/// let predictors = FdMatrix::from_column_major(z, 60, 1).unwrap();
/// let mut config = ProfileMonitorConfig::default();
/// config.fosr_lambda = 0.01;
/// config.step_size = 5;
/// config.ncomp = 2;
/// let chart = profile_phase1_argvals_penalty(&y, &predictors, &argvals, &config).unwrap();
/// assert!(chart.argvals_penalty);
/// let result = profile_monitor(&chart, &y, &predictors, &argvals, &config).unwrap();
/// assert_eq!(result.t2.len(), 9);
/// ```
#[must_use = "expensive computation whose result should not be discarded"]
pub fn profile_phase1_argvals_penalty(
    y_curves: &FdMatrix,
    predictors: &FdMatrix,
    argvals: &[f64],
    config: &ProfileMonitorConfig,
) -> Result<ProfileChart, FdarError> {
    build_chart(y_curves, predictors, argvals, config, true)
}

/// Function-on-scalar regression with the penalty of [`fosr_with_argvals`] if a grid is given, else
/// with that of [`fosr`].
fn fit_fosr(
    y: &FdMatrix,
    predictors: &FdMatrix,
    lambda: f64,
    penalty_grid: Option<&[f64]>,
) -> Result<FosrResult, FdarError> {
    match penalty_grid {
        Some(argvals) => fosr_with_argvals(y, predictors, argvals, lambda),
        None => fosr(y, predictors, lambda),
    }
}

fn build_chart(
    y_curves: &FdMatrix,
    predictors: &FdMatrix,
    argvals: &[f64],
    config: &ProfileMonitorConfig,
    argvals_penalty: bool,
) -> Result<ProfileChart, FdarError> {
    let penalty_grid = argvals_penalty.then_some(argvals);
    let (n, _m, _expected_n_windows) = profile_validate(y_curves, predictors, argvals, config)?;

    // Fit reference FOSR on full data
    let reference_fosr = fit_fosr(y_curves, predictors, config.fosr_lambda, penalty_grid)?;

    // Rolling windows: extract per-window FOSR betas
    let beta_vecs = rolling_betas(y_curves, predictors, config, penalty_grid)?;
    let n_windows = beta_vecs.nrows();

    if n_windows < 4 {
        return Err(FdarError::InvalidDimension {
            parameter: "data",
            expected: "enough data for at least 4 windows".to_string(),
            actual: format!("{n_windows} windows"),
        });
    }

    // FPCA on vectorized betas
    let ncomp = config.ncomp.min(n_windows - 1).min(beta_vecs.ncols());
    let beta_argvals = stacked_grid(argvals, predictors.ncols());
    let beta_fpca = fdata_to_pc(&beta_vecs, ncomp, &beta_argvals)?;
    let actual_ncomp = beta_fpca.scores.ncols();

    // Eigenvalues
    let eigenvalues: Vec<f64> = beta_fpca
        .singular_values
        .iter()
        .take(actual_ncomp)
        .map(|&sv| sv * sv / (n_windows as f64 - 1.0))
        .collect();

    // Compute Phase I T² for autocorrelation diagnostic
    let phase1_t2 = hotelling_t2(&beta_fpca.scores, &eigenvalues)?;
    let lag1_autocorrelation = profile_lag1_autocorr(&phase1_t2);
    let effective_n_windows = profile_effective_n(n_windows, lag1_autocorrelation);

    // Control limit
    let t2_limit = t2_control_limit(actual_ncomp, config.alpha)?;

    let _ = n; // n captured in profile_validate; unused after rolling window check
    Ok(ProfileChart {
        reference_fosr,
        beta_fpca,
        eigenvalues,
        t2_limit,
        lag1_autocorrelation,
        effective_n_windows,
        config: config.clone(),
        argvals: argvals.to_vec(),
        argvals_penalty,
    })
}

/// Validate profile_phase1 inputs.
/// Returns `(n, m, expected_n_windows)` on success.
fn profile_validate(
    y_curves: &FdMatrix,
    predictors: &FdMatrix,
    argvals: &[f64],
    config: &ProfileMonitorConfig,
) -> Result<(usize, usize, usize), FdarError> {
    let (n, m) = y_curves.shape();
    if predictors.nrows() != n {
        return Err(FdarError::InvalidDimension {
            parameter: "predictors",
            expected: format!("{n} rows"),
            actual: format!("{} rows", predictors.nrows()),
        });
    }
    if argvals.len() != m {
        return Err(FdarError::InvalidDimension {
            parameter: "argvals",
            expected: format!("{m}"),
            actual: format!("{}", argvals.len()),
        });
    }
    if config.step_size == 0 {
        return Err(FdarError::InvalidParameter {
            parameter: "step_size",
            message: "step_size must be at least 1".to_string(),
        });
    }
    profile_validate_windows(n, config)?;
    // Early check: ensure enough windows before expensive FOSR fitting.
    let expected_n_windows = if n >= config.window_size {
        (n - config.window_size) / config.step_size + 1
    } else {
        0
    };
    if expected_n_windows < 4 {
        return Err(FdarError::InvalidDimension {
            parameter: "data",
            expected: "enough data for at least 4 windows".to_string(),
            actual: format!(
                "{expected_n_windows} windows (n={n}, window_size={}, step_size={})",
                config.window_size, config.step_size
            ),
        });
    }
    Ok((n, m, expected_n_windows))
}

/// Validate window-size guards (window_size < 3, window_size > n).
fn profile_validate_windows(n: usize, config: &ProfileMonitorConfig) -> Result<(), FdarError> {
    if config.window_size < 3 {
        return Err(FdarError::InvalidParameter {
            parameter: "window_size",
            message: format!("window_size must be >= 3, got {}", config.window_size),
        });
    }
    if config.window_size > n {
        return Err(FdarError::InvalidParameter {
            parameter: "window_size",
            message: format!(
                "window_size ({}) exceeds data size ({n})",
                config.window_size
            ),
        });
    }
    Ok(())
}

/// Lag-1 autocorrelation of the T² sequence via unbiased sample variance (n-1 denominator).
/// Returns 0.0 when the sequence is too short (≤ 2) or has zero variance.
fn profile_lag1_autocorr(phase1_t2: &[f64]) -> f64 {
    if phase1_t2.len() <= 2 {
        return 0.0;
    }
    // Lag-1 autocorrelation using unbiased sample variance (n-1 denominator).
    // Both variance and covariance use the (n-1) denominator. The ratio
    // ρ₁ = cov/var is invariant to this choice, but (n-1) gives the unbiased
    // sample variance.
    let n_t2 = phase1_t2.len();
    let mean_t2 = phase1_t2.iter().sum::<f64>() / n_t2 as f64;
    let var_t2: f64 = phase1_t2
        .iter()
        .map(|&v| (v - mean_t2).powi(2))
        .sum::<f64>()
        / (n_t2 - 1) as f64;
    if var_t2 > 0.0 {
        let cov1: f64 = (0..n_t2 - 1)
            .map(|i| (phase1_t2[i] - mean_t2) * (phase1_t2[i + 1] - mean_t2))
            .sum::<f64>()
            / (n_t2 - 1) as f64;
        (cov1 / var_t2).clamp(-1.0, 1.0)
    } else {
        0.0
    }
}

/// Bartlett (1946) effective sample size: n_eff = n_windows / (1 + 2|ρ₁|).
///
/// See Bartlett, M.S. (1946), Section 3. The formula is derived for AR(1)
/// processes and provides a first-order correction for general stationary
/// processes. Uses absolute value because both positive (overlapping windows)
/// and negative (anti-correlated) autocorrelation reduce effective degrees of freedom.
fn profile_effective_n(n_windows: usize, lag1: f64) -> f64 {
    // Bartlett (1946) effective sample size: n_eff = n / (1 + 2|ρ₁|).
    // See Bartlett, M.S. (1946), Section 3.
    // The Bartlett (1946) formula n_eff = n/(1 + 2ρ₁) is derived for
    // AR(1) processes and provides a first-order correction for general
    // stationary processes. For rolling-window statistics with overlap
    // fraction f = 1 - step_size/window_size, the lag-1 autocorrelation
    // is approximately f, so n_eff ≈ n/(1 + 2f). This is conservative
    // (underestimates n_eff) for non-AR(1) dependence structures.
    if lag1.abs() > 0.01 {
        // Use absolute value: both positive (overlapping windows) and negative
        // (anti-correlated) autocorrelation reduce the effective degrees of freedom.
        let bartlett_factor = (1.0 + 2.0 * lag1.abs()).max(1.0);
        (n_windows as f64 / bartlett_factor).max(2.0)
    } else {
        n_windows as f64
    }
}

/// Monitor new data against a Phase I profile chart.
///
/// 1. Fits FOSR per rolling window on new data, with the penalty of the chart
/// 2. Vectorizes β(t) and projects onto Phase I beta-FPCA
/// 3. Computes T-squared
///
/// # Arguments
/// * `chart` - Phase I profile chart
/// * `new_y` - New response functional data (n × m)
/// * `new_predictors` - New scalar predictors (n × p)
/// * `argvals` - Grid points of `new_y` (length m), which must be those of the chart
/// * `config` - Profile monitoring configuration
///
/// No statistic needs `argvals`: the FPCA of the chart holds its integration weights. As in the other
/// monitoring functions, only the number of points is checked, so curves from another grid with as many
/// points give wrong results without a sign. Move them to the grid of the chart with
/// [`FitGrid::curves_on_fit_grid`](crate::fit_grid::FitGrid::curves_on_fit_grid).
///
/// # Errors
///
/// Returns [`FdarError::InvalidDimension`] if `new_y` or `argvals` does not have as many points as the grid of
/// the chart or `new_predictors` not one row per curve, and errors from FOSR or projection.
#[must_use = "monitoring result should not be discarded"]
pub fn profile_monitor(
    chart: &ProfileChart,
    new_y: &FdMatrix,
    new_predictors: &FdMatrix,
    argvals: &[f64],
    config: &ProfileMonitorConfig,
) -> Result<ProfileMonitorResult, FdarError> {
    if config.step_size == 0 {
        return Err(FdarError::InvalidParameter {
            parameter: "step_size",
            message: "step_size must be at least 1".to_string(),
        });
    }
    let n = new_y.nrows();
    if new_predictors.nrows() != n {
        return Err(FdarError::InvalidDimension {
            parameter: "new_predictors",
            expected: format!("{n} rows"),
            actual: format!("{} rows", new_predictors.nrows()),
        });
    }
    // Validate that new_y grid size matches the reference FOSR grid (m)
    let expected_m = chart.reference_fosr.beta.ncols();
    if new_y.ncols() != expected_m {
        return Err(FdarError::InvalidDimension {
            parameter: "new_y",
            expected: format!("{expected_m} columns (grid points)"),
            actual: format!("{} columns", new_y.ncols()),
        });
    }
    if argvals.len() != expected_m {
        return Err(FdarError::InvalidDimension {
            parameter: "argvals",
            expected: format!("{expected_m} (grid points of the chart)"),
            actual: format!("{}", argvals.len()),
        });
    }

    // Rolling windows on new data
    let penalty_grid = chart.argvals_penalty.then_some(chart.argvals.as_slice());
    let beta_vecs = rolling_betas(new_y, new_predictors, config, penalty_grid)?;

    // Project onto Phase I FPCA
    let beta_scores = chart.beta_fpca.project(&beta_vecs)?;

    // T-squared
    let t2 = hotelling_t2(&beta_scores, &chart.eigenvalues)?;

    // Alarms
    let t2_alarm: Vec<bool> = t2.iter().map(|&v| v > chart.t2_limit.ucl).collect();

    Ok(ProfileMonitorResult {
        betas: beta_vecs,
        t2,
        t2_alarm,
        beta_scores,
    })
}

/// Grid for `p` coefficient functions stacked one after the other, rescaled to `[0, 1]`.
///
/// Each block repeats the spacing of `argvals`; blocks are one mean spacing apart, so a
/// uniform `argvals` gives a uniform stacked grid. T² does not depend on the total length.
fn stacked_grid(argvals: &[f64], p: usize) -> Vec<f64> {
    let m = argvals.len();
    if relative_cell_widths(argvals).is_none() {
        return unit_grid(p * m);
    }
    let length = argvals[m - 1] - argvals[0];
    let gap = length / (m - 1) as f64;
    let total = p as f64 * (length + gap) - gap;
    (0..p * m)
        .map(|k| ((k / m) as f64 * (length + gap) + argvals[k % m] - argvals[0]) / total)
        .collect()
}

/// Extract vectorized FOSR betas from rolling windows.
///
/// Each window must have sufficient rank for FOSR fitting. If a window fails
/// (e.g., due to collinear predictors), the function returns an error.
/// Ensure `window_size` is large enough relative to `p` (number of predictors).
fn rolling_betas(
    y_curves: &FdMatrix,
    predictors: &FdMatrix,
    config: &ProfileMonitorConfig,
    penalty_grid: Option<&[f64]>,
) -> Result<FdMatrix, FdarError> {
    let n = y_curves.nrows();
    let m = y_curves.ncols();
    let p = predictors.ncols();

    if config.window_size < p + 2 {
        return Err(FdarError::InvalidParameter {
            parameter: "window_size",
            message: format!(
                "window_size ({}) must be >= p + 2 = {} for FOSR fitting",
                config.window_size,
                p + 2
            ),
        });
    }

    let mut windows = Vec::new();
    let mut start = 0;
    while start + config.window_size <= n {
        windows.push(start);
        start += config.step_size;
    }

    if windows.is_empty() {
        return Err(FdarError::InvalidDimension {
            parameter: "data",
            expected: format!(
                "at least {} observations for one window",
                config.window_size
            ),
            actual: format!("{n} observations"),
        });
    }

    // Beta coefficients are vectorized in row-major order:
    // β₁(t₁),...,β₁(t_m),β₂(t₁),...,β₂(t_m).
    // Each row of beta_mat represents one window's complete coefficient function.
    let beta_len = p * m;
    let n_windows = windows.len();
    let mut beta_mat = FdMatrix::zeros(n_windows, beta_len);

    for (w_idx, &win_start) in windows.iter().enumerate() {
        // Extract window data
        let mut y_window = FdMatrix::zeros(config.window_size, m);
        let mut pred_window = FdMatrix::zeros(config.window_size, p);
        for i in 0..config.window_size {
            for j in 0..m {
                y_window[(i, j)] = y_curves[(win_start + i, j)];
            }
            for j in 0..p {
                pred_window[(i, j)] = predictors[(win_start + i, j)];
            }
        }

        // Fit FOSR
        let fosr_result = fit_fosr(&y_window, &pred_window, config.fosr_lambda, penalty_grid)?;

        // Vectorize beta (p × m) into row of beta_mat
        // fosr_result.beta is p × m where row j = βⱼ(t)
        for j in 0..p {
            for t in 0..m {
                beta_mat[(w_idx, j * m + t)] = fosr_result.beta[(j, t)];
            }
        }
    }

    Ok(beta_mat)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stacked_grid_repeats_the_spacing() {
        assert_eq!(stacked_grid(&[2.0, 4.0, 6.0], 2), unit_grid(6));
        // Spacings 1, 3 and gap 2, total length 10.
        let g = stacked_grid(&[0.0, 1.0, 4.0], 2);
        let truth = [0.0, 0.1, 0.4, 0.6, 0.7, 1.0];
        assert!(g.iter().zip(&truth).all(|(a, b)| (a - b).abs() < 1e-12));
    }
}
