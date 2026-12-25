//! Phase-aware (elastic) SPM monitoring.
//!
//! Separates amplitude and phase variation using elastic alignment,
//! then monitors each component independently. This prevents phase
//! variation from masking amplitude shifts and vice versa.
//!
//! # Mathematical framework
//!
//! The SRSF (Square Root Slope Function) of f is q(t) = sign(f'(t))·sqrt(|f'(t)|).
//! The Fisher-Rao distance d_FR(f_1, f_2) = inf_gamma ||q_1 - (q_2 o gamma)·sqrt(gamma')||
//! is a proper metric on the quotient space of functions modulo reparametrization
//! (Srivastava et al., 2011, Theorem 3.1). This distance decomposes into amplitude
//! (||q_1 - q_2 o gamma* · sqrt(gamma*')||) and phase (||gamma* - id||) components,
//! where gamma* is the optimal warping (Tucker et al., 2013, section 2.1, Eqs. 3--5, pp. 52--54).
//!
//! The amplitude and phase decomposition assumes the SRSF representation. This
//! requires the input functions to be absolutely continuous. Highly discontinuous
//! or noisy data should be smoothed before elastic alignment.
//!
//! Elastic SPM is most beneficial when significant phase variation exists
//! (e.g., time-warped peaks, shifted features). If phase variation is
//! negligible, standard `spm_phase1` on unaligned data is simpler and
//! equally effective.
//!
//! To assess whether elastic SPM is warranted, compare ARL0 or alarm rates
//! between `elastic_spm_phase1` and standard `spm_phase1` on the same data.
//! If phase variation is negligible, both will perform similarly.
//!
//! # Numerical considerations
//!
//! The SRSF transform involves computing f'(t) via finite differences and
//! taking the square root of |f'(t)|. Near-zero derivatives produce q(t)
//! values close to zero, which is numerically stable. However, large
//! derivatives (sharp peaks or jumps) amplify through the square root,
//! so pre-smoothing is recommended for noisy data. The alignment step
//! uses dynamic programming (O(m^2) per pair), so computational cost
//! scales quadratically with grid resolution m.
//!
//! # References
//!
//! - Srivastava, A., Wu, W., Kurtek, S., Klassen, E. & Marron, J.S. (2011).
//!   Registration of functional data using Fisher-Rao metric. arXiv:1103.3817,
//!   Theorem 3.1 (metric properties), section 3 (convergence of Karcher mean).
//! - Tucker, J.D., Wu, W. & Srivastava, A. (2013). Generative models for
//!   functional data using phase and amplitude separation. *Computational
//!   Statistics & Data Analysis*, 61, 50--66, section 2.1, Eqs. 3--5, pp. 52--54.
//!
//! # Design notes
//!
//! - Amplitude and phase charts are monitored independently. If amplitude and
//!   phase variation are correlated in your process, consider using a joint
//!   monitoring approach or adjusting significance levels for multiple testing.
//! - `align_lambda`: Controls alignment regularization. 0.0 (default) gives pure
//!   elastic alignment; increase toward 1.0 to penalize warping and preserve
//!   more amplitude structure.

use crate::alignment::{align_to_target, try_align_to_target, try_karcher_mean};
use crate::error::FdarError;
use crate::grid::{uneven_cell_widths, weighted_point_sum};
use crate::linalg::check_finite_input;
use crate::matrix::FdMatrix;
use crate::new_data::check_curve_length;

use super::phase::{spm_monitor, spm_phase1, SpmChart, SpmConfig, SpmMonitorResult};

/// Configuration for elastic SPM.
///
/// Construct via `ElasticSpmConfig::default()`, then assign the fields you need (e.g. `let mut c = ElasticSpmConfig::default(); c.field = …;`). This struct is `#[non_exhaustive]`, so external crates cannot build it with a struct literal — not even functional-update `..Default::default()` form.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct ElasticSpmConfig {
    /// Base SPM configuration.
    pub spm: SpmConfig,
    /// Alignment regularization parameter (default 0.0).
    ///
    /// Mathematically, lambda controls the penalty on warping distance:
    /// d(f_1, f_2; lambda) = ||q_1 - q_2 o gamma · sqrt(gamma')||^2 + lambda · ||gamma - id||^2.
    /// At lambda = 0, pure elastic alignment (no penalty on warping complexity).
    /// At lambda -> infinity, no alignment (identity warping only).
    /// Values in [0.01, 0.1] provide moderate regularization suitable for
    /// most applications.
    pub align_lambda: f64,
    /// Whether to also monitor phase variation (default true).
    pub monitor_phase: bool,
    /// Number of PCs for warping function FPCA (default 3).
    ///
    /// Warping functions are typically lower-dimensional than amplitude,
    /// so fewer components suffice. Default 3 captures the dominant modes
    /// of phase variation.
    pub warp_ncomp: usize,
    /// Maximum iterations for Karcher mean computation (default 20).
    ///
    /// Convergence is checked at `karcher_tolerance` (relative SRSF change).
    /// Increase for highly variable data or if alignment residuals are large.
    pub max_karcher_iterations: usize,
    /// Convergence tolerance for Karcher mean (relative SRSF change).
    /// Default 1e-4. Decrease for higher precision at the cost of more
    /// iterations.
    pub karcher_tolerance: f64,
}

impl Default for ElasticSpmConfig {
    fn default() -> Self {
        Self {
            spm: SpmConfig::default(),
            align_lambda: 0.0,
            monitor_phase: true,
            warp_ncomp: 3,
            max_karcher_iterations: 20,
            karcher_tolerance: 1e-4,
        }
    }
}

/// Phase I elastic SPM chart.
///
/// The Karcher mean minimizes E[d_FR(f, mu)^2] over the quotient space of
/// functions modulo reparametrization. Convergence is guaranteed when the
/// data lies in a geodesically convex neighborhood of the Frechet mean
/// (Srivastava et al., 2011, section 3). In practice, convergence is assessed
/// by monitoring the relative change in the SRSF of the mean between
/// iterations (controlled by `karcher_tolerance`).
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct ElasticSpmChart {
    /// Karcher mean of the training data (Frechet mean under the Fisher-Rao metric).
    pub karcher_mean: Vec<f64>,
    /// SPM chart for amplitude (aligned data).
    pub amplitude_chart: SpmChart,
    /// SPM chart for phase (warping functions), if monitoring phase.
    pub phase_chart: Option<SpmChart>,
    /// Configuration used.
    pub config: ElasticSpmConfig,
    /// Mean integrated squared alignment residual (lower = better alignment).
    /// Computed as the average of ||f_i composed with gamma_i - mu||^2 across training
    /// observations. Values near 0 indicate excellent alignment (all curves collapse
    /// onto the mean). Compare against the mean squared distance before alignment
    /// (i.e., ||f_i - mu_arithmetic||^2) to quantify alignment benefit. A reduction
    /// of > 50% indicates substantial phase variation was present. The residual
    /// itself has no universal threshold; interpret relative to the unaligned
    /// baseline.
    pub mean_alignment_residual: f64,
}

/// Result of Phase II elastic SPM monitoring.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct ElasticSpmMonitorResult {
    /// Amplitude monitoring result.
    pub amplitude: SpmMonitorResult,
    /// Phase monitoring result (if monitoring phase).
    pub phase: Option<SpmMonitorResult>,
    /// The new observations after alignment to the Phase I Karcher mean.
    /// Useful for visual inspection and downstream analysis.
    pub aligned_data: FdMatrix,
    /// Warping functions for new data.
    pub warping_functions: FdMatrix,
}

/// Build a Phase I elastic SPM chart.
///
/// 1. Computes the Karcher mean of the training data
/// 2. Aligns all observations to the Karcher mean
/// 3. Builds an SPM chart on the aligned data (amplitude)
/// 4. Optionally builds an SPM chart on the warping functions (phase)
///
/// # Arguments
/// * `data` - In-control functional data (n x m)
/// * `argvals` - Grid points (length m)
/// * `config` - Elastic SPM configuration
///
/// # Errors
///
/// Returns errors from alignment or SPM chart construction. Alignment failures
/// (e.g., non-convergence of Karcher mean) propagate as errors. If alignment
/// fails, common remedies:
/// - (a) Increase `max_karcher_iterations` -- the Karcher mean algorithm
///   converges geometrically, but the rate depends on the curvature of the
///   quotient space. Highly variable data may need 50+ iterations.
/// - (b) Pre-smooth the data -- discontinuities in f'(t) produce SRSF
///   artifacts that slow or prevent convergence.
/// - (c) Increase `align_lambda` toward 1.0 to regularize warping. This
///   constrains gamma closer to the identity, reducing the search space and
///   improving convergence at the cost of incomplete alignment.
/// - (d) Fall back to standard `spm_phase1` which monitors without alignment.
///
/// Returns [`FdarError::InvalidParameter`] if a value is NaN or infinite, `argvals` is not strictly
/// increasing, or `align_lambda` is outside [0, 1].
///
/// # Example
/// ```no_run
/// use fdars_core::matrix::FdMatrix;
/// use fdars_core::spm::elastic_spm::{elastic_spm_phase1, ElasticSpmConfig};
/// let data = FdMatrix::from_column_major(
///     (0..200).map(|i| (i as f64 * 0.1).sin()).collect(), 20, 10
/// ).unwrap();
/// let argvals: Vec<f64> = (0..10).map(|i| i as f64 / 9.0).collect();
/// let mut config = ElasticSpmConfig::default();
/// config.monitor_phase = false;
/// let chart = elastic_spm_phase1(&data, &argvals, &config).unwrap();
/// assert!(chart.mean_alignment_residual >= 0.0);
/// ```
#[must_use = "expensive computation whose result should not be discarded"]
pub fn elastic_spm_phase1(
    data: &FdMatrix,
    argvals: &[f64],
    config: &ElasticSpmConfig,
) -> Result<ElasticSpmChart, FdarError> {
    let (n, m) = data.shape();
    if n < 4 {
        return Err(FdarError::InvalidDimension {
            parameter: "data",
            expected: "at least 4 observations".to_string(),
            actual: format!("{n} observations"),
        });
    }
    if argvals.len() != m {
        return Err(FdarError::InvalidDimension {
            parameter: "argvals",
            expected: format!("{m}"),
            actual: format!("{}", argvals.len()),
        });
    }
    if config.monitor_phase && config.warp_ncomp < 1 {
        return Err(FdarError::InvalidParameter {
            parameter: "warp_ncomp",
            message: "warp_ncomp must be >= 1 when monitor_phase is true".to_string(),
        });
    }
    if config.align_lambda < 0.0 || config.align_lambda > 1.0 {
        return Err(FdarError::InvalidParameter {
            parameter: "align_lambda",
            message: format!(
                "align_lambda must be in [0, 1], got {}",
                config.align_lambda
            ),
        });
    }

    // Step 1: Karcher mean
    let km_result = try_karcher_mean(
        data,
        argvals,
        config.max_karcher_iterations,
        config.karcher_tolerance,
        config.align_lambda,
    )?;

    // Step 2: Align all to Karcher mean
    let alignment = align_to_target(data, &km_result.mean, argvals, config.align_lambda);

    // Compute alignment quality: mean integrated squared residual
    let (n_aligned, m_aligned) = alignment.aligned_data.shape();
    let mean_alignment_residual = if m_aligned > 0 && n_aligned > 0 {
        let widths = uneven_cell_widths(argvals);
        let total_width: f64 = widths
            .as_ref()
            .map_or(m_aligned as f64, |w| w.iter().sum::<f64>());
        let mut total_residual = 0.0;
        for i in 0..n_aligned {
            let sq_diff = weighted_point_sum(m_aligned, widths.as_deref(), |j| {
                let d = alignment.aligned_data[(i, j)] - km_result.mean[j];
                d * d
            });
            total_residual += sq_diff / total_width;
        }
        total_residual / n_aligned as f64
    } else {
        0.0
    };

    // Step 3: SPM on aligned data (amplitude)
    let amplitude_chart = spm_phase1(&alignment.aligned_data, argvals, &config.spm)?;

    // Step 4: Optionally SPM on warping functions (phase)
    let phase_chart = if config.monitor_phase {
        let phase_config = SpmConfig {
            ncomp: config.warp_ncomp,
            alpha: config.spm.alpha,
            tuning_fraction: config.spm.tuning_fraction,
            // Use a distinct seed for the phase chart's tuning/calibration split
            // to ensure independent partitioning from the amplitude chart.
            seed: config.spm.seed.wrapping_add(1),
        };
        Some(spm_phase1(&alignment.gammas, argvals, &phase_config)?)
    } else {
        None
    };

    Ok(ElasticSpmChart {
        karcher_mean: km_result.mean,
        amplitude_chart,
        phase_chart,
        config: config.clone(),
        mean_alignment_residual,
    })
}

/// Monitor new data against a Phase I elastic SPM chart.
///
/// 1. Aligns new observations to the stored Karcher mean
/// 2. Monitors aligned data through the amplitude chart
/// 3. Optionally monitors warping functions through the phase chart
///
/// # Arguments
/// * `chart` - Phase I elastic SPM chart
/// * `new_data` - New functional observations (n_new x m)
/// * `argvals` - Grid points (length m)
///
/// `argvals` must be the grid of the fit. Only its length is checked: another grid with as many points
/// gives wrong results. Move curves on another grid to that of the fit with
/// [`FitGrid::curves_on_fit_grid`](crate::fit_grid::FitGrid::curves_on_fit_grid).
///
/// # Errors
///
/// Returns [`FdarError::InvalidDimension`] if `new_data` or `argvals` does not have the training
/// grid length, and errors from alignment or monitoring.
/// Returns [`FdarError::InvalidParameter`] if a value is NaN or infinite or `argvals` is not strictly
/// increasing.
#[must_use = "monitoring result should not be discarded"]
pub fn elastic_spm_monitor(
    chart: &ElasticSpmChart,
    new_data: &FdMatrix,
    argvals: &[f64],
) -> Result<ElasticSpmMonitorResult, FdarError> {
    let m = chart.karcher_mean.len();
    if new_data.ncols() != m {
        return Err(FdarError::InvalidDimension {
            parameter: "new_data",
            expected: format!("{m} columns"),
            actual: format!("{} columns", new_data.ncols()),
        });
    }
    check_curve_length(argvals.len(), m, "argvals")?;

    // Align new data to Karcher mean
    check_finite_input(new_data.as_slice(), "new_data")?;
    let alignment = try_align_to_target(
        new_data,
        &chart.karcher_mean,
        argvals,
        chart.config.align_lambda,
    )?;

    // Monitor amplitude
    let amplitude = spm_monitor(&chart.amplitude_chart, &alignment.aligned_data, argvals)?;

    // Optionally monitor phase
    let phase = if let Some(ref phase_chart) = chart.phase_chart {
        Some(spm_monitor(phase_chart, &alignment.gammas, argvals)?)
    } else {
        None
    };

    Ok(ElasticSpmMonitorResult {
        amplitude,
        phase,
        aligned_data: alignment.aligned_data,
        warping_functions: alignment.gammas,
    })
}
