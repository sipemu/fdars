//! Local residual monitoring: sup and scan-window statistics for short events.
//!
//! The SPE chart integrates the squared FPCA reconstruction residual over the
//! whole domain, so a short local event (a dip lasting a few grid points)
//! barely moves it, and Hotelling T² does not see events outside the retained
//! principal-component subspace at all. This module adds two *local* residual
//! statistics per new curve, with control limits calibrated on the Phase I
//! calibration curves without optimism.
//!
//! # Method
//!
//! 1. **Residuals.** For a curve `x`, `r(t) = (x(t) − μ̂(t)) − Σ_k ξ_k φ_k(t)` is
//!    the FPCA reconstruction residual of the chart built by
//!    [`spm_phase1`]. The calibration curves of that chart are not used for the
//!    FPCA (tuning/calibration split), so their residuals follow the same law as
//!    the residuals of new in-control curves.
//! 2. **Pointwise standardisation.** `z(t) = (r(t) − m(t)) / s(t)` with `m`, `s`
//!    the pointwise mean and standard deviation of the calibration residuals.
//!    For the calibration statistics themselves, `m` and `s` are recomputed
//!    **leave-one-out** (closed-form downdating), so a calibration curve never
//!    standardises itself and the limits are not optimistic.
//! 3. **Sup statistic** (`sup_stat`): `max_t |z(t)|` (or `max_t −z(t)` /
//!    `max_t z(t)` for one-sided monitoring, see [`ScanDirection`]).
//! 4. **Scan statistic** (`scan_stat`): for each window width `w` (in grid
//!    points), `S_w = max_start |Σ_{j ∈ window} z_j| / √w`, the standardised
//!    window *mean*. The signed mean is used rather than a sum of squares
//!    because a dip is a coherent, signed shift: under Gaussian noise the
//!    window mean is the likelihood-ratio statistic for a constant shift over
//!    the window (its signal grows like `δ√w`), while a sum of squares adds
//!    χ² noise and discards the sign. Widths are put on a common scale and
//!    combined by their maximum: `T = max_w (S_w − a_w) / b_w`, where `a_w`,
//!    `b_w` are the mean and standard deviation of the leave-one-out
//!    calibration values of `S_w` (for a calibration curve, computed from the
//!    *other* calibration curves). `T` itself is then calibrated, so the
//!    multiplicity over widths is accounted for exactly by the limit, not by a
//!    Bonferroni-type bound. (A rank-based min-p combination was rejected: its
//!    values tie at 1 in the upper tail, which makes the limit degenerate for
//!    small calibration sets.)
//! 5. **Limits.** Both limits are the conformal order statistic
//!    `k = ⌈(n_cal + 1)(1 − α)⌉` of the leave-one-out calibration statistics.
//!    The stated per-curve false-alarm rate is `(n_cal + 1 − k) / (n_cal + 1) ≤ α`
//!    and, because each curve is judged on its own (Shewhart-type chart), the
//!    in-control run length is geometric with `ARL₀ = 1 / rate`.
//!
//! Windows are defined in grid points, so on a non-uniform grid a width covers
//! a varying length of the domain.
//!
//! The SPE / T² chart built and returned alongside is exactly
//! [`spm_phase1`] / [`spm_monitor`], so existing outputs are unchanged.
//!
//! # References
//!
//! - Glaz, J., Naus, J. & Wallenstein, S. (2001). *Scan Statistics*. Springer.
//! - Vovk, V., Gammerman, A. & Shafer, G. (2005). *Algorithmic Learning in a
//!   Random World*, §2 (conformal order-statistic limits). Springer.

use crate::error::FdarError;
use crate::matrix::FdMatrix;
use crate::regression::FpcaResult;

use super::control::ControlLimit;
use super::phase::{
    center_data, centered_reconstruct, split_indices, spm_monitor, spm_phase1, SpmChart, SpmConfig,
    SpmMonitorResult,
};

/// Which residual direction the local statistics react to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum ScanDirection {
    /// Dips and spikes: uses `|z|` / `|Σ z|` (default).
    #[default]
    TwoSided,
    /// Dips only: uses `−z` / `−Σ z`.
    Lower,
    /// Spikes only: uses `z` / `Σ z`.
    Upper,
}

impl ScanDirection {
    #[inline]
    fn apply(self, v: f64) -> f64 {
        match self {
            ScanDirection::TwoSided => v.abs(),
            ScanDirection::Lower => -v,
            ScanDirection::Upper => v,
        }
    }
}

/// Configuration of the local residual statistics.
///
/// Construct via `LocalResidualConfig::default()`, then assign the fields you need (e.g. `let mut c = LocalResidualConfig::default(); c.field = …;`). This struct is `#[non_exhaustive]`, so external crates cannot build it with a struct literal — not even functional-update `..Default::default()` form.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct LocalResidualConfig {
    /// Scan window widths in grid points (each in `1..=m`). Empty (default)
    /// selects `1, 2, 4, …` up to `max(1, m / 4)`.
    pub widths: Vec<usize>,
    /// Direction of the events to detect (default [`ScanDirection::TwoSided`]).
    pub direction: ScanDirection,
    /// Nominal per-curve false-alarm rate of both local charts (default 0.05).
    pub alpha: f64,
}

impl Default for LocalResidualConfig {
    fn default() -> Self {
        Self {
            widths: Vec::new(),
            direction: ScanDirection::TwoSided,
            alpha: 0.05,
        }
    }
}

/// Phase I chart for local residual monitoring.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub struct LocalResidualChart {
    /// The SPE / T² chart, identical to [`spm_phase1`] with the same inputs.
    pub spm: SpmChart,
    /// Configuration used (with `widths` as given).
    pub config: LocalResidualConfig,
    /// Resolved, sorted and de-duplicated window widths (grid points).
    pub widths: Vec<usize>,
    /// Pointwise mean `m(t)` of the calibration residuals (length m).
    pub residual_mean: Vec<f64>,
    /// Pointwise standard deviation `s(t)` of the calibration residuals (length m),
    /// floored at a tiny positive value.
    pub residual_sd: Vec<f64>,
    /// Leave-one-out sup statistics of the calibration curves.
    pub sup_phase1: Vec<f64>,
    /// Leave-one-out per-width scan statistics `S_w` of the calibration curves
    /// (`n_cal × widths.len()`).
    pub scan_by_width_phase1: FdMatrix,
    /// Leave-one-out combined scan statistics `T` of the calibration curves.
    pub scan_phase1: Vec<f64>,
    /// Control limit of the sup statistic.
    pub sup_limit: ControlLimit,
    /// Mean `a_w` of the leave-one-out calibration `S_w`, per width.
    pub scan_width_mean: Vec<f64>,
    /// Standard deviation `b_w` of the leave-one-out calibration `S_w`, per width.
    pub scan_width_sd: Vec<f64>,
    /// Control limit of the combined scan statistic.
    pub scan_limit: ControlLimit,
    /// Stated per-curve false-alarm rate of both charts,
    /// `(n_cal + 1 − k) / (n_cal + 1)` with `k = ⌈(n_cal + 1)(1 − α)⌉` (≤ `alpha`).
    pub false_alarm_rate: f64,
    /// In-control average run length `1 / false_alarm_rate` (geometric run length).
    pub arl0: f64,
}

/// Result of local residual monitoring for new curves.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub struct LocalResidualMonitorResult {
    /// SPE / T² monitoring, identical to [`spm_monitor`].
    pub spm: SpmMonitorResult,
    /// Standardised residuals `z(t)` (n_new × m).
    pub standardized_residuals: FdMatrix,
    /// Sup statistic per curve.
    pub sup_stat: Vec<f64>,
    /// Sup control limit (same for all curves).
    pub sup_limit: f64,
    /// Sup alarm flags (`sup_stat > sup_limit`).
    pub sup_alarm: Vec<bool>,
    /// Grid index of the sup per curve.
    pub sup_argmax: Vec<usize>,
    /// Combined scan statistic `T = max_w (S_w − a_w) / b_w` per curve.
    pub scan_stat: Vec<f64>,
    /// Scan control limit (same for all curves).
    pub scan_limit: f64,
    /// Scan alarm flags (`scan_stat > scan_limit`).
    pub scan_alarm: Vec<bool>,
    /// Width (grid points) of the most extreme window per curve.
    pub scan_width: Vec<usize>,
    /// First grid index of the most extreme window per curve.
    pub scan_start: Vec<usize>,
    /// Last grid index (inclusive) of the most extreme window per curve.
    pub scan_end: Vec<usize>,
    /// Raw per-width scan statistics `S_w` (n_new × widths.len()).
    pub scan_by_width: FdMatrix,
}

// ── Internal helpers ─────────────────────────────────────────────────────

/// FPCA reconstruction residuals `centered − recon` (n × m).
fn fpca_residuals(fpca: &FpcaResult, ncomp: usize, data: &FdMatrix) -> Result<FdMatrix, FdarError> {
    let scores = fpca.project(data)?;
    let mut res = center_data(data, &fpca.mean);
    let recon = centered_reconstruct(fpca, &scores, ncomp);
    for (r, c) in res.as_mut_slice().iter_mut().zip(recon.as_slice()) {
        *r -= c;
    }
    Ok(res)
}

/// Pointwise mean and centred sum of squares of the rows of `res`.
fn pointwise_moments(res: &FdMatrix) -> (Vec<f64>, Vec<f64>) {
    let (n, m) = res.shape();
    let mut mean = vec![0.0; m];
    let mut ss = vec![0.0; m];
    for j in 0..m {
        let col = res.column(j);
        let mu = col.iter().sum::<f64>() / n as f64;
        mean[j] = mu;
        ss[j] = col.iter().map(|v| (v - mu) * (v - mu)).sum();
    }
    (mean, ss)
}

/// Leave-one-out mean and standard deviation at one grid point via downdating:
/// `μ₋ᵢ = (nμ − rᵢ)/(n − 1)`, `SS₋ᵢ = SS − n/(n − 1)·(rᵢ − μ)²`, `s₋ᵢ² = SS₋ᵢ/(n − 2)`.
#[inline]
fn loo_mean_sd(mu: f64, ss: f64, r_i: f64, n: usize, floor: f64) -> (f64, f64) {
    let nf = n as f64;
    let d = r_i - mu;
    let mu_loo = (nf * mu - r_i) / (nf - 1.0);
    let ss_loo = (ss - nf / (nf - 1.0) * d * d).max(0.0);
    let sd_loo = (ss_loo / (nf - 2.0)).sqrt().max(floor);
    (mu_loo, sd_loo)
}

/// Most extreme window of width `w`: returns `(S_w, start)` with
/// `S_w = max_start dir(Σ_window z) / √w` (first maximiser on ties).
fn scan_width(z: &[f64], w: usize, dir: ScanDirection) -> (f64, usize) {
    let mut sum: f64 = z[..w].iter().sum();
    let mut best = dir.apply(sum);
    let mut best_start = 0;
    for start in 1..=(z.len() - w) {
        sum += z[start + w - 1] - z[start - 1];
        let v = dir.apply(sum);
        if v > best {
            best = v;
            best_start = start;
        }
    }
    (best / (w as f64).sqrt(), best_start)
}

/// Per-curve local statistics on a standardised residual row.
struct CurveStats {
    sup: f64,
    sup_idx: usize,
    by_width: Vec<(f64, usize)>,
}

fn curve_stats(z: &[f64], widths: &[usize], dir: ScanDirection) -> CurveStats {
    let (sup, sup_idx) = scan_width(z, 1, dir);
    let by_width = widths.iter().map(|&w| scan_width(z, w, dir)).collect();
    CurveStats {
        sup,
        sup_idx,
        by_width,
    }
}

/// Combined statistic `max_w (S_w − a_w) / b_w` and the maximising width index.
fn combine_widths(stats: &[(f64, usize)], mean: &[f64], sd: &[f64]) -> (f64, usize) {
    let mut best = f64::NEG_INFINITY;
    let mut best_w = 0;
    for (w, &(s, _)) in stats.iter().enumerate() {
        let u = (s - mean[w]) / sd[w];
        if u > best {
            best = u;
            best_w = w;
        }
    }
    (best, best_w)
}

/// Per-width mean / sd of the calibration scan statistics, and the
/// leave-one-out combined statistic of every calibration curve.
fn calibrate_scan(by_width: &FdMatrix) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let (n, nw) = by_width.shape();
    let (mean, ss) = pointwise_moments(by_width);
    let sd_raw: Vec<f64> = ss.iter().map(|&v| (v / (n as f64 - 1.0)).sqrt()).collect();
    let floors: Vec<f64> = sd_raw
        .iter()
        .zip(&mean)
        .map(|(&s, &a)| 1e-12 * (s + a.abs()).max(f64::MIN_POSITIVE))
        .collect();
    let mut stats = vec![(0.0, 0); nw];
    let mut loo_mean = vec![0.0; nw];
    let mut loo_sd = vec![0.0; nw];
    let combined = (0..n)
        .map(|i| {
            for w in 0..nw {
                let v = by_width[(i, w)];
                stats[w] = (v, 0);
                (loo_mean[w], loo_sd[w]) = loo_mean_sd(mean[w], ss[w], v, n, floors[w]);
            }
            combine_widths(&stats, &loo_mean, &loo_sd).0
        })
        .collect();
    let sd = sd_raw
        .iter()
        .zip(&floors)
        .map(|(&s, &f)| s.max(f))
        .collect();
    (mean, sd, combined)
}

/// Conformal order statistic: the `k`-th smallest value, `k = ⌈(n+1)(1−α)⌉`.
fn conformal_limit(values: &[f64], k: usize) -> f64 {
    let mut v = values.to_vec();
    v.sort_by(f64::total_cmp);
    v[k - 1]
}

fn check_finite(data: &FdMatrix, parameter: &'static str) -> Result<(), FdarError> {
    if let Some(pos) = data.as_slice().iter().position(|v| !v.is_finite()) {
        let n = data.nrows();
        return Err(FdarError::InvalidParameter {
            parameter,
            message: format!(
                "non-finite value at row {}, column {}; local residual monitoring requires complete finite curves",
                pos % n,
                pos / n
            ),
        });
    }
    Ok(())
}

/// Validate and resolve the window widths.
fn resolve_widths(widths: &[usize], m: usize) -> Result<Vec<usize>, FdarError> {
    if widths.is_empty() {
        let max_w = (m / 4).max(1);
        let mut out = Vec::new();
        let mut w = 1;
        while w <= max_w {
            out.push(w);
            w *= 2;
        }
        return Ok(out);
    }
    if let Some(&bad) = widths.iter().find(|&&w| w == 0 || w > m) {
        return Err(FdarError::InvalidParameter {
            parameter: "widths",
            message: format!("window width {bad} must lie in 1..={m} (number of grid points)"),
        });
    }
    let mut out = widths.to_vec();
    out.sort_unstable();
    out.dedup();
    Ok(out)
}

/// Conformal rank `k`, checking that the calibration set is large enough.
fn conformal_rank(n_cal: usize, alpha: f64) -> Result<usize, FdarError> {
    let k = crate::conformal::ceil_rank((n_cal as f64 + 1.0) * (1.0 - alpha));
    if n_cal < 3 || k > n_cal {
        return Err(FdarError::InvalidDimension {
            parameter: "data",
            expected: format!(
                "a calibration set with at least max(3, ⌈(n_cal + 1)(1 − α)⌉) curves for alpha = {alpha}"
            ),
            actual: format!("{n_cal} calibration curves"),
        });
    }
    Ok(k.max(1))
}

fn validate_local_config(local: &LocalResidualConfig) -> Result<(), FdarError> {
    if local.alpha.is_nan() || local.alpha <= 0.0 || local.alpha >= 1.0 {
        return Err(FdarError::InvalidParameter {
            parameter: "alpha",
            message: format!("alpha must lie in (0, 1), got {}", local.alpha),
        });
    }
    Ok(())
}

/// Leave-one-out calibration statistics: `(sup, per-width matrix)`.
fn calibration_stats(
    res: &FdMatrix,
    mean: &[f64],
    ss: &[f64],
    floor: f64,
    widths: &[usize],
    dir: ScanDirection,
) -> (Vec<f64>, FdMatrix) {
    let (n, m) = res.shape();
    let mut sup = Vec::with_capacity(n);
    let mut by_width = FdMatrix::zeros(n, widths.len());
    let mut z = vec![0.0; m];
    for i in 0..n {
        for j in 0..m {
            let r = res[(i, j)];
            let (mu, sd) = loo_mean_sd(mean[j], ss[j], r, n, floor);
            z[j] = (r - mu) / sd;
        }
        let cs = curve_stats(&z, widths, dir);
        sup.push(cs.sup);
        for (w, &(s, _)) in cs.by_width.iter().enumerate() {
            by_width[(i, w)] = s;
        }
    }
    (sup, by_width)
}

/// Build a local residual (sup / scan) chart from Phase I data.
///
/// Builds the usual SPE / T² chart with [`spm_phase1`] (returned unchanged in
/// [`LocalResidualChart::spm`]) and calibrates the local statistics on the
/// out-of-sample residuals of its calibration curves, with leave-one-out
/// standardisation and conformal order-statistic limits (see the
/// [module documentation](self)).
///
/// # Arguments
/// * `data` - In-control functional data (n × m)
/// * `argvals` - Grid points (length m)
/// * `config` - SPM configuration (FPCA, split, seed)
/// * `local` - Local statistic configuration (widths, direction, alpha)
///
/// # Errors
///
/// * [`FdarError::InvalidParameter`] if `data` contains a non-finite value,
///   `alpha` is outside `(0, 1)` or a width is outside `1..=m`.
/// * [`FdarError::InvalidDimension`] if the calibration set has fewer than
///   `max(3, ⌈(n_cal + 1)(1 − α)⌉)` curves, or from [`spm_phase1`].
/// * [`FdarError::ComputationFailed`] if all calibration residuals are zero.
///
/// # Example
/// ```
/// use fdars_core::matrix::FdMatrix;
/// use fdars_core::spm::phase::SpmConfig;
/// use fdars_core::spm::local_residual::{spm_local_phase1, LocalResidualConfig};
/// let (n, m) = (60, 40);
/// let mut vals = vec![0.0; n * m];
/// for i in 0..n {
///     for j in 0..m {
///         let t = j as f64 / (m - 1) as f64;
///         let noise = ((i * 31 + j * 17) % 23) as f64 / 23.0 - 0.5;
///         vals[i + j * n] = (i as f64 * 0.37).sin() * (6.0 * t).sin() + 0.1 * noise;
///     }
/// }
/// let data = FdMatrix::from_column_major(vals, n, m).unwrap();
/// let argvals: Vec<f64> = (0..m).map(|j| j as f64 / (m - 1) as f64).collect();
/// let mut config = SpmConfig::default();
/// config.ncomp = 2;
/// let chart = spm_local_phase1(&data, &argvals, &config, &LocalResidualConfig::default()).unwrap();
/// assert_eq!(chart.widths, vec![1, 2, 4, 8]);
/// assert!(chart.false_alarm_rate <= 0.05);
/// assert!(chart.scan_limit.ucl.is_finite());
/// ```
#[must_use = "expensive computation whose result should not be discarded"]
pub fn spm_local_phase1(
    data: &FdMatrix,
    argvals: &[f64],
    config: &SpmConfig,
    local: &LocalResidualConfig,
) -> Result<LocalResidualChart, FdarError> {
    validate_local_config(local)?;
    check_finite(data, "data")?;
    let (n, m) = data.shape();
    let spm = spm_phase1(data, argvals, config)?;
    let widths = resolve_widths(&local.widths, m)?;

    // Same deterministic split as spm_phase1 → the chart's calibration curves.
    let (_, cal_idx) = split_indices(n, config.tuning_fraction, config.seed);
    let cal_data = crate::cv::subset_rows(data, &cal_idx);
    let n_cal = cal_data.nrows();
    let k = conformal_rank(n_cal, local.alpha)?;

    let res = fpca_residuals(&spm.fpca, spm.eigenvalues.len(), &cal_data)?;
    let (mean, ss) = pointwise_moments(&res);
    let sd_raw: Vec<f64> = ss
        .iter()
        .map(|&s| (s / (n_cal as f64 - 1.0)).sqrt())
        .collect();
    let sd_scale = sd_raw.iter().sum::<f64>() / m as f64;
    if sd_scale.is_nan() || sd_scale <= 0.0 {
        return Err(FdarError::ComputationFailed {
            operation: "spm_local_phase1",
            detail: "all calibration residuals are zero (FPCA reconstructs the data exactly); \
                     reduce ncomp"
                .to_string(),
        });
    }
    let floor = 1e-8 * sd_scale;
    let residual_sd: Vec<f64> = sd_raw.iter().map(|&s| s.max(floor)).collect();

    let (sup_phase1, scan_by_width_phase1) =
        calibration_stats(&res, &mean, &ss, floor, &widths, local.direction);
    let (scan_width_mean, scan_width_sd, scan_phase1) = calibrate_scan(&scan_by_width_phase1);

    let false_alarm_rate = (n_cal + 1 - k) as f64 / (n_cal as f64 + 1.0);
    let sup_limit = ControlLimit {
        ucl: conformal_limit(&sup_phase1, k),
        alpha: local.alpha,
        description: format!(
            "conformal order statistic {k}/{n_cal} of leave-one-out sup |z| (false-alarm rate {false_alarm_rate:.4})"
        ),
    };
    let scan_limit = ControlLimit {
        ucl: conformal_limit(&scan_phase1, k),
        alpha: local.alpha,
        description: format!(
            "conformal order statistic {k}/{n_cal} of leave-one-out standardised max scan over widths {widths:?} (false-alarm rate {false_alarm_rate:.4})"
        ),
    };

    Ok(LocalResidualChart {
        spm,
        config: local.clone(),
        widths,
        residual_mean: mean,
        residual_sd,
        sup_phase1,
        scan_by_width_phase1,
        scan_phase1,
        scan_width_mean,
        scan_width_sd,
        sup_limit,
        scan_limit,
        false_alarm_rate,
        arl0: 1.0 / false_alarm_rate,
    })
}

/// Monitor new curves with the local residual (sup / scan) statistics.
///
/// Also runs [`spm_monitor`] on the embedded SPE / T² chart (returned
/// unchanged in [`LocalResidualMonitorResult::spm`]).
///
/// # Arguments
/// * `chart` - Chart from [`spm_local_phase1`]
/// * `new_data` - New functional observations (n_new × m)
/// * `argvals` - Grid points (length m)
///
/// `argvals` must be the grid of the fit. Only its length is checked: another grid with as many points
/// gives wrong results. Move curves on another grid to that of the fit with
/// [`FitGrid::curves_on_fit_grid`](crate::fit_grid::FitGrid::curves_on_fit_grid).
///
/// # Errors
///
/// * [`FdarError::InvalidDimension`] if `new_data` or `argvals` do not match
///   the chart's grid size.
/// * [`FdarError::InvalidParameter`] if `new_data` contains a non-finite value.
///
/// # Example
/// ```
/// use fdars_core::matrix::FdMatrix;
/// use fdars_core::spm::phase::SpmConfig;
/// use fdars_core::spm::local_residual::{spm_local_monitor, spm_local_phase1, LocalResidualConfig};
/// let (n, m) = (60, 40);
/// let curve = |i: usize, j: usize| {
///     let t = j as f64 / (m - 1) as f64;
///     let noise = ((i * 31 + j * 17) % 23) as f64 / 23.0 - 0.5;
///     (i as f64 * 0.37).sin() * (6.0 * t).sin() + 0.1 * noise
/// };
/// let mut vals = vec![0.0; n * m];
/// for i in 0..n { for j in 0..m { vals[i + j * n] = curve(i, j); } }
/// let data = FdMatrix::from_column_major(vals, n, m).unwrap();
/// let argvals: Vec<f64> = (0..m).map(|j| j as f64 / (m - 1) as f64).collect();
/// let mut config = SpmConfig::default();
/// config.ncomp = 2;
/// let chart = spm_local_phase1(&data, &argvals, &config, &LocalResidualConfig::default()).unwrap();
///
/// // A new curve with a short, deep dip at grid points 20..=22.
/// let mut new_vals: Vec<f64> = (0..m).map(|j| curve(7, j)).collect();
/// for v in &mut new_vals[20..23] { *v -= 2.0; }
/// let new_data = FdMatrix::from_column_major(new_vals, 1, m).unwrap();
/// let res = spm_local_monitor(&chart, &new_data, &argvals).unwrap();
/// assert!(res.scan_alarm[0]);
/// assert!(res.scan_start[0] <= 22 && res.scan_end[0] >= 20);
/// assert!((20..=22).contains(&res.sup_argmax[0]));
/// ```
#[must_use = "monitoring result should not be discarded"]
pub fn spm_local_monitor(
    chart: &LocalResidualChart,
    new_data: &FdMatrix,
    argvals: &[f64],
) -> Result<LocalResidualMonitorResult, FdarError> {
    let m = chart.residual_mean.len();
    if new_data.ncols() != m {
        return Err(FdarError::InvalidDimension {
            parameter: "new_data",
            expected: format!("{m} columns"),
            actual: format!("{} columns", new_data.ncols()),
        });
    }
    if argvals.len() != m {
        return Err(FdarError::InvalidDimension {
            parameter: "argvals",
            expected: format!("{m}"),
            actual: format!("{}", argvals.len()),
        });
    }
    check_finite(new_data, "new_data")?;
    let spm = spm_monitor(&chart.spm, new_data, argvals)?;

    let n_new = new_data.nrows();
    let mut z_mat = fpca_residuals(&chart.spm.fpca, chart.spm.eigenvalues.len(), new_data)?;
    for j in 0..m {
        let (mu, sd) = (chart.residual_mean[j], chart.residual_sd[j]);
        for v in z_mat.column_mut(j) {
            *v = (*v - mu) / sd;
        }
    }

    let nw = chart.widths.len();
    let mut out = MonitorAccumulator::new(n_new, nw);
    let mut z = vec![0.0; m];
    for i in 0..n_new {
        z_mat.row_to_buf(i, &mut z);
        let cs = curve_stats(&z, &chart.widths, chart.config.direction);
        let (t, w_idx) = combine_widths(&cs.by_width, &chart.scan_width_mean, &chart.scan_width_sd);
        out.push(i, &cs, t, w_idx, &chart.widths);
    }

    let sup_limit = chart.sup_limit.ucl;
    let scan_limit = chart.scan_limit.ucl;
    Ok(LocalResidualMonitorResult {
        spm,
        standardized_residuals: z_mat,
        sup_alarm: out.sup.iter().map(|&s| s > sup_limit).collect(),
        sup_stat: out.sup,
        sup_limit,
        sup_argmax: out.sup_idx,
        scan_alarm: out.scan.iter().map(|&s| s > scan_limit).collect(),
        scan_stat: out.scan,
        scan_limit,
        scan_width: out.width,
        scan_start: out.start,
        scan_end: out.end,
        scan_by_width: out.by_width,
    })
}

/// Collects per-curve outputs of [`spm_local_monitor`].
struct MonitorAccumulator {
    sup: Vec<f64>,
    sup_idx: Vec<usize>,
    scan: Vec<f64>,
    width: Vec<usize>,
    start: Vec<usize>,
    end: Vec<usize>,
    by_width: FdMatrix,
}

impl MonitorAccumulator {
    fn new(n: usize, nw: usize) -> Self {
        Self {
            sup: Vec::with_capacity(n),
            sup_idx: Vec::with_capacity(n),
            scan: Vec::with_capacity(n),
            width: Vec::with_capacity(n),
            start: Vec::with_capacity(n),
            end: Vec::with_capacity(n),
            by_width: FdMatrix::zeros(n, nw),
        }
    }

    fn push(&mut self, i: usize, cs: &CurveStats, t: f64, w_idx: usize, widths: &[usize]) {
        self.sup.push(cs.sup);
        self.sup_idx.push(cs.sup_idx);
        self.scan.push(t);
        let w = widths[w_idx];
        let start = cs.by_width[w_idx].1;
        self.width.push(w);
        self.start.push(start);
        self.end.push(start + w - 1);
        for (k, &(s, _)) in cs.by_width.iter().enumerate() {
            self.by_width[(i, k)] = s;
        }
    }
}

#[cfg(test)]
#[path = "local_residual_tests.rs"]
mod tests;
