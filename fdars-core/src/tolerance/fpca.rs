use super::helpers::{build_band, normal_quantile, percentile_sorted, pointwise_mean_std};
use super::BandType;
use super::ToleranceBand;
use crate::error::FdarError;
use crate::grid::{unit_grid, validate_argvals};
use crate::iter_maybe_parallel;
use crate::matrix::FdMatrix;
use crate::regression::fdata_to_pc;
use rand::prelude::*;
use rand_distr::StandardNormal;
#[cfg(feature = "parallel")]
use rayon::iter::ParallelIterator;

// ─── FPCA + Bootstrap Tolerance Band ────────────────────────────────────────

/// Per-component score statistics needed for bootstrap sampling.
pub(super) struct ScoreStats {
    pub(super) means: Vec<f64>,
    pub(super) stds: Vec<f64>,
}

/// Compute per-component score mean and std from FPCA results.
pub(super) fn compute_score_stats(scores: &FdMatrix, n: usize) -> ScoreStats {
    let ncomp = scores.ncols();
    let mut means = vec![0.0; ncomp];
    let mut stds = vec![0.0; ncomp];
    for k in 0..ncomp {
        let col = scores.column(k);
        let mean = col.iter().sum::<f64>() / n as f64;
        means[k] = mean;
        let var = col.iter().map(|&v| (v - mean) * (v - mean)).sum::<f64>() / (n as f64 - 1.0);
        stds[k] = var.sqrt();
    }
    // The spread of components without variance: too small to change the bands.
    let limit = zero_limit(&stds);
    for s in &mut stds {
        *s = s.max(limit);
    }
    ScoreStats { means, stds }
}

/// Standard deviations below this limit count as 0: 1e-15, or 1e-8 times the largest of them if that is lower, because
/// the curves have very small units.
fn zero_limit(stds: &[f64]) -> f64 {
    let largest = stds.iter().copied().fold(0.0, f64::max);
    if largest > 0.0 {
        (1e-8 * largest).clamp(f64::MIN_POSITIVE, 1e-15)
    } else {
        1e-15
    }
}

/// Sample a single bootstrap curve from FPCA model.
pub(super) fn sample_bootstrap_curve(
    rng: &mut StdRng,
    mean: &[f64],
    rotation: &FdMatrix,
    stats: &ScoreStats,
    curve: &mut [f64],
) {
    let m = mean.len();
    let ncomp = stats.means.len();
    curve[..m].copy_from_slice(&mean[..m]);
    for k in 0..ncomp {
        let z: f64 = rng.sample(StandardNormal);
        let score = stats.means[k] + stats.stds[k] * z;
        for j in 0..m {
            curve[j] += score * rotation[(j, k)];
        }
    }
}

/// Pointwise bootstrap: collect per-point std across bootstrap replicates.
fn fpca_pointwise_boot(
    fpca: &crate::regression::FpcaResult,
    stats: &ScoreStats,
    n: usize,
    m: usize,
    nb: usize,
    coverage: f64,
    seed: u64,
) -> ToleranceBand {
    let boot_stds: Vec<Vec<f64>> = iter_maybe_parallel!(0..nb)
        .map(|b| {
            let mut rng = crate::helpers::seed_for_thread(seed, b);
            let mut curve = vec![0.0; m];
            let mut sum = vec![0.0; m];
            let mut sum_sq = vec![0.0; m];
            for _ in 0..n {
                sample_bootstrap_curve(&mut rng, &fpca.mean, &fpca.rotation, stats, &mut curve);
                for j in 0..m {
                    sum[j] += curve[j];
                    sum_sq[j] += curve[j] * curve[j];
                }
            }
            let nf = n as f64;
            (0..m)
                .map(|j| (sum_sq[j] / nf - (sum[j] / nf).powi(2)).max(0.0).sqrt())
                .collect::<Vec<f64>>()
        })
        .collect();

    let z = normal_quantile((1.0 + coverage) / 2.0);
    let center = fpca.mean.clone();
    let mut half_width = vec![0.0; m];
    for j in 0..m {
        let mut stds_j: Vec<f64> = boot_stds.iter().map(|s| s[j]).collect();
        let pct = percentile_sorted(&mut stds_j, coverage);
        half_width[j] = z * pct;
    }
    build_band(center, half_width)
}

/// Points where the curves differ by more than rounding errors.
fn varying_points(center: &[f64], stds: &[f64]) -> Vec<usize> {
    let largest = stds.iter().copied().fold(0.0, f64::max);
    (0..stds.len())
        .filter(|&j| stds[j] > (1e-12 * largest).max(1e-14 * center[j].abs()))
        .collect()
}

/// Simultaneous bootstrap: compute sup-norm scaling factor.
///
/// Points where all curves are equal do not count: the band has no width there, and their deviations are rounding errors.
fn fpca_simultaneous_boot(
    data: &FdMatrix,
    fpca: &crate::regression::FpcaResult,
    stats: &ScoreStats,
    n: usize,
    m: usize,
    nb: usize,
    coverage: f64,
    seed: u64,
) -> ToleranceBand {
    let (center, data_std) = pointwise_mean_std(data);
    let points = varying_points(&center, &data_std);

    let mut sup_norms: Vec<f64> = iter_maybe_parallel!(0..nb)
        .map(|b| {
            let mut rng = crate::helpers::seed_for_thread(seed, b);
            let mut max_dev = 0.0_f64;
            let mut curve = vec![0.0; m];
            for _ in 0..n {
                sample_bootstrap_curve(&mut rng, &fpca.mean, &fpca.rotation, stats, &mut curve);
                let dev = points
                    .iter()
                    .map(|&j| (curve[j] - center[j]).abs() / data_std[j])
                    .fold(0.0_f64, f64::max);
                max_dev = max_dev.max(dev);
            }
            max_dev
        })
        .collect();

    let k_factor = percentile_sorted(&mut sup_norms, coverage);
    let half_width: Vec<f64> = data_std.iter().map(|&s| k_factor * s).collect();
    build_band(center, half_width)
}

/// Compute a tolerance band via FPCA and bootstrap.
///
/// Decomposes the data using functional PCA, then uses a parametric bootstrap
/// on PC scores to estimate the band width.
///
/// The curves are assumed to be observed on a uniform grid on `[0, 1]`. The band does not depend
/// on the length of the domain, but on a non-uniform grid the retained components differ; use
/// [`fpca_tolerance_band_with_argvals`] there.
///
/// # Arguments
/// * `data` — Functional data matrix (n observations x m evaluation points)
/// * `ncomp` — Number of principal components to retain
/// * `nb` — Number of bootstrap replicates
/// * `coverage` — Target coverage probability (e.g., 0.95)
/// * `band_type` — [`BandType::Pointwise`] or [`BandType::Simultaneous`]
/// * `seed` — Random seed for reproducibility
///
/// # Returns
/// `Ok(ToleranceBand)` on success, or `Err(FdarError)` if inputs are invalid or FPCA fails.
///
/// # Errors
///
/// Returns [`FdarError::InvalidDimension`] if `data` has fewer than 3 rows
/// or zero columns.
/// Returns [`FdarError::InvalidParameter`] if `ncomp` is zero, `nb` is zero,
/// or `coverage` is not in the open interval (0, 1).
/// Returns [`FdarError::ComputationFailed`] if the underlying FPCA fails.
///
/// # Examples
///
/// ```
/// use fdars_core::simulation::{sim_fundata, EFunType, EValType};
/// use fdars_core::tolerance::{fpca_tolerance_band, BandType};
///
/// let t: Vec<f64> = (0..50).map(|i| i as f64 / 49.0).collect();
/// let data = sim_fundata(30, &t, 5, EFunType::Fourier, EValType::Exponential, Some(42));
///
/// let band = fpca_tolerance_band(&data, 3, 100, 0.95, BandType::Pointwise, 42).unwrap();
/// assert_eq!(band.lower.len(), 50);
/// assert!(band.lower.iter().zip(band.upper.iter()).all(|(l, u)| l < u));
/// ```
#[must_use = "expensive computation whose result should not be discarded"]
pub fn fpca_tolerance_band(
    data: &FdMatrix,
    ncomp: usize,
    nb: usize,
    coverage: f64,
    band_type: BandType,
    seed: u64,
) -> Result<ToleranceBand, FdarError> {
    fpca_tolerance_band_with_argvals(
        data,
        &unit_grid(data.ncols()),
        ncomp,
        nb,
        coverage,
        band_type,
        seed,
    )
}

/// [`fpca_tolerance_band`] for curves observed on the grid `argvals`.
///
/// `argvals` are the m evaluation points; the other arguments are those of [`fpca_tolerance_band`],
/// which this function reproduces bit for bit on the uniform grid on `[0, 1]`.
///
/// # Errors
///
/// In addition to the errors of [`fpca_tolerance_band`], returns [`FdarError::InvalidDimension`] if
/// `argvals.len() != m` and [`FdarError::InvalidParameter`] if `argvals` is not finite and
/// strictly increasing.
#[must_use = "expensive computation whose result should not be discarded"]
pub fn fpca_tolerance_band_with_argvals(
    data: &FdMatrix,
    argvals: &[f64],
    ncomp: usize,
    nb: usize,
    coverage: f64,
    band_type: BandType,
    seed: u64,
) -> Result<ToleranceBand, FdarError> {
    let (n, m) = data.shape();
    if n < 3 || m == 0 {
        return Err(FdarError::InvalidDimension {
            parameter: "data",
            expected: "at least 3 rows and 1 column".to_string(),
            actual: format!("{n} x {m}"),
        });
    }
    if ncomp == 0 {
        return Err(FdarError::InvalidParameter {
            parameter: "ncomp",
            message: "must be >= 1".to_string(),
        });
    }
    if nb == 0 {
        return Err(FdarError::InvalidParameter {
            parameter: "nb",
            message: "must be >= 1".to_string(),
        });
    }
    if coverage <= 0.0 || coverage >= 1.0 {
        return Err(FdarError::InvalidParameter {
            parameter: "coverage",
            message: format!("must be in (0, 1), got {coverage}"),
        });
    }

    validate_argvals(argvals, m)?;
    fpca_tolerance_band_with_model(data, argvals, ncomp, nb, coverage, band_type, seed)
        .map(|(band, _model)| band)
}

/// Gaussian FPC-score model fitted by [`fpca_tolerance_band`].
///
/// Curves are drawn as `fpca.mean + Σ_k s_k φ_k` with independent
/// `s_k ~ N(stats.means[k], stats.stds[k]²)` (see `sample_bootstrap_curve`).
pub(super) struct FpcaScoreModel {
    pub(super) fpca: crate::regression::FpcaResult,
    pub(super) stats: ScoreStats,
}

/// [`fpca_tolerance_band`] that also returns the fitted score model.
///
/// The caller must have validated the inputs (`n >= 3`, `m >= 1`, `ncomp >= 1`,
/// `nb >= 1`, `coverage` in (0, 1), a valid grid). The band is bit-identical to
/// [`fpca_tolerance_band`]'s.
pub(super) fn fpca_tolerance_band_with_model(
    data: &FdMatrix,
    argvals: &[f64],
    ncomp: usize,
    nb: usize,
    coverage: f64,
    band_type: BandType,
    seed: u64,
) -> Result<(ToleranceBand, FpcaScoreModel), FdarError> {
    let (n, m) = data.shape();
    let fpca = fdata_to_pc(data, ncomp, argvals)?;
    let stats = compute_score_stats(&fpca.scores, n);

    let band = match band_type {
        BandType::Pointwise => fpca_pointwise_boot(&fpca, &stats, n, m, nb, coverage, seed),
        BandType::Simultaneous => {
            fpca_simultaneous_boot(data, &fpca, &stats, n, m, nb, coverage, seed)
        }
    };
    Ok((band, FpcaScoreModel { fpca, stats }))
}
