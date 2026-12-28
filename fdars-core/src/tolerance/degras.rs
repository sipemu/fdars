use super::helpers::{build_band, percentile_sorted};
use super::{MultiplierDistribution, ToleranceBand};
use crate::error::FdarError;
use crate::fdata::mean_1d;
use crate::iter_maybe_parallel;
use crate::matrix::FdMatrix;
use crate::smoothing::local_polynomial;
use rand::prelude::*;
use rand_distr::StandardNormal;
#[cfg(feature = "parallel")]
use rayon::iter::ParallelIterator;

// ─── SCB for the Mean (Degras) ──────────────────────────────────────────────

/// Raise standard deviations or errors that are 0 (points where all curves are equal), so that they can be divided by.
///
/// The limit is 1e-15, or 1e-15 times the largest of them if they are small, because the curves have small units.
pub(super) fn raise_zeros(mut sigma: Vec<f64>) -> Vec<f64> {
    let largest = sigma.iter().copied().fold(0.0, f64::max);
    let limit = if largest > 0.0 && largest <= 1e-5 {
        (1e-15 * largest).max(f64::MIN_POSITIVE)
    } else {
        1e-15
    };
    for s in &mut sigma {
        *s = s.max(limit);
    }
    sigma
}

/// Compute pointwise residual standard deviation (using n-1 divisor to match R's sd()), see [`raise_zeros`].
pub(super) fn residual_sigma(data: &FdMatrix, center: &[f64], n: usize, m: usize) -> Vec<f64> {
    let nf_minus1 = (n as f64 - 1.0).max(1.0);
    let sigma = (0..m)
        .map(|j| {
            let var: f64 = (0..n).map(|i| (data[(i, j)] - center[j]).powi(2)).sum();
            (var / nf_minus1).sqrt()
        })
        .collect();
    raise_zeros(sigma)
}

/// Generate n multiplier weights for Degras bootstrap.
pub(super) fn generate_multiplier_weights(
    rng: &mut StdRng,
    n: usize,
    multiplier: MultiplierDistribution,
) -> Vec<f64> {
    (0..n)
        .map(|_| match multiplier {
            MultiplierDistribution::Gaussian => rng.sample::<f64, _>(StandardNormal),
            MultiplierDistribution::Rademacher => {
                if rng.gen_bool(0.5) {
                    1.0
                } else {
                    -1.0
                }
            }
        })
        .collect()
}

/// Compute a simultaneous confidence band for the mean function (Degras method).
///
/// Uses a multiplier bootstrap to estimate the critical value for a
/// simultaneous confidence band around the mean.
///
/// # Arguments
/// * `data` — Functional data matrix (n x m)
/// * `argvals` — Evaluation points (length m)
/// * `bandwidth` — Kernel bandwidth for local polynomial smoothing
/// * `nb` — Number of bootstrap replicates
/// * `confidence` — Confidence level (e.g., 0.95)
/// * `multiplier` — [`MultiplierDistribution::Gaussian`] or [`MultiplierDistribution::Rademacher`]
///
/// # Returns
/// `Ok(ToleranceBand)` on success, or `Err(FdarError)` if inputs are invalid.
///
/// # Errors
///
/// Returns [`FdarError::InvalidDimension`] if `data` has fewer than 3 rows,
/// zero columns, or if `argvals` length does not match the number of columns.
/// Returns [`FdarError::InvalidParameter`] if `bandwidth` is not positive,
/// `nb` is zero, or `confidence` is not in the open interval (0, 1).
///
/// # Examples
///
/// ```
/// use fdars_core::simulation::{sim_fundata, EFunType, EValType};
/// use fdars_core::tolerance::{scb_mean_degras, MultiplierDistribution};
///
/// let t: Vec<f64> = (0..50).map(|i| i as f64 / 49.0).collect();
/// let data = sim_fundata(50, &t, 5, EFunType::Fourier, EValType::Exponential, Some(42));
///
/// let band = scb_mean_degras(&data, &t, 0.15, 200, 0.95, MultiplierDistribution::Gaussian).unwrap();
/// assert_eq!(band.center.len(), 50);
/// assert!(band.lower.iter().zip(band.upper.iter()).all(|(l, u)| l < u));
/// ```
pub fn scb_mean_degras(
    data: &FdMatrix,
    argvals: &[f64],
    bandwidth: f64,
    nb: usize,
    confidence: f64,
    multiplier: MultiplierDistribution,
) -> Result<ToleranceBand, FdarError> {
    scb_mean_degras_with_critical(data, argvals, bandwidth, nb, confidence, multiplier)
        .map(|(band, _)| band)
}

/// [`scb_mean_degras`] that also returns the bootstrap critical value `c`
/// (the `confidence`-quantile of the sup statistic), so that
/// `half_width[j] = c · σ̂(t_j) / √n`.
pub(crate) fn scb_mean_degras_with_critical(
    data: &FdMatrix,
    argvals: &[f64],
    bandwidth: f64,
    nb: usize,
    confidence: f64,
    multiplier: MultiplierDistribution,
) -> Result<(ToleranceBand, f64), FdarError> {
    let (n, m) = data.shape();
    if n < 3 || m == 0 {
        return Err(FdarError::InvalidDimension {
            parameter: "data",
            expected: "at least 3 rows and 1 column".to_string(),
            actual: format!("{n} x {m}"),
        });
    }
    if argvals.len() != m {
        return Err(FdarError::InvalidDimension {
            parameter: "argvals",
            expected: format!("length {m} (matching data columns)"),
            actual: format!("length {}", argvals.len()),
        });
    }
    if bandwidth <= 0.0 {
        return Err(FdarError::InvalidParameter {
            parameter: "bandwidth",
            message: format!("must be positive, got {bandwidth}"),
        });
    }
    if nb == 0 {
        return Err(FdarError::InvalidParameter {
            parameter: "nb",
            message: "must be >= 1".to_string(),
        });
    }
    if confidence <= 0.0 || confidence >= 1.0 {
        return Err(FdarError::InvalidParameter {
            parameter: "confidence",
            message: format!("must be in (0, 1), got {confidence}"),
        });
    }

    let raw_mean = mean_1d(data);
    let center = local_polynomial(argvals, &raw_mean, argvals, bandwidth, 1, "epanechnikov")?;
    let sigma_hat = residual_sigma(data, &center, n, m);

    let sqrt_n = (n as f64).sqrt();
    let mut sup_stats: Vec<f64> = iter_maybe_parallel!(0..nb)
        .map(|b| {
            let mut rng = StdRng::seed_from_u64(42 + b as u64);
            let weights = generate_multiplier_weights(&mut rng, n, multiplier);
            (0..m)
                .map(|j| {
                    let z: f64 = (0..n)
                        .map(|i| weights[i] * (data[(i, j)] - center[j]))
                        .sum::<f64>()
                        / (sqrt_n * sigma_hat[j]);
                    z.abs()
                })
                .fold(0.0_f64, f64::max)
        })
        .collect();

    let c = percentile_sorted(&mut sup_stats, confidence);
    let half_width: Vec<f64> = sigma_hat.iter().map(|&s| c * s / sqrt_n).collect();

    Ok((build_band(center, half_width), c))
}

/// Like [`scb_mean_degras_with_critical`] for the difference of the means of two independent samples of any size:
/// `half_width = c · sqrt(σ̂_a² / n_a + σ̂_b² / n_b)`, with multipliers for the curves of both samples.
pub(crate) fn scb_mean_difference_with_critical(
    data_a: &FdMatrix,
    data_b: &FdMatrix,
    argvals: &[f64],
    bandwidth: f64,
    nb: usize,
    confidence: f64,
    multiplier: MultiplierDistribution,
) -> Result<(ToleranceBand, f64), FdarError> {
    let m = argvals.len();
    // Each band is only needed for its center and the checks of the arguments, so one replicate is enough.
    let one = nb.min(1);
    let (band_a, _) =
        scb_mean_degras_with_critical(data_a, argvals, bandwidth, one, confidence, multiplier)?;
    let (band_b, _) =
        scb_mean_degras_with_critical(data_b, argvals, bandwidth, one, confidence, multiplier)?;
    let samples = [(data_a, &band_a.center), (data_b, &band_b.center)];
    let mut variance = vec![0.0; m];
    for (data, center) in samples {
        let n = data.nrows();
        for (v, s) in variance.iter_mut().zip(residual_sigma(data, center, n, m)) {
            *v += s * s / n as f64;
        }
    }
    let se: Vec<f64> = variance.iter().map(|v| v.sqrt()).collect();

    let mut sup_stats: Vec<f64> = iter_maybe_parallel!(0..nb)
        .map(|b| {
            let mut rng = StdRng::seed_from_u64(42 + b as u64);
            let weights =
                samples.map(|(d, _)| generate_multiplier_weights(&mut rng, d.nrows(), multiplier));
            let mean = |s: usize, j: usize| {
                let (data, center) = samples[s];
                let sum: f64 = data
                    .column(j)
                    .iter()
                    .zip(&weights[s])
                    .map(|(x, w)| w * (x - center[j]))
                    .sum();
                sum / data.nrows() as f64
            };
            (0..m)
                .map(|j| ((mean(0, j) - mean(1, j)) / se[j]).abs())
                .fold(0.0_f64, f64::max)
        })
        .collect();
    let c = percentile_sorted(&mut sup_stats, confidence);
    let center = band_a.center.iter().zip(&band_b.center);
    let center = center.map(|(a, b)| a - b).collect();
    let half_width = se.iter().map(|s| c * s).collect();
    Ok((build_band(center, half_width), c))
}
