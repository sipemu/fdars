//! Warping function statistics: mean, variance, confidence bands.
//!
//! After elastic alignment, the warping functions contain information about
//! phase variation. This module provides summary statistics and uncertainty
//! quantification for sets of warping functions.

use super::checks::check_alignment_grid;
use crate::error::FdarError;
use crate::linalg::check_finite_input;
use crate::matrix::FdMatrix;
use crate::warp_grid::WarpGrid;
use crate::warping::{
    exp_map_sphere, inner_product_l2, inv_exp_map_sphere, l2_norm_l2, psi_to_gam,
};

/// Statistics computed on a set of warping functions.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct WarpStatistics {
    /// Pointwise mean warp (length m).
    pub mean: Vec<f64>,
    /// Pointwise variance (length m).
    pub variance: Vec<f64>,
    /// Pointwise standard deviation (length m).
    pub std_dev: Vec<f64>,
    /// Lower confidence band (length m).
    pub lower_band: Vec<f64>,
    /// Upper confidence band (length m).
    pub upper_band: Vec<f64>,
    /// Karcher mean warp on the Hilbert sphere (length m).
    pub karcher_mean_warp: Vec<f64>,
    /// Per-warp geodesic distances from the Karcher mean (length n). For the distances from the identity see
    /// [`warp_complexity`](super::warp_complexity).
    pub geodesic_distances: Vec<f64>,
}

/// Inverse normal CDF (probit) via rational approximation (Abramowitz & Stegun 26.2.23).
fn normal_quantile(p: f64) -> f64 {
    const C0: f64 = 2.515_517;
    const C1: f64 = 0.802_853;
    const C2: f64 = 0.010_328;
    const D1: f64 = 1.432_788;
    const D2: f64 = 0.189_269;
    const D3: f64 = 0.001_308;

    if p <= 0.0 || p >= 1.0 {
        return f64::NAN;
    }
    if (p - 0.5).abs() < 1e-15 {
        return 0.0;
    }

    let (sign, q) = if p < 0.5 { (-1.0, 1.0 - p) } else { (1.0, p) };
    let t = (-2.0 * (1.0 - q).ln()).sqrt();
    let numerator = C0 + C1 * t + C2 * t * t;
    let denominator = 1.0 + D1 * t + D2 * t * t + D3 * t * t * t;
    sign * (t - numerator / denominator)
}

/// Compute summary statistics for a set of warping functions.
///
/// Given an n x m matrix of warping functions (one per row) and the common
/// evaluation grid, computes pointwise statistics, confidence bands, the
/// Karcher mean warp on the Hilbert sphere, and per-warp geodesic distances.
///
/// # Arguments
/// * `gammas` — Warping functions matrix (n x m), one warp per row.
/// * `argvals` — Common evaluation points (length m).
/// * `confidence_level` — Confidence level for the bands (e.g. 0.95).
///
/// # Errors
/// Returns `FdarError::InvalidDimension` if n < 2 or m does not match.
/// Returns `FdarError::InvalidParameter` if confidence_level is not in (0, 1).
/// Returns [`FdarError::InvalidParameter`] if a value is NaN or infinite or `argvals` is not strictly
/// increasing.
#[must_use = "expensive computation whose result should not be discarded"]
pub fn warp_statistics(
    gammas: &FdMatrix,
    argvals: &[f64],
    confidence_level: f64,
) -> Result<WarpStatistics, FdarError> {
    let (n, m) = gammas.shape();

    // Validate dimensions
    if n < 2 {
        return Err(FdarError::InvalidDimension {
            parameter: "gammas",
            expected: "at least 2 rows".to_string(),
            actual: format!("{n} rows"),
        });
    }
    if m != argvals.len() {
        return Err(FdarError::InvalidDimension {
            parameter: "argvals",
            expected: format!("length {m}"),
            actual: format!("length {}", argvals.len()),
        });
    }
    if m < 2 {
        return Err(FdarError::InvalidDimension {
            parameter: "gammas",
            expected: "at least 2 columns".to_string(),
            actual: format!("{m} columns"),
        });
    }

    // Validate confidence level
    if confidence_level <= 0.0 || confidence_level >= 1.0 {
        return Err(FdarError::InvalidParameter {
            parameter: "confidence_level",
            message: format!("must be in (0, 1), got {confidence_level}"),
        });
    }

    check_alignment_grid(argvals, m)?;
    check_finite_input(gammas.as_slice(), "gammas")?;

    let nf = n as f64;

    // ── Step 1: Pointwise mean, variance, std_dev ──

    let mut mean = vec![0.0; m];
    let mut variance = vec![0.0; m];

    for j in 0..m {
        let col = gammas.column(j);
        let mu = col.iter().sum::<f64>() / nf;
        mean[j] = mu;
        let var = col.iter().map(|&v| (v - mu) * (v - mu)).sum::<f64>() / (nf - 1.0);
        variance[j] = var;
    }

    let std_dev: Vec<f64> = variance.iter().map(|&v| v.sqrt()).collect();

    // ── Step 2: Confidence bands ──

    let alpha = 1.0 - confidence_level;
    let z = normal_quantile(1.0 - alpha / 2.0);
    let sqrt_n = nf.sqrt();

    let lower_band: Vec<f64> = mean
        .iter()
        .zip(std_dev.iter())
        .map(|(&mu, &sd)| mu - z * sd / sqrt_n)
        .collect();
    let upper_band: Vec<f64> = mean
        .iter()
        .zip(std_dev.iter())
        .map(|(&mu, &sd)| mu + z * sd / sqrt_n)
        .collect();

    // ── Step 3: Karcher mean warp on the Hilbert sphere ──

    let t0 = argvals[0];
    let t1 = argvals[m - 1];
    let domain = t1 - t0;

    // Convert all warps to psi representation
    let grid = WarpGrid::new(argvals);
    let psis: Vec<Vec<f64>> = (0..n)
        .map(|i| grid.psi(&grid.to_unit(&gammas.row(i))))
        .collect();

    let psi_mean = karcher_mean_psi(&psis, &grid.time, nf);
    let karcher_mean_warp = psi_to_warp(&psi_mean, &grid.time, t0, domain, argvals);

    // ── Step 4: Geodesic distances ──

    let geodesic_distances: Vec<f64> = psis
        .iter()
        .map(|psi| sphere_angle(psi, &psi_mean, &grid.time))
        .collect();

    Ok(WarpStatistics {
        mean,
        variance,
        std_dev,
        lower_band,
        upper_band,
        karcher_mean_warp,
        geodesic_distances,
    })
}

/// Angle between two functions, which need not have the norm 1. 0 if one of them is 0.
fn sphere_angle(a: &[f64], b: &[f64], time: &[f64]) -> f64 {
    let norms = l2_norm_l2(a, time) * l2_norm_l2(b, time);
    if norms < 1e-10 {
        return 0.0;
    }
    (inner_product_l2(a, b, time) / norms)
        .clamp(-1.0, 1.0)
        .acos()
}

/// Compute the Karcher mean on the psi (Hilbert sphere) representation.
///
/// Runs up to 20 gradient-descent iterations with step size 0.5; stops early
/// when the mean tangent norm falls below 1e-10. Sphere re-normalization is
/// applied after each step. The sequence of `inv_exp_map_sphere` / `exp_map_sphere`
/// calls is lifted verbatim — FP accumulation order preserved.
fn karcher_mean_psi(psis: &[Vec<f64>], time_01: &[f64], nf: f64) -> Vec<f64> {
    let m = time_01.len();
    let mut psi_mean = psis[0].clone();
    let max_iter = 20;
    let step_size = 0.5;

    for _ in 0..max_iter {
        let mut mean_tangent = vec![0.0; m];
        for psi_i in psis {
            let v = inv_exp_map_sphere(&psi_mean, psi_i, time_01);
            for (mt, vi) in mean_tangent.iter_mut().zip(v.iter()) {
                *mt += vi / nf;
            }
        }

        let tangent_norm = l2_norm_l2(&mean_tangent, time_01);
        if tangent_norm < 1e-10 {
            break;
        }

        let step_tangent: Vec<f64> = mean_tangent.iter().map(|&v| v * step_size).collect();
        psi_mean = exp_map_sphere(&psi_mean, &step_tangent, time_01);

        let norm = l2_norm_l2(&psi_mean, time_01);
        if norm > 1e-10 {
            for v in &mut psi_mean {
                *v /= norm;
            }
        }
    }

    psi_mean
}

/// The warping function on the original domain that belongs to a square root slope.
fn psi_to_warp(psi: &[f64], time_01: &[f64], t0: f64, domain: f64, argvals: &[f64]) -> Vec<f64> {
    let karcher_gam_01 = psi_to_gam(psi, time_01);
    let mut karcher_mean_warp: Vec<f64> = karcher_gam_01.iter().map(|&g| t0 + g * domain).collect();
    crate::warping::normalize_warp(&mut karcher_mean_warp, argvals);
    karcher_mean_warp
}
