//! Kernel functions and mean estimation for irregular functional data.

use crate::error::FdarError;
use crate::linalg::check_finite_input;
use crate::slice_maybe_parallel;
use crate::smoothing::{nadaraya_watson_at, Kernel, SMALLEST_WEIGHT_SUM};
use crate::utility::{check_not_zero, check_positive};
#[cfg(feature = "parallel")]
use rayon::iter::ParallelIterator;

use super::IrregFdata;

/// Kernel function type for smoothing operations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum KernelType {
    /// Epanechnikov kernel: K(u) = 0.75(1 - u^2) for |u| <= 1
    Epanechnikov,
    /// Gaussian kernel: K(u) = exp(-u^2/2) / sqrt(2*pi)
    Gaussian,
}

/// Epanechnikov kernel function.
#[inline]
pub(crate) fn kernel_epanechnikov(u: f64) -> f64 {
    if u.abs() <= 1.0 {
        0.75 * (1.0 - u * u)
    } else {
        0.0
    }
}

/// Gaussian kernel function.
#[inline]
pub(crate) fn kernel_gaussian(u: f64) -> f64 {
    (-0.5 * u * u).exp() / (2.0 * std::f64::consts::PI).sqrt()
}

impl KernelType {
    #[inline]
    pub(crate) fn as_fn(self) -> fn(f64) -> f64 {
        match self {
            KernelType::Epanechnikov => kernel_epanechnikov,
            KernelType::Gaussian => kernel_gaussian,
        }
    }
}

/// The kernel of the scatterplot smoothers with the same weights up to a constant.
fn smoothing_kernel(kernel_type: KernelType) -> Kernel {
    Kernel::new(match kernel_type {
        KernelType::Epanechnikov => "epanechnikov",
        KernelType::Gaussian => "gaussian",
    })
}

/// Require observations at finite points and a positive bandwidth. The values are not checked: a NaN
/// value gives NaN.
pub(super) fn check_smoothing_input(ifd: &IrregFdata, bandwidth: f64) -> Result<(), FdarError> {
    check_not_zero(ifd.total_points(), "ifd")?;
    check_finite_input(&ifd.argvals, "ifd.argvals")?;
    check_positive(bandwidth, "bandwidth")
}

/// Estimate mean function at specified target points using kernel smoothing.
///
/// Uses local weighted averaging (Nadaraya-Watson estimator) at each target point:
/// mu_hat(t) = sum_{i,j} K_h(t - t_{ij}) x_{ij} / sum_{i,j} K_h(t - t_{ij})
///
/// A target without observations within reach of the kernel gets NaN. For the Gaussian kernel the reach
/// is about 38 bandwidths, where the weights become 0 in floating point. Everything is NaN if `ifd` has no
/// observations or a point that is not finite, or `bandwidth` is not finite and positive.
/// [`try_mean_irreg`] returns an error in the last two cases, and if a value or target is not finite.
///
/// # Arguments
/// * `ifd` - Irregular functional data
/// * `target_argvals` - Points at which to estimate the mean
/// * `bandwidth` - Kernel bandwidth
/// * `kernel_type` - Kernel function to use
///
/// # Returns
/// Estimated mean function values at target points
pub fn mean_irreg(
    ifd: &IrregFdata,
    target_argvals: &[f64],
    bandwidth: f64,
    kernel_type: KernelType,
) -> Vec<f64> {
    if check_smoothing_input(ifd, bandwidth).is_err() {
        return vec![f64::NAN; target_argvals.len()];
    }
    let n = ifd.n_obs();
    let kernel = kernel_type.as_fn();

    slice_maybe_parallel!(target_argvals)
        .map(|&t| {
            let mut sum_weights = 0.0;
            let mut sum_values = 0.0;

            for i in 0..n {
                let (obs_t, obs_x) = ifd.get_obs(i);

                for (&ti, &xi) in obs_t.iter().zip(obs_x.iter()) {
                    let u = (ti - t) / bandwidth;
                    let w = kernel(u);
                    sum_weights += w;
                    sum_values += w * xi;
                }
            }

            if sum_weights > SMALLEST_WEIGHT_SUM {
                sum_values / sum_weights
            } else if sum_weights > 0.0 {
                // The weights are losing digits: compare them with the largest one.
                let kernel = smoothing_kernel(kernel_type);
                nadaraya_watson_at(&ifd.argvals, &ifd.values, t, bandwidth, kernel)
                    .unwrap_or(f64::NAN)
            } else {
                f64::NAN
            }
        })
        .collect()
}

/// Fallible counterpart of [`mean_irreg`]: same result on valid input.
///
/// # Errors
///
/// [`FdarError::InvalidDimension`] if `ifd` has no observations, and [`FdarError::InvalidParameter`] if
/// the points or values of `ifd` or the target points are not finite or `bandwidth` is not finite
/// and positive.
pub fn try_mean_irreg(
    ifd: &IrregFdata,
    target_argvals: &[f64],
    bandwidth: f64,
    kernel_type: KernelType,
) -> Result<Vec<f64>, FdarError> {
    check_smoothing_input(ifd, bandwidth)?;
    check_finite_input(&ifd.values, "ifd.values")?;
    check_finite_input(target_argvals, "target_argvals")?;
    Ok(mean_irreg(ifd, target_argvals, bandwidth, kernel_type))
}
