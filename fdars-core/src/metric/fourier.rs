//! Fourier-based semimetric for functional data.

use crate::dim::Dim;
use crate::error::FdarError;
use crate::iter_maybe_parallel;
use crate::matrix::FdMatrix;
#[cfg(feature = "parallel")]
use rayon::iter::ParallelIterator;
use rustfft::num_complex::Complex;
use rustfft::FftPlanner;

use super::checks::Distances;
use super::{cross_distance_matrix, self_distance_matrix};

/// Compute Fourier coefficients for a curve using a pre-planned FFT.
fn fft_coefficients_with_plan(data: &[f64], nfreq: usize, fft: &dyn rustfft::Fft<f64>) -> Vec<f64> {
    let n = data.len();
    let nfreq = nfreq.min(n / 2);
    let mut buffer: Vec<Complex<f64>> = data.iter().map(|&x| Complex::new(x, 0.0)).collect();
    fft.process(&mut buffer);
    buffer
        .iter()
        .take(nfreq + 1)
        .map(|c| c.norm() / n as f64)
        .collect()
}

/// Compute semimetric based on Fourier coefficients for self-distances.
pub(crate) fn fourier_self_1d(data: &FdMatrix, nfreq: usize) -> FdMatrix {
    let n = data.nrows();
    let m = data.ncols();
    if n == 0 || m == 0 {
        return FdMatrix::zeros(0, 0);
    }
    let mut planner = FftPlanner::<f64>::new();
    let fft = planner.plan_fft_forward(m);
    let rows: Vec<Vec<f64>> = (0..n).map(|i| data.row(i)).collect();
    let coeffs: Vec<Vec<f64>> = iter_maybe_parallel!(0..n)
        .map(|i| fft_coefficients_with_plan(&rows[i], nfreq, fft.as_ref()))
        .collect();
    self_distance_matrix(n, |i, j| {
        coeffs[i]
            .iter()
            .zip(coeffs[j].iter())
            .map(|(a, b)| (a - b).powi(2))
            .sum::<f64>()
            .sqrt()
    })
}

/// Compute semimetric based on Fourier coefficients for cross-distances.
pub(crate) fn fourier_cross_1d(data1: &FdMatrix, data2: &FdMatrix, nfreq: usize) -> FdMatrix {
    let n1 = data1.nrows();
    let n2 = data2.nrows();
    let m = data1.ncols();
    if n1 == 0 || n2 == 0 || m == 0 || data2.ncols() != m {
        return FdMatrix::zeros(0, 0);
    }
    let mut planner = FftPlanner::<f64>::new();
    let fft = planner.plan_fft_forward(m);
    let rows1: Vec<Vec<f64>> = (0..n1).map(|i| data1.row(i)).collect();
    let rows2: Vec<Vec<f64>> = (0..n2).map(|i| data2.row(i)).collect();
    let coeffs1: Vec<Vec<f64>> = iter_maybe_parallel!(0..n1)
        .map(|i| fft_coefficients_with_plan(&rows1[i], nfreq, fft.as_ref()))
        .collect();
    let coeffs2: Vec<Vec<f64>> = iter_maybe_parallel!(0..n2)
        .map(|i| fft_coefficients_with_plan(&rows2[i], nfreq, fft.as_ref()))
        .collect();
    cross_distance_matrix(n1, n2, |i, j| {
        coeffs1[i]
            .iter()
            .zip(coeffs2[j].iter())
            .map(|(a, b)| (a - b).powi(2))
            .sum::<f64>()
            .sqrt()
    })
}

/// Fourier-coefficient self-distance matrix via a unified [`Dim`] dispatch.
///
/// Both [`Dim`] arms forward to `fourier_self_1d`; `dim` makes intent explicit.
///
/// Curves on different grids
/// make every distance NaN. A NaN or infinite value in a curve makes the distances of this curve
/// NaN. [`try_fourier_self`] returns an error instead.
pub fn fourier_self(data: &FdMatrix, nfreq: usize, dim: Dim) -> FdMatrix {
    Distances::within(data, Ok(())).matrix(|| match dim {
        Dim::One | Dim::Two => fourier_self_1d(data, nfreq),
    })
}

/// Fallible counterpart of [`fourier_self`]: same distances on valid input, an error where [`fourier_self`]
/// returns NaN.
///
/// # Errors
///
/// * [`FdarError::InvalidDimension`] if lengths do not match or there are no evaluation points.
/// * [`FdarError::InvalidParameter`] if a data value is NaN or infinite.
///
/// # Examples
///
/// ```
/// use fdars_core::dim::Dim;
/// use fdars_core::matrix::FdMatrix;
/// use fdars_core::metric::{fourier_self, try_fourier_self};
///
/// let values = (0..40).map(|i| (i as f64 * 0.7).sin()).collect();
/// let data = FdMatrix::from_column_major(values, 4, 10).unwrap();
/// let d = try_fourier_self(&data, 3, Dim::One).unwrap();
/// assert_eq!(d, fourier_self(&data, 3, Dim::One));
/// let mut bad = data.clone();
/// bad[(1, 2)] = f64::NAN;
/// assert!(try_fourier_self(&bad, 3, Dim::One).is_err());
/// ```
#[must_use = "distance matrix should not be discarded"]
pub fn try_fourier_self(data: &FdMatrix, nfreq: usize, dim: Dim) -> Result<FdMatrix, FdarError> {
    Distances::within(data, Ok(())).try_matrix("fourier_self", || match dim {
        Dim::One | Dim::Two => fourier_self_1d(data, nfreq),
    })
}

/// Fourier-coefficient cross-distance matrix via a unified [`Dim`] dispatch.
///
/// Both [`Dim`] arms forward to `fourier_cross_1d`; `dim` makes intent explicit.
///
/// Curves on different grids
/// make every distance NaN. A NaN or infinite value in a curve makes the distances of this curve
/// NaN. [`try_fourier_cross`] returns an error instead.
pub fn fourier_cross(data1: &FdMatrix, data2: &FdMatrix, nfreq: usize, dim: Dim) -> FdMatrix {
    Distances::between_aligned(data1, data2, Ok(())).matrix(|| match dim {
        Dim::One | Dim::Two => fourier_cross_1d(data1, data2, nfreq),
    })
}

/// Fallible counterpart of [`fourier_cross`]: same distances on valid input, an error where [`fourier_cross`]
/// returns NaN.
///
/// # Errors
///
/// * [`FdarError::InvalidDimension`] if lengths do not match or there are no evaluation points.
/// * [`FdarError::InvalidParameter`] if a data value is NaN or infinite.
///
/// # Examples
///
/// ```
/// use fdars_core::dim::Dim;
/// use fdars_core::matrix::FdMatrix;
/// use fdars_core::metric::{fourier_cross, try_fourier_cross};
///
/// let values = (0..40).map(|i| (i as f64 * 0.7).sin()).collect();
/// let data = FdMatrix::from_column_major(values, 4, 10).unwrap();
/// let d = try_fourier_cross(&data, &data, 3, Dim::One).unwrap();
/// assert_eq!(d, fourier_cross(&data, &data, 3, Dim::One));
/// let mut bad = data.clone();
/// bad[(1, 2)] = f64::NAN;
/// assert!(try_fourier_cross(&data, &bad, 3, Dim::One).is_err());
/// ```
#[must_use = "distance matrix should not be discarded"]
pub fn try_fourier_cross(
    data1: &FdMatrix,
    data2: &FdMatrix,
    nfreq: usize,
    dim: Dim,
) -> Result<FdMatrix, FdarError> {
    Distances::between_aligned(data1, data2, Ok(())).try_matrix("fourier_cross", || match dim {
        Dim::One | Dim::Two => fourier_cross_1d(data1, data2, nfreq),
    })
}
