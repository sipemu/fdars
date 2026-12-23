use crate::error::FdarError;
use crate::fdata::{deriv, DerivDomain, DerivResult};
use crate::grid::{validate_argvals, validate_even_grid};
use crate::iter_maybe_parallel;
use crate::matrix::FdMatrix;
use crate::utility::{check_curves, check_not_negative};
#[cfg(feature = "parallel")]
use rayon::iter::ParallelIterator;

use super::{compute_prominence, Peak, PeakDetectionResult};

/// Optionally smooth data using Fourier basis before peak detection.
///
/// With automatic selection, curves with too few points for a Fourier fit are used as they are. A
/// number of basis functions that cannot be fitted is an error.
fn smooth_for_peaks(
    data: &FdMatrix,
    argvals: &[f64],
    smooth_first: bool,
    smooth_nbasis: Option<usize>,
) -> Result<Vec<f64>, FdarError> {
    if !smooth_first {
        return Ok(data.as_slice().to_vec());
    }
    if let Some(nbasis) = smooth_nbasis {
        return Ok(crate::basis::fourier_fit(data, argvals, nbasis)?
            .fitted
            .into_vec());
    }
    let nbasis = crate::basis::select_fourier_nbasis_gcv(data, argvals, 5, 25);
    Ok(match crate::basis::fourier_fit(data, argvals, nbasis) {
        Ok(result) => result.fitted.into_vec(),
        Err(_) => data.as_slice().to_vec(),
    })
}

/// Detect peaks in a single curve using derivative zero-crossings.
fn detect_peaks_single_curve(
    curve: &[f64],
    d1: &[f64],
    argvals: &[f64],
    min_dist_points: usize,
    min_prominence: Option<f64>,
    data_range: f64,
) -> (Vec<Peak>, Vec<f64>) {
    let m = curve.len();
    let mut peak_indices = Vec::new();
    for j in 1..m {
        if d1[j - 1] > 0.0 && d1[j] <= 0.0 {
            let idx = if (d1[j - 1] - d1[j]).abs() > 1e-15 {
                j - 1
            } else {
                j
            };

            if peak_indices.is_empty()
                || idx - peak_indices[peak_indices.len() - 1] >= min_dist_points
            {
                peak_indices.push(idx);
            }
        }
    }

    let mut peaks: Vec<Peak> = peak_indices
        .iter()
        .map(|&idx| {
            let prominence = compute_prominence(curve, idx) / data_range;
            Peak {
                time: argvals[idx],
                value: curve[idx],
                prominence,
            }
        })
        .collect();

    if let Some(min_prom) = min_prominence {
        peaks.retain(|p| p.prominence >= min_prom);
    }

    let distances: Vec<f64> = peaks.windows(2).map(|w| w[1].time - w[0].time).collect();

    (peaks, distances)
}

/// Detect peaks in functional data.
///
/// Uses derivative zero-crossings to find local maxima, with optional
/// Fourier basis smoothing and filtering by minimum distance and prominence.
///
/// With `min_distance` the grid must be evenly spaced, because the distance is converted to a number
/// of points; without it the grid may be uneven.
///
/// Input that cannot be used (wrong lengths, NaN or infinite values, a grid that is not increasing or
/// not evenly spaced, a negative or NaN distance or prominence, fewer than 3 basis functions) gives an
/// empty `peaks` without an entry per curve and a NaN `mean_period`; [`try_detect_peaks`] returns an
/// error instead.
///
/// # Arguments
/// * `data` - Column-major matrix (n x m)
/// * `argvals` - Evaluation points
/// * `min_distance` - Minimum time between peaks (None = no constraint)
/// * `min_prominence` - Minimum prominence (0-1 scale, None = no filter)
/// * `smooth_first` - Whether to smooth data before peak detection using Fourier basis
/// * `smooth_nbasis` - Number of Fourier basis functions. If None and smooth_first=true,
///   uses GCV to automatically select optimal nbasis (range 5-25).
pub fn detect_peaks(
    data: &FdMatrix,
    argvals: &[f64],
    min_distance: Option<f64>,
    min_prominence: Option<f64>,
    smooth_first: bool,
    smooth_nbasis: Option<usize>,
) -> PeakDetectionResult {
    try_detect_peaks(
        data,
        argvals,
        min_distance,
        min_prominence,
        smooth_first,
        smooth_nbasis,
    )
    .unwrap_or_else(|_| PeakDetectionResult {
        peaks: Vec::new(),
        inter_peak_distances: Vec::new(),
        mean_period: f64::NAN,
    })
}

/// Fallible counterpart of [`detect_peaks`]: same result on valid input.
///
/// # Errors
///
/// - [`FdarError::InvalidDimension`] if `argvals` does not have one value per point, there are no curves
///   or fewer than 3 points.
/// - [`FdarError::InvalidParameter`] if the data are not finite, `argvals` is not finite,
///   strictly increasing and, with `min_distance`, evenly spaced, or a distance or prominence is
///   negative or NaN.
/// - The error of [`fourier_fit`](fn@crate::basis::fourier_fit) if `smooth_nbasis` cannot be fitted.
pub fn try_detect_peaks(
    data: &FdMatrix,
    argvals: &[f64],
    min_distance: Option<f64>,
    min_prominence: Option<f64>,
    smooth_first: bool,
    smooth_nbasis: Option<usize>,
) -> Result<PeakDetectionResult, FdarError> {
    check_curves(data, 3, "data")?;
    let min_time = min_distance.unwrap_or(0.0);
    check_not_negative(min_time, "min_distance")?;
    if min_time > 0.0 {
        validate_even_grid(argvals, data.ncols())?;
    } else {
        validate_argvals(argvals, data.ncols())?;
    }
    check_not_negative(min_prominence.unwrap_or(0.0), "min_prominence")?;
    compute_detect_peaks(
        data,
        argvals,
        min_distance,
        min_prominence,
        smooth_first,
        smooth_nbasis,
    )
}

fn compute_detect_peaks(
    data: &FdMatrix,
    argvals: &[f64],
    min_distance: Option<f64>,
    min_prominence: Option<f64>,
    smooth_first: bool,
    smooth_nbasis: Option<usize>,
) -> Result<PeakDetectionResult, FdarError> {
    let (n, m) = data.shape();
    let dt = (argvals[m - 1] - argvals[0]) / (m - 1) as f64;
    let min_dist_points = min_distance.map_or(1, |d| (d / dt).round() as usize);

    let work_data = smooth_for_peaks(data, argvals, smooth_first, smooth_nbasis)?;

    // Compute first derivative
    let work_mat = FdMatrix::from_column_major(work_data.clone(), n, m)
        .expect("dimension invariant: data.len() == n * m");
    let DerivResult::OneD(deriv1_mat) = deriv(&work_mat, DerivDomain::OneD { argvals, nderiv: 1 })
    else {
        unreachable!("1D domain yields a 1D result");
    };
    let deriv1 = deriv1_mat.into_vec();

    // Compute data range for prominence normalization
    let data_range: f64 = {
        let mut min_val = f64::INFINITY;
        let mut max_val = f64::NEG_INFINITY;
        for &v in &work_data {
            min_val = min_val.min(v);
            max_val = max_val.max(v);
        }
        (max_val - min_val).max(1e-15)
    };

    // Find peaks for each sample
    let results: Vec<(Vec<Peak>, Vec<f64>)> = iter_maybe_parallel!(0..n)
        .map(|i| {
            let curve: Vec<f64> = (0..m).map(|j| work_data[i + j * n]).collect();
            let d1: Vec<f64> = (0..m).map(|j| deriv1[i + j * n]).collect();
            detect_peaks_single_curve(
                &curve,
                &d1,
                argvals,
                min_dist_points,
                min_prominence,
                data_range,
            )
        })
        .collect();

    let peaks: Vec<Vec<Peak>> = results.iter().map(|(p, _)| p.clone()).collect();
    let inter_peak_distances: Vec<Vec<f64>> = results.iter().map(|(_, d)| d.clone()).collect();

    // Compute mean period from all inter-peak distances
    let all_distances: Vec<f64> = inter_peak_distances.iter().flatten().copied().collect();
    let mean_period = if all_distances.is_empty() {
        f64::NAN
    } else {
        all_distances.iter().sum::<f64>() / all_distances.len() as f64
    };

    Ok(PeakDetectionResult {
        peaks,
        inter_peak_distances,
        mean_period,
    })
}
