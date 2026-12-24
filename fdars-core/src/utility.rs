//! Utility functions for functional data analysis.

use crate::autodiff::Scalar;
use crate::error::FdarError;
use crate::grid::fpca_weights;
use crate::helpers::simpsons_weights;
use crate::iter_maybe_parallel;
use crate::linalg::check_finite_input;
use crate::matrix::FdMatrix;
use crate::new_data::{check_finite_curve, nan_matrix, nan_scalar};
#[cfg(feature = "parallel")]
use rayon::iter::ParallelIterator;
use std::f64::consts::PI;

/// Require `actual == expected` values in `parameter`.
pub(crate) fn check_length(
    actual: usize,
    expected: usize,
    parameter: &'static str,
) -> Result<(), FdarError> {
    if actual == expected {
        return Ok(());
    }
    Err(FdarError::InvalidDimension {
        parameter,
        expected: format!("{expected} values"),
        actual: actual.to_string(),
    })
}

/// Require a count `>= 1`.
pub(crate) fn check_not_zero(value: usize, parameter: &'static str) -> Result<(), FdarError> {
    if value > 0 {
        return Ok(());
    }
    Err(FdarError::InvalidDimension {
        parameter,
        expected: "at least 1".to_string(),
        actual: "0".to_string(),
    })
}

/// Require a finite parameter `>= 0`.
pub(crate) fn check_not_negative(value: f64, parameter: &'static str) -> Result<(), FdarError> {
    if value.is_finite() && value >= 0.0 {
        return Ok(());
    }
    Err(FdarError::InvalidParameter {
        parameter,
        message: format!("must be finite and >= 0, got {value}"),
    })
}

/// Require a finite parameter `> 0`.
pub(crate) fn check_positive(value: f64, parameter: &'static str) -> Result<(), FdarError> {
    if value.is_finite() && value > 0.0 {
        return Ok(());
    }
    Err(FdarError::InvalidParameter {
        parameter,
        message: format!("must be finite and > 0, got {value}"),
    })
}

/// Require a finite parameter.
pub(crate) fn check_finite_value(value: f64, parameter: &'static str) -> Result<(), FdarError> {
    crate::linalg::check_finite_input(&[value], parameter).map_err(|_| {
        FdarError::InvalidParameter {
            parameter,
            message: format!("must be finite, got {value}"),
        }
    })
}

/// Require at least one curve and `min_points` evaluation points, all values finite.
pub(crate) fn check_curves(
    data: &FdMatrix,
    min_points: usize,
    parameter: &'static str,
) -> Result<(), FdarError> {
    let (n, m) = data.shape();
    if n == 0 || m < min_points {
        return Err(FdarError::InvalidDimension {
            parameter,
            expected: format!("at least 1 curve and {min_points} evaluation points"),
            actual: format!("{n} x {m}"),
        });
    }
    crate::linalg::check_finite_input(data.as_slice(), parameter)
}

/// Compute Simpson's rule integration for a single function.
///
/// Different lengths or no values give NaN; [`try_integrate_simpson`] returns an error instead.
///
/// # Arguments
/// * `values` - Function values at evaluation points
/// * `argvals` - Evaluation points
pub fn integrate_simpson(values: &[f64], argvals: &[f64]) -> f64 {
    if values.len() != argvals.len() || values.is_empty() {
        return f64::NAN;
    }

    let weights = simpsons_weights(argvals);
    values
        .iter()
        .zip(weights.iter())
        .map(|(&v, &w)| v * w)
        .sum()
}

/// Fallible counterpart of [`integrate_simpson`]: same integral on valid input.
///
/// # Errors
///
/// * [`FdarError::InvalidDimension`] if there are no values or the lengths differ.
/// * [`FdarError::InvalidParameter`] if a value is NaN or infinite.
///
/// # Examples
///
/// ```
/// use fdars_core::utility::try_integrate_simpson;
///
/// // Simpson's rule is exact for t^2: the integral over [0, 1] is 1/3.
/// let integral = try_integrate_simpson(&[0.0, 0.25, 1.0], &[0.0, 0.5, 1.0]).unwrap();
/// assert!((integral - 1.0 / 3.0).abs() < 1e-15);
/// assert!(try_integrate_simpson(&[0.0, 0.25], &[0.0, 0.5, 1.0]).is_err());
/// ```
pub fn try_integrate_simpson(values: &[f64], argvals: &[f64]) -> Result<f64, FdarError> {
    check_not_zero(values.len(), "values")?;
    check_length(argvals.len(), values.len(), "argvals")?;
    check_finite_input(values, "values")?;
    check_finite_input(argvals, "argvals")?;
    Ok(integrate_simpson(values, argvals))
}

/// Compute inner product between two functional data curves.
///
/// Different lengths or no values give NaN (with NaN gradient); [`try_inner_product`] returns an
/// error instead.
///
/// Generic over the scalar type `T`. Existing call sites that pass `&[f64]`
/// continue to compile unchanged — `T = f64` is inferred from the `&[T]`
/// arguments. The generalization is in-place (GEN-01).
///
/// The body uses an explicit `T::zero()` accumulator loop instead of iterator
/// `.sum()` because `T: Scalar` does not include `std::iter::Sum`. Weights
/// stay `Vec<f64>` and are lifted once per element via `T::from_f64`.
///
/// The weights are those of [`simpsons_weights`], or trapezoidal ones
/// if one of them is not positive: the inner product of a curve with itself is never negative.
///
/// # Arguments
/// * `curve1` - First curve values
/// * `curve2` - Second curve values
/// * `argvals` - Evaluation points (f64 grid — quadrature constants)
pub fn inner_product<T: Scalar>(curve1: &[T], curve2: &[T], argvals: &[f64]) -> T {
    if curve1.len() != curve2.len() || curve1.len() != argvals.len() || curve1.is_empty() {
        return nan_scalar(curve1) + nan_scalar(curve2);
    }

    let weights = fpca_weights(argvals); // Vec<f64> — unchanged
    let mut acc = T::zero();
    for i in 0..curve1.len() {
        acc += curve1[i] * curve2[i] * T::from_f64(weights[i]);
    }
    acc
}

/// Fallible counterpart of [`inner_product`]: same value on valid input.
///
/// # Errors
///
/// * [`FdarError::InvalidDimension`] if there are no values or the lengths differ.
/// * [`FdarError::InvalidParameter`] if a value is NaN or infinite.
///
/// # Examples
///
/// ```
/// use fdars_core::utility::try_inner_product;
///
/// let t = [0.0, 0.5, 1.0];
/// // The integral of t * t over [0, 1] is 1/3.
/// let ip = try_inner_product(&t, &t, &t).unwrap();
/// assert!((ip - 1.0 / 3.0).abs() < 1e-15);
/// assert!(try_inner_product(&t, &t[1..], &t).is_err());
/// ```
pub fn try_inner_product<T: Scalar>(
    curve1: &[T],
    curve2: &[T],
    argvals: &[f64],
) -> Result<T, FdarError> {
    check_not_zero(curve1.len(), "curve1")?;
    check_length(curve2.len(), curve1.len(), "curve2")?;
    check_length(argvals.len(), curve1.len(), "argvals")?;
    check_finite_curve(curve1, "curve1")?;
    check_finite_curve(curve2, "curve2")?;
    check_finite_input(argvals, "argvals")?;
    Ok(inner_product(curve1, curve2, argvals))
}

/// Compute inner product matrix for functional data.
///
/// `argvals` of the wrong length make every entry NaN, a NaN in a curve the entries of this
/// curve. No curves give an empty matrix. [`try_inner_product_matrix`] returns an error for bad
/// input.
///
/// # Arguments
/// * `data` - Matrix of observations (n rows) x evaluation points (m cols)
/// * `argvals` - Evaluation points
///
/// # Returns
/// Symmetric inner product matrix (n x n)
pub fn inner_product_matrix(data: &FdMatrix, argvals: &[f64]) -> FdMatrix {
    let n = data.nrows();
    let m = data.ncols();

    if n == 0 || m == 0 {
        return FdMatrix::zeros(0, 0);
    }
    if argvals.len() != m {
        return nan_matrix(n, n);
    }

    let weights = fpca_weights(argvals);

    // Compute upper triangle (parallel when feature enabled)
    let upper_triangle: Vec<(usize, usize, f64)> = iter_maybe_parallel!(0..n)
        .flat_map(|i| {
            (i..n)
                .map(|j| {
                    let mut ip = 0.0;
                    for k in 0..m {
                        ip += data[(i, k)] * data[(j, k)] * weights[k];
                    }
                    (i, j, ip)
                })
                .collect::<Vec<_>>()
        })
        .collect();

    // Build symmetric matrix
    let mut result = FdMatrix::zeros(n, n);
    for (i, j, ip) in upper_triangle {
        result[(i, j)] = ip;
        result[(j, i)] = ip;
    }

    result
}

/// Fallible counterpart of [`inner_product_matrix`]: same matrix on valid input.
///
/// # Errors
///
/// * [`FdarError::InvalidDimension`] if there are no evaluation points or `argvals` has the wrong
///   length.
/// * [`FdarError::InvalidParameter`] if a value is NaN or infinite.
///
/// # Examples
///
/// ```
/// use fdars_core::matrix::FdMatrix;
/// use fdars_core::utility::try_inner_product_matrix;
///
/// // The constant curves 1 and 3 on [0, 1].
/// let data = FdMatrix::from_column_major(vec![1.0, 3.0, 1.0, 3.0], 2, 2).unwrap();
/// let gram = try_inner_product_matrix(&data, &[0.0, 1.0]).unwrap();
/// assert_eq!(gram.as_slice(), &[1.0, 3.0, 3.0, 9.0]);
/// assert!(try_inner_product_matrix(&data, &[0.0]).is_err());
/// ```
pub fn try_inner_product_matrix(data: &FdMatrix, argvals: &[f64]) -> Result<FdMatrix, FdarError> {
    check_not_zero(data.ncols(), "data")?;
    check_length(argvals.len(), data.ncols(), "argvals")?;
    check_finite_input(data.as_slice(), "data")?;
    check_finite_input(argvals, "argvals")?;
    Ok(inner_product_matrix(data, argvals))
}

/// Packed symmetric index for 1-based indices in lower-triangular storage.
fn packed_sym_index(a: usize, b: usize) -> usize {
    let (hi, lo) = if a >= b { (a, b) } else { (b, a) };
    hi * (hi - 1) / 2 + lo - 1
}

/// Compute the angular distance sum for a single (i, j) pair over all reference points.
fn adot_pair_sum(inprod: &[f64], n: usize, i: usize, j: usize) -> f64 {
    let ij = packed_sym_index(i, j);
    let ii = packed_sym_index(i, i);
    let jj = packed_sym_index(j, j);
    let mut sumr = 0.0;

    for r in 1..=n {
        if i == r || j == r {
            sumr += PI;
        } else {
            let rr = packed_sym_index(r, r);
            let ir = packed_sym_index(i, r);
            let rj = packed_sym_index(r, j);

            let num = inprod[ij] - inprod[ir] - inprod[rj] + inprod[rr];
            let aux1 = (inprod[ii] - 2.0 * inprod[ir] + inprod[rr]).sqrt();
            let aux2 = (inprod[jj] - 2.0 * inprod[rj] + inprod[rr]).sqrt();
            let den = aux1 * aux2;

            let mut quo = if den.abs() > 1e-10 { num / den } else { 0.0 };
            quo = quo.clamp(-1.0, 1.0);

            sumr += (PI - quo.acos()).abs();
        }
    }

    sumr
}

/// Compute the Adot matrix used in the PCvM statistic, in packed form.
///
/// # Arguments
/// * `n` - Number of curves
/// * `inprod` - Lower triangle of the inner product matrix, row by row (length `n (n + 1) / 2`)
///
/// # Returns
/// The value of the diagonal followed by the entries below it, `(n² - n + 2) / 2` in total.
/// They are NaN if `inprod` has a NaN or infinite value. The result is empty for `n = 0` or an
/// `inprod` of the wrong length. [`try_compute_adot`] returns an error in all these cases.
pub fn compute_adot(n: usize, inprod: &[f64]) -> Vec<f64> {
    if n == 0 {
        return Vec::new();
    }

    let expected_len = (n * n + n) / 2;
    if inprod.len() != expected_len {
        return Vec::new();
    }

    let out_len = adot_length(n);
    if check_finite_input(inprod, "inprod").is_err() {
        return vec![f64::NAN; out_len];
    }
    let mut adot_vec = vec![0.0; out_len];

    adot_vec[0] = PI * (n + 1) as f64;

    // Collect all (i, j) pairs for parallel processing
    let pairs: Vec<(usize, usize)> = (2..=n).flat_map(|i| (1..i).map(move |j| (i, j))).collect();

    // Compute adot values (parallel when feature enabled)
    let results: Vec<(usize, f64)> = iter_maybe_parallel!(pairs)
        .map(|(i, j)| {
            let sumr = adot_pair_sum(inprod, n, i, j);
            let idx = 1 + ((i - 1) * (i - 2) / 2) + j - 1;
            (idx, sumr)
        })
        .collect();

    // Fill in the results
    for (idx, val) in results {
        if idx < adot_vec.len() {
            adot_vec[idx] = val;
        }
    }

    adot_vec
}

/// Length of the packed Adot matrix of `n >= 1` curves.
fn adot_length(n: usize) -> usize {
    (n * n - n + 2) / 2
}

/// Fallible counterpart of [`compute_adot`]: same vector on valid input.
///
/// # Errors
///
/// * [`FdarError::InvalidDimension`] if `n` is 0 or `inprod` has the wrong length.
/// * [`FdarError::InvalidParameter`] if a value is NaN or infinite.
///
/// # Examples
///
/// ```
/// use fdars_core::utility::try_compute_adot;
/// use std::f64::consts::PI;
///
/// // Two curves: the diagonal is (n + 1) pi, the other entry 2 pi.
/// let adot = try_compute_adot(2, &[1.0, 0.0, 1.0]).unwrap();
/// assert_eq!(adot, [3.0 * PI, 2.0 * PI]);
/// assert!(try_compute_adot(3, &[1.0, 0.0, 1.0]).is_err());
/// ```
pub fn try_compute_adot(n: usize, inprod: &[f64]) -> Result<Vec<f64>, FdarError> {
    check_not_zero(n, "n")?;
    check_length(inprod.len(), (n * n + n) / 2, "inprod")?;
    check_finite_input(inprod, "inprod")?;
    Ok(compute_adot(n, inprod))
}

/// Compute the PCvM statistic.
///
/// # Arguments
/// * `adot_vec` - Packed Adot matrix from [`compute_adot`]
/// * `residuals` - Residuals, one per curve
///
/// The statistic is NaN if `adot_vec` does not belong to `residuals.len()` curves, and 0 without
/// residuals or with an empty `adot_vec`. [`try_pcvm_statistic`] returns an error in all these cases.
pub fn pcvm_statistic(adot_vec: &[f64], residuals: &[f64]) -> f64 {
    let n = residuals.len();

    if n == 0 || adot_vec.is_empty() {
        return 0.0;
    }
    if adot_vec.len() != adot_length(n) {
        return f64::NAN;
    }

    let mut sums = 0.0;
    for i in 2..=n {
        for j in 1..i {
            let idx = 1 + ((i - 1) * (i - 2) / 2) + j - 1;
            if idx < adot_vec.len() {
                sums += residuals[i - 1] * adot_vec[idx] * residuals[j - 1];
            }
        }
    }

    let diag_sum: f64 = residuals.iter().map(|r| r * r).sum();
    adot_vec[0] * diag_sum + 2.0 * sums
}

/// Fallible counterpart of [`pcvm_statistic`]: same statistic on valid input.
///
/// # Errors
///
/// * [`FdarError::InvalidDimension`] if there are no residuals or `adot_vec` does not belong to
///   this number of curves.
/// * [`FdarError::InvalidParameter`] if a value is NaN or infinite.
///
/// # Examples
///
/// ```
/// use fdars_core::utility::try_pcvm_statistic;
///
/// // 3 (1^2 + 2^2) + 2 * (2 * 1 * 2)
/// assert_eq!(try_pcvm_statistic(&[3.0, 2.0], &[1.0, 2.0]).unwrap(), 23.0);
/// assert!(try_pcvm_statistic(&[3.0], &[1.0, 2.0]).is_err());
/// ```
pub fn try_pcvm_statistic(adot_vec: &[f64], residuals: &[f64]) -> Result<f64, FdarError> {
    check_not_zero(residuals.len(), "residuals")?;
    check_length(adot_vec.len(), adot_length(residuals.len()), "adot_vec")?;
    check_finite_input(adot_vec, "adot_vec")?;
    check_finite_input(residuals, "residuals")?;
    Ok(pcvm_statistic(adot_vec, residuals))
}

/// Result of random projection statistics.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct RpStatResult {
    /// CvM statistics for each projection
    pub cvm: Vec<f64>,
    /// KS statistics for each projection
    pub ks: Vec<f64>,
}

/// Compute random projection statistics.
///
/// # Arguments
/// * `proj_x_ord` - For each projection the 1-based indices of the curves in the order of their
///   projections (length `n * n_proj`)
/// * `residuals` - Residuals, one per curve
/// * `n_proj` - Number of projections
///
/// Both statistics are NaN if `proj_x_ord` has the wrong length or an index outside `1..=n`, or a
/// residual is NaN or infinite. They are empty for `n_proj = 0`. [`try_rp_stat`] returns an error
/// in these cases.
pub fn rp_stat(proj_x_ord: &[i32], residuals: &[f64], n_proj: usize) -> RpStatResult {
    try_rp_stat(proj_x_ord, residuals, n_proj).unwrap_or_else(|_| RpStatResult {
        cvm: vec![f64::NAN; n_proj],
        ks: vec![f64::NAN; n_proj],
    })
}

/// Fallible counterpart of [`rp_stat`]: same statistics on valid input.
///
/// # Errors
///
/// * [`FdarError::InvalidDimension`] if there are no residuals or projections, or `proj_x_ord`
///   does not have `residuals.len() * n_proj` values.
/// * [`FdarError::InvalidParameter`] if an index is outside `1..=n` or a residual is NaN or
///   infinite.
///
/// # Examples
///
/// ```
/// use fdars_core::utility::try_rp_stat;
///
/// // Partial sums of the residuals in the order 2, 1: 3 and 1.
/// let stat = try_rp_stat(&[2, 1], &[-2.0, 3.0], 1).unwrap();
/// assert_eq!(stat.cvm, [10.0 / 4.0]);
/// assert_eq!(stat.ks, [3.0 / 2.0_f64.sqrt()]);
/// assert!(try_rp_stat(&[2, 3], &[-2.0, 3.0], 1).is_err());
/// ```
pub fn try_rp_stat(
    proj_x_ord: &[i32],
    residuals: &[f64],
    n_proj: usize,
) -> Result<RpStatResult, FdarError> {
    let n = residuals.len();
    check_not_zero(n, "residuals")?;
    check_not_zero(n_proj, "n_proj")?;
    check_length(proj_x_ord.len(), n * n_proj, "proj_x_ord")?;
    check_finite_input(residuals, "residuals")?;
    let valid = |&i: &i32| usize::try_from(i).is_ok_and(|i| (1..=n).contains(&i));
    if let Some(k) = proj_x_ord.iter().position(|i| !valid(i)) {
        return Err(FdarError::InvalidParameter {
            parameter: "proj_x_ord",
            message: format!("must be in 1..={n}, got {} at index {k}", proj_x_ord[k]),
        });
    }

    // Process projections (parallel when feature enabled)
    let stats: Vec<(f64, f64)> = iter_maybe_parallel!(0..n_proj)
        .map(|p| {
            let mut y = vec![0.0; n];
            let mut cumsum = 0.0;

            for i in 0..n {
                cumsum += residuals[proj_x_ord[p * n + i] as usize - 1];
                y[i] = cumsum;
            }

            let sum_y_sq: f64 = y.iter().map(|yi| yi * yi).sum();
            let cvm = sum_y_sq / (n * n) as f64;

            let max_abs_y = y.iter().map(|yi| yi.abs()).fold(0.0, f64::max);
            let ks = max_abs_y / (n as f64).sqrt();

            (cvm, ks)
        })
        .collect();

    let cvm_stats: Vec<f64> = stats.iter().map(|(cvm, _)| *cvm).collect();
    let ks_stats: Vec<f64> = stats.iter().map(|(_, ks)| *ks).collect();

    Ok(RpStatResult {
        cvm: cvm_stats,
        ks: ks_stats,
    })
}

/// k-NN prediction for functional regression.
///
/// # Arguments
/// * `distance_matrix` - Distance matrix (n_test rows x n_train cols)
/// * `y` - Training response values (length n_train)
/// * `k` - Number of nearest neighbors
///
/// Every prediction is NaN if `y` has the wrong length, `k` is 0 or there is no training data.
/// A NaN distance makes the prediction of its test point NaN, because the nearest neighbors are
/// unknown. [`try_knn_predict`] returns an error instead.
pub fn knn_predict(distance_matrix: &FdMatrix, y: &[f64], k: usize) -> Vec<f64> {
    let n_test = distance_matrix.nrows();
    let n_train = distance_matrix.ncols();

    if n_train == 0 || k == 0 || y.len() != n_train {
        return vec![f64::NAN; n_test];
    }

    let k = k.min(n_train);

    iter_maybe_parallel!(0..n_test)
        .map(|i| {
            // Get distances from test point i to all training points
            let mut distances: Vec<(usize, f64)> =
                (0..n_train).map(|j| (j, distance_matrix[(i, j)])).collect();
            if distances.iter().any(|(_, d)| d.is_nan()) {
                return f64::NAN;
            }

            // Sort by distance
            distances.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));

            // Average of k nearest neighbors
            let sum: f64 = distances.iter().take(k).map(|(j, _)| y[*j]).sum();
            sum / k as f64
        })
        .collect()
}

fn check_knn_values(distance_matrix: &FdMatrix, y: &[f64], k: usize) -> Result<(), FdarError> {
    if k == 0 {
        return Err(FdarError::InvalidParameter {
            parameter: "k",
            message: "must be >= 1".to_string(),
        });
    }
    check_finite_input(y, "y")?;
    match distance_matrix.as_slice().iter().position(|d| d.is_nan()) {
        None => Ok(()),
        Some(k) => Err(FdarError::InvalidParameter {
            parameter: "distance_matrix",
            message: format!("must not contain NaN, found at (column-major) index {k}"),
        }),
    }
}

/// Fallible counterpart of [`knn_predict`]: same predictions on valid input.
///
/// # Errors
///
/// * [`FdarError::InvalidDimension`] if there is no training data or `y` has the wrong length.
/// * [`FdarError::InvalidParameter`] if `k` is 0, a distance is NaN, or a response is NaN or
///   infinite.
///
/// # Examples
///
/// ```
/// use fdars_core::matrix::FdMatrix;
/// use fdars_core::utility::try_knn_predict;
///
/// // One test point with distances 3, 1 and 2 to the training points.
/// let d = FdMatrix::from_column_major(vec![3.0, 1.0, 2.0], 1, 3).unwrap();
/// assert_eq!(try_knn_predict(&d, &[10.0, 20.0, 40.0], 2).unwrap(), [30.0]);
/// assert!(try_knn_predict(&d, &[10.0, 20.0], 2).is_err());
/// ```
pub fn try_knn_predict(
    distance_matrix: &FdMatrix,
    y: &[f64],
    k: usize,
) -> Result<Vec<f64>, FdarError> {
    check_not_zero(distance_matrix.ncols(), "distance_matrix")?;
    check_length(y.len(), distance_matrix.ncols(), "y")?;
    check_knn_values(distance_matrix, y, k)?;
    Ok(knn_predict(distance_matrix, y, k))
}

/// Compute leave-one-out cross-validation error for k-NN.
///
/// # Arguments
/// * `distance_matrix` - Square distance matrix (n x n)
/// * `y` - Response values (length n)
/// * `k` - Number of nearest neighbors
///
/// The error is infinite, so that a search over `k` does not select it, if there are fewer than
/// 2 points, the shapes do not match, `k` is 0, or a distance or response is NaN.
/// [`try_knn_loocv`] returns an error instead.
pub fn knn_loocv(distance_matrix: &FdMatrix, y: &[f64], k: usize) -> f64 {
    let n = distance_matrix.nrows();

    if n < 2
        || y.len() != n
        || distance_matrix.ncols() != n
        || check_knn_values(distance_matrix, y, k).is_err()
    {
        return f64::INFINITY;
    }

    let k = k.min(n - 1);

    let errors: Vec<f64> = iter_maybe_parallel!(0..n)
        .map(|i| {
            // Get distances from point i to all other points
            let mut distances: Vec<(usize, f64)> = (0..n)
                .filter(|&j| j != i)
                .map(|j| (j, distance_matrix[(i, j)]))
                .collect();

            // Sort by distance
            distances.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));

            // Prediction
            let pred: f64 = distances.iter().take(k).map(|(j, _)| y[*j]).sum::<f64>() / k as f64;

            // Squared error
            (y[i] - pred).powi(2)
        })
        .collect();

    errors.iter().sum::<f64>() / n as f64
}

/// Fallible counterpart of [`knn_loocv`]: same error estimate on valid input.
///
/// # Errors
///
/// * [`FdarError::InvalidDimension`] if there are fewer than 2 points, the matrix is not square or
///   `y` has the wrong length.
/// * [`FdarError::InvalidParameter`] if `k` is 0, a distance is NaN, or a response is NaN or
///   infinite.
///
/// # Examples
///
/// ```
/// use fdars_core::matrix::FdMatrix;
/// use fdars_core::utility::try_knn_loocv;
///
/// // Two points predict each other.
/// let d = FdMatrix::from_column_major(vec![0.0, 1.0, 1.0, 0.0], 2, 2).unwrap();
/// assert_eq!(try_knn_loocv(&d, &[1.0, 4.0], 1).unwrap(), 9.0);
/// assert!(try_knn_loocv(&d, &[1.0], 1).is_err());
/// ```
pub fn try_knn_loocv(distance_matrix: &FdMatrix, y: &[f64], k: usize) -> Result<f64, FdarError> {
    let n = distance_matrix.nrows();
    if n < 2 || distance_matrix.ncols() != n {
        return Err(FdarError::InvalidDimension {
            parameter: "distance_matrix",
            expected: "square matrix with at least 2 rows".to_string(),
            actual: format!("{n}x{}", distance_matrix.ncols()),
        });
    }
    check_length(y.len(), n, "y")?;
    check_knn_values(distance_matrix, y, k)?;
    Ok(knn_loocv(distance_matrix, y, k))
}

/// Safely convert a non-negative f64 to usize, clamping to `0..=usize::MAX`.
///
/// Returns 0 for negative values and NaN.
#[inline]
pub(crate) fn f64_to_usize_clamped(x: f64) -> usize {
    if x.is_nan() || x <= 0.0 {
        0
    } else if x >= usize::MAX as f64 {
        usize::MAX
    } else {
        x as usize
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_helpers::uniform_grid;

    // ── inner_product GEN-01 tests ──

    /// Bit-identical parity: inner_product<f64> reproduces the pre-change iterator chain.
    #[test]
    fn test_inner_product_parity() {
        let argvals = vec![0.0_f64, 0.5, 1.0];
        let c1 = vec![1.0_f64, 2.0, 3.0];
        let c2 = vec![4.0_f64, 5.0, 6.0];
        // Reference: the EXACT pre-change iterator chain (independent oracle).
        let weights = simpsons_weights(&argvals);
        let expected: f64 = c1
            .iter()
            .zip(c2.iter())
            .zip(weights.iter())
            .map(|((&a, &b), &w)| a * b * w)
            .sum();
        let got: f64 = inner_product(&c1, &c2, &argvals);
        assert_eq!(
            got, expected,
            "inner_product<f64> must be bit-identical to pre-change iterator chain"
        );
    }

    /// Forward-mode gradient check: tangent from inner_product<Dual> matches central FD.
    #[test]
    fn test_inner_product_dual() {
        use crate::autodiff::Dual;
        let argvals = vec![0.0_f64, 0.5, 1.0];
        let c1_f64 = vec![1.0_f64, 2.0, 3.0];
        let c2_f64 = vec![4.0_f64, 5.0, 6.0];
        let h = 1e-5_f64;
        // Differentiate w.r.t. c1[1]
        let idx = 1;
        let c1_dual: Vec<Dual> = c1_f64
            .iter()
            .enumerate()
            .map(|(i, &v)| {
                if i == idx {
                    Dual::seed(v)
                } else {
                    Dual::constant(v)
                }
            })
            .collect();
        let c2_dual: Vec<Dual> = c2_f64.iter().map(|&v| Dual::constant(v)).collect();
        let (_, tangent) = inner_product(&c1_dual, &c2_dual, &argvals).extract();
        // Central finite difference
        let mut c1_plus = c1_f64.clone();
        let mut c1_minus = c1_f64.clone();
        c1_plus[idx] += h;
        c1_minus[idx] -= h;
        let fd = (inner_product::<f64>(&c1_plus, &c2_f64, &argvals)
            - inner_product::<f64>(&c1_minus, &c2_f64, &argvals))
            / (2.0 * h);
        let tol = 1e-5 * fd.abs().max(1e-10);
        assert!(
            (tangent - fd).abs() <= tol,
            "Dual tangent {tangent} vs FD {fd}, diff={}, tol={tol}",
            (tangent - fd).abs()
        );
    }

    #[test]
    fn test_integrate_simpson_constant() {
        let argvals = uniform_grid(11);
        let values = vec![1.0; 11];
        let result = integrate_simpson(&values, &argvals);
        assert!((result - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_inner_product_orthogonal() {
        let argvals = uniform_grid(101);
        let curve1: Vec<f64> = argvals.iter().map(|&t| (2.0 * PI * t).sin()).collect();
        let curve2: Vec<f64> = argvals.iter().map(|&t| (2.0 * PI * t).cos()).collect();
        let result = inner_product(&curve1, &curve2, &argvals);
        assert!(result.abs() < 0.01);
    }

    #[test]
    fn test_inner_product_matrix_symmetry() {
        let n = 5;
        let m = 10;
        let argvals = uniform_grid(m);
        let data: Vec<f64> = (0..n * m).map(|i| (i as f64).sin()).collect();
        let mat = FdMatrix::from_column_major(data, n, m).unwrap();

        let matrix = inner_product_matrix(&mat, &argvals);

        for i in 0..n {
            for j in 0..n {
                let diff = (matrix[(i, j)] - matrix[(j, i)]).abs();
                assert!(diff < 1e-10, "Matrix should be symmetric");
            }
        }
    }

    #[test]
    fn test_knn_predict() {
        let n_train = 10;
        let n_test = 3;
        let k = 3;

        let mut distance_data = vec![0.0; n_test * n_train];
        for i in 0..n_test {
            for j in 0..n_train {
                distance_data[i + j * n_test] = ((i as f64) - (j as f64)).abs();
            }
        }
        let distance_matrix = FdMatrix::from_column_major(distance_data, n_test, n_train).unwrap();

        let y: Vec<f64> = (0..n_train).map(|i| i as f64).collect();
        let predictions = knn_predict(&distance_matrix, &y, k);

        assert_eq!(predictions.len(), n_test);
    }

    // ============== compute_adot tests ==============

    #[test]
    fn test_compute_adot_basic() {
        let n = 4;
        // Upper-triangular packed inner product: (n*(n+1))/2 = 10 elements
        // Layout: (1,1), (2,1), (2,2), (3,1), (3,2), (3,3), (4,1), (4,2), (4,3), (4,4)
        let mut inprod = vec![0.0; (n * (n + 1)) / 2];
        // Set diagonal to 1.0 (identity-like)
        // idx for (i,i): i*(i-1)/2 + i - 1 = i*(i+1)/2 - 1
        for i in 1..=n {
            let idx = i * (i - 1) / 2 + i - 1;
            inprod[idx] = 1.0;
        }

        let adot = compute_adot(n, &inprod);

        let expected_len = (n * n - n + 2) / 2;
        assert_eq!(
            adot.len(),
            expected_len,
            "Adot length should be (n^2-n+2)/2"
        );
        assert!(
            (adot[0] - PI * (n + 1) as f64).abs() < 1e-10,
            "First element should be π*(n+1), got {}",
            adot[0]
        );
        for (i, &val) in adot.iter().enumerate() {
            assert!(val.is_finite(), "Adot[{}] should be finite, got {}", i, val);
        }
    }

    #[test]
    fn test_compute_adot_n1() {
        let n = 1;
        let inprod = vec![1.0]; // (1*(1+1))/2 = 1
        let adot = compute_adot(n, &inprod);

        assert_eq!(adot.len(), 1, "n=1 should give length 1");
        assert!(
            (adot[0] - PI * 2.0).abs() < 1e-10,
            "n=1: first element should be π*2, got {}",
            adot[0]
        );
    }

    #[test]
    fn test_compute_adot_invalid() {
        // n=0
        assert!(compute_adot(0, &[]).is_empty());

        // Wrong inprod length
        assert!(compute_adot(4, &[1.0, 2.0]).is_empty());
    }

    // ============== pcvm_statistic tests ==============

    #[test]
    fn test_pcvm_statistic_basic() {
        let n = 4;
        let mut inprod = vec![0.0; (n * (n + 1)) / 2];
        for i in 1..=n {
            let idx = i * (i - 1) / 2 + i - 1;
            inprod[idx] = 1.0;
        }
        let adot = compute_adot(n, &inprod);
        let residuals = vec![0.5, -0.3, 0.2, -0.1];

        let stat = pcvm_statistic(&adot, &residuals);

        assert!(stat.is_finite(), "PCvM statistic should be finite");
        assert!(stat >= 0.0, "PCvM statistic should be non-negative");
    }

    #[test]
    fn test_pcvm_statistic_zero_residuals() {
        let n = 4;
        let mut inprod = vec![0.0; (n * (n + 1)) / 2];
        for i in 1..=n {
            let idx = i * (i - 1) / 2 + i - 1;
            inprod[idx] = 1.0;
        }
        let adot = compute_adot(n, &inprod);
        let residuals = vec![0.0, 0.0, 0.0, 0.0];

        let stat = pcvm_statistic(&adot, &residuals);
        assert!(
            stat.abs() < 1e-10,
            "PCvM with zero residuals should be ~0, got {}",
            stat
        );
    }

    #[test]
    fn test_pcvm_statistic_empty() {
        assert!(pcvm_statistic(&[], &[]).abs() < 1e-10);
        assert!(pcvm_statistic(&[1.0], &[]).abs() < 1e-10);
    }

    // ============== rp_stat tests ==============

    #[test]
    fn test_rp_stat_basic() {
        let n_proj = 3;
        let residuals = vec![0.5, -0.3, 0.2, -0.1, 0.4];

        // proj_x_ord is n_proj columns of n rows, 1-indexed ranks
        let proj_x_ord: Vec<i32> = vec![
            1, 3, 5, 2, 4, // projection 1
            2, 4, 1, 5, 3, // projection 2
            5, 1, 3, 4, 2, // projection 3
        ];

        let result = rp_stat(&proj_x_ord, &residuals, n_proj);

        assert_eq!(result.cvm.len(), n_proj);
        assert_eq!(result.ks.len(), n_proj);
        for &cvm_val in &result.cvm {
            assert!(cvm_val >= 0.0, "CvM stat should be non-negative");
            assert!(cvm_val.is_finite(), "CvM stat should be finite");
        }
        for &ks_val in &result.ks {
            assert!(ks_val >= 0.0, "KS stat should be non-negative");
            assert!(ks_val.is_finite(), "KS stat should be finite");
        }
    }

    #[test]
    fn test_rp_stat_invalid() {
        let result = rp_stat(&[], &[], 0);
        assert!(result.cvm.is_empty());
        assert!(result.ks.is_empty());

        let result = rp_stat(&[], &[1.0], 0);
        assert!(result.cvm.is_empty());
    }

    // ============== knn_loocv tests ==============

    #[test]
    fn test_knn_loocv_basic() {
        let size = 5;
        let k = 2;
        // Simple distance matrix
        let mut dist_data = vec![0.0; size * size];
        for i in 0..size {
            for j in 0..size {
                dist_data[i + j * size] = ((i as f64) - (j as f64)).abs();
            }
        }
        let dist = FdMatrix::from_column_major(dist_data, size, size).unwrap();
        let y: Vec<f64> = (0..size).map(|i| i as f64 * 2.0).collect();

        let mse = knn_loocv(&dist, &y, k);

        assert!(mse.is_finite(), "k-NN LOOCV MSE should be finite");
        assert!(mse >= 0.0, "k-NN LOOCV MSE should be non-negative");
    }

    #[test]
    fn test_knn_loocv_perfect() {
        // When nearest neighbors have the same y value, MSE should be ~0
        let n = 4;
        let k = 1;
        // Distance matrix where each pair of adjacent points is close
        let mut dist = FdMatrix::from_column_major(vec![100.0; n * n], n, n).unwrap();
        for i in 0..n {
            dist[(i, i)] = 0.0;
        }
        // Make pairs (0,1) and (2,3) very close
        dist[(0, 1)] = 0.1;
        dist[(1, 0)] = 0.1;
        dist[(2, 3)] = 0.1;
        dist[(3, 2)] = 0.1;

        // Same y for paired points
        let y = vec![1.0, 1.0, 5.0, 5.0];
        let mse = knn_loocv(&dist, &y, k);

        assert!(
            mse < 1e-10,
            "k-NN LOOCV MSE should be ~0 for perfectly paired data, got {}",
            mse
        );
    }

    #[test]
    fn test_knn_loocv_invalid() {
        let empty = FdMatrix::zeros(0, 0);
        assert!(knn_loocv(&empty, &[], 1).is_infinite());
        let single = FdMatrix::from_column_major(vec![0.0], 1, 1).unwrap();
        assert!(knn_loocv(&single, &[1.0], 0).is_infinite());
    }
}
