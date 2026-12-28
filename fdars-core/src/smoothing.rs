//! Smoothing functions for functional data.
//!
//! This module provides kernel-based smoothing methods including
//! Nadaraya-Watson, local linear, and local polynomial regression.

use crate::error::FdarError;
use crate::linalg::check_finite_input;
use crate::slice_maybe_parallel;
use crate::utility::{check_length, check_not_zero, check_positive};
#[cfg(feature = "parallel")]
use rayon::iter::ParallelIterator;

/// Gaussian kernel function.
fn gaussian_kernel(u: f64) -> f64 {
    (-0.5 * u * u).exp() / (2.0 * std::f64::consts::PI).sqrt()
}

/// Epanechnikov kernel function.
fn epanechnikov_kernel(u: f64) -> f64 {
    if u.abs() <= 1.0 {
        0.75 * (1.0 - u * u)
    } else {
        0.0
    }
}

/// Tri-cube kernel function (used by R's loess()).
fn tricube_kernel(u: f64) -> f64 {
    let abs_u = u.abs();
    if abs_u < 1.0 {
        (1.0 - abs_u.powi(3)).powi(3)
    } else {
        0.0
    }
}

/// Get kernel function by name.
fn get_kernel(kernel_type: &str) -> fn(f64) -> f64 {
    match kernel_type.to_lowercase().as_str() {
        "epanechnikov" | "epan" => epanechnikov_kernel,
        "tricube" | "tri-cube" => tricube_kernel,
        _ => gaussian_kernel,
    }
}

/// A kernel, and whether it is zero outside `[-1, 1]`.
#[derive(Clone, Copy)]
pub(crate) struct Kernel {
    weight: fn(f64) -> f64,
    compact: bool,
}

impl Kernel {
    pub(crate) fn new(kernel_type: &str) -> Self {
        let name = kernel_type.to_lowercase();
        Self {
            weight: get_kernel(kernel_type),
            compact: matches!(
                name.as_str(),
                "epanechnikov" | "epan" | "tricube" | "tri-cube"
            ),
        }
    }

    /// Logarithms of the kernel weights at `x0` relative to the largest one, `-inf` for a point
    /// outside a compact kernel. They do not underflow. `None` if no point has weight.
    fn log_weights(self, x: &[f64], x0: f64, bandwidth: f64) -> Option<Vec<f64>> {
        let distance = |&xi: &f64| (xi - x0).abs();
        if self.compact {
            let mut lw: Vec<f64> = x
                .iter()
                .map(|xi| (self.weight)(distance(xi) / bandwidth).ln())
                .collect();
            let largest = lw.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            for v in &mut lw {
                *v -= largest;
                if *v < SMALLEST_COMPACT_WEIGHT.ln() {
                    *v = f64::NEG_INFINITY;
                }
            }
            return largest.is_finite().then_some(lw);
        }
        let nearest = x.iter().map(distance).fold(f64::INFINITY, f64::min);
        let log_weight = |xi: &f64| {
            let d = distance(xi);
            if d == nearest {
                return 0.0;
            }
            // Written as a product, which stays accurate for a large d / bandwidth.
            let lw = -0.5 * ((d - nearest) / bandwidth) * ((d + nearest) / bandwidth);
            if lw.is_nan() {
                f64::NEG_INFINITY
            } else {
                lw
            }
        };
        (!x.is_empty()).then(|| x.iter().map(log_weight).collect())
    }
}

/// Sums of weights below this are not used directly, because products of them can underflow.
pub(crate) const SMALLEST_WEIGHT_SUM: f64 = 1e-100;

/// Relative weight below which a point counts as outside the window of a compact kernel. A point on
/// the edge has weight 0 or, by rounding, about 1e-16.
const SMALLEST_COMPACT_WEIGHT: f64 = 1e-14;

/// Smallest part of a sum of squares that has to be left after regression on the lower powers. It
/// has no units, and rounding errors are far below it.
const MIN_LEFT_AFTER_REGRESSION: f64 = 1e-10;

/// If the points away from `x0` have less than this part of the weight, the fit at `x0` is the mean
/// of the values there, up to rounding.
const NEGLIGIBLE_WEIGHT: f64 = 1e-16;

/// Weighted polynomial fit at `x0` from the logarithms of the weights, and the degree reached: at
/// most the number of different points with weight minus one.
///
/// The basis polynomials are `1, (x - z0), (x - z0) (x - z1), ...` with the points `z0, z1, ...` in
/// the order of their weights, so each is 0 at all points with more weight than its own, and its
/// normal equation can be divided by that weight. No sum underflows then, and the result is right
/// however different the weights are. In the limit it is the polynomial through the nearest points.
fn fit_from_log_weights(
    x: &[f64],
    y: &[f64],
    x0: f64,
    log_weights: &[f64],
    degree: usize,
) -> (f64, usize) {
    let used: Vec<usize> = (0..x.len())
        .filter(|&i| log_weights[i] > f64::NEG_INFINITY)
        .collect();
    // (values at the used points, value at x0, logarithm of the largest weight where it is not 0)
    let mut basis: Vec<(Vec<f64>, f64, f64)> = Vec::new();
    let (mut at_points, mut at_x0) = (vec![1.0; used.len()], 1.0);
    let (mut first, mut scale) = (None, 1.0);
    while basis.len() <= degree {
        let heaviest = (0..used.len())
            .filter(|&j| at_points[j] != 0.0)
            .max_by(|&a, &b| log_weights[used[a]].total_cmp(&log_weights[used[b]]));
        let Some(node) = heaviest.map(|j| used[j]) else {
            break;
        };
        if first.is_none() {
            first = Some(node);
            let largest = used.iter().map(|&i| (x[i] - x[node]).abs());
            let largest = largest.fold((x0 - x[node]).abs(), f64::max);
            scale = if largest > 0.0 { largest } else { 1.0 };
        }
        // Points much closer together than to x0 count as one.
        let same = 1e-8 * (x0 - x[first.unwrap_or(node)]).abs();
        let next = used.iter().zip(&at_points).map(|(&i, &p)| {
            let d = x[i] - x[node];
            if d.abs() <= same {
                0.0
            } else {
                p * d / scale
            }
        });
        let next = next.collect();
        let values = std::mem::replace(&mut at_points, next);
        basis.push((values, at_x0, log_weights[node]));
        at_x0 *= (x0 - x[node]) / scale;
    }
    let Some(first) = first else {
        return (f64::NAN, 0);
    };

    let k = basis.len();
    let (mut a, mut b) = (vec![0.0; k * k], vec![0.0; k]);
    for (r, (row, _, largest)) in basis.iter().enumerate() {
        for (j, &i) in used.iter().enumerate().filter(|&(j, _)| row[j] != 0.0) {
            let wp = (log_weights[i] - largest).exp() * row[j];
            for (c, (column, _, _)) in basis.iter().enumerate() {
                a[r * k + c] += wp * column[j];
            }
            b[r] += wp * (y[i] - y[first]);
        }
    }
    // Up to the scale of the rows the matrix is positive definite: no pivoting.
    for r in 0..k {
        eliminate_below(&mut a, &mut b, k, r);
    }
    let mut value = y[first];
    for r in (0..k).rev() {
        let known: f64 = (r + 1..k).map(|c| a[r * k + c] * b[c]).sum();
        b[r] = (b[r] - known) / a[r * k + r];
        value += b[r] * basis[r].1;
    }
    (value, k - 1)
}

/// Nadaraya-Watson estimate at `x0`. `None` if no observation is in the window of a compact kernel.
pub(crate) fn nadaraya_watson_at(
    x: &[f64],
    y: &[f64],
    x0: f64,
    bandwidth: f64,
    kernel: Kernel,
) -> Option<f64> {
    let mut num = 0.0;
    let mut denom = 0.0;
    for i in 0..x.len() {
        let u = (x[i] - x0) / bandwidth;
        let w = (kernel.weight)(u);
        num += w * y[i];
        denom += w;
    }
    if denom > SMALLEST_WEIGHT_SUM {
        return Some(num / denom);
    }
    let log_weights = kernel.log_weights(x, x0, bandwidth)?;
    if num.is_nan() {
        return Some(f64::NAN);
    }
    Some(fit_from_log_weights(x, y, x0, &log_weights, 0).0)
}

/// Local linear estimate at `x0`. `None` if no observation is in the window of a compact kernel.
fn local_linear_at(x: &[f64], y: &[f64], x0: f64, bandwidth: f64, kernel: Kernel) -> Option<f64> {
    // Compute weighted moments
    let mut s0 = 0.0;
    let mut s1 = 0.0;
    let mut s2 = 0.0;
    let mut t0 = 0.0;
    let mut t1 = 0.0;

    for i in 0..x.len() {
        let u = (x[i] - x0) / bandwidth;
        let w = (kernel.weight)(u);
        let d = x[i] - x0;

        s0 += w;
        s1 += w * d;
        s2 += w * d * d;
        t0 += w * y[i];
        t1 += w * y[i] * d;
    }

    if s0 > SMALLEST_WEIGHT_SUM {
        if s2 <= NEGLIGIBLE_WEIGHT * bandwidth * bandwidth * s0 {
            return Some(t0 / s0);
        }
        // The determinant is s0 * s2 for points spread evenly around x0 and 0 for a single point.
        let det = s0 * s2 - s1 * s1;
        if det > MIN_LEFT_AFTER_REGRESSION * s0 * s2 {
            return Some((s2 * t0 - s1 * t1) / det);
        }
    }
    let log_weights = kernel.log_weights(x, x0, bandwidth)?;
    if t0.is_nan() {
        return Some(f64::NAN);
    }
    match fit_from_log_weights(x, y, x0, &log_weights, 1) {
        // All points with weight are at the same x: no slope.
        (_, 0) if s0 > SMALLEST_WEIGHT_SUM => Some(t0 / s0),
        (value, _) => Some(value),
    }
}

/// Number of leading powers whose coefficients the normal equations determine: the pivots of the
/// Cholesky decomposition of `xtx` scaled to a unit diagonal, which have no units.
fn determined_powers(xtx: &[f64], p: usize) -> usize {
    let mut l = vec![0.0; p * p];
    for j in 0..p {
        for k in 0..=j {
            let unit = (xtx[j * p + j] * xtx[k * p + k]).sqrt();
            let below: f64 = (0..k).map(|m| l[j * p + m] * l[k * p + m]).sum();
            let left = xtx[j * p + k] / unit - below;
            if k < j {
                l[j * p + k] = left / l[k * p + k];
            } else if left > MIN_LEFT_AFTER_REGRESSION {
                l[j * p + j] = left.sqrt();
            } else {
                // Also if xtx[j, j] is 0.
                return j;
            }
        }
    }
    p
}

/// Number of different `x` with weight.
fn different_points(x: &[f64], log_weights: &[f64]) -> usize {
    let mut used: Vec<f64> = x
        .iter()
        .zip(log_weights)
        .filter(|(_, &lw)| lw > f64::NEG_INFINITY)
        .map(|(&xi, _)| xi)
        .collect();
    used.sort_by(f64::total_cmp);
    used.dedup();
    used.len()
}

/// Local polynomial estimate of degree `p - 1 >= 2` at `x0`. `None` if no observation is in the
/// window of a compact kernel.
fn local_polynomial_at(
    x: &[f64],
    y: &[f64],
    x0: f64,
    bandwidth: f64,
    p: usize,
    kernel: Kernel,
) -> Option<f64> {
    let (mut xtx, mut xty) =
        accumulate_weighted_normal_equations(x, y, x0, bandwidth, p, kernel.weight);
    let (s0, t0) = (xtx[0], xty[0]);
    if s0 > SMALLEST_WEIGHT_SUM {
        if xtx[p + 1] <= NEGLIGIBLE_WEIGHT * bandwidth * bandwidth * s0 {
            return Some(t0 / s0);
        }
        let determined = determined_powers(&xtx, p);
        if determined == p {
            return Some(solve_leading(&mut xtx, &mut xty, p, p)[0]);
        }
        // With fewer different points than coefficients, the polynomial of the highest degree that
        // they determine goes through them.
        let log_weights = kernel.log_weights(x, x0, bandwidth)?;
        if different_points(x, &log_weights) <= determined {
            return Some(solve_leading(&mut xtx, &mut xty, p, determined)[0]);
        }
    }
    let log_weights = kernel.log_weights(x, x0, bandwidth)?;
    if t0.is_nan() {
        return Some(f64::NAN);
    }
    Some(fit_from_log_weights(x, y, x0, &log_weights, p - 1).0)
}

/// Collect the estimates at `x_new`, or an error with the first point that has none.
fn estimates_or_error(
    operation: &'static str,
    estimates: Vec<Option<f64>>,
    x_new: &[f64],
    bandwidth: f64,
) -> Result<Vec<f64>, FdarError> {
    if let Some(i) = estimates.iter().position(Option::is_none) {
        return Err(no_data_in_window(
            operation, "x_new", i, x_new[i], bandwidth,
        ));
    }
    Ok(estimates.into_iter().flatten().collect())
}

fn no_data_in_window(
    operation: &'static str,
    name: &str,
    i: usize,
    point: f64,
    bandwidth: f64,
) -> FdarError {
    FdarError::ComputationFailed {
        operation,
        detail: format!(
            "no observation has kernel weight at {name}[{i}] = {point} (bandwidth {bandwidth}); \
             use a larger bandwidth or the gaussian kernel"
        ),
    }
}

/// Check the arguments of a smoother and return the number of observations. `y` may contain NaN,
/// which gives NaN at the points it contributes to.
fn check_points_and_values(x: &[f64], y: &[f64], x_new: &[f64]) -> Result<usize, FdarError> {
    let n = x.len();
    if n == 0 {
        return Err(FdarError::InvalidDimension {
            parameter: "x",
            expected: "non-empty slice".to_string(),
            actual: "empty".to_string(),
        });
    }
    if y.len() != n {
        return Err(FdarError::InvalidDimension {
            parameter: "y",
            expected: format!("length {n} (matching x)"),
            actual: format!("length {}", y.len()),
        });
    }
    if x_new.is_empty() {
        return Err(FdarError::InvalidDimension {
            parameter: "x_new",
            expected: "non-empty slice".to_string(),
            actual: "empty".to_string(),
        });
    }
    check_finite_input(x, "x")?;
    check_finite_input(x_new, "x_new")?;
    Ok(n)
}

/// Nadaraya-Watson kernel smoother.
///
/// # Arguments
/// * `x` - Predictor values
/// * `y` - Response values
/// * `x_new` - Points at which to evaluate the smoother
/// * `bandwidth` - Kernel bandwidth
/// * `kernel` - Kernel type ("gaussian", "epanechnikov" or "tricube")
///
/// # Returns
/// Smoothed values at x_new. With the Gaussian kernel every point has a value: where all weights
/// underflow they are compared with the largest one, and in the limit the result is the mean of the
/// nearest observations.
///
/// # Errors
/// Returns [`FdarError::InvalidDimension`] if `x` is empty, `x_new` is empty,
/// or `x` and `y` have different lengths.
/// Returns [`FdarError::InvalidParameter`] if `bandwidth` is not finite and positive or a point is
/// NaN or infinite. NaN in `y` gives NaN.
/// Returns [`FdarError::ComputationFailed`] with the first point of `x_new` that has no observation
/// in the window of a compact kernel ("epanechnikov", "tricube").
///
/// # Examples
///
/// ```
/// use fdars_core::smoothing::nadaraya_watson;
///
/// let x: Vec<f64> = (0..20).map(|i| i as f64 / 19.0).collect();
/// let y: Vec<f64> = x.iter().map(|&xi| (xi * 6.0).sin()).collect();
/// let smoothed = nadaraya_watson(&x, &y, &x, 0.1, "gaussian").unwrap();
/// assert_eq!(smoothed.len(), 20);
/// assert!(smoothed.iter().all(|v| v.is_finite()));
///
/// // At x = 3 there are no data: an error with a compact kernel, the nearest value with "gaussian".
/// assert!(nadaraya_watson(&x, &y, &[3.0], 0.1, "epanechnikov").is_err());
/// let far = nadaraya_watson(&x, &y, &[3.0], 0.01, "gaussian").unwrap();
/// assert!((far[0] - y[19]).abs() < 1e-12);
/// ```
pub fn nadaraya_watson(
    x: &[f64],
    y: &[f64],
    x_new: &[f64],
    bandwidth: f64,
    kernel: &str,
) -> Result<Vec<f64>, FdarError> {
    check_points_and_values(x, y, x_new)?;
    check_positive(bandwidth, "bandwidth")?;

    let kernel = Kernel::new(kernel);
    let estimates = slice_maybe_parallel!(x_new)
        .map(|&x0| nadaraya_watson_at(x, y, x0, bandwidth, kernel))
        .collect();
    estimates_or_error("nadaraya_watson", estimates, x_new, bandwidth)
}

/// Local linear regression smoother.
///
/// # Arguments
/// * `x` - Predictor values
/// * `y` - Response values
/// * `x_new` - Points at which to evaluate the smoother
/// * `bandwidth` - Kernel bandwidth
/// * `kernel` - Kernel type
///
/// # Returns
/// Smoothed values at x_new. They do not depend on the units of `x`. Where only one distinct `x` has
/// weight there is no slope, and the value is the mean of its observations. With the Gaussian kernel
/// every point has a value: where all weights underflow, the limit is the line through the nearest
/// observations, so far from the data the result is an extrapolation.
///
/// # Errors
/// Returns [`FdarError::InvalidDimension`] if `x` is empty, `x_new` is empty,
/// or `x` and `y` have different lengths.
/// Returns [`FdarError::InvalidParameter`] if `bandwidth` is not finite and positive or a point is
/// NaN or infinite. NaN in `y` gives NaN.
/// Returns [`FdarError::ComputationFailed`] with the first point of `x_new` that has no observation
/// in the window of a compact kernel ("epanechnikov", "tricube").
///
/// # Examples
///
/// ```
/// use fdars_core::smoothing::local_linear;
///
/// let x: Vec<f64> = (0..30).map(|i| i as f64 / 29.0).collect();
/// let y: Vec<f64> = x.iter().map(|&xi| 2.0 * xi + 1.0).collect();
/// let smoothed = local_linear(&x, &y, &x, 0.2, "gaussian").unwrap();
/// assert_eq!(smoothed.len(), 30);
/// // Local linear should fit linear data well in the interior
/// assert!((smoothed[15] - (2.0 * x[15] + 1.0)).abs() < 0.1);
/// ```
pub fn local_linear(
    x: &[f64],
    y: &[f64],
    x_new: &[f64],
    bandwidth: f64,
    kernel: &str,
) -> Result<Vec<f64>, FdarError> {
    check_points_and_values(x, y, x_new)?;
    check_positive(bandwidth, "bandwidth")?;

    let kernel = Kernel::new(kernel);
    let estimates = slice_maybe_parallel!(x_new)
        .map(|&x0| local_linear_at(x, y, x0, bandwidth, kernel))
        .collect();
    estimates_or_error("local_linear", estimates, x_new, bandwidth)
}

/// Accumulate weighted normal equations (X'WX and X'Wy) for local polynomial fit.
fn accumulate_weighted_normal_equations(
    x: &[f64],
    y: &[f64],
    x0: f64,
    bandwidth: f64,
    p: usize,
    kernel_fn: impl Fn(f64) -> f64,
) -> (Vec<f64>, Vec<f64>) {
    let n = x.len();
    let mut xtx = vec![0.0; p * p];
    let mut xty = vec![0.0; p];

    for i in 0..n {
        let u = (x[i] - x0) / bandwidth;
        let w = kernel_fn(u);
        let d = x[i] - x0;

        for j in 0..p {
            let w_dj = w * d.powi(j as i32);
            for k in 0..p {
                xtx[j * p + k] += w_dj * d.powi(k as i32);
            }
            xty[j] += w_dj * y[i];
        }
    }

    (xtx, xty)
}

/// Solve a linear system using Gaussian elimination with partial pivoting.
/// Returns the solution vector, or a zero vector if the system is singular.
/// Gaussian elimination with partial pivoting (forward pass).
/// Find the row with the largest absolute value in column `col` at or below the diagonal.
fn find_pivot(a: &[f64], p: usize, col: usize) -> usize {
    let mut max_idx = col;
    for j in (col + 1)..p {
        if a[j * p + col].abs() > a[max_idx * p + col].abs() {
            max_idx = j;
        }
    }
    max_idx
}

/// Swap two rows in both the matrix `a` and the RHS vector `b`.
fn swap_rows(a: &mut [f64], b: &mut [f64], p: usize, row_a: usize, row_b: usize) {
    for k in 0..p {
        a.swap(row_a * p + k, row_b * p + k);
    }
    b.swap(row_a, row_b);
}

/// Subtract a scaled copy of the pivot row from all rows below it.
fn eliminate_below(a: &mut [f64], b: &mut [f64], p: usize, pivot_row: usize) {
    let pivot = a[pivot_row * p + pivot_row];
    for j in (pivot_row + 1)..p {
        let factor = a[j * p + pivot_row] / pivot;
        for k in pivot_row..p {
            a[j * p + k] -= factor * a[pivot_row * p + k];
        }
        b[j] -= factor * b[pivot_row];
    }
}

/// Returns which pivots are more than rounding errors, relative to the size `sizes[i]` of row and
/// column `i`.
fn forward_eliminate(a: &mut [f64], b: &mut [f64], p: usize, sizes: &[f64]) -> Vec<bool> {
    let limit = crate::linalg::rounding_level(p);
    let mut row_sizes = sizes.to_vec();
    let mut used = vec![true; p];
    for i in 0..p {
        let max_idx = find_pivot(a, p, i);
        if max_idx != i {
            swap_rows(a, b, p, i, max_idx);
            row_sizes.swap(i, max_idx);
        }

        if a[i * p + i].abs() <= limit * row_sizes[i] * sizes[i] {
            used[i] = false;
            continue;
        }

        eliminate_below(a, b, p, i);
    }
    used
}

/// Back substitution for an upper-triangular system. Coefficients without a usable pivot are 0.
fn back_substitute(a: &[f64], b: &[f64], p: usize, used: &[bool]) -> Vec<f64> {
    let mut coefs = vec![0.0; p];
    for i in (0..p).rev() {
        let mut sum = b[i];
        for j in (i + 1)..p {
            sum -= a[i * p + j] * coefs[j];
        }
        if used[i] {
            coefs[i] = sum / a[i * p + i];
        }
    }
    coefs
}

/// Coefficients of a system of which only the first `determined` columns are independent. The others
/// get 0. The steps are those of [`solve_normal_equations`], without its limits for the pivots.
fn solve_leading(a: &mut [f64], b: &mut [f64], p: usize, determined: usize) -> Vec<f64> {
    for i in 0..determined {
        let max_idx = find_pivot(a, p, i);
        if max_idx != i {
            swap_rows(a, b, p, i, max_idx);
        }
        eliminate_below(a, b, p, i);
    }
    let mut coefs = vec![0.0; p];
    for i in (0..determined).rev() {
        let mut sum = b[i];
        for j in (i + 1)..p {
            sum -= a[i * p + j] * coefs[j];
        }
        coefs[i] = sum / a[i * p + i];
    }
    coefs
}

/// Solve normal equations `Ax = b` via Gaussian elimination with partial pivoting.
///
/// `a` is a symmetric positive semidefinite p×p matrix, `b` the right-hand side. Both are modified in
/// place. The coefficient of a column that depends on the others is 0. Whether it does is decided
/// relative to the diagonal of `a`, so the units of the columns do not matter (GH #152).
pub(crate) fn solve_normal_equations(a: &mut [f64], b: &mut [f64], p: usize) -> Vec<f64> {
    let sizes: Vec<f64> = (0..p).map(|i| a[i * p + i].abs().sqrt()).collect();
    let used = forward_eliminate(a, b, p, &sizes);
    back_substitute(a, b, p, &used)
}

/// Local polynomial regression smoother.
///
/// # Arguments
/// * `x` - Predictor values
/// * `y` - Response values
/// * `x_new` - Points at which to evaluate the smoother
/// * `bandwidth` - Kernel bandwidth
/// * `degree` - Polynomial degree
/// * `kernel` - Kernel type
///
/// # Returns
/// Smoothed values at x_new. They do not depend on the units of `x`. Where fewer
/// than `degree + 1` distinct `x` have weight, the degree is lower. With the Gaussian kernel every
/// point has a value: where all weights underflow, the limit is the polynomial through the nearest
/// observations, so far from the data the result is an extrapolation.
///
/// # Errors
/// Returns [`FdarError::InvalidDimension`] if `x` is empty, `x_new` is empty,
/// or `x` and `y` have different lengths.
/// Returns [`FdarError::InvalidParameter`] if `bandwidth` is not finite and positive or a point is
/// NaN or infinite. NaN in `y` gives NaN.
/// Returns [`FdarError::ComputationFailed`] with the first point of `x_new` that has no observation
/// in the window of a compact kernel ("epanechnikov", "tricube").
///
/// # Examples
///
/// ```
/// use fdars_core::smoothing::local_polynomial;
///
/// // A local quadratic fit gives a parabola back, also between the points.
/// let x: Vec<f64> = (0..21).map(|j| j as f64 / 20.0).collect();
/// let y: Vec<f64> = x.iter().map(|x| 1.0 + 2.0 * x - 3.0 * x * x).collect();
/// let fit = local_polynomial(&x, &y, &[0.0, 0.33], 0.2, 2, "gaussian").unwrap();
/// assert!((fit[0] - 1.0).abs() < 1e-9);
/// assert!((fit[1] - (1.0 + 0.66 - 3.0 * 0.33 * 0.33)).abs() < 1e-9);
/// ```
pub fn local_polynomial(
    x: &[f64],
    y: &[f64],
    x_new: &[f64],
    bandwidth: f64,
    degree: usize,
    kernel: &str,
) -> Result<Vec<f64>, FdarError> {
    check_points_and_values(x, y, x_new)?;
    check_positive(bandwidth, "bandwidth")?;
    if degree == 0 {
        return nadaraya_watson(x, y, x_new, bandwidth, kernel);
    }

    if degree == 1 {
        return local_linear(x, y, x_new, bandwidth, kernel);
    }

    let kernel = Kernel::new(kernel);
    let p = degree + 1; // Number of coefficients
    let estimates = slice_maybe_parallel!(x_new)
        .map(|&x0| local_polynomial_at(x, y, x0, bandwidth, p, kernel))
        .collect();
    estimates_or_error("local_polynomial", estimates, x_new, bandwidth)
}

/// k-Nearest Neighbors smoother.
///
/// # Arguments
/// * `x` - Predictor values
/// * `y` - Response values
/// * `x_new` - Points at which to evaluate the smoother
/// * `k` - Number of neighbors
///
/// # Returns
/// Smoothed values at x_new
///
/// # Errors
/// Returns [`FdarError::InvalidDimension`] if `x` is empty, `x_new` is empty,
/// or `x` and `y` have different lengths.
/// Returns [`FdarError::InvalidParameter`] if `k` is zero or a point is NaN or infinite. NaN in `y`
/// gives NaN at the points that have it as a neighbour.
pub fn knn_smoother(x: &[f64], y: &[f64], x_new: &[f64], k: usize) -> Result<Vec<f64>, FdarError> {
    let n = check_points_and_values(x, y, x_new)?;
    if k == 0 {
        return Err(FdarError::InvalidParameter {
            parameter: "k",
            message: "must be at least 1".to_string(),
        });
    }

    let k = k.min(n);

    Ok(slice_maybe_parallel!(x_new)
        .map(|&x0| {
            // Compute distances
            let mut distances: Vec<(usize, f64)> = x
                .iter()
                .enumerate()
                .map(|(i, &xi)| (i, (xi - x0).abs()))
                .collect();

            // Partial sort to get k nearest
            distances.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));

            // Average of k nearest neighbors
            let sum: f64 = distances.iter().take(k).map(|(i, _)| y[*i]).sum();
            sum / k as f64
        })
        .collect())
}

/// Compute smoothing matrix for Nadaraya-Watson.
///
/// Returns the smoother matrix S such that y_hat = S * y.
///
/// # Errors
/// Returns [`FdarError::InvalidDimension`] if `x` is empty.
/// Returns [`FdarError::InvalidParameter`] if `bandwidth` is not finite and positive or `x` has NaN
/// or infinite values.
pub fn smoothing_matrix_nw(x: &[f64], bandwidth: f64, kernel: &str) -> Result<Vec<f64>, FdarError> {
    let n = x.len();
    if n == 0 {
        return Err(FdarError::InvalidDimension {
            parameter: "x",
            expected: "non-empty slice".to_string(),
            actual: "empty".to_string(),
        });
    }
    check_finite_input(x, "x")?;
    check_positive(bandwidth, "bandwidth")?;

    let kernel_fn = get_kernel(kernel);
    let mut s = vec![0.0; n * n];

    for i in 0..n {
        let mut row_sum = 0.0;
        for j in 0..n {
            let u = (x[j] - x[i]) / bandwidth;
            s[i + j * n] = kernel_fn(u);
            row_sum += s[i + j * n];
        }
        if row_sum > 1e-10 {
            for j in 0..n {
                s[i + j * n] /= row_sum;
            }
        }
    }

    Ok(s)
}

// ─── Cross-Validation for Kernel Smoothers ──────────────────────────────────

/// CV criterion type for bandwidth selection.
///
/// Marked `#[non_exhaustive]` so future criteria can be added without a breaking
/// change; match on it with a wildcard arm.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum CvCriterion {
    /// Leave-one-out cross-validation (R's `CV.S`).
    Cv,
    /// Generalized cross-validation (R's `GCV.S`).
    Gcv,
    /// Corrected Akaike information criterion for the smoother (AICc of
    /// Hurvich, Simonoff & Tsai 1998):
    /// `ln(RSS/n) + 1 + 2·(tr(S) + 1) / (n − tr(S) − 2)`, with the smoother-matrix
    /// trace `tr(S)` as the effective degrees of freedom (the same trace GCV
    /// uses). See [`aic_smoother`].
    Aic,
}

/// Where the selected bandwidth lies relative to the searched range.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BandwidthBoundary {
    /// The criterion minimum is bracketed by the grid (and refined).
    Interior,
    /// The minimum is at the lower end of the range: the true optimum may be
    /// smaller — widen the range downwards before trusting `h_opt`.
    Lower,
    /// The minimum is at the upper end of the range: the true optimum may be
    /// larger — widen the range upwards before trusting `h_opt`.
    Upper,
}

/// Result of bandwidth optimization.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct OptimBandwidthResult {
    /// Optimal bandwidth.
    pub h_opt: f64,
    /// Criterion used.
    pub criterion: CvCriterion,
    /// Criterion value at optimal h.
    pub value: f64,
    /// Whether `h_opt` is interior or sits on an edge of the searched range.
    pub boundary: BandwidthBoundary,
    /// The `(h_min, h_max)` range actually searched (the data-driven default
    /// when `h_range` was `None` or invalid).
    pub h_range: (f64, f64),
}

/// Require at least two observations, all finite.
fn check_smoother_data(x: &[f64], y: &[f64]) -> Result<(), FdarError> {
    if x.len() < 2 {
        return Err(FdarError::InvalidDimension {
            parameter: "x",
            expected: "at least 2 values".to_string(),
            actual: x.len().to_string(),
        });
    }
    check_length(y.len(), x.len(), "y")?;
    check_finite_input(x, "x")?;
    check_finite_input(y, "y")
}

/// Leave-one-out prediction of observation `i` from row `i` of the smoother matrix `s` without its
/// diagonal, scaled to sum 1. `None` if no other observation has kernel weight.
fn loo_prediction(
    s: &[f64],
    i: usize,
    x: &[f64],
    y: &[f64],
    bandwidth: f64,
    kernel: Kernel,
) -> Option<f64> {
    let n = x.len();
    let weight = |j: usize| if j == i { 0.0 } else { s[i + j * n] };
    let row_sum: f64 = (0..n).map(weight).sum();
    if row_sum > 1e-10 {
        return Some((0..n).map(|j| weight(j) / row_sum * y[j]).sum());
    }
    let others = |v: &[f64]| [&v[..i], &v[i + 1..]].concat();
    nadaraya_watson_at(&others(x), &others(y), x[i], bandwidth, kernel)
}

/// LOO-CV score for a kernel smoother (R's `CV.S`).
///
/// Computes the leave-one-out CV score by zeroing the diagonal of the
/// smoothing matrix, re-normalizing rows, and computing mean squared error.
/// If all Gaussian weights of the other observations underflow, they are taken relative to the
/// largest one, as in [`nadaraya_watson`].
///
/// # Arguments
/// * `x` — Predictor values
/// * `y` — Response values
/// * `bandwidth` — Kernel bandwidth
/// * `kernel` — Kernel type ("gaussian", "epanechnikov", "tricube")
///
/// # Returns
/// Mean squared LOO prediction error, or `INFINITY` if inputs are invalid, including NaN in `x` or
/// `y`, or if an observation has no other one in the window of a compact kernel and so no
/// prediction. [`try_cv_smoother`] returns an error instead.
pub fn cv_smoother(x: &[f64], y: &[f64], bandwidth: f64, kernel: &str) -> f64 {
    try_cv_smoother(x, y, bandwidth, kernel).unwrap_or(f64::INFINITY)
}

/// Fallible counterpart of [`cv_smoother`]: same result on valid input.
///
/// # Errors
///
/// [`FdarError::InvalidDimension`] if there are fewer than two observations or `y` has the wrong
/// length, and [`FdarError::InvalidParameter`] if `x` or `y` is not finite or `bandwidth` is not
/// finite and positive. [`FdarError::ComputationFailed`] with the first observation that has no
/// other one in the window of a compact kernel.
pub fn try_cv_smoother(
    x: &[f64],
    y: &[f64],
    bandwidth: f64,
    kernel: &str,
) -> Result<f64, FdarError> {
    check_smoother_data(x, y)?;
    let s = smoothing_matrix_nw(x, bandwidth, kernel)?;
    let kernel = Kernel::new(kernel);
    let mut mse = 0.0;
    for i in 0..x.len() {
        let y_hat = loo_prediction(&s, i, x, y, bandwidth, kernel)
            .ok_or_else(|| no_data_in_window("cv_smoother", "x", i, x[i], bandwidth))?;
        let resid = y[i] - y_hat;
        mse += resid * resid;
    }
    Ok(mse / x.len() as f64)
}

/// GCV score for a kernel smoother (R's `GCV.S`).
///
/// Computes `(RSS / n) / (1 - tr(S) / n)²`.
///
/// # Arguments
/// * `x` — Predictor values
/// * `y` — Response values
/// * `bandwidth` — Kernel bandwidth
/// * `kernel` — Kernel type
///
/// # Returns
/// GCV score, or `INFINITY` if inputs are invalid (including NaN in `x` or `y`) or denominator is
/// near zero. [`try_gcv_smoother`] returns an error for invalid input.
pub fn gcv_smoother(x: &[f64], y: &[f64], bandwidth: f64, kernel: &str) -> f64 {
    let n = x.len();
    if check_smoother_data(x, y).is_err() {
        return f64::INFINITY;
    }

    let s = match smoothing_matrix_nw(x, bandwidth, kernel) {
        Ok(s) => s,
        Err(_) => return f64::INFINITY,
    };

    // y_hat = S * y
    let mut rss = 0.0;
    for i in 0..n {
        let y_hat: f64 = (0..n).map(|j| s[i + j * n] * y[j]).sum();
        let resid = y[i] - y_hat;
        rss += resid * resid;
    }

    // trace(S) = sum of diagonal
    let trace_s: f64 = (0..n).map(|i| s[i + i * n]).sum();

    let denom = 1.0 - trace_s / n as f64;
    if denom.abs() < 1e-10 {
        f64::INFINITY
    } else {
        (rss / n as f64) / (denom * denom)
    }
}

/// Fallible counterpart of [`gcv_smoother`]: same result on valid input.
///
/// # Errors
///
/// [`FdarError::InvalidDimension`] if there are fewer than two observations or `y` has the wrong
/// length, and [`FdarError::InvalidParameter`] if `x` or `y` is not finite or `bandwidth` is not
/// finite and positive.
pub fn try_gcv_smoother(
    x: &[f64],
    y: &[f64],
    bandwidth: f64,
    kernel: &str,
) -> Result<f64, FdarError> {
    check_smoother_data(x, y)?;
    check_positive(bandwidth, "bandwidth")?;
    Ok(gcv_smoother(x, y, bandwidth, kernel))
}

/// AICc score for a kernel smoother (Hurvich, Simonoff & Tsai 1998).
///
/// Computes the corrected AIC
///
/// `AICc = ln(RSS/n) + 1 + 2·(tr(S) + 1) / (n − tr(S) − 2)`
///
/// (Hurvich, Simonoff & Tsai 1998, *JRSS-B* 60:271–293, eq. 3), where `RSS` and
/// `tr(S)` come from the same Nadaraya–Watson smoother matrix `S` that
/// [`gcv_smoother`] uses; `tr(S)` is the effective degrees of freedom.
///
/// The plain smoother AIC `n·ln(RSS/n) + 2·tr(S)` is *not* usable for bandwidth
/// selection: as `h → 0`, `S → I`, `RSS → 0` and `ln(RSS/n) → −∞` faster than the
/// bounded penalty grows, so it always picks the smallest bandwidth searched.
/// The AICc penalty diverges as `tr(S) → n − 2`, which keeps the minimiser
/// away from interpolation.
///
/// # Arguments
/// * `x` — Predictor values
/// * `y` — Response values
/// * `bandwidth` — Kernel bandwidth
/// * `kernel` — Kernel type ("gaussian", "epanechnikov", "tricube")
///
/// # Returns
/// AICc score, or `INFINITY` if inputs are invalid (n < 2, length mismatch, NaN in `x` or `y`, or
/// non-positive bandwidth) or the smoother is too close to interpolation
/// (`n − tr(S) − 2 ≤ 0`). [`try_aic_smoother`] returns an error for invalid input.
///
/// # Examples
///
/// ```
/// use fdars_core::smoothing::aic_smoother;
///
/// let x: Vec<f64> = (0..30).map(|i| i as f64 / 29.0).collect();
/// let y: Vec<f64> = x.iter().map(|&t| (6.0 * t).sin()).collect();
/// assert!(aic_smoother(&x, &y, 0.1, "gaussian").is_finite());
/// // A bandwidth far below the grid spacing interpolates: tr(S) ≈ n.
/// assert_eq!(aic_smoother(&x, &y, 1e-4, "gaussian"), f64::INFINITY);
/// ```
pub fn aic_smoother(x: &[f64], y: &[f64], bandwidth: f64, kernel: &str) -> f64 {
    let n = x.len();
    if check_smoother_data(x, y).is_err() {
        return f64::INFINITY;
    }

    let s = match smoothing_matrix_nw(x, bandwidth, kernel) {
        Ok(s) => s,
        Err(_) => return f64::INFINITY,
    };

    // y_hat = S * y  →  RSS
    let mut rss = 0.0;
    for i in 0..n {
        let y_hat: f64 = (0..n).map(|j| s[i + j * n] * y[j]).sum();
        let resid = y[i] - y_hat;
        rss += resid * resid;
    }

    // trace(S) = sum of diagonal — same hat-matrix trace GCV uses as df
    let trace_s: f64 = (0..n).map(|i| s[i + i * n]).sum();

    let n_f = n as f64;
    let denom = n_f - trace_s - 2.0;
    if denom <= 0.0 {
        return f64::INFINITY;
    }
    (rss / n_f).max(1e-300).ln() + 1.0 + 2.0 * (trace_s + 1.0) / denom
}

/// Fallible counterpart of [`aic_smoother`]: same result on valid input.
///
/// # Errors
///
/// [`FdarError::InvalidDimension`] if there are fewer than two observations or `y` has the wrong
/// length, and [`FdarError::InvalidParameter`] if `x` or `y` is not finite or `bandwidth` is not
/// finite and positive.
pub fn try_aic_smoother(
    x: &[f64],
    y: &[f64],
    bandwidth: f64,
    kernel: &str,
) -> Result<f64, FdarError> {
    check_smoother_data(x, y)?;
    check_positive(bandwidth, "bandwidth")?;
    Ok(aic_smoother(x, y, bandwidth, kernel))
}

/// Relative kernel weight `K(u)/K(0)` a neighbour must keep at the smallest
/// default bandwidth (`e^-2`, i.e. two standard deviations for the Gaussian).
const MIN_NEIGHBOUR_WEIGHT: f64 = 0.135_335_283_236_612_7;

/// Scaled distance `u*` at which `K(u*)/K(0) = MIN_NEIGHBOUR_WEIGHT`
/// (bisection; all supported kernels decrease monotonically on `[0, ∞)`).
fn kernel_weight_radius(kernel: &str) -> f64 {
    let k = get_kernel(kernel);
    let k0 = k(0.0);
    let (mut lo, mut hi) = (0.0_f64, 16.0_f64);
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        if k(mid) >= MIN_NEIGHBOUR_WEIGHT * k0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    lo
}

/// Largest nearest-distinct-neighbour distance of the design, or `None` when
/// there are fewer than two distinct finite `x` values.
fn max_nearest_neighbour_distance(x: &[f64]) -> Option<f64> {
    let mut xs: Vec<f64> = x.iter().copied().filter(|v| v.is_finite()).collect();
    xs.sort_by(f64::total_cmp);
    xs.dedup();
    if xs.len() < 2 {
        return None;
    }
    let gaps: Vec<f64> = xs.windows(2).map(|w| w[1] - w[0]).collect();
    let last = gaps.len() - 1;
    let nn = (0..xs.len()).map(|i| match i {
        0 => gaps[0],
        i if i > last => gaps[last],
        i => gaps[i - 1].min(gaps[i]),
    });
    Some(nn.fold(0.0, f64::max))
}

/// Data-driven default bandwidth range `(h_lo, h_hi)`.
///
/// `h_lo` is the smallest bandwidth at which every observation still has a
/// neighbour with relative kernel weight ≥ `e^-2` (largest nearest-neighbour
/// distance divided by the kernel radius `u*`), so the smoother is not
/// degenerate; `h_hi` is half the data range (at least `2·h_lo`).
fn default_bandwidth_range(x: &[f64], kernel: &str) -> (f64, f64) {
    let Some(nn_max) = max_nearest_neighbour_distance(x) else {
        return (1e-10, 2e-10);
    };
    let x_min = x
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .fold(f64::INFINITY, f64::min);
    let x_max = x
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .fold(f64::NEG_INFINITY, f64::max);
    let h_lo = nn_max / kernel_weight_radius(kernel);
    let h_hi = (0.5 * (x_max - x_min)).max(2.0 * h_lo);
    (h_lo, h_hi)
}

/// Golden-section search for the minimum of `f(exp(t))` on `t ∈ [a, b]`;
/// returns the best `(h, score)` evaluated.
fn golden_section_log_h(f: impl Fn(f64) -> f64, mut a: f64, mut b: f64) -> (f64, f64) {
    const INV_PHI: f64 = 0.618_033_988_749_894_8;
    let mut c = b - INV_PHI * (b - a);
    let mut d = a + INV_PHI * (b - a);
    let mut fc = f(c.exp());
    let mut fd = f(d.exp());
    let mut best = if fd < fc { (d, fd) } else { (c, fc) };
    for _ in 0..100 {
        if (b - a) < 1e-7 {
            break;
        }
        if fc <= fd {
            b = d;
            d = c;
            fd = fc;
            c = b - INV_PHI * (b - a);
            fc = f(c.exp());
            if fc < best.1 {
                best = (c, fc);
            }
        } else {
            a = c;
            c = d;
            fc = fd;
            d = a + INV_PHI * (b - a);
            fd = f(d.exp());
            if fd < best.1 {
                best = (d, fd);
            }
        }
    }
    (best.0.exp(), best.1)
}

/// Bandwidth optimizer for kernel smoothers (R's `optim.np`).
///
/// Minimises the chosen criterion (CV, GCV or AICc) over a **log-spaced** grid
/// of `n_grid` bandwidths in `[h_min, h_max]`, then refines an interior grid
/// minimum by golden-section search (in `ln h`) on the bracket formed by its
/// two grid neighbours. The returned
/// [`boundary`](OptimBandwidthResult::boundary) says whether the minimum was
/// bracketed ([`BandwidthBoundary::Interior`]) or landed on an end of the range
/// (`Lower` / `Upper`, no refinement) — in the latter case the true optimum may
/// lie outside the range and the search should be widened.
///
/// With fewer than two observations, a wrong length of `y` or NaN or infinite values in `x` or `y`,
/// `h_opt`, `value` and `h_range` are NaN and `boundary` means nothing. [`try_optim_bandwidth`]
/// returns an error instead.
///
/// If the criterion is infinite at every bandwidth of the grid, `h_opt` is NaN and `value` is
/// infinite. This is the case for CV with a compact kernel if every bandwidth leaves an observation
/// without a neighbour, and for AIC with too few observations. [`try_optim_bandwidth`] returns an
/// error here too.
///
/// # Arguments
/// * `x` — Predictor values
/// * `y` — Response values
/// * `h_range` — Optional `(h_min, h_max)` with `0 < h_min < h_max` (both
///   finite). `None` **or an invalid range** selects the data-driven default:
///   `h_min` is the largest nearest-neighbour distance of `x` divided by the
///   kernel radius `u*` with `K(u*)/K(0) = e^-2` (so every point keeps a
///   neighbour with non-negligible weight: `u* = 2` for the Gaussian, ≈ 1.07
///   Epanechnikov, ≈ 1.27 tricube), and `h_max` is half the range of `x`. The
///   range actually searched is reported in
///   [`h_range`](OptimBandwidthResult::h_range).
/// * `criterion` — CV, GCV or AIC (AICc, see [`aic_smoother`])
/// * `kernel` — Kernel type
/// * `n_grid` — Number of grid points (at least 2; 50 is a good default)
///
/// # Examples
///
/// ```
/// use fdars_core::smoothing::{optim_bandwidth, BandwidthBoundary, CvCriterion};
///
/// let x: Vec<f64> = (0..50).map(|i| i as f64 / 49.0).collect();
/// let y: Vec<f64> = x
///     .iter()
///     .enumerate()
///     .map(|(i, &t)| (4.0 * std::f64::consts::PI * t).sin() + 0.2 * ((i * 7 % 11) as f64 / 5.0 - 1.0))
///     .collect();
/// let result = optim_bandwidth(&x, &y, None, CvCriterion::Gcv, "gaussian", 50);
/// assert_eq!(result.boundary, BandwidthBoundary::Interior);
/// assert!(result.h_opt > result.h_range.0 && result.h_opt < result.h_range.1);
/// assert!(result.value.is_finite());
/// ```
pub fn optim_bandwidth(
    x: &[f64],
    y: &[f64],
    h_range: Option<(f64, f64)>,
    criterion: CvCriterion,
    kernel: &str,
    n_grid: usize,
) -> OptimBandwidthResult {
    if check_smoother_data(x, y).is_err() {
        return OptimBandwidthResult {
            h_opt: f64::NAN,
            criterion,
            value: f64::NAN,
            boundary: BandwidthBoundary::Lower,
            h_range: (f64::NAN, f64::NAN),
        };
    }
    let n_grid = n_grid.max(2);

    let (h_min, h_max) = match h_range {
        Some((lo, hi)) if lo > 0.0 && hi > lo && hi.is_finite() => (lo, hi),
        _ => default_bandwidth_range(x, kernel),
    };

    let score_fn = match criterion {
        CvCriterion::Cv => cv_smoother,
        CvCriterion::Gcv => gcv_smoother,
        CvCriterion::Aic => aic_smoother,
    };
    let score = |h: f64| score_fn(x, y, h, kernel);

    let (t_min, t_max) = (h_min.ln(), h_max.ln());
    let t_at = |i: usize| t_min + (t_max - t_min) * i as f64 / (n_grid - 1) as f64;
    let grid_h = |i: usize| match i {
        0 => h_min,
        i if i == n_grid - 1 => h_max,
        i => t_at(i).exp(),
    };

    let mut best_i = 0;
    let mut best_score = f64::INFINITY;
    for i in 0..n_grid {
        let sc = score(grid_h(i));
        if sc < best_score {
            best_score = sc;
            best_i = i;
        }
    }

    let (boundary, h_opt, value) = if best_score == f64::INFINITY {
        (BandwidthBoundary::Lower, f64::NAN, best_score)
    } else if best_i == 0 {
        (BandwidthBoundary::Lower, h_min, best_score)
    } else if best_i == n_grid - 1 {
        (BandwidthBoundary::Upper, h_max, best_score)
    } else {
        let (h_ref, s_ref) = golden_section_log_h(score, t_at(best_i - 1), t_at(best_i + 1));
        if s_ref < best_score {
            (BandwidthBoundary::Interior, h_ref, s_ref)
        } else {
            (BandwidthBoundary::Interior, grid_h(best_i), best_score)
        }
    };

    OptimBandwidthResult {
        h_opt,
        criterion,
        value,
        boundary,
        h_range: (h_min, h_max),
    }
}

/// Fallible counterpart of [`optim_bandwidth`]: same result on valid input.
///
/// # Errors
///
/// [`FdarError::InvalidDimension`] if there are fewer than two observations or `y` has the wrong
/// length, and [`FdarError::InvalidParameter`] if `x` or `y` is not finite, `h_range` is not finite
/// with `0 < h_min < h_max` or `n_grid < 2`. [`FdarError::ComputationFailed`] if the criterion is
/// infinite at every bandwidth of the grid.
///
/// # Examples
///
/// ```
/// use fdars_core::smoothing::{try_optim_bandwidth, CvCriterion};
///
/// let x: Vec<f64> = (0..20).map(|i| i as f64 / 19.0).collect();
/// let mut y: Vec<f64> = x.iter().map(|&t| (6.0 * t).sin()).collect();
/// assert!(try_optim_bandwidth(&x, &y, None, CvCriterion::Gcv, "gaussian", 20).is_ok());
/// y[3] = f64::NAN;
/// assert!(try_optim_bandwidth(&x, &y, None, CvCriterion::Gcv, "gaussian", 20).is_err());
/// ```
pub fn try_optim_bandwidth(
    x: &[f64],
    y: &[f64],
    h_range: Option<(f64, f64)>,
    criterion: CvCriterion,
    kernel: &str,
    n_grid: usize,
) -> Result<OptimBandwidthResult, FdarError> {
    check_smoother_data(x, y)?;
    if let Some((lo, hi)) = h_range {
        check_positive(lo, "h_range")?;
        check_positive(hi, "h_range")?;
        if hi <= lo {
            return Err(FdarError::InvalidParameter {
                parameter: "h_range",
                message: format!("must have h_min < h_max, got ({lo}, {hi})"),
            });
        }
    }
    if n_grid < 2 {
        return Err(FdarError::InvalidParameter {
            parameter: "n_grid",
            message: format!("must be at least 2, got {n_grid}"),
        });
    }
    let result = optim_bandwidth(x, y, h_range, criterion, kernel, n_grid);
    if result.h_opt.is_nan() {
        return Err(FdarError::ComputationFailed {
            operation: "optim_bandwidth",
            detail: format!(
                "{criterion:?} is infinite at every bandwidth from {} to {}",
                result.h_range.0, result.h_range.1
            ),
        });
    }
    Ok(result)
}

// ─── kNN CV Functions ───────────────────────────────────────────────────────

/// Result of kNN k-selection by cross-validation.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct KnnCvResult {
    /// Optimal k (number of neighbors).
    pub optimal_k: usize,
    /// CV error for each k tested (index 0 = k=1).
    pub cv_errors: Vec<f64>,
}

/// Neighbours of observation `i` (excluding `i` itself), sorted by distance
/// `|x[j] - x[i]|`; equal distances are ordered by ascending index `j`.
fn sorted_loo_neighbors(x: &[f64], i: usize) -> Vec<(usize, f64)> {
    let mut dists: Vec<(usize, f64)> = (0..x.len())
        .filter(|&j| j != i)
        .map(|j| (j, (x[j] - x[i]).abs()))
        .collect();
    dists.sort_by(|a, b| {
        a.1.partial_cmp(&b.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.0.cmp(&b.0))
    });
    dists
}

/// Epanechnikov-weighted kNN prediction from the first `k` entries of a
/// sorted neighbour list that does **not** contain the target observation.
///
/// The bandwidth is the midpoint between the k-th neighbour distance `d_k`
/// and the first neighbour distance strictly greater than `d_k` (or `2 d_k`
/// when no such neighbour exists), so all `k` neighbours have `u < 1` and a
/// positive kernel weight even when several neighbours tie at `d_k`. If the
/// weights still vanish numerically, the unweighted mean of the `k`
/// neighbours is returned.
fn knn_epan_predict(neighbors: &[(usize, f64)], y: &[f64], k: usize) -> f64 {
    let k = k.min(neighbors.len());
    if k == 0 {
        return f64::NAN;
    }
    let d_k = neighbors[k - 1].1;
    let d_next = neighbors[k..]
        .iter()
        .map(|&(_, d)| d)
        .find(|&d| d > d_k)
        .unwrap_or(d_k * 2.0);
    // 0 if the neighbours are at the point itself; then any bandwidth gives them equal weights.
    let h = (d_k + d_next) / 2.0;
    let h = if h > 0.0 { h } else { 1.0 };

    let mut num = 0.0;
    let mut den = 0.0;
    for &(j, dist) in &neighbors[..k] {
        let w = epanechnikov_kernel(dist / h);
        num += w * y[j];
        den += w;
    }
    if den > 1e-10 {
        num / den
    } else {
        neighbors[..k].iter().map(|&(j, _)| y[j]).sum::<f64>() / k as f64
    }
}

/// Global LOO-CV for kNN k selection (R's `knn.gcv`).
///
/// For each candidate k, computes the exact leave-one-out prediction error
/// of a kernel-weighted kNN estimator with Epanechnikov kernel:
///
/// ```text
/// CV(k) = (1/n) Σ_i (y_i − ŷ_{−i,k}(x_i))²
/// ```
///
/// where `ŷ_{−i,k}` is built from the k nearest neighbours of `x_i` among
/// the *other* observations; `y_i` never enters its own prediction. Despite
/// the name (kept for parity with R's `knn.gcv`, "global" as opposed to the
/// per-point [`knn_lcv`]), this is exact LOO, not the generalised-CV trace
/// approximation.
///
/// **Ties.** Neighbours at equal distance are ordered by ascending
/// observation index, so on an equally spaced grid the k-th neighbour is
/// chosen deterministically. The bandwidth extends past the tie (midpoint
/// to the next strictly larger distance), so each of the k chosen
/// neighbours receives positive weight.
///
/// With fewer than two observations LOO is undefined and `cv_errors` is
/// `[NaN]` (`optimal_k = 1`). If `y` has the wrong length or `x` or `y` has NaN
/// or infinite values, all `cv_errors` are NaN and `optimal_k = 1` means
/// nothing. [`try_knn_gcv`] returns an error instead.
///
/// # Arguments
/// * `x` — Predictor values
/// * `y` — Response values
/// * `max_k` — Maximum k to test (tests k = 1, 2, …, max_k)
///
/// # Examples
///
/// ```
/// use fdars_core::knn_gcv;
/// let x: Vec<f64> = (0..40).map(|i| i as f64 / 39.0).collect();
/// let y: Vec<f64> = x.iter().map(|&t| (6.0 * t).sin()).collect();
/// let r = knn_gcv(&x, &y, 8);
/// assert_eq!(r.cv_errors.len(), 8);
/// assert!(r.optimal_k >= 1 && r.optimal_k <= 8);
/// ```
pub fn knn_gcv(x: &[f64], y: &[f64], max_k: usize) -> KnnCvResult {
    let n = x.len();
    if n < 2 {
        return KnnCvResult {
            optimal_k: 1,
            cv_errors: vec![f64::NAN],
        };
    }
    let max_k = max_k.min(n - 1).max(1);
    if check_smoother_data(x, y).is_err() {
        return KnnCvResult {
            optimal_k: 1,
            cv_errors: vec![f64::NAN; max_k],
        };
    }

    let sorted_neighbors: Vec<Vec<(usize, f64)>> =
        (0..n).map(|i| sorted_loo_neighbors(x, i)).collect();

    let cv_errors: Vec<f64> = (1..=max_k)
        .map(|k| {
            let sse: f64 = (0..n)
                .map(|i| (y[i] - knn_epan_predict(&sorted_neighbors[i], y, k)).powi(2))
                .sum();
            sse / n as f64
        })
        .collect();

    let optimal_k = cv_errors
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
        .map_or(1, |(i, _)| i + 1);

    KnnCvResult {
        optimal_k,
        cv_errors,
    }
}

/// Fallible counterpart of [`knn_gcv`]: same result on valid input.
///
/// # Errors
///
/// [`FdarError::InvalidDimension`] if there are fewer than two observations, `y` has the wrong length
/// or `max_k` is zero, and [`FdarError::InvalidParameter`] if `x` or `y` is not finite.
pub fn try_knn_gcv(x: &[f64], y: &[f64], max_k: usize) -> Result<KnnCvResult, FdarError> {
    check_smoother_data(x, y)?;
    check_not_zero(max_k, "max_k")?;
    Ok(knn_gcv(x, y, max_k))
}

/// Local (per-observation) LOO-CV for kNN k selection (R's `knn.lcv`).
///
/// For each observation, independently selects the best k by minimizing
/// the absolute LOO prediction error at that point.
///
/// # Arguments
/// * `x` — Predictor values
/// * `y` — Response values
/// * `max_k` — Maximum k to test
///
/// # Returns
/// Vector of per-observation optimal k values (length n). They are 0, which is not a valid number of
/// neighbours, if there are fewer than two observations, `y` has the wrong length or `x` or `y` has
/// NaN or infinite values. [`try_knn_lcv`] returns an error instead.
pub fn knn_lcv(x: &[f64], y: &[f64], max_k: usize) -> Vec<usize> {
    let n = x.len();
    if check_smoother_data(x, y).is_err() {
        return vec![0; n];
    }
    let max_k = max_k.min(n - 1).max(1);

    let mut per_obs_k = vec![1usize; n];

    for i in 0..n {
        // Sort neighbors by distance (excluding self; ties by index)
        let neighbors = sorted_loo_neighbors(x, i);

        let mut best_k = 1;
        let mut best_err = f64::INFINITY;

        for k in 1..=max_k {
            // Simple kNN average of k nearest neighbors
            let sum: f64 = neighbors.iter().take(k).map(|&(j, _)| y[j]).sum();
            let y_hat = sum / k as f64;
            let err = (y[i] - y_hat).abs();
            if err < best_err {
                best_err = err;
                best_k = k;
            }
        }
        per_obs_k[i] = best_k;
    }

    per_obs_k
}

/// Fallible counterpart of [`knn_lcv`]: same result on valid input.
///
/// # Errors
///
/// [`FdarError::InvalidDimension`] if there are fewer than two observations, `y` has the wrong length
/// or `max_k` is zero, and [`FdarError::InvalidParameter`] if `x` or `y` is not finite.
pub fn try_knn_lcv(x: &[f64], y: &[f64], max_k: usize) -> Result<Vec<usize>, FdarError> {
    check_smoother_data(x, y)?;
    check_not_zero(max_k, "max_k")?;
    Ok(knn_lcv(x, y, max_k))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_helpers::uniform_grid;

    // ============== Nadaraya-Watson tests ==============

    #[test]
    fn test_nw_constant_data() {
        let x = uniform_grid(20);
        let y: Vec<f64> = vec![5.0; 20];

        let y_smooth = nadaraya_watson(&x, &y, &x, 0.1, "gaussian").unwrap();

        // Smoothing constant data should return constant
        for &yi in &y_smooth {
            assert!(
                (yi - 5.0).abs() < 0.1,
                "Constant data should remain constant"
            );
        }
    }

    #[test]
    fn test_nw_linear_data() {
        let x = uniform_grid(50);
        let y: Vec<f64> = x.iter().map(|&xi| 2.0 * xi + 1.0).collect();

        let y_smooth = nadaraya_watson(&x, &y, &x, 0.2, "gaussian").unwrap();

        // Linear data should be approximately preserved (with some edge effects)
        for i in 10..40 {
            let expected = 2.0 * x[i] + 1.0;
            assert!(
                (y_smooth[i] - expected).abs() < 0.2,
                "Linear trend should be approximately preserved"
            );
        }
    }

    #[test]
    fn test_nw_gaussian_vs_epanechnikov() {
        let x = uniform_grid(30);
        let y: Vec<f64> = x
            .iter()
            .map(|&xi| (2.0 * std::f64::consts::PI * xi).sin())
            .collect();

        let y_gauss = nadaraya_watson(&x, &y, &x, 0.1, "gaussian").unwrap();
        let y_epan = nadaraya_watson(&x, &y, &x, 0.1, "epanechnikov").unwrap();

        // Both should produce valid output
        assert_eq!(y_gauss.len(), 30);
        assert_eq!(y_epan.len(), 30);

        // They should be different (different kernels)
        let diff: f64 = y_gauss
            .iter()
            .zip(&y_epan)
            .map(|(a, b)| (a - b).abs())
            .sum();
        assert!(
            diff > 0.0,
            "Different kernels should give different results"
        );
    }

    #[test]
    fn test_nw_invalid_input() {
        // Empty input
        assert!(nadaraya_watson(&[], &[], &[0.5], 0.1, "gaussian").is_err());

        // Mismatched lengths
        assert!(nadaraya_watson(&[0.0, 1.0], &[1.0], &[0.5], 0.1, "gaussian").is_err());

        // Zero bandwidth
        assert!(nadaraya_watson(&[0.0, 1.0], &[1.0, 2.0], &[0.5], 0.0, "gaussian").is_err());

        // Empty x_new
        assert!(nadaraya_watson(&[0.0, 1.0], &[1.0, 2.0], &[], 0.1, "gaussian").is_err());
    }

    // ============== Local linear tests ==============

    #[test]
    fn test_ll_constant_data() {
        let x = uniform_grid(20);
        let y: Vec<f64> = vec![3.0; 20];

        let y_smooth = local_linear(&x, &y, &x, 0.15, "gaussian").unwrap();

        for &yi in &y_smooth {
            assert!((yi - 3.0).abs() < 0.1, "Constant should remain constant");
        }
    }

    #[test]
    fn test_ll_linear_data_exact() {
        let x = uniform_grid(30);
        let y: Vec<f64> = x.iter().map(|&xi| 3.0 * xi + 2.0).collect();

        let y_smooth = local_linear(&x, &y, &x, 0.2, "gaussian").unwrap();

        // Local linear should fit linear data exactly (in interior)
        for i in 5..25 {
            let expected = 3.0 * x[i] + 2.0;
            assert!(
                (y_smooth[i] - expected).abs() < 0.1,
                "Local linear should fit linear data well"
            );
        }
    }

    #[test]
    fn test_ll_invalid_input() {
        assert!(local_linear(&[], &[], &[0.5], 0.1, "gaussian").is_err());

        assert!(local_linear(&[0.0, 1.0], &[1.0, 2.0], &[0.5], -0.1, "gaussian").is_err());
    }

    // ============== Local polynomial tests ==============

    #[test]
    fn test_lp_degree1_equals_local_linear() {
        let x = uniform_grid(25);
        let y: Vec<f64> = x.iter().map(|&xi| xi * xi).collect();

        let y_ll = local_linear(&x, &y, &x, 0.15, "gaussian").unwrap();
        let y_lp = local_polynomial(&x, &y, &x, 0.15, 1, "gaussian").unwrap();

        for i in 0..25 {
            assert!(
                (y_ll[i] - y_lp[i]).abs() < 1e-10,
                "Degree 1 should equal local linear"
            );
        }
    }

    #[test]
    fn test_lp_quadratic_data() {
        let x = uniform_grid(40);
        let y: Vec<f64> = x.iter().map(|&xi| xi * xi).collect();

        let y_smooth = local_polynomial(&x, &y, &x, 0.15, 2, "gaussian").unwrap();

        // Local quadratic should fit quadratic data well in interior
        for i in 8..32 {
            let expected = x[i] * x[i];
            assert!(
                (y_smooth[i] - expected).abs() < 0.1,
                "Local quadratic should fit quadratic data"
            );
        }
    }

    #[test]
    fn test_lp_invalid_input() {
        // Zero degree delegates to Nadaraya-Watson (not zeros)
        let result =
            local_polynomial(&[0.0, 1.0], &[1.0, 2.0], &[0.5], 0.1, 0, "gaussian").unwrap();
        let nw = nadaraya_watson(&[0.0, 1.0], &[1.0, 2.0], &[0.5], 0.1, "gaussian").unwrap();
        assert_eq!(result, nw);

        // Empty input
        assert!(local_polynomial(&[], &[], &[0.5], 0.1, 2, "gaussian").is_err());
    }

    // ============== KNN smoother tests ==============

    #[test]
    fn test_knn_k1_nearest() {
        let x = vec![0.0, 0.5, 1.0];
        let y = vec![1.0, 2.0, 3.0];

        let result = knn_smoother(&x, &y, &[0.1, 0.6, 0.9], 1).unwrap();

        // k=1 should return the nearest neighbor's y value
        assert!((result[0] - 1.0).abs() < 1e-10, "0.1 nearest to 0.0 -> 1.0");
        assert!((result[1] - 2.0).abs() < 1e-10, "0.6 nearest to 0.5 -> 2.0");
        assert!((result[2] - 3.0).abs() < 1e-10, "0.9 nearest to 1.0 -> 3.0");
    }

    #[test]
    fn test_knn_k_equals_n_is_mean() {
        let x = vec![0.0, 0.25, 0.5, 0.75, 1.0];
        let y = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let expected_mean = 3.0;

        let result = knn_smoother(&x, &y, &[0.5], 5).unwrap();

        assert!(
            (result[0] - expected_mean).abs() < 1e-10,
            "k=n should return mean"
        );
    }

    #[test]
    fn test_knn_invalid_input() {
        assert!(knn_smoother(&[], &[], &[0.5], 3).is_err());

        assert!(knn_smoother(&[0.0, 1.0], &[1.0, 2.0], &[0.5], 0).is_err());
    }

    // ============== Smoothing matrix tests ==============

    #[test]
    fn test_smoothing_matrix_row_stochastic() {
        let x = uniform_grid(10);
        let s = smoothing_matrix_nw(&x, 0.2, "gaussian").unwrap();

        assert_eq!(s.len(), 100);

        // Each row should sum to 1 (row stochastic)
        for i in 0..10 {
            let row_sum: f64 = (0..10).map(|j| s[i + j * 10]).sum();
            assert!(
                (row_sum - 1.0).abs() < 1e-10,
                "Row {} should sum to 1, got {}",
                i,
                row_sum
            );
        }
    }

    #[test]
    fn test_smoothing_matrix_invalid_input() {
        assert!(smoothing_matrix_nw(&[], 0.1, "gaussian").is_err());

        assert!(smoothing_matrix_nw(&[0.0, 1.0], 0.0, "gaussian").is_err());
    }

    #[test]
    fn test_nan_nw_no_panic() {
        let x = vec![0.0, 0.25, 0.5, 0.75, 1.0];
        let mut y = vec![0.0, 1.0, 2.0, 1.0, 0.0];
        y[2] = f64::NAN;
        let result = nadaraya_watson(&x, &y, &x, 0.3, "gaussian").unwrap();
        assert_eq!(result.len(), x.len());
        // NaN should propagate but not panic
    }

    #[test]
    fn test_n1_smoother() {
        // Single data point
        let x = vec![0.5];
        let y = vec![3.0];
        let x_new = vec![0.5];
        let result = nadaraya_watson(&x, &y, &x_new, 0.3, "gaussian").unwrap();
        assert_eq!(result.len(), 1);
        assert!(
            (result[0] - 3.0).abs() < 1e-6,
            "Single point smoother should return the value"
        );
    }

    #[test]
    fn test_duplicate_x_smoother() {
        // Duplicate x values
        let x = vec![0.0, 0.0, 0.5, 1.0, 1.0];
        let y = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let x_new = vec![0.0, 0.5, 1.0];
        let result = nadaraya_watson(&x, &y, &x_new, 0.3, "gaussian").unwrap();
        assert_eq!(result.len(), 3);
        for v in &result {
            assert!(v.is_finite());
        }
    }

    // ============== CV smoother tests ==============

    #[test]
    fn test_cv_smoother_linear_data() {
        let x = uniform_grid(30);
        let y: Vec<f64> = x.iter().map(|&xi| 2.0 * xi + 1.0).collect();
        let cv = cv_smoother(&x, &y, 0.2, "gaussian");
        assert!(cv.is_finite());
        assert!(cv >= 0.0);
        assert!(cv < 1.0, "CV error for smooth linear data should be small");
    }

    #[test]
    fn test_cv_smoother_invalid() {
        assert_eq!(cv_smoother(&[], &[], 0.1, "gaussian"), f64::INFINITY);
        assert_eq!(
            cv_smoother(&[0.0, 1.0], &[1.0, 2.0], -0.1, "gaussian"),
            f64::INFINITY
        );
    }

    #[test]
    fn test_gcv_smoother_linear_data() {
        let x = uniform_grid(30);
        let y: Vec<f64> = x.iter().map(|&xi| 2.0 * xi + 1.0).collect();
        let gcv = gcv_smoother(&x, &y, 0.2, "gaussian");
        assert!(gcv.is_finite());
        assert!(gcv >= 0.0);
    }

    #[test]
    fn test_gcv_smoother_invalid() {
        assert_eq!(gcv_smoother(&[], &[], 0.1, "gaussian"), f64::INFINITY);
    }

    #[test]
    fn test_optim_bandwidth_returns_valid() {
        let x = uniform_grid(30);
        let y: Vec<f64> = x
            .iter()
            .map(|&xi| (2.0 * std::f64::consts::PI * xi).sin())
            .collect();

        let result = optim_bandwidth(&x, &y, None, CvCriterion::Gcv, "gaussian", 20);
        assert!(result.h_opt > 0.0);
        assert!(result.value.is_finite());
        assert_eq!(result.criterion, CvCriterion::Gcv);
    }

    #[test]
    fn test_optim_bandwidth_cv_vs_gcv() {
        let x = uniform_grid(25);
        let y: Vec<f64> = x.iter().map(|&xi| xi * xi).collect();

        let cv_result = optim_bandwidth(&x, &y, None, CvCriterion::Cv, "gaussian", 20);
        let gcv_result = optim_bandwidth(&x, &y, None, CvCriterion::Gcv, "gaussian", 20);

        assert!(cv_result.h_opt > 0.0);
        assert!(gcv_result.h_opt > 0.0);
    }

    #[test]
    fn test_optim_bandwidth_custom_range() {
        let x = uniform_grid(20);
        let y: Vec<f64> = x.to_vec();
        let result = optim_bandwidth(&x, &y, Some((0.05, 0.5)), CvCriterion::Cv, "gaussian", 10);
        assert!(result.h_opt >= 0.05);
        assert!(result.h_opt <= 0.5);
    }

    // ============== AIC smoother tests ==============

    #[test]
    fn test_aic_smoother_matches_hand_computed() {
        // Small fixture; recompute AICc = ln(RSS/n) + 1 + 2(tr+1)/(n−tr−2)
        // (Hurvich, Simonoff & Tsai 1998) from the same smoother matrix.
        let x = vec![0.0, 0.25, 0.5, 0.75, 1.0];
        let y = vec![0.1, 0.4, 0.35, 0.8, 1.2];
        let bandwidth = 0.3;
        let kernel = "gaussian";

        let s = smoothing_matrix_nw(&x, bandwidth, kernel).unwrap();
        let n = x.len();
        let mut rss = 0.0;
        for i in 0..n {
            let y_hat: f64 = (0..n).map(|j| s[i + j * n] * y[j]).sum();
            let resid = y[i] - y_hat;
            rss += resid * resid;
        }
        let trace_s: f64 = (0..n).map(|i| s[i + i * n]).sum();
        let n_f = n as f64;
        assert!(n_f - trace_s - 2.0 > 0.0, "fixture must be non-degenerate");
        let expected = (rss / n_f).ln() + 1.0 + 2.0 * (trace_s + 1.0) / (n_f - trace_s - 2.0);

        let got = aic_smoother(&x, &y, bandwidth, kernel);
        assert!(
            (got - expected).abs() < 1e-12,
            "got={got}, expected={expected}"
        );
    }

    #[test]
    fn test_aic_smoother_invalid_inputs() {
        // n < 2, length mismatch, non-positive bandwidth → INFINITY.
        assert_eq!(aic_smoother(&[0.0], &[1.0], 0.3, "gaussian"), f64::INFINITY);
        assert_eq!(
            aic_smoother(&[0.0, 1.0], &[1.0], 0.3, "gaussian"),
            f64::INFINITY
        );
        assert_eq!(
            aic_smoother(&[0.0, 1.0], &[1.0, 2.0], 0.0, "gaussian"),
            f64::INFINITY
        );
    }

    #[test]
    fn test_optim_bandwidth_aic_no_worse_than_log_grid() {
        // optim_bandwidth with AIC must return a value no worse than the best
        // point of the log-spaced grid it searches, and the reported value must
        // be the criterion at the reported bandwidth.
        let x = uniform_grid(25);
        let y: Vec<f64> = x
            .iter()
            .enumerate()
            .map(|(i, &xi)| (2.0 * std::f64::consts::PI * xi).sin() + 0.3 * issue_noise(i))
            .collect();
        let kernel = "gaussian";
        let n_grid = 20;

        let result = optim_bandwidth(&x, &y, None, CvCriterion::Aic, kernel, n_grid);
        assert_eq!(result.criterion, CvCriterion::Aic);
        let (h_lo, h_hi) = result.h_range;
        let grid_best = (0..n_grid)
            .map(|i| {
                let t = h_lo.ln() + (h_hi / h_lo).ln() * i as f64 / (n_grid - 1) as f64;
                aic_smoother(&x, &y, t.exp(), kernel)
            })
            .fold(f64::INFINITY, f64::min);
        assert!(
            result.value <= grid_best,
            "{} > {}",
            result.value,
            grid_best
        );
        assert_eq!(result.value, aic_smoother(&x, &y, result.h_opt, kernel));
    }

    #[test]
    fn test_optim_bandwidth_aic_distinct_from_gcv() {
        // AIC(c) and GCV share the same df (tr(S)) but combine it differently,
        // so on noisy data they select different bandwidths — the AIC path is
        // genuinely distinct, not a GCV alias.
        let n = 50usize;
        let x: Vec<f64> = (0..n).map(|i| i as f64 / (n as f64 - 1.0)).collect();
        let y: Vec<f64> = x
            .iter()
            .enumerate()
            .map(|(i, &xi)| (2.0 * std::f64::consts::PI * xi).sin() + 0.5 * issue_noise(i))
            .collect();
        let kernel = "gaussian";
        let range = Some((0.01, 0.5));

        let aic = optim_bandwidth(&x, &y, range, CvCriterion::Aic, kernel, 60);
        let gcv = optim_bandwidth(&x, &y, range, CvCriterion::Gcv, kernel, 60);
        assert_eq!(aic.boundary, BandwidthBoundary::Interior);
        assert_eq!(gcv.boundary, BandwidthBoundary::Interior);
        assert_ne!(
            aic.h_opt, gcv.h_opt,
            "AIC and GCV selected the same bandwidth; expected divergence"
        );
    }

    // ============== GH #111: bracketing grid, edge flag, AICc ==============

    /// Deterministic noise of the GH #111 repro: approx. uniform on [-0.5, 0.5).
    fn issue_noise(i: usize) -> f64 {
        ((i as f64 * 12.9898).sin() * 43758.5453).rem_euclid(1.0) - 0.5
    }

    /// GH #111 repro data: `sin(4πx) + 0.7·noise` on an equispaced grid of [0, 1].
    fn issue_data(n: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let x: Vec<f64> = (0..n).map(|i| i as f64 / (n - 1) as f64).collect();
        let truth: Vec<f64> = x
            .iter()
            .map(|&xi| (4.0 * std::f64::consts::PI * xi).sin())
            .collect();
        let y = truth
            .iter()
            .enumerate()
            .map(|(i, &t)| t + 0.7 * issue_noise(i))
            .collect();
        (x, y, truth)
    }

    /// Bandwidth minimising the true MSE of the NW fit against `truth`
    /// (fine log grid on [0.005, 0.5]).
    fn oracle_h(x: &[f64], y: &[f64], truth: &[f64]) -> f64 {
        let mut best = (f64::NAN, f64::INFINITY);
        for k in 0..2001 {
            let h = (0.005f64.ln() + (100.0f64).ln() * k as f64 / 2000.0).exp();
            let fit = nadaraya_watson(x, y, x, h, "gaussian").unwrap();
            let mse: f64 = fit.iter().zip(truth).map(|(f, t)| (f - t).powi(2)).sum();
            if mse < best.1 {
                best = (h, mse);
            }
        }
        best.0
    }

    #[test]
    fn test_optim_bandwidth_issue111_default_grid_brackets_optimum() {
        // Before the fix every criterion returned the lower edge of the default
        // grid (0.0915 at n = 50, 0.0693 at n = 200), 3-4× the true optimum, and
        // AIC returned the smallest h of any wide grid.
        // The default search must now bracket the optimum (interior, refined)
        // and land close to the true-MSE-optimal bandwidth: within a factor of
        // 1.6 (ratio h_opt / h_oracle ∈ [1/1.6, 1.6]; observed 0.89-1.53, the
        // upper end being AICc at n = 50, which is known to over-smooth slightly).
        for n in [50usize, 200] {
            let (x, y, truth) = issue_data(n);
            let h_oracle = oracle_h(&x, &y, &truth);
            for c in [CvCriterion::Gcv, CvCriterion::Cv, CvCriterion::Aic] {
                let r = optim_bandwidth(&x, &y, None, c, "gaussian", 50);
                assert_eq!(r.boundary, BandwidthBoundary::Interior, "n={n} {c:?}");
                assert!(
                    r.h_opt > r.h_range.0 && r.h_opt < r.h_range.1,
                    "n={n} {c:?}: h={} range={:?}",
                    r.h_opt,
                    r.h_range
                );
                let ratio = r.h_opt / h_oracle;
                assert!(
                    (1.0 / 1.6..=1.6).contains(&ratio),
                    "n={n} {c:?}: h={} oracle={h_oracle} ratio={ratio}",
                    r.h_opt
                );
            }
        }
    }

    #[test]
    fn test_optim_bandwidth_issue111_aic_not_degenerate_on_wide_grid() {
        // Plain n·ln(RSS/n) + 2·tr(S) picked h = 0.002 (interpolation) on the
        // issue's wide grid; AICc must give an interior, sensible bandwidth.
        for n in [50usize, 200] {
            let (x, y, _) = issue_data(n);
            let r = optim_bandwidth(
                &x,
                &y,
                Some((0.002, 0.5)),
                CvCriterion::Aic,
                "gaussian",
                200,
            );
            assert_eq!(r.boundary, BandwidthBoundary::Interior, "n={n}");
            assert!(r.h_opt > 0.01 && r.h_opt < 0.05, "n={n}: h={}", r.h_opt);
            // Interpolating bandwidths (h ≤ spacing / 10) are rejected outright.
            assert_eq!(aic_smoother(&x, &y, 0.0005, "gaussian"), f64::INFINITY);
        }
    }

    #[test]
    fn test_optim_bandwidth_issue111_matches_fda_usc() {
        // Reference: R fda.usc 2.2.0, S.NW(x, h) (Ker.norm) with GCV.S(y, S),
        // CV.S(y, S) and AICc = log(RSS/n) + 1 + 2(tr S + 1)/(n − tr S − 2)
        // hand-coded from S.NW; argmins via a 2001-point log grid on
        // [0.005, 0.5] refined by optimize(tol = 1e-12) in log h.
        // Data: the GH #111 repro (noise via (sin(12.9898 i)·43758.5453) %% 1 − 0.5).
        #[rustfmt::skip]
        let refs: [(usize, CvCriterion, f64, f64); 6] = [
            (50, CvCriterion::Gcv, 0.025_708_279_8, 0.054_346_978_649_574_4),
            (50, CvCriterion::Cv, 0.027_768_617_3, 0.059_544_148_936_425_9),
            (50, CvCriterion::Aic, 0.034_205_979_0, -1.693_160_096_503_38),
            (200, CvCriterion::Gcv, 0.018_949_015_9, 0.047_572_314_488_550_6),
            (200, CvCriterion::Cv, 0.018_946_868_9, 0.047_839_867_743_759),
            (200, CvCriterion::Aic, 0.020_212_450_9, -2.018_904_884_468_77),
        ];
        for (n, c, h_ref, v_ref) in refs {
            let (x, y, _) = issue_data(n);
            let r = optim_bandwidth(&x, &y, None, c, "gaussian", 50);
            // The criterion is flat at its minimum, so h agrees to ~1e-4
            // relative while the value agrees to ~1e-9.
            assert!(
                ((r.h_opt - h_ref) / h_ref).abs() < 1e-3,
                "n={n} {c:?}: h={} ref={h_ref}",
                r.h_opt
            );
            assert!(
                ((r.value - v_ref) / v_ref).abs() < 1e-9,
                "n={n} {c:?}: value={} ref={v_ref}",
                r.value
            );
        }
        // Criterion values at fixed bandwidths (same R session).
        #[rustfmt::skip]
        let pts: [(usize, f64, f64, f64, f64); 4] = [
            (50, 0.02, 0.055_508_009_161_023_4, 0.062_044_607_051_764_2, -1.367_342_677_496_72),
            (50, 0.05, 0.069_808_195_246_235_3, 0.073_407_911_720_294_6, -1.552_221_237_857_54),
            (200, 0.02, 0.047_602_999_289_209_3, 0.047_871_618_587_154_4, -2.018_875_017_895_36),
            (200, 0.05, 0.068_577_681_466_607, 0.069_045_095_062_834, -1.666_392_549_465_02),
        ];
        for (n, h, g, cv, aicc) in pts {
            let (x, y, _) = issue_data(n);
            for (got, want) in [
                (gcv_smoother(&x, &y, h, "gaussian"), g),
                (cv_smoother(&x, &y, h, "gaussian"), cv),
                (aic_smoother(&x, &y, h, "gaussian"), aicc),
            ] {
                assert!(
                    ((got - want) / want).abs() < 1e-9,
                    "n={n} h={h}: {got} vs {want}"
                );
            }
        }
    }

    #[test]
    fn test_optim_bandwidth_issue111_edge_flags() {
        let (x, y, _) = issue_data(50);
        // Range entirely above the optimum → minimum on the lower edge.
        let r = optim_bandwidth(&x, &y, Some((0.1, 0.5)), CvCriterion::Gcv, "gaussian", 30);
        assert_eq!(r.boundary, BandwidthBoundary::Lower);
        assert_eq!(r.h_opt, 0.1);
        assert_eq!(r.h_range, (0.1, 0.5));
        assert_eq!(r.value, gcv_smoother(&x, &y, 0.1, "gaussian"));
        // Range entirely below the optimum → minimum on the upper edge.
        let r = optim_bandwidth(
            &x,
            &y,
            Some((0.012, 0.018)),
            CvCriterion::Cv,
            "gaussian",
            30,
        );
        assert_eq!(r.boundary, BandwidthBoundary::Upper);
        assert_eq!(r.h_opt, 0.018);
        // Two-point grid can never bracket.
        let r = optim_bandwidth(&x, &y, None, CvCriterion::Gcv, "gaussian", 2);
        assert_ne!(r.boundary, BandwidthBoundary::Interior);
    }

    #[test]
    fn test_optim_bandwidth_issue111_invalid_range_falls_back_visibly() {
        let (x, y, _) = issue_data(50);
        let default = optim_bandwidth(&x, &y, None, CvCriterion::Gcv, "gaussian", 30);
        for bad in [(-1.0, 0.5), (0.0, 0.5), (0.5, 0.1), (0.1, f64::INFINITY)] {
            let r = optim_bandwidth(&x, &y, Some(bad), CvCriterion::Gcv, "gaussian", 30);
            assert_eq!(r.h_range, default.h_range, "{bad:?}");
            assert_eq!(r.h_opt, default.h_opt, "{bad:?}");
        }
    }

    #[test]
    fn test_default_bandwidth_range_from_design() {
        // Equispaced n = 50 on [0, 1]: spacing Δ = 1/49, range/2 = 0.5.
        let x = uniform_grid(50);
        let delta = 1.0 / 49.0;
        // Gaussian: K(u)/K(0) = e^{-u²/2} = e^{-2} at u* = 2 → h_lo = Δ/2.
        let (lo, hi) = default_bandwidth_range(&x, "gaussian");
        assert!((lo - delta / 2.0).abs() < 1e-12, "{lo}");
        assert!((hi - 0.5).abs() < 1e-15);
        // Epanechnikov: 1 − u² = e^{-2} → u* = sqrt(1 − e^{-2}).
        let (lo, _) = default_bandwidth_range(&x, "epanechnikov");
        let u = (1.0 - (-2.0f64).exp()).sqrt();
        assert!((lo - delta / u).abs() < 1e-12, "{lo}");
        // Tricube: (1 − u³)³ = e^{-2} → u* = (1 − e^{-2/3})^{1/3}.
        let (lo, _) = default_bandwidth_range(&x, "tricube");
        let u = (1.0 - (-2.0f64 / 3.0).exp()).cbrt();
        assert!((lo - delta / u).abs() < 1e-12, "{lo}");
        // Irregular design with duplicates: the largest nearest-distinct-
        // neighbour distance governs (isolated point 1.0 → 0.4).
        let x = [0.0, 0.0, 0.1, 0.2, 0.6, 1.0];
        let (lo, hi) = default_bandwidth_range(&x, "gaussian");
        assert!((lo - 0.2).abs() < 1e-12, "{lo}");
        assert!((hi - 0.5).abs() < 1e-15);
        // Every observation keeps a neighbour with weight ≥ e^{-2}·K(0) at h_lo,
        // for compact kernels too, so the LOO smoother is defined everywhere.
        let x = uniform_grid(40);
        for k in ["gaussian", "epanechnikov", "tricube"] {
            let (lo, _) = default_bandwidth_range(&x, k);
            assert!(cv_smoother(&x, &x, lo, k).is_finite(), "{k}");
            assert!(aic_smoother(&x, &x, lo, k).is_finite(), "{k}");
        }
    }

    #[test]
    fn test_gcv_cv_unchanged_by_aic_addition() {
        // Guard: adding the Aic variant must not perturb existing GCV/CV paths.
        let x = uniform_grid(25);
        let y: Vec<f64> = x.iter().map(|&xi| xi * xi).collect();
        let kernel = "gaussian";
        let h = 0.2;
        // Recompute the classic formulas directly and compare to the public fns.
        let n = x.len();
        let s = smoothing_matrix_nw(&x, h, kernel).unwrap();
        let mut rss = 0.0;
        for i in 0..n {
            let y_hat: f64 = (0..n).map(|j| s[i + j * n] * y[j]).sum();
            rss += (y[i] - y_hat).powi(2);
        }
        let trace_s: f64 = (0..n).map(|i| s[i + i * n]).sum();
        let denom = 1.0 - trace_s / n as f64;
        let expected_gcv = (rss / n as f64) / (denom * denom);
        assert!((gcv_smoother(&x, &y, h, kernel) - expected_gcv).abs() < 1e-12);
    }

    // ============== kNN CV tests ==============

    #[test]
    fn test_knn_gcv_returns_valid() {
        let x = uniform_grid(20);
        let y: Vec<f64> = x.iter().map(|&xi| xi * xi).collect();

        let result = knn_gcv(&x, &y, 10);
        assert!(result.optimal_k >= 1);
        assert!(result.optimal_k <= 10);
        assert_eq!(result.cv_errors.len(), 10);
        for &e in &result.cv_errors {
            assert!(e.is_finite());
            assert!(e >= 0.0);
        }
    }

    #[test]
    fn test_knn_gcv_constant_data() {
        let x = uniform_grid(15);
        let y = vec![5.0; 15];
        let result = knn_gcv(&x, &y, 5);
        // For constant data, error should be near zero for any k
        for &e in &result.cv_errors {
            assert!(e < 0.01, "Constant data: CV error should be near zero");
        }
    }

    // ---- GH #112: knn_gcv LOO must not use the held-out y[i] ----

    /// Deterministic stand-in for U(-0.5, 0.5) noise (from the issue repro).
    fn issue112_noise(i: usize) -> f64 {
        ((i as f64 * 12.9898).sin() * 43758.5453).rem_euclid(1.0) - 0.5
    }

    fn issue112_grid(n: usize) -> Vec<f64> {
        (0..n).map(|i| i as f64 / (n - 1) as f64).collect()
    }

    fn var(v: &[f64]) -> f64 {
        let m = v.iter().sum::<f64>() / v.len() as f64;
        v.iter().map(|&a| (a - m).powi(2)).sum::<f64>() / v.len() as f64
    }

    #[test]
    fn test_knn_gcv_hand_computed_loo() {
        // x = 0..4, y = [1,3,2,5,4]. Ties are broken by lower index, so on
        // the grid the k=1 neighbour of an interior point is its left one.
        // k=1: preds [3,1,3,2,5] -> resid [-2,2,-1,3,-1] -> CV = 19/5.
        // k=2: i=0 uses {1 (d=1), 2 (d=2)}, h=(2+3)/2=2.5, w=[0.63,0.27]
        //      -> 2.7; i=1..3 use the two d=1 neighbours with equal weight
        //      -> 1.5, 4, 3; i=4 -> (0.63*5+0.27*2)/0.9 = 4.1.
        //      resid^2 = [2.89, 2.25, 4, 4, 0.01] -> CV = 13.15/5 = 2.63.
        // (The pre-fix code gave CV(1) = 1.0: zero error at i = 1, 2, 3.)
        let x = [0.0, 1.0, 2.0, 3.0, 4.0];
        let y = [1.0, 3.0, 2.0, 5.0, 4.0];
        let r = knn_gcv(&x, &y, 2);
        assert!((r.cv_errors[0] - 3.8).abs() < 1e-12, "{:?}", r.cv_errors);
        assert!((r.cv_errors[1] - 2.63).abs() < 1e-12, "{:?}", r.cv_errors);
        assert_eq!(r.optimal_k, 2);
    }

    #[test]
    fn test_knn_gcv_prediction_independent_of_held_out_y() {
        // Honest LOO: changing y[i] must not change the prediction at x[i].
        let x = issue112_grid(30);
        let y: Vec<f64> = (0..30).map(|i| issue112_noise(i) + x[i]).collect();
        for k in [1, 2, 3, 5] {
            for i in 0..30 {
                let nb = sorted_loo_neighbors(&x, i);
                let p0 = knn_epan_predict(&nb, &y, k);
                let mut y2 = y.clone();
                y2[i] = 1e6;
                let p1 = knn_epan_predict(&nb, &y2, k);
                assert_eq!(p0.to_bits(), p1.to_bits(), "k={k}, i={i}");
            }
        }
    }

    #[test]
    fn test_knn_gcv_pure_noise_uniform_grid() {
        // Issue repro, pure-noise case: the LOO error of every k must be
        // at least about the noise variance, and k = 1 must not win.
        let n = 200;
        let x = issue112_grid(n);
        let e: Vec<f64> = (0..n).map(|i| 0.7 * issue112_noise(i)).collect();
        let r = knn_gcv(&x, &e, 20);
        let v = var(&e);
        for (k, &cv) in r.cv_errors.iter().enumerate() {
            assert!(cv > 0.5 * v, "k={}: cv={cv} vs var={v}", k + 1);
        }
        assert!(r.optimal_k > 1);
    }

    #[test]
    fn test_knn_gcv_signal_uniform_grid_selects_near_oracle_k() {
        // Issue repro, signal case. Oracle: the k minimising the true error
        // of the same LOO predictions against the noiseless signal f. The
        // selected k must be > 1, within 3 of the oracle k, and its oracle
        // risk within 10% of the minimum. (Python port: k_sel = 11,
        // k_oracle = 12, risk ratio 1.012.)
        let n = 200;
        let x = issue112_grid(n);
        let f: Vec<f64> = x
            .iter()
            .map(|&t| (4.0 * std::f64::consts::PI * t).sin())
            .collect();
        let e: Vec<f64> = (0..n).map(|i| 0.7 * issue112_noise(i)).collect();
        let y: Vec<f64> = f.iter().zip(&e).map(|(a, b)| a + b).collect();
        let max_k = 20;
        let r = knn_gcv(&x, &y, max_k);

        let nbs: Vec<_> = (0..n).map(|i| sorted_loo_neighbors(&x, i)).collect();
        let risk: Vec<f64> = (1..=max_k)
            .map(|k| {
                (0..n)
                    .map(|i| (f[i] - knn_epan_predict(&nbs[i], &y, k)).powi(2))
                    .sum::<f64>()
                    / n as f64
            })
            .collect();
        let (k_oracle, min_risk) = risk
            .iter()
            .enumerate()
            .min_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .map(|(i, &r)| (i + 1, r))
            .unwrap();

        assert!(r.optimal_k > 1);
        assert!(
            r.optimal_k.abs_diff(k_oracle) <= 3,
            "k_sel={} k_oracle={k_oracle}",
            r.optimal_k
        );
        assert!(risk[r.optimal_k - 1] <= 1.10 * min_risk);
        // LOO error >= noise variance for every k (honest estimate).
        let v = var(&e);
        assert!(
            r.cv_errors.iter().all(|&c| c > 0.9 * v),
            "{:?}",
            r.cv_errors
        );
    }

    #[test]
    fn test_knn_gcv_tie_free_design_unchanged() {
        // Jittered x has no distance ties, so the fix must not change the
        // result. Reference values: issue #112 output from fdars-core 0.49.1
        // via pyfda (cv[0..5] = 0.0881, 0.0640, 0.0621, 0.0578, 0.0567; k=10).
        let n = 200;
        let x = issue112_grid(n);
        let xj: Vec<f64> = x
            .iter()
            .enumerate()
            .map(|(i, &t)| t + 0.3 / (n - 1) as f64 * issue112_noise(i + 1000))
            .collect();
        let y: Vec<f64> = x
            .iter()
            .enumerate()
            .map(|(i, &t)| (4.0 * std::f64::consts::PI * t).sin() + 0.7 * issue112_noise(i))
            .collect();
        let r = knn_gcv(&xj, &y, 20);
        assert_eq!(r.optimal_k, 10);
        for (got, want) in r
            .cv_errors
            .iter()
            .zip([0.0881, 0.0640, 0.0621, 0.0578, 0.0567])
        {
            assert!((got - want).abs() < 5e-5, "{got} vs {want}");
        }
    }

    #[test]
    fn test_knn_gcv_tie_handling_deterministic() {
        // Interior grid point with two equidistant neighbours: the lower
        // index is used for k=1, independent of call; all-tied (duplicate x)
        // input still yields finite errors with no self-leak.
        let x = [0.0, 1.0, 2.0];
        let y = [10.0, 0.0, 20.0];
        let nb = sorted_loo_neighbors(&x, 1);
        assert_eq!(nb.iter().map(|t| t.0).collect::<Vec<_>>(), vec![0, 2]);
        assert_eq!(knn_epan_predict(&nb, &y, 1), 10.0);
        let a = knn_gcv(&x, &y, 2);
        let b = knn_gcv(&x, &y, 2);
        assert_eq!(a, b);

        let xd = [1.0; 4];
        let yd = [1.0, 2.0, 3.0, 4.0];
        let r = knn_gcv(&xd, &yd, 3);
        // k=3 at every point: mean of the other three values.
        let want = (0..4)
            .map(|i| {
                let m = (10.0 - yd[i]) / 3.0;
                (yd[i] - m).powi(2)
            })
            .sum::<f64>()
            / 4.0;
        assert!((r.cv_errors[2] - want).abs() < 1e-12);
        assert!(r.cv_errors.iter().all(|&c| c > 0.0));
    }

    #[test]
    fn test_knn_gcv_too_few_points() {
        let r = knn_gcv(&[0.5], &[1.0], 3);
        assert_eq!(r.optimal_k, 1);
        assert_eq!(r.cv_errors.len(), 1);
        assert!(r.cv_errors[0].is_nan());
    }

    #[test]
    fn test_knn_lcv_returns_valid() {
        let x = uniform_grid(15);
        let y: Vec<f64> = x.to_vec();

        let result = knn_lcv(&x, &y, 5);
        assert_eq!(result.len(), 15);
        for &k in &result {
            assert!(k >= 1);
            assert!(k <= 5);
        }
    }

    #[test]
    fn test_knn_lcv_constant_data() {
        let x = uniform_grid(10);
        let y = vec![3.0; 10];
        let result = knn_lcv(&x, &y, 5);
        assert_eq!(result.len(), 10);
        // For constant data, all k values should give zero error
        // so k=1 is optimal (first tested)
        for &k in &result {
            assert!(k >= 1);
        }
    }

    // ============== Tricube kernel tests ==============

    #[test]
    fn test_tricube_kernel_values() {
        // At u=0, tricube should be 1.0
        let k0 = tricube_kernel(0.0);
        assert!((k0 - 1.0).abs() < 1e-10, "tricube(0) should be 1.0");

        // At |u| >= 1, tricube should be 0.0
        assert_eq!(tricube_kernel(1.0), 0.0, "tricube(1) should be 0");
        assert_eq!(tricube_kernel(-1.0), 0.0, "tricube(-1) should be 0");
        assert_eq!(tricube_kernel(2.0), 0.0, "tricube(2) should be 0");

        // At u=0.5, should be positive and less than 1
        let k05 = tricube_kernel(0.5);
        assert!(k05 > 0.0 && k05 < 1.0, "tricube(0.5) should be in (0, 1)");
    }

    #[test]
    fn test_nw_tricube_constant_data() {
        let x = uniform_grid(20);
        let y = vec![5.0; 20];

        let y_smooth = nadaraya_watson(&x, &y, &x, 0.2, "tricube").unwrap();

        for &yi in &y_smooth {
            assert!(
                (yi - 5.0).abs() < 0.1,
                "Tricube NW: constant data should remain constant"
            );
        }
    }

    #[test]
    fn test_nw_tricube_linear_data() {
        let x = uniform_grid(50);
        let y: Vec<f64> = x.iter().map(|&xi| 2.0 * xi + 1.0).collect();

        let y_smooth = nadaraya_watson(&x, &y, &x, 0.2, "tricube").unwrap();

        // Interior points should be approximately correct
        for i in 10..40 {
            let expected = 2.0 * x[i] + 1.0;
            assert!(
                (y_smooth[i] - expected).abs() < 0.3,
                "Tricube NW: linear trend should be approximately preserved at i={i}"
            );
        }
    }

    #[test]
    fn test_nw_tricube_vs_gaussian() {
        let x = uniform_grid(30);
        let y: Vec<f64> = x
            .iter()
            .map(|&xi| (2.0 * std::f64::consts::PI * xi).sin())
            .collect();

        let y_gauss = nadaraya_watson(&x, &y, &x, 0.15, "gaussian").unwrap();
        let y_tri = nadaraya_watson(&x, &y, &x, 0.15, "tricube").unwrap();

        assert_eq!(y_gauss.len(), y_tri.len());

        // Both should produce valid output
        assert!(y_tri.iter().all(|v| v.is_finite()));

        // They should be different
        let diff: f64 = y_gauss.iter().zip(&y_tri).map(|(a, b)| (a - b).abs()).sum();
        assert!(
            diff > 0.0,
            "Gaussian and tricube kernels should give different results"
        );
    }

    #[test]
    fn test_nw_tricube_vs_epanechnikov() {
        let x = uniform_grid(30);
        let y: Vec<f64> = x
            .iter()
            .map(|&xi| (2.0 * std::f64::consts::PI * xi).sin())
            .collect();

        let y_epan = nadaraya_watson(&x, &y, &x, 0.15, "epanechnikov").unwrap();
        let y_tri = nadaraya_watson(&x, &y, &x, 0.15, "tricube").unwrap();

        // Both compact support kernels should produce finite output
        assert!(y_epan.iter().all(|v| v.is_finite()));
        assert!(y_tri.iter().all(|v| v.is_finite()));

        // Should differ since kernel shapes are different
        let diff: f64 = y_epan.iter().zip(&y_tri).map(|(a, b)| (a - b).abs()).sum();
        assert!(
            diff > 0.0,
            "Epanechnikov and tricube should give different results"
        );
    }

    #[test]
    fn test_ll_tricube_constant_data() {
        let x = uniform_grid(20);
        let y = vec![3.0; 20];

        let y_smooth = local_linear(&x, &y, &x, 0.2, "tricube").unwrap();

        for &yi in &y_smooth {
            assert!(
                (yi - 3.0).abs() < 0.1,
                "Tricube LL: constant should remain constant"
            );
        }
    }

    #[test]
    fn test_ll_tricube_linear_data() {
        let x = uniform_grid(30);
        let y: Vec<f64> = x.iter().map(|&xi| 3.0 * xi + 2.0).collect();

        let y_smooth = local_linear(&x, &y, &x, 0.2, "tricube").unwrap();

        // Local linear should fit linear data well in the interior
        for i in 5..25 {
            let expected = 3.0 * x[i] + 2.0;
            assert!(
                (y_smooth[i] - expected).abs() < 0.2,
                "Tricube LL: should fit linear data well at i={i}"
            );
        }
    }

    #[test]
    fn test_ll_tricube_vs_gaussian() {
        let x = uniform_grid(30);
        let y: Vec<f64> = x.iter().map(|&xi| xi * xi).collect();

        let y_gauss = local_linear(&x, &y, &x, 0.15, "gaussian").unwrap();
        let y_tri = local_linear(&x, &y, &x, 0.15, "tricube").unwrap();

        assert_eq!(y_gauss.len(), y_tri.len());
        assert!(y_tri.iter().all(|v| v.is_finite()));

        let diff: f64 = y_gauss.iter().zip(&y_tri).map(|(a, b)| (a - b).abs()).sum();
        assert!(
            diff > 0.0,
            "Gaussian and tricube local linear should differ"
        );
    }

    #[test]
    fn test_lp_tricube_quadratic() {
        let x = uniform_grid(40);
        let y: Vec<f64> = x.iter().map(|&xi| xi * xi).collect();

        let y_smooth = local_polynomial(&x, &y, &x, 0.15, 2, "tricube").unwrap();

        // Local quadratic with tricube should fit well in interior
        for i in 8..32 {
            let expected = x[i] * x[i];
            assert!(
                (y_smooth[i] - expected).abs() < 0.15,
                "Tricube LP: should fit quadratic data at i={i}"
            );
        }
    }

    #[test]
    fn test_get_kernel_tricube_aliases() {
        // "tricube" and "tri-cube" should both resolve to the tricube kernel
        let k1 = get_kernel("tricube");
        let k2 = get_kernel("tri-cube");

        let test_val = 0.5;
        assert!(
            (k1(test_val) - k2(test_val)).abs() < 1e-15,
            "Both tricube aliases should give the same result"
        );
    }

    #[test]
    fn test_smoothing_matrix_tricube() {
        let x = uniform_grid(10);
        let s = smoothing_matrix_nw(&x, 0.2, "tricube").unwrap();

        assert_eq!(s.len(), 100);

        // Each row should sum to 1 (row stochastic)
        for i in 0..10 {
            let row_sum: f64 = (0..10).map(|j| s[i + j * 10]).sum();
            assert!(
                (row_sum - 1.0).abs() < 1e-10,
                "Tricube: row {} should sum to 1, got {}",
                i,
                row_sum
            );
        }
    }

    #[test]
    fn test_cv_smoother_tricube() {
        let x = uniform_grid(30);
        let y: Vec<f64> = x.iter().map(|&xi| 2.0 * xi + 1.0).collect();
        let cv = cv_smoother(&x, &y, 0.2, "tricube");
        assert!(cv.is_finite());
        assert!(cv >= 0.0);
    }

    #[test]
    fn test_optim_bandwidth_tricube() {
        let x = uniform_grid(25);
        let y: Vec<f64> = x
            .iter()
            .map(|&xi| (2.0 * std::f64::consts::PI * xi).sin())
            .collect();

        let result = optim_bandwidth(&x, &y, None, CvCriterion::Gcv, "tricube", 20);
        assert!(result.h_opt > 0.0);
        assert!(result.value.is_finite());
    }
}
