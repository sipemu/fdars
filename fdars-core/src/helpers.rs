//! Helper functions for numerical integration and common operations.

use crate::autodiff::Scalar;
use crate::error::FdarError;
use crate::grid::validate_argvals;
use crate::linalg::check_finite_input;
use crate::new_data::{check_finite_curve, nan_matrix, nan_scalar};
use crate::utility::{check_curves, check_finite_value, check_length, check_not_zero};

/// Small epsilon for numerical comparisons (e.g., avoiding division by zero).
pub const NUMERICAL_EPS: f64 = 1e-10;

/// Default convergence tolerance for iterative algorithms.
pub const DEFAULT_CONVERGENCE_TOL: f64 = 1e-6;

fn check_increasing(x: &[f64], parameter: &'static str) -> Result<(), FdarError> {
    check_order(x, parameter, "must be strictly increasing", |a, b| a < b)
}

fn check_not_decreasing(x: &[f64], parameter: &'static str) -> Result<(), FdarError> {
    check_order(x, parameter, "must not decrease", |a, b| a <= b)
}

/// Require finite points in the given order.
fn check_order(
    x: &[f64],
    parameter: &'static str,
    message: &str,
    in_order: fn(f64, f64) -> bool,
) -> Result<(), FdarError> {
    check_finite_input(x, parameter)?;
    if x.windows(2).all(|w| in_order(w[0], w[1])) {
        return Ok(());
    }
    Err(FdarError::InvalidParameter {
        parameter,
        message: message.to_string(),
    })
}

/// Order for sorting in which every NaN comes last. Without a NaN it is `partial_cmp`.
///
/// `partial_cmp(..).unwrap_or(Equal)` is not an order if there is a NaN: the sort functions of the standard
/// library may then panic. `total_cmp` puts -0.0 before 0.0, which changes the order of ties.
pub(crate) fn nan_last(a: &f64, b: &f64) -> std::cmp::Ordering {
    a.partial_cmp(b)
        .unwrap_or_else(|| a.is_nan().cmp(&b.is_nan()))
}

/// Sort ascending, every NaN last.
pub(crate) fn sort_nan_safe(slice: &mut [f64]) {
    slice.sort_by(nan_last);
}

/// Per-thread deterministic RNG seeding — the single home for the parallel-loop
/// determinism contract (CONS-02).
///
/// Given a base `seed` and a per-iteration index `k` (the loop's `i` / `b` /
/// `rep` / `p`), returns an `StdRng` seeded at `seed + k`. Using
/// `wrapping_add` makes the offset total (no overflow panic in debug builds)
/// while remaining **bit-identical** to the plain `seed + k as u64` form for all
/// non-overflowing inputs — so every hand-rolled thread-offset site migrates to
/// this helper without changing a single RNG draw.
///
/// The body is EXACTLY `StdRng::seed_from_u64(seed.wrapping_add(k as u64))` and
/// must stay that way: it is the determinism contract that keeps bootstrap CIs,
/// tolerance bands, outlier detection, and generative alignment reproducible.
#[inline]
pub(crate) fn seed_for_thread(seed: u64, k: usize) -> rand::rngs::StdRng {
    use rand::SeedableRng;
    rand::rngs::StdRng::seed_from_u64(seed.wrapping_add(k as u64))
}

/// Whether `p` is a valid order for the Lp norm / distance family: `p > 0`
/// (finite or `+∞`). Rejects `p ≤ 0`, `-∞` and NaN.
#[inline]
pub(crate) fn lp_order_is_valid(p: f64) -> bool {
    p > 0.0
}

/// Validate the order `p` of an Lp norm / distance, see [`lp_order_is_valid`].
pub(crate) fn validate_lp_order(p: f64) -> Result<(), crate::error::FdarError> {
    if lp_order_is_valid(p) {
        Ok(())
    } else {
        Err(crate::error::FdarError::InvalidParameter {
            parameter: "p",
            message: format!("Lp order must be > 0 (use f64::INFINITY for the sup norm), got {p}"),
        })
    }
}

/// `max_k |v_k|` that propagates NaN (unlike `f64::max`), so the sup norm
/// treats missing values the same way as the finite-p sums do. Empty → 0.
#[inline]
pub(crate) fn max_abs_nan(values: impl Iterator<Item = f64>) -> f64 {
    let mut acc = 0.0_f64;
    for v in values {
        let a = v.abs();
        if a.is_nan() {
            return f64::NAN;
        }
        if a > acc {
            acc = a;
        }
    }
    acc
}

/// Extract curves from column-major data matrix.
///
/// Converts a flat column-major matrix into a vector of curve vectors,
/// where each curve contains all evaluation points for one observation.
///
/// # Arguments
/// * `data` - Functional data matrix (n x m)
///
/// # Returns
/// Vector of n curves, each containing m values
pub fn extract_curves(data: &crate::matrix::FdMatrix) -> Vec<Vec<f64>> {
    data.rows()
}

/// Compute L2 distance between two curves using integration weights.
///
/// Generic over the scalar type `T`. Existing call sites that pass `&[f64]`
/// continue to compile unchanged — `T = f64` is inferred from the arguments.
/// The generalization is in-place, not a `_generic` companion (GEN-01, D-01).
///
/// The f64/generic boundary invariant: curve values become `T`; integration
/// weights stay `f64` and are lifted once via `T::from_f64` where they mix
/// with a `T` value.
///
/// If the lengths differ or a value is NaN the result is NaN; for empty curves it is 0.
/// [`try_l2_distance`] returns an error instead.
///
/// # Arguments
/// * `curve1` - First curve values
/// * `curve2` - Second curve values
/// * `weights` - Integration weights (f64 quadrature constants)
///
/// # Returns
/// L2 distance between the curves
pub fn l2_distance<T: Scalar>(curve1: &[T], curve2: &[T], weights: &[f64]) -> T {
    if curve2.len() != curve1.len() || weights.len() != curve1.len() {
        return nan_scalar(curve1);
    }
    let mut dist_sq = T::zero();
    for i in 0..curve1.len() {
        let diff = curve1[i] - curve2[i];
        dist_sq += diff * diff * T::from_f64(weights[i]);
    }
    dist_sq.sqrt()
}

/// Fallible counterpart of [`l2_distance`]: same result on valid input.
///
/// # Errors
///
/// [`FdarError::InvalidDimension`] if `curve1` is empty or the lengths differ, and
/// [`FdarError::InvalidParameter`] if a value is not finite.
pub fn try_l2_distance<T: Scalar>(
    curve1: &[T],
    curve2: &[T],
    weights: &[f64],
) -> Result<T, FdarError> {
    check_not_zero(curve1.len(), "curve1")?;
    check_length(curve2.len(), curve1.len(), "curve2")?;
    check_length(weights.len(), curve1.len(), "weights")?;
    check_finite_curve(curve1, "curve1")?;
    check_finite_curve(curve2, "curve2")?;
    check_finite_input(weights, "weights")?;
    Ok(l2_distance(curve1, curve2, weights))
}

/// Compute Simpson's 1/3 rule integration weights for a grid.
///
/// For odd n (even number of intervals): standard composite Simpson's 1/3 rule.
/// For even n: Simpson's 1/3 for first n-1 points, trapezoidal for last interval.
/// For non-uniform grids: generalized Simpson's weights per sub-interval pair.
///
/// # Negative weights
/// On an uneven grid a weight can be negative: the first point of a pair of steps `h1`, `h2` gets
/// `(2 h1 - h2)(h1 + h2) / (6 h1)` from this pair, which is negative for `h2 > 2 h1`, and likewise the last
/// point for `h1 > 2 h2`. The integral of a smooth function is still accurate, but the "squared
/// norm" `Σ_j w_j f_j²` can be negative. For norms, distances and `sqrt(w)` use trapezoidal
/// weights on such grids, as the functions of this crate do.
///
/// # Arguments
/// * `argvals` - Grid points (evaluation points)
///
/// # Returns
/// Vector of integration weights
///
/// # Examples
///
/// ```
/// use fdars_core::helpers::simpsons_weights;
///
/// // The weights 1, 4, 2, 4, 1 times h / 3, which integrate a parabola exactly.
/// let t = [0.0, 0.5, 1.0, 1.5, 2.0];
/// let w = simpsons_weights(&t);
/// assert!((w[1] - 4.0 * 0.5 / 3.0).abs() < 1e-12);
/// let integral: f64 = w.iter().zip(&t).map(|(w, t)| w * t * t).sum();
/// assert!((integral - 8.0 / 3.0).abs() < 1e-12);
/// ```
pub fn simpsons_weights(argvals: &[f64]) -> Vec<f64> {
    let n = argvals.len();
    if n < 2 {
        return vec![1.0; n];
    }

    let mut weights = vec![0.0; n];

    if n == 2 {
        // Trapezoidal rule
        let h = argvals[1] - argvals[0];
        weights[0] = h / 2.0;
        weights[1] = h / 2.0;
        return weights;
    }

    // Check if grid is uniform
    let h0 = argvals[1] - argvals[0];
    let is_uniform = argvals
        .windows(2)
        .all(|w| ((w[1] - w[0]) - h0).abs() < 1e-12 * h0.abs());

    if is_uniform {
        simpsons_weights_uniform(&mut weights, n, h0);
    } else {
        simpsons_weights_nonuniform(&mut weights, argvals, n);
    }

    weights
}

/// Uniform grid Simpson's 1/3 weights.
fn simpsons_weights_uniform(weights: &mut [f64], n: usize, h0: f64) {
    let n_intervals = n - 1;
    if n_intervals % 2 == 0 {
        // Even number of intervals (odd n): pure Simpson's
        weights[0] = h0 / 3.0;
        weights[n - 1] = h0 / 3.0;
        for i in 1..n - 1 {
            weights[i] = if i % 2 == 1 {
                4.0 * h0 / 3.0
            } else {
                2.0 * h0 / 3.0
            };
        }
    } else {
        // Odd number of intervals (even n): Simpson's + trapezoidal for last
        let n_simp = n - 1;
        weights[0] = h0 / 3.0;
        weights[n_simp - 1] = h0 / 3.0;
        for i in 1..n_simp - 1 {
            weights[i] = if i % 2 == 1 {
                4.0 * h0 / 3.0
            } else {
                2.0 * h0 / 3.0
            };
        }
        weights[n_simp - 1] += h0 / 2.0;
        weights[n - 1] += h0 / 2.0;
    }
}

/// Non-uniform grid generalized Simpson's weights.
fn simpsons_weights_nonuniform(weights: &mut [f64], argvals: &[f64], n: usize) {
    let n_intervals = n - 1;
    let n_pairs = n_intervals / 2;

    for k in 0..n_pairs {
        let i0 = 2 * k;
        let i1 = i0 + 1;
        let i2 = i0 + 2;
        let h1 = argvals[i1] - argvals[i0];
        let h2 = argvals[i2] - argvals[i1];
        let h_sum = h1 + h2;

        weights[i0] += (2.0 * h1 - h2) * h_sum / (6.0 * h1);
        weights[i1] += h_sum * h_sum * h_sum / (6.0 * h1 * h2);
        weights[i2] += (2.0 * h2 - h1) * h_sum / (6.0 * h2);
    }

    if n_intervals % 2 == 1 {
        let h_last = argvals[n - 1] - argvals[n - 2];
        weights[n - 2] += h_last / 2.0;
        weights[n - 1] += h_last / 2.0;
    }
}

/// Compute 2D integration weights using tensor product of 1D weights.
///
/// Returns a flattened vector of weights for an m1 x m2 grid. They can be negative on uneven grids, see
/// [`simpsons_weights`].
///
/// # Arguments
/// * `argvals_s` - Grid points in s direction
/// * `argvals_t` - Grid points in t direction
///
/// # Returns
/// Flattened vector of integration weights (column-major: s-varies-fastest, matching FdMatrix surface layout)
pub fn simpsons_weights_2d(argvals_s: &[f64], argvals_t: &[f64]) -> Vec<f64> {
    let weights_s = simpsons_weights(argvals_s);
    let weights_t = simpsons_weights(argvals_t);
    let m1 = argvals_s.len();
    let m2 = argvals_t.len();

    let mut weights = vec![0.0; m1 * m2];
    for i in 0..m1 {
        for j in 0..m2 {
            weights[i + j * m1] = weights_s[i] * weights_t[j];
        }
    }
    weights
}

/// Linear interpolation at point `t` using binary search.
///
/// Clamps to boundary values outside the domain of `x`.
///
/// If `x` is empty, the lengths differ or `t` is NaN the result is NaN. That `x` is finite and
/// increasing is not checked, because this runs in inner loops; [`try_linear_interp`] checks it and
/// returns an error.
pub fn linear_interp(x: &[f64], y: &[f64], t: f64) -> f64 {
    if x.is_empty() || y.len() != x.len() || t.is_nan() {
        return f64::NAN;
    }
    if t <= x[0] {
        return y[0];
    }
    let last = x.len() - 1;
    if t >= x[last] {
        return y[last];
    }

    let idx = match x.binary_search_by(|v| v.partial_cmp(&t).unwrap_or(std::cmp::Ordering::Equal)) {
        Ok(i) => return y[i],
        Err(i) => i,
    };

    let t0 = x[idx - 1];
    let t1 = x[idx];
    let y0 = y[idx - 1];
    let y1 = y[idx];
    y0 + (y1 - y0) * (t - t0) / (t1 - t0)
}

/// Fallible counterpart of [`linear_interp`]: same result on valid input.
///
/// # Errors
///
/// [`FdarError::InvalidDimension`] if `x` is empty or the lengths differ, and
/// [`FdarError::InvalidParameter`] if a value is not finite or `x` is not strictly increasing.
///
/// # Examples
///
/// ```
/// use fdars_core::helpers::try_linear_interp;
///
/// assert_eq!(try_linear_interp(&[0.0, 1.0], &[0.0, 2.0], 0.5).unwrap(), 1.0);
/// assert!(try_linear_interp(&[1.0, 0.0], &[0.0, 2.0], 0.5).is_err());
/// ```
pub fn try_linear_interp(x: &[f64], y: &[f64], t: f64) -> Result<f64, FdarError> {
    check_not_zero(x.len(), "x")?;
    check_increasing(x, "x")?;
    check_length(y.len(), x.len(), "y")?;
    check_finite_input(y, "y")?;
    check_finite_value(t, "t")?;
    Ok(linear_interp(x, y, t))
}

/// Cumulative integration using Simpson's rule where possible.
///
/// For pairs of intervals uses Simpson's 1/3 rule for higher accuracy.
/// Falls back to trapezoidal for the last interval if n is even.
///
/// The integral of a nonnegative function can decrease from one point to the next: Simpson's rule for
/// two intervals can give less than the trapezoidal rule for the first one, and where one step is
/// more than twice the other it has a negative weight. Use [`trapz`] on growing parts of the grid
/// if you need a distribution function that never decreases.
///
/// If the lengths differ, all values are NaN. That `x` increases is not checked, because this runs in inner loops;
/// [`try_cumulative_trapz`] checks it and returns an error.
pub fn cumulative_trapz(y: &[f64], x: &[f64]) -> Vec<f64> {
    cumulative_integral(y, x, f64::INFINITY)
}

/// [`cumulative_trapz`] with the trapezoidal rule for each pair of intervals whose widths differ by
/// more than a factor of 2.
///
/// Simpson's rule has a negative weight on such a pair, and its error grows with the ratio of the
/// widths. On an even grid the result is that of [`cumulative_trapz`].
pub(crate) fn cumulative_integral_stable(y: &[f64], x: &[f64]) -> Vec<f64> {
    cumulative_integral(y, x, 2.0)
}

/// Running integral of a function that is not negative, for distribution and quantile functions: [`cumulative_trapz`] if all Simpson weights of the grid are positive, else
/// [`cumulative_integral_stable`].
///
/// The rule changes on the same grids as [`fpca_weights`](crate::grid::fpca_weights).
/// [`psi_to_gam`](crate::warping::psi_to_gam) does not use it: it takes the running maximum, and
/// Simpson's rule is more accurate for a smooth ψ.
pub(crate) fn cumulative_integral_positive(y: &[f64], x: &[f64]) -> Vec<f64> {
    cumulative_integral(y, x, positive_width_ratio(x))
}

/// Largest ratio of neighbouring widths for which [`cumulative_integral_positive`] uses Simpson's
/// rule on the grid `x`.
pub(crate) fn positive_width_ratio(x: &[f64]) -> f64 {
    let ratio_above_2 = |w: &[f64]| {
        let (h1, h2) = (w[1] - w[0], w[2] - w[1]);
        h1.max(h2) > 2.0 * h1.min(h2)
    };
    let increasing = x.windows(2).all(|w| w[1] > w[0]);
    let uneven = increasing && x.windows(3).any(ratio_above_2);
    if uneven && simpsons_weights(x).iter().any(|&w| w <= 0.0) {
        2.0
    } else {
        f64::INFINITY
    }
}

/// Distribution function of a density with the integral 1.
///
/// [`cumulative_integral_positive`] with two corrections, which leave a valid distribution function
/// as it is:
/// - It never decreases. Within a pair of intervals the trapezoidal value can be above the Simpson value at
///   the end of the pair, and is then lowered to it, so the values at the ends of the pairs and the total stay.
/// - It ends at 1 if it missed 1 by more than `tolerance`. The density is normalised with the
///   trapezoidal rule, so Simpson's rule gives another total on a coarse grid, and the outer quantiles were
///   all at the end of the grid or never reached it.
pub(crate) fn distribution_function(density: &[f64], x: &[f64], tolerance: f64) -> Vec<f64> {
    let mut cdf = cumulative_integral_positive(density, x);
    for k in (1..cdf.len()).rev() {
        if cdf[k] < cdf[k - 1] {
            cdf[k - 1] = cdf[k];
        }
    }
    let total = cdf.last().copied().unwrap_or(1.0);
    if total > 0.0 && (total - 1.0).abs() > tolerance {
        cdf.iter_mut().for_each(|v| *v /= total);
    }
    cdf
}

/// Quantiles at the even probabilities `t`, from 0 to 1, of a density with the integral 1.
///
/// Rounding errors can make the distribution function reach 1 long before the end of the grid if the
/// density is very small there. The last quantile is still the end of the grid, as the first one is
/// its start.
pub(crate) fn quantile_function(density: &[f64], x: &[f64], t: &[f64]) -> Vec<f64> {
    // A smaller error moves no quantile by more than one step of `t`.
    let cdf = distribution_function(density, x, 1.0 / (t.len() - 1) as f64);
    let mut quantiles: Vec<f64> = t.iter().map(|&t| linear_interp(&cdf, x, t)).collect();
    let m = x.len();
    if let (true, Some(last)) = (m > 1 && cdf[m - 2] >= 1.0, quantiles.last_mut()) {
        *last = x[m - 1];
    }
    quantiles
}

/// Cumulative Simpson integration; pairs of intervals with a width ratio above `max_ratio` use the
/// trapezoidal rule.
fn cumulative_integral(y: &[f64], x: &[f64], max_ratio: f64) -> Vec<f64> {
    cumulative_pairs(
        y,
        x,
        |k| !widths_differ(x, k, max_ratio),
        |k| trapezoid(y, x, k),
    )
}

/// Whether the widths of the intervals that end at `k` and `k + 1` differ by more than `max_ratio`.
pub(crate) fn widths_differ(x: &[f64], k: usize, max_ratio: f64) -> bool {
    let (h1, h2) = (x[k] - x[k - 1], x[k + 1] - x[k]);
    h1.max(h2) > max_ratio * h1.min(h2)
}

/// Trapezoidal rule for the interval that ends at `k`.
pub(crate) fn trapezoid(y: &[f64], x: &[f64], k: usize) -> f64 {
    0.5 * (y[k] + y[k - 1]) * (x[k] - x[k - 1])
}

/// Running integral over pairs of intervals: Simpson's rule for the pair around point `k` if
/// `simpson(k)`, else and for a remaining interval `interval(k)` for the one that ends at `k`.
pub(crate) fn cumulative_pairs(
    y: &[f64],
    x: &[f64],
    simpson: impl Fn(usize) -> bool,
    interval: impl Fn(usize) -> f64,
) -> Vec<f64> {
    let n = y.len();
    if x.len() != n {
        return vec![f64::NAN; n];
    }
    let mut out = vec![0.0; n];
    if n < 2 {
        return out;
    }

    let mut k = 1;
    while k + 1 < n {
        if simpson(k) {
            let h1 = x[k] - x[k - 1];
            let h2 = x[k + 1] - x[k];
            let h_sum = h1 + h2;

            // Generalized Simpson's for this pair of intervals
            let integral = h_sum / 6.0
                * (y[k - 1] * (2.0 * h1 - h2) / h1
                    + y[k] * h_sum * h_sum / (h1 * h2)
                    + y[k + 1] * (2.0 * h2 - h1) / h2);

            // Intermediate value: trapezoidal rule
            out[k] = out[k - 1] + trapezoid(y, x, k);
            out[k + 1] = out[k - 1] + integral;
        } else {
            out[k] = out[k - 1] + interval(k);
            out[k + 1] = out[k] + interval(k + 1);
        }
        k += 2;
    }

    // If there's a remaining interval, use trapezoidal
    if k < n {
        out[k] = out[k - 1] + interval(k);
    }

    out
}

/// Fallible counterpart of [`cumulative_trapz`]: same result on valid input.
///
/// # Errors
///
/// [`FdarError::InvalidDimension`] if `y` is empty or the lengths differ, and
/// [`FdarError::InvalidParameter`] if a value is not finite or `x` is not strictly increasing.
pub fn try_cumulative_trapz(y: &[f64], x: &[f64]) -> Result<Vec<f64>, FdarError> {
    check_not_zero(y.len(), "y")?;
    check_length(x.len(), y.len(), "x")?;
    check_increasing(x, "x")?;
    check_finite_input(y, "y")?;
    Ok(cumulative_trapz(y, x))
}

/// Trapezoidal integration of `y` over `x`.
///
/// Generic over the scalar type `T`. Existing call sites that pass `&[f64]`
/// continue to compile unchanged — `T = f64` is inferred from the `&[T]`
/// argument. The generalization is in-place (GEN-01).
///
/// Ordering invariant: `0.5 * (x[k] - x[k-1])` is folded entirely in `f64`
/// first, then lifted once via `T::from_f64`. This preserves bit-identical
/// accumulation order at `T=f64`. `x` stays `&[f64]` (quadrature constants).
///
/// If the lengths differ, the result is NaN. That `x` increases is not checked, because this runs in inner loops;
/// [`try_trapz`] checks it and returns an error.
pub fn trapz<T: Scalar>(y: &[T], x: &[f64]) -> T {
    if x.len() != y.len() {
        return nan_scalar(y);
    }
    let mut sum = T::zero();
    for k in 1..y.len() {
        let half_dx = T::from_f64(0.5 * (x[k] - x[k - 1]));
        sum += half_dx * (y[k] + y[k - 1]);
    }
    sum
}

/// Fallible counterpart of [`trapz`]: same result on valid input.
///
/// # Errors
///
/// [`FdarError::InvalidDimension`] if `y` is empty or the lengths differ, and
/// [`FdarError::InvalidParameter`] if a value is not finite or `x` decreases.
pub fn try_trapz<T: Scalar>(y: &[T], x: &[f64]) -> Result<T, FdarError> {
    check_not_zero(y.len(), "y")?;
    check_length(x.len(), y.len(), "x")?;
    check_not_decreasing(x, "x")?;
    check_finite_curve(y, "y")?;
    Ok(trapz(y, x))
}

/// Gaussian kernel: K(d, h) = exp(-d² / (2h²)).
///
/// This is the un-normalized version used by Nadaraya-Watson regression
/// and kernel classification. For density estimation with normalization,
/// see the smoothing module.
///
/// The result depends only on `d / h`, however small `h` is. It is 0 if `h` is 0 or negative.
pub fn gaussian_kernel(d: f64, h: f64) -> f64 {
    if h <= 0.0 {
        return 0.0;
    }
    if h < 1e-15 {
        // The squares can underflow.
        let u = d / h;
        return (-0.5 * u * u).exp();
    }
    (-d * d / (2.0 * h * h)).exp()
}

/// Require a finite `n × n` distance matrix.
fn check_distances(dists: &[f64], n: usize) -> Result<(), FdarError> {
    if n.checked_mul(n) != Some(dists.len()) {
        return Err(FdarError::InvalidDimension {
            parameter: "dists",
            expected: format!("{n} x {n} values"),
            actual: dists.len().to_string(),
        });
    }
    check_finite_input(dists, "dists")
}

/// Extract bandwidth candidates from a flat n×n distance matrix.
///
/// Collects the upper-triangle nonzero distances, sorts them, and returns
/// `n_quantiles` evenly-spaced quantile values. Used for LOO-CV bandwidth
/// grid search in kernel regression and classification.
///
/// The result is empty if no distance is positive, and also if `dists` does not have `n * n` finite
/// values. [`try_bandwidth_candidates_from_dists`] returns an error in the second case.
pub fn bandwidth_candidates_from_dists(dists: &[f64], n: usize, n_quantiles: usize) -> Vec<f64> {
    if check_distances(dists, n).is_err() {
        return Vec::new();
    }
    let mut nonzero: Vec<f64> = (0..n)
        .flat_map(|i| ((i + 1)..n).map(move |j| dists[i * n + j]))
        .filter(|&d| d > 0.0)
        .collect();
    sort_nan_safe(&mut nonzero);

    if nonzero.is_empty() {
        return Vec::new();
    }

    // Distances this small are rounding errors.
    let limit = 1e-15 * nonzero[nonzero.len() - 1].min(1.0);
    (1..=n_quantiles)
        .map(|q| {
            let p = q as f64 / (n_quantiles + 1) as f64;
            let idx = ((nonzero.len() as f64 * p) as usize).min(nonzero.len() - 1);
            nonzero[idx]
        })
        .filter(|&h| h > limit)
        .collect()
}

/// Fallible counterpart of [`bandwidth_candidates_from_dists`]: same result on valid input.
///
/// # Errors
///
/// [`FdarError::InvalidDimension`] if `dists` does not have `n * n` values or `n_quantiles` is zero,
/// and [`FdarError::InvalidParameter`] if a distance is not finite.
pub fn try_bandwidth_candidates_from_dists(
    dists: &[f64],
    n: usize,
    n_quantiles: usize,
) -> Result<Vec<f64>, FdarError> {
    check_distances(dists, n)?;
    check_not_zero(n_quantiles, "n_quantiles")?;
    Ok(bandwidth_candidates_from_dists(dists, n, n_quantiles))
}

/// Compute a quantile from a sorted slice.
///
/// `p` should be in [0, 1]. Uses linear interpolation between adjacent values.
pub fn quantile_sorted(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return f64::NAN;
    }
    if sorted.len() == 1 || p <= 0.0 {
        return sorted[0];
    }
    if p >= 1.0 {
        return sorted[sorted.len() - 1];
    }
    let pos = p * (sorted.len() - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = (lo + 1).min(sorted.len() - 1);
    let frac = pos - lo as f64;
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

/// Require at least one finite observation and a finite residual for each.
fn check_residuals(y_true: &[f64], residuals: &[f64]) -> Result<(), FdarError> {
    check_not_zero(y_true.len(), "y_true")?;
    check_length(residuals.len(), y_true.len(), "residuals")?;
    check_finite_input(y_true, "y_true")?;
    check_finite_input(residuals, "residuals")
}

/// Compute R² (coefficient of determination).
///
/// NaN if there are no observations, the lengths differ or a value is NaN or infinite.
/// [`try_r_squared`] returns an error instead.
pub fn r_squared(y_true: &[f64], residuals: &[f64]) -> f64 {
    if check_residuals(y_true, residuals).is_err() {
        return f64::NAN;
    }
    let n = y_true.len();
    let mean = y_true.iter().sum::<f64>() / n as f64;
    let ss_tot: f64 = y_true.iter().map(|&y| (y - mean).powi(2)).sum();
    let ss_res: f64 = residuals.iter().map(|r| r * r).sum();
    let raw: f64 = y_true.iter().map(|y| y * y).sum();
    crate::linalg::r_squared_or_zero(ss_res, ss_tot, raw)
}

/// Fallible counterpart of [`r_squared`]: same result on valid input.
///
/// # Errors
///
/// [`FdarError::InvalidDimension`] if `y_true` is empty or the lengths differ, and
/// [`FdarError::InvalidParameter`] if a value is not finite.
pub fn try_r_squared(y_true: &[f64], residuals: &[f64]) -> Result<f64, FdarError> {
    check_residuals(y_true, residuals)?;
    Ok(r_squared(y_true, residuals))
}

/// Compute adjusted R².
///
/// NaN if there are no observations, the lengths differ or a value is NaN or infinite.
///
/// With `p + 1` or fewer observations no degree of freedom is left, the adjusted R² does not exist, and the
/// result is the plain R², often close to 1. `summary.lm` in R gives NaN there.
///
/// [`try_r_squared_adj`] returns an error in all these cases, also with `p + 1` or fewer observations.
pub fn r_squared_adj(y_true: &[f64], residuals: &[f64], p: usize) -> f64 {
    let n = y_true.len();
    let r2 = r_squared(y_true, residuals);
    if n <= p + 1 {
        return r2;
    }
    1.0 - (1.0 - r2) * (n - 1) as f64 / (n - p - 1) as f64
}

/// Fallible counterpart of [`r_squared_adj`]: same result on valid input. Too few observations for `p`
/// predictors are an error here, not the plain R².
///
/// # Errors
///
/// [`FdarError::InvalidDimension`] if `y_true` is empty or the lengths differ, and
/// [`FdarError::InvalidParameter`] if a value is not finite or there are at most
/// `p + 1` observations.
///
/// # Examples
///
/// ```
/// use fdars_core::helpers::{r_squared_adj, try_r_squared_adj};
///
/// let y = [1.0, 2.0, 3.0, 4.0, 5.0];
/// let residuals = [0.5, -0.5, 0.0, -0.5, 0.5];
/// // R² = 1 - 1 / 10. With one predictor the adjusted value is 1 - 0.1 * 4 / 3.
/// assert!((try_r_squared_adj(&y, &residuals, 1).unwrap() - (1.0 - 0.4 / 3.0)).abs() < 1e-12);
/// // Five observations are too few for four predictors.
/// assert!(try_r_squared_adj(&y, &residuals, 4).is_err());
/// assert!((r_squared_adj(&y, &residuals, 4) - 0.9).abs() < 1e-12);
/// ```
pub fn try_r_squared_adj(y_true: &[f64], residuals: &[f64], p: usize) -> Result<f64, FdarError> {
    check_residuals(y_true, residuals)?;
    if y_true.len() <= p + 1 {
        return Err(FdarError::InvalidParameter {
            parameter: "p",
            message: format!(
                "must be below the number of observations minus 1, {}, got {p}",
                y_true.len() - 1
            ),
        });
    }
    Ok(r_squared_adj(y_true, residuals, p))
}

/// Compute AIC from residual sum of squares.
///
/// AIC = n * ln(RSS/n) + 2p
pub fn aic(n: usize, rss: f64, p: usize) -> f64 {
    let nf = n as f64;
    nf * (rss / nf).ln() + 2.0 * p as f64
}

/// Compute BIC from residual sum of squares.
///
/// BIC = n * ln(RSS/n) + ln(n) * p
pub fn bic(n: usize, rss: f64, p: usize) -> f64 {
    let nf = n as f64;
    nf * (rss / nf).ln() + nf.ln() * p as f64
}

/// Interpolation method for resampling functional data.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum InterpolationMethod {
    /// Linear interpolation between adjacent points.
    Linear,
    /// Cubic Hermite interpolation (monotone, C1 continuous).
    CubicHermite,
}

/// Interpolate functional data to a new grid.
///
/// Resamples each curve from `data` evaluated at `argvals` to the new
/// evaluation points `new_argvals`.
///
/// A point outside the domain gets the boundary value; use [`fdata_interpolate_with_policy`] for other
/// choices. The result is NaN if `argvals` has the wrong length, is not finite or does not increase, or
/// if there are fewer than two points per curve; its size is `1 × m_new` without curves and `n × 1`
/// without new points. A NaN or infinite new point gives a NaN column, and a NaN in `data` gives NaN
/// next to it. [`try_fdata_interpolate`] returns an error in all these cases.
///
/// # Arguments
/// * `data` - Functional data matrix (n x m)
/// * `argvals` - Original evaluation points (length m, must be sorted)
/// * `new_argvals` - New evaluation points (length m_new, must be sorted, within original domain)
/// * `method` - Interpolation method
///
/// # Returns
/// Interpolated matrix (n x m_new)
#[must_use]
pub fn fdata_interpolate(
    data: &crate::matrix::FdMatrix,
    argvals: &[f64],
    new_argvals: &[f64],
    method: InterpolationMethod,
) -> crate::matrix::FdMatrix {
    let (n, m) = data.shape();
    let m_new = new_argvals.len();
    if n == 0 || m < 2 || m_new == 0 {
        return nan_matrix(n.max(1), m_new.max(1));
    }
    if validate_argvals(argvals, m).is_err() {
        return nan_matrix(n, m_new);
    }

    let mut result = crate::matrix::FdMatrix::zeros(n, m_new);

    for i in 0..n {
        let y: Vec<f64> = (0..m).map(|j| data[(i, j)]).collect();
        for (j, &t) in new_argvals.iter().enumerate() {
            result[(i, j)] = match method {
                _ if !t.is_finite() => f64::NAN,
                InterpolationMethod::Linear => linear_interp(argvals, &y, t),
                InterpolationMethod::CubicHermite => cubic_hermite_interp(argvals, &y, t),
            };
        }
    }

    result
}

/// Fallible counterpart of [`fdata_interpolate`]: same result on valid input.
///
/// # Errors
///
/// [`FdarError::InvalidDimension`] if `data` has no curves or fewer than two points, `argvals` has the
/// wrong length or `new_argvals` is empty, and [`FdarError::InvalidParameter`] if a value is not
/// finite or `argvals` is not strictly increasing.
///
/// # Examples
///
/// ```
/// use fdars_core::helpers::{try_fdata_interpolate, InterpolationMethod};
/// use fdars_core::matrix::FdMatrix;
///
/// let data = FdMatrix::from_column_major(vec![0.0, 2.0, 4.0], 1, 3).unwrap();
/// let linear = InterpolationMethod::Linear;
/// let out = try_fdata_interpolate(&data, &[0.0, 1.0, 2.0], &[0.5, 1.5], linear).unwrap();
/// assert_eq!(out.as_slice(), &[1.0, 3.0]);
/// assert!(try_fdata_interpolate(&data, &[0.0, 1.0], &[0.5], linear).is_err());
/// ```
pub fn try_fdata_interpolate(
    data: &crate::matrix::FdMatrix,
    argvals: &[f64],
    new_argvals: &[f64],
    method: InterpolationMethod,
) -> Result<crate::matrix::FdMatrix, FdarError> {
    check_curves(data, 2, "data")?;
    validate_argvals(argvals, data.ncols())?;
    check_not_zero(new_argvals.len(), "new_argvals")?;
    check_finite_input(new_argvals, "new_argvals")?;
    Ok(fdata_interpolate(data, argvals, new_argvals, method))
}

/// Fit an order-k spline interpolant per curve and evaluate at arbitrary query points.
///
/// For each curve in `data` (sampled at `argvals`), builds the unique spline of the given
/// `order` (degree `order − 1`) that passes through every data point, `f(argvals[j]) = y_j`,
/// and evaluates it at `query_points`. Returns a new `FdMatrix` with shape
/// `(n, query_points.len())`. This is interpolation, not smoothing.
///
/// # Knots and end conditions
/// The knot vector depends on the data sites and is the same as SciPy's
/// `scipy.interpolate.make_interp_spline(argvals, y, k = order − 1)` default
/// ("not-a-knot", de Boor, *A Practical Guide to Splines*, XIII(12)): `argvals[0]` and
/// `argvals[m−1]` are each repeated `order` times, and the interior knots are the data
/// sites `argvals[(d+1)/2 .. m−(d+1)/2]` for odd degree `d` and the midpoints of
/// consecutive sites for even `d`. In particular:
/// * `order = 1` — piecewise constant (each site's value holds until the next site),
/// * `order = 2` — piecewise linear interpolation through the data,
/// * `order = 4` — the classic not-a-knot cubic spline (identical to SciPy's
///   `CubicSpline(argvals, y)` default; R's `spline(method = "fmm")` uses a different
///   end condition and differs near the ends).
///
/// These knots satisfy the Schoenberg–Whitney conditions for every strictly increasing
/// grid, so the collocation system is nonsingular. It is banded and totally positive and is
/// solved once by banded Gaussian elimination; the factorisation is reused for all curves.
///
/// # Arguments
/// * `data`         — Functional data matrix (`n × m`)
/// * `argvals`      — Original evaluation points (`length m`, strictly increasing)
/// * `query_points` — Points to evaluate at (must lie within `[argvals[0], argvals[m-1]]`)
/// * `order`        — Spline order = degree + 1 (1 = piecewise constant, 2 = linear,
///   3 = quadratic, 4 = cubic, …); must be in `[1, m)`
///
/// # Returns
/// Interpolated `FdMatrix` of shape `(n, query_points.len())`
///
/// # Errors
/// * `FdarError::InvalidDimension` — `argvals.len() != data.ncols()` or `query_points` is empty
/// * `FdarError::InvalidParameter` — `order` is 0 or ≥ `m`; `argvals` is not strictly
///   increasing (or not finite); or any query point is outside `[argvals[0], argvals[m-1]]`
/// * `FdarError::ComputationFailed` — the collocation system could not be factorised
///
/// # Examples
/// ```
/// use fdars_core::{spline_interpolate, FdMatrix};
///
/// // Non-uniform grid; cubic (order 4) interpolant of y = t^3 reproduces it exactly.
/// let t = vec![0.0, 0.1, 0.15, 0.4, 0.7, 0.75, 1.0];
/// let y: Vec<f64> = t.iter().map(|&x: &f64| x.powi(3)).collect();
/// let data = FdMatrix::from_column_major(y, 1, t.len()).unwrap();
/// let out = spline_interpolate(&data, &t, &[0.05, 0.5, 0.9], 4).unwrap();
/// assert!((out[(0, 1)] - 0.125).abs() < 1e-12);
/// ```
pub fn spline_interpolate(
    data: &crate::matrix::FdMatrix,
    argvals: &[f64],
    query_points: &[f64],
    order: usize,
) -> Result<crate::matrix::FdMatrix, crate::FdarError> {
    let m = data.ncols();

    // --- Input validation ---
    if argvals.len() != m {
        return Err(crate::FdarError::InvalidDimension {
            parameter: "argvals",
            expected: format!("{m}"),
            actual: format!("{}", argvals.len()),
        });
    }
    if query_points.is_empty() {
        return Err(crate::FdarError::InvalidDimension {
            parameter: "query_points",
            expected: ">= 1".to_string(),
            actual: "0".to_string(),
        });
    }
    if order == 0 || order >= m {
        return Err(crate::FdarError::InvalidParameter {
            parameter: "order",
            message: format!("must be in [1, {m}), got {order}"),
        });
    }
    let t_min = argvals[0];
    let t_max = argvals[m - 1];
    for &q in query_points {
        if q < t_min || q > t_max {
            return Err(crate::FdarError::InvalidParameter {
                parameter: "query_points",
                message: format!(
                    "all query points must lie in [{t_min}, {t_max}]; found {q} which is outside the interpolation domain"
                ),
            });
        }
    }

    let interp = SplineInterpolator::new(argvals, order)?;
    let mask = vec![false; query_points.len()];
    Ok(interp.evaluate(data, query_points, &mask, None))
}

/// Order-k spline interpolant on fixed, strictly increasing data sites.
///
/// Holds the not-a-knot knot vector and the banded LU factorisation of the
/// collocation matrix, so that coefficients for many curves cost `O(m · order)` each.
struct SplineInterpolator {
    knots: Vec<f64>,
    order: usize,
    lu: BandedLu,
}

impl SplineInterpolator {
    /// Build knots and factorise the `m × m` collocation matrix on `argvals`.
    fn new(argvals: &[f64], order: usize) -> Result<Self, crate::FdarError> {
        validate_strictly_increasing(argvals)?;
        let m = argvals.len();
        let knots = interp_spline_knots(argvals, order);
        let mut spans = Vec::with_capacity(m);
        let mut vals = vec![0.0; m * order];
        for (i, &x) in argvals.iter().enumerate() {
            let span = spline_find_span(&knots, order, m, x);
            spline_nonzero_basis(
                &knots,
                order,
                span,
                x,
                &mut vals[i * order..(i + 1) * order],
            );
            spans.push(span);
        }
        let lu = BandedLu::from_collocation(&spans, &vals, order)?;
        Ok(Self { knots, order, lu })
    }

    /// Interpolate every curve of `data` and evaluate at `queries`.
    ///
    /// Columns with `fill_mask[j] == true` are set to `fill_val` (when given) instead.
    fn evaluate(
        &self,
        data: &crate::matrix::FdMatrix,
        queries: &[f64],
        fill_mask: &[bool],
        fill_val: Option<f64>,
    ) -> crate::matrix::FdMatrix {
        let (n, m) = data.shape();
        let k = self.order;
        let m_q = queries.len();
        let mut spans = Vec::with_capacity(m_q);
        let mut vals = vec![0.0; m_q * k];
        for (j, &q) in queries.iter().enumerate() {
            let span = spline_find_span(&self.knots, k, m, q);
            spline_nonzero_basis(&self.knots, k, span, q, &mut vals[j * k..(j + 1) * k]);
            spans.push(span);
        }
        let mut out = crate::matrix::FdMatrix::zeros(n, m_q);
        let mut coefs = vec![0.0; m];
        for i in 0..n {
            for (j, c) in coefs.iter_mut().enumerate() {
                *c = data[(i, j)];
            }
            self.lu.solve_in_place(&mut coefs);
            for j in 0..m_q {
                if fill_mask[j] {
                    if let Some(v) = fill_val {
                        out[(i, j)] = v;
                    }
                    continue;
                }
                let first = spans[j] + 1 - k;
                out[(i, j)] = vals[j * k..(j + 1) * k]
                    .iter()
                    .zip(&coefs[first..first + k])
                    .map(|(b, c)| b * c)
                    .sum();
            }
        }
        out
    }
}

/// Require finite, strictly increasing interpolation sites.
fn validate_strictly_increasing(argvals: &[f64]) -> Result<(), crate::FdarError> {
    if argvals.iter().any(|v| !v.is_finite()) {
        return Err(crate::FdarError::InvalidParameter {
            parameter: "argvals",
            message: "must be finite for spline interpolation".to_string(),
        });
    }
    if let Some(w) = argvals.windows(2).find(|w| w[1] <= w[0]) {
        return Err(crate::FdarError::InvalidParameter {
            parameter: "argvals",
            message: format!(
                "must be strictly increasing for spline interpolation; found {} followed by {}",
                w[0], w[1]
            ),
        });
    }
    Ok(())
}

/// Clamped not-a-knot knot vector for order-`order` interpolation at sites `x`.
///
/// Matches SciPy's `make_interp_spline` default (`_not_a_knot`, with `k = order − 1`):
/// interior knots are the sites `x[(d+1)/2 .. m−(d+1)/2]` for odd degree `d`, midpoints of
/// consecutive sites for even `d ≥ 2`, and the sites themselves for `d = 0`. Length `m + order`.
fn interp_spline_knots(x: &[f64], order: usize) -> Vec<f64> {
    let m = x.len();
    let d = order - 1;
    if d == 0 {
        let mut knots = x.to_vec();
        knots.push(x[m - 1]);
        return knots;
    }
    let mut knots = Vec::with_capacity(m + order);
    knots.extend(std::iter::repeat(x[0]).take(order));
    if d % 2 == 1 {
        let h = d.div_ceil(2);
        knots.extend_from_slice(&x[h..m - h]);
    } else {
        let h = d / 2;
        knots.extend((h..m - 1 - h).map(|i| 0.5 * (x[i] + x[i + 1])));
    }
    knots.extend(std::iter::repeat(x[m - 1]).take(order));
    knots
}

/// Knot span `μ ∈ [order−1, nbasis−1]` with `knots[μ] ≤ x < knots[μ+1]`
/// (the right end point belongs to the last span).
fn spline_find_span(knots: &[f64], order: usize, nbasis: usize, x: f64) -> usize {
    let count = knots[..nbasis].partition_point(|&t| t <= x);
    count.saturating_sub(1).clamp(order - 1, nbasis - 1)
}

/// The `order` B-splines that are non-zero on span `span`, evaluated at `x`
/// (Cox–de Boor triangle; `out[r]` holds `B_{span−order+1+r}(x)`).
fn spline_nonzero_basis(knots: &[f64], order: usize, span: usize, x: f64, out: &mut [f64]) {
    let mut left = vec![0.0; order];
    let mut right = vec![0.0; order];
    out[0] = 1.0;
    for j in 1..order {
        left[j] = x - knots[span + 1 - j];
        right[j] = knots[span + j] - x;
        let mut saved = 0.0;
        for r in 0..j {
            let temp = out[r] / (right[r + 1] + left[j - r]);
            out[r] = saved + right[r + 1] * temp;
            saved = left[j - r] * temp;
        }
        out[j] = saved;
    }
}

/// LU factorisation (no pivoting) of a square band matrix.
///
/// Gaussian elimination without pivoting is stable for totally positive matrices such as
/// B-spline collocation matrices at increasing sites (de Boor & Pinkus, 1977), and creates
/// no fill-in outside the band.
struct BandedLu {
    n: usize,
    kl: usize,
    ku: usize,
    /// Row-major band storage: entry `(i, j)` at `i * (kl + ku + 1) + (j + kl − i)`.
    band: Vec<f64>,
}

impl BandedLu {
    /// Assemble the collocation matrix (row `i` has `order` entries starting at
    /// column `spans[i] + 1 − order`) and factorise it.
    fn from_collocation(
        spans: &[usize],
        vals: &[f64],
        order: usize,
    ) -> Result<Self, crate::FdarError> {
        let n = spans.len();
        let (mut kl, mut ku) = (0usize, 0usize);
        for (i, &s) in spans.iter().enumerate() {
            let first = s + 1 - order;
            kl = kl.max(i.saturating_sub(first));
            ku = ku.max(s.saturating_sub(i));
        }
        let w = kl + ku + 1;
        let mut band = vec![0.0; n * w];
        for (i, &s) in spans.iter().enumerate() {
            let first = s + 1 - order;
            for r in 0..order {
                band[i * w + (first + r + kl - i)] = vals[i * order + r];
            }
        }
        let mut lu = Self { n, kl, ku, band };
        lu.factor()?;
        Ok(lu)
    }

    #[inline]
    fn idx(&self, i: usize, j: usize) -> usize {
        i * (self.kl + self.ku + 1) + (j + self.kl - i)
    }

    fn factor(&mut self) -> Result<(), crate::FdarError> {
        for p in 0..self.n {
            let pivot = self.band[self.idx(p, p)];
            if !pivot.is_finite() || pivot.abs() < f64::MIN_POSITIVE {
                return Err(crate::FdarError::ComputationFailed {
                    operation: "spline_interpolate collocation factorisation",
                    detail: format!("zero pivot at row {p}"),
                });
            }
            let col_end = (p + self.ku).min(self.n - 1);
            for i in p + 1..=(p + self.kl).min(self.n - 1) {
                let ip = self.idx(i, p);
                let l = self.band[ip] / pivot;
                self.band[ip] = l;
                if l == 0.0 {
                    continue;
                }
                for j in p + 1..=col_end {
                    let upj = self.band[self.idx(p, j)];
                    let ij = self.idx(i, j);
                    self.band[ij] -= l * upj;
                }
            }
        }
        Ok(())
    }

    /// Solve `A x = b` in place using the stored factors.
    fn solve_in_place(&self, b: &mut [f64]) {
        let n = self.n;
        for i in 0..n {
            let mut s = b[i];
            for j in i.saturating_sub(self.kl)..i {
                s -= self.band[self.idx(i, j)] * b[j];
            }
            b[i] = s;
        }
        for i in (0..n).rev() {
            let mut s = b[i];
            for j in i + 1..=(i + self.ku).min(n - 1) {
                s -= self.band[self.idx(i, j)] * b[j];
            }
            b[i] = s / self.band[self.idx(i, i)];
        }
    }
}

/// Interpolate functional data to a new grid using splines with explicit extrapolation control.
///
/// Like [`spline_interpolate`] (same not-a-knot spline interpolant through every data point)
/// but applies `policy` for any query point that falls outside the domain
/// `[argvals[0], argvals[m-1]]` instead of always returning an error. In-range queries
/// produce identical values to the [`spline_interpolate`] path.
///
/// # Arguments
/// * `data`         — Functional data matrix (`n × m`)
/// * `argvals`      — Original evaluation points (length `m`, strictly increasing)
/// * `query_points` — Points to evaluate at (may include out-of-range values)
/// * `order`        — Spline order = degree + 1 (1 = piecewise constant, 2 = linear,
///   3 = quadratic, 4 = cubic, …); must be in `[1, m)`
/// * `policy`       — Extrapolation policy for out-of-range query points
///
/// # Returns
/// Interpolated `FdMatrix` of shape `(n, query_points.len())`
///
/// # Errors
/// * `FdarError::InvalidDimension` — `argvals.len() != data.ncols()` or `query_points` is empty
/// * `FdarError::InvalidParameter` — `order` is 0 or ≥ `m`; or `policy == Exception` and any
///   query point is outside `[argvals[0], argvals[m-1]]`; or `policy == Periodic` and the domain
///   length is zero; or `argvals` is not strictly increasing (or not finite)
/// * `FdarError::ComputationFailed` — the collocation system could not be factorised
///
/// # Policy Semantics
/// * `Boundary` — clamp OOB query to the nearest boundary (`t_min` or `t_max`) before spline eval
/// * `Exception` — return `Err(FdarError::InvalidParameter { parameter: "query_points", .. })` on first OOB
/// * `Fill(v)` — set OOB output cells to constant `v`; in-range cells use spline interpolation
/// * `Periodic` — wrap OOB query modulo the domain length (same recipe as in
///   [`fdata_interpolate_with_policy`]); requires `argvals[0] < argvals[m-1]`
pub fn spline_interpolate_with_policy(
    data: &crate::matrix::FdMatrix,
    argvals: &[f64],
    query_points: &[f64],
    order: usize,
    policy: ExtrapolationPolicy,
) -> Result<crate::matrix::FdMatrix, crate::FdarError> {
    let m = data.ncols();

    // --- Input validation (mirrors spline_interpolate) ---
    if argvals.len() != m {
        return Err(crate::FdarError::InvalidDimension {
            parameter: "argvals",
            expected: format!("{m}"),
            actual: format!("{}", argvals.len()),
        });
    }
    if query_points.is_empty() {
        return Err(crate::FdarError::InvalidDimension {
            parameter: "query_points",
            expected: ">= 1".to_string(),
            actual: "0".to_string(),
        });
    }
    if order == 0 || order >= m {
        return Err(crate::FdarError::InvalidParameter {
            parameter: "order",
            message: format!("must be in [1, {m}), got {order}"),
        });
    }

    let t_min = argvals[0];
    let t_max = argvals[m - 1];
    let domain_len = t_max - t_min;

    // Periodic requires a positive domain length.
    if domain_len <= 0.0 && matches!(policy, ExtrapolationPolicy::Periodic) {
        return Err(crate::FdarError::InvalidParameter {
            parameter: "argvals",
            message: "Periodic extrapolation requires a positive domain length \
                      (argvals[0] < argvals[m-1])"
                .to_string(),
        });
    }

    // --- Map each query point to an effective in-range point (or mark as Fill) ---
    let (effective, fill_mask) =
        spline_map_queries(query_points, t_min, t_max, domain_len, &policy)?;

    // --- Run the core spline logic on the effective (all in-range) query points ---
    let interp = SplineInterpolator::new(argvals, order)?;
    let fill_val = if let ExtrapolationPolicy::Fill(v) = policy {
        Some(v)
    } else {
        None
    };
    Ok(interp.evaluate(data, &effective, &fill_mask, fill_val))
}

/// Map each query point to an effective in-domain value according to the extrapolation policy.
///
/// Returns `(effective, fill_mask)`: `effective[j]` is the remapped in-range query point;
/// `fill_mask[j]` is `true` when the column should be overwritten with the Fill constant.
/// FP-accumulation order verbatim.
fn spline_map_queries(
    query_points: &[f64],
    t_min: f64,
    t_max: f64,
    domain_len: f64,
    policy: &ExtrapolationPolicy,
) -> Result<(Vec<f64>, Vec<bool>), crate::FdarError> {
    let m_q = query_points.len();
    let mut effective = Vec::with_capacity(m_q);
    let mut fill_mask = vec![false; m_q];
    for (j, &q) in query_points.iter().enumerate() {
        let in_range = q >= t_min && q <= t_max;
        if in_range {
            effective.push(q);
        } else {
            match policy {
                ExtrapolationPolicy::Boundary => effective.push(q.clamp(t_min, t_max)),
                ExtrapolationPolicy::Exception => {
                    return Err(crate::FdarError::InvalidParameter {
                        parameter: "query_points",
                        message: format!("query {q} is outside domain [{t_min}, {t_max}]"),
                    });
                }
                ExtrapolationPolicy::Fill(_) => {
                    fill_mask[j] = true;
                    effective.push(t_min); // dummy in-range value — will be discarded
                }
                ExtrapolationPolicy::Periodic => {
                    let wrapped = t_min + ((q - t_min) % domain_len + domain_len) % domain_len;
                    effective.push(wrapped);
                }
            }
        }
    }
    Ok((effective, fill_mask))
}

/// Cubic Hermite interpolation at a single point.
///
/// Uses Fritsch-Carlson monotone slopes for C1 interpolation.
fn cubic_hermite_interp(x: &[f64], y: &[f64], t: f64) -> f64 {
    let n = x.len();
    if n < 2 {
        return if n == 1 { y[0] } else { 0.0 };
    }

    // Clamp to domain
    if t <= x[0] {
        return y[0];
    }
    if t >= x[n - 1] {
        return y[n - 1];
    }

    // Find interval via binary search
    let k = match x.binary_search_by(|v| v.partial_cmp(&t).unwrap_or(std::cmp::Ordering::Equal)) {
        Ok(i) => return y[i],
        Err(i) => {
            if i == 0 {
                0
            } else {
                i - 1
            }
        }
    };

    // Compute slopes (Fritsch-Carlson)
    let slopes: Vec<f64> = x
        .windows(2)
        .zip(y.windows(2))
        .map(|(xw, yw)| (yw[1] - yw[0]) / (xw[1] - xw[0]))
        .collect();

    // Tangents at each point
    let mut tangents = vec![0.0; n];
    tangents[0] = slopes[0];
    tangents[n - 1] = slopes[n - 2];
    for i in 1..n - 1 {
        if slopes[i - 1].is_nan() || slopes[i].is_nan() {
            tangents[i] = f64::NAN;
        } else if slopes[i - 1].signum() != slopes[i].signum() {
            tangents[i] = 0.0;
        } else {
            tangents[i] = (slopes[i - 1] + slopes[i]) / 2.0;
        }
    }

    // Hermite basis
    let h = x[k + 1] - x[k];
    let s = (t - x[k]) / h;
    let s2 = s * s;
    let s3 = s2 * s;

    let h00 = 2.0 * s3 - 3.0 * s2 + 1.0;
    let h10 = s3 - 2.0 * s2 + s;
    let h01 = -2.0 * s3 + 3.0 * s2;
    let h11 = s3 - s2;

    h00 * y[k] + h10 * h * tangents[k] + h01 * y[k + 1] + h11 * h * tangents[k + 1]
}

/// Numerical gradient with uniform spacing using 5-point stencil (O(h⁴)).
///
/// Interior points use the 5-point central difference:
///   `g[i] = (-y[i+2] + 8*y[i+1] - 8*y[i-1] + y[i-2]) / (12*h)`
///
/// Near-boundary points use appropriate forward/backward formulas.
pub fn gradient_uniform(y: &[f64], h: f64) -> Vec<f64> {
    let n = y.len();
    let mut g = vec![0.0; n];
    if n < 2 {
        return g;
    }
    if n == 2 {
        g[0] = (y[1] - y[0]) / h;
        g[1] = (y[1] - y[0]) / h;
        return g;
    }
    if n == 3 {
        g[0] = (-3.0 * y[0] + 4.0 * y[1] - y[2]) / (2.0 * h);
        g[1] = (y[2] - y[0]) / (2.0 * h);
        g[2] = (y[0] - 4.0 * y[1] + 3.0 * y[2]) / (2.0 * h);
        return g;
    }
    if n == 4 {
        g[0] = (-3.0 * y[0] + 4.0 * y[1] - y[2]) / (2.0 * h);
        g[1] = (y[2] - y[0]) / (2.0 * h);
        g[2] = (y[3] - y[1]) / (2.0 * h);
        g[3] = (y[1] - 4.0 * y[2] + 3.0 * y[3]) / (2.0 * h);
        return g;
    }

    // n >= 5: use 5-point stencil for interior, 4-point formulas at boundaries
    // Left boundary: O(h³) forward formula
    g[0] = (-25.0 * y[0] + 48.0 * y[1] - 36.0 * y[2] + 16.0 * y[3] - 3.0 * y[4]) / (12.0 * h);
    g[1] = (-3.0 * y[0] - 10.0 * y[1] + 18.0 * y[2] - 6.0 * y[3] + y[4]) / (12.0 * h);

    // Interior: 5-point central difference O(h⁴)
    for i in 2..n - 2 {
        g[i] = (-y[i + 2] + 8.0 * y[i + 1] - 8.0 * y[i - 1] + y[i - 2]) / (12.0 * h);
    }

    // Right boundary: O(h³) backward formula
    g[n - 2] = (-y[n - 5] + 6.0 * y[n - 4] - 18.0 * y[n - 3] + 10.0 * y[n - 2] + 3.0 * y[n - 1])
        / (12.0 * h);
    g[n - 1] = (3.0 * y[n - 5] - 16.0 * y[n - 4] + 36.0 * y[n - 3] - 48.0 * y[n - 2]
        + 25.0 * y[n - 1])
        / (12.0 * h);
    g
}

/// Numerical gradient for non-uniform grids using 3-point Lagrange derivative.
///
/// At interior points uses the three-point formula:
///   `g[i] = y[i-1]*h_r/(-h_l*(h_l+h_r)) + y[i]*(h_r-h_l)/(h_l*h_r) + y[i+1]*h_l/(h_r*(h_l+h_r))`
/// where `h_l = t[i]-t[i-1]` and `h_r = t[i+1]-t[i]`.
///
/// Boundary points use forward/backward 3-point formulas, or the slope of the last interval if the
/// one next to it has length 0.
///
/// If the lengths differ all values are NaN; a single point has the gradient 0. Where a point of `t` is
/// repeated there is no derivative, and the values there are NaN. That `t` increases is not checked,
/// because this runs in inner loops; [`try_gradient_nonuniform`] checks it and returns an error.
pub fn gradient_nonuniform(y: &[f64], t: &[f64]) -> Vec<f64> {
    let n = y.len();
    if t.len() != n {
        return vec![f64::NAN; n];
    }
    let mut g = vec![0.0; n];
    if n < 2 {
        return g;
    }
    // The products of two steps below 1e-154 are 0, above 1e154 infinite. A power of 2 rounds nothing.
    let span = (t[n - 1] - t[0]).abs();
    if span.is_finite() && span > 0.0 && !(1e-140..=1e140).contains(&span) {
        let factor = 2f64.powi(-span.log2().clamp(-1000.0, 1000.0) as i32);
        let scaled: Vec<f64> = t.iter().map(|t| t * factor).collect();
        let g = gradient_nonuniform(y, &scaled);
        return g.iter().map(|g| g * factor).collect();
    }
    if n == 2 {
        g[0] = slope(y[1] - y[0], t[1] - t[0]);
        g[1] = g[0];
        return g;
    }

    // Left boundary: 3-point forward Lagrange derivative
    let h0 = t[1] - t[0];
    let h1 = t[2] - t[0];
    if h0 != 0.0 && h1 != 0.0 && h1 != h0 {
        g[0] = y[0] * (-h1 - h0) / (h0 * h1) + y[1] * h1 / (h0 * (h1 - h0))
            - y[2] * h0 / (h1 * (h1 - h0));
    } else {
        g[0] = slope(y[1] - y[0], h0);
    }

    // Interior: 3-point Lagrange central formula
    gradient_nonuniform_interior(y, t, n, &mut g);

    // Right boundary: 3-point backward Lagrange derivative
    let h_last = t[n - 1] - t[n - 2];
    let h_prev = t[n - 1] - t[n - 3];
    let h_mid = t[n - 2] - t[n - 3];
    if h_last != 0.0 && h_prev != 0.0 && h_mid != 0.0 {
        g[n - 1] = y[n - 3] * h_last / (h_mid * h_prev) - y[n - 2] * h_prev / (h_mid * h_last)
            + y[n - 1] * (h_prev + h_last) / (h_prev * h_last);
    } else {
        g[n - 1] = slope(y[n - 1] - y[n - 2], h_last);
    }

    g
}

/// `dy / dt`, or NaN for an interval of length 0.
fn slope(dy: f64, dt: f64) -> f64 {
    if dt == 0.0 {
        f64::NAN
    } else {
        dy / dt
    }
}

/// Fallible counterpart of [`gradient_nonuniform`]: same result on valid input.
///
/// # Errors
///
/// [`FdarError::InvalidDimension`] if there are fewer than two values or the lengths differ, and
/// [`FdarError::InvalidParameter`] if a value is not finite or `t` is not strictly increasing.
pub fn try_gradient_nonuniform(y: &[f64], t: &[f64]) -> Result<Vec<f64>, FdarError> {
    check_length(t.len(), y.len(), "t")?;
    if y.len() < 2 {
        return Err(FdarError::InvalidDimension {
            parameter: "y",
            expected: "at least 2 values".to_string(),
            actual: y.len().to_string(),
        });
    }
    check_increasing(t, "t")?;
    check_finite_input(y, "y")?;
    Ok(gradient_nonuniform(y, t))
}

/// Interior 3-point Lagrange central finite-difference loop for non-uniform grids.
///
/// Fills `g[1..n-1]` using:
///   `g[i] = -y[i-1]*h_r/(h_l*h_sum) + y[i]*(h_r-h_l)/(h_l*h_r) + y[i+1]*h_l/(h_r*h_sum)`
/// An interval of length 0 (h_l, h_r or h_sum) gives `g[i] = NaN`.
/// FP-accumulation order verbatim.
fn gradient_nonuniform_interior(y: &[f64], t: &[f64], n: usize, g: &mut [f64]) {
    for i in 1..n - 1 {
        let h_l = t[i] - t[i - 1];
        let h_r = t[i + 1] - t[i];
        let h_sum = h_l + h_r;
        if h_l == 0.0 || h_r == 0.0 || h_sum == 0.0 {
            g[i] = f64::NAN;
            continue;
        }
        g[i] = -y[i - 1] * h_r / (h_l * h_sum)
            + y[i] * (h_r - h_l) / (h_l * h_r)
            + y[i + 1] * h_l / (h_r * h_sum);
    }
}

/// Whether all steps of `t` (at least 2 points) are equal up to rounding errors.
///
/// Besides the absolute limit of 1e-12, which alone would call every grid with smaller steps even, the
/// steps must agree to 1e-6 of their length (GH #149). Rounding `t` itself adds up to a few units of the
/// last place of its largest value.
pub(crate) fn has_even_steps(t: &[f64]) -> bool {
    let h0 = t[1] - t[0];
    let largest = t[0].abs().max(t[t.len() - 1].abs());
    let relative = 1e-6 * h0.abs() + 8.0 * f64::EPSILON * largest;
    let absolute = 1e-12 * h0.abs().max(1.0);
    t.windows(2).all(|w| {
        let difference = ((w[1] - w[0]) - h0).abs();
        difference < absolute && difference <= relative
    })
}

/// Numerical gradient that auto-detects uniform vs non-uniform grids.
///
/// If the steps of `t` are equal up to rounding errors, relative to their length, dispatches to
/// [`gradient_uniform`] for optimal accuracy. Otherwise falls back to
/// [`gradient_nonuniform`].
///
/// If the lengths differ all values are NaN; a single point has the gradient 0. Where a point of `t` is
/// repeated there is no derivative, and the values there are NaN. That `t` increases is not checked,
/// because this runs in inner loops; [`try_gradient`] checks it and returns an error.
pub fn gradient(y: &[f64], t: &[f64]) -> Vec<f64> {
    let n = t.len();
    if y.len() != n {
        return vec![f64::NAN; y.len()];
    }
    if n < 2 {
        return vec![0.0; n];
    }

    let h0 = t[1] - t[0];
    if h0 != 0.0 && has_even_steps(t) {
        gradient_uniform(y, h0)
    } else {
        gradient_nonuniform(y, t)
    }
}

/// Fallible counterpart of [`gradient`]: same result on valid input.
///
/// # Errors
///
/// [`FdarError::InvalidDimension`] if there are fewer than two values or the lengths differ, and
/// [`FdarError::InvalidParameter`] if a value is not finite or `t` is not strictly increasing.
pub fn try_gradient(y: &[f64], t: &[f64]) -> Result<Vec<f64>, FdarError> {
    check_length(t.len(), y.len(), "t")?;
    if y.len() < 2 {
        return Err(FdarError::InvalidDimension {
            parameter: "y",
            expected: "at least 2 values".to_string(),
            actual: y.len().to_string(),
        });
    }
    check_increasing(t, "t")?;
    check_finite_input(y, "y")?;
    Ok(gradient(y, t))
}

/// Extrapolation policy controlling behavior when a query point falls
/// outside the domain of `argvals`.
///
/// Used with [`fdata_interpolate_with_policy`] to give callers explicit control
/// over out-of-range query handling instead of the silent boundary clamp that
/// [`fdata_interpolate`] applies.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum ExtrapolationPolicy {
    /// Clamp the query point to the nearest boundary value.
    ///
    /// A query at `t < t_min` returns the interpolated value at `t_min`;
    /// a query at `t > t_max` returns the interpolated value at `t_max`.
    Boundary,
    /// Return an error for any out-of-range query point.
    ///
    /// Returns `Err(FdarError::InvalidParameter { parameter: "new_argvals", .. })`
    /// when a query point lies outside `[argvals[0], argvals[m-1]]`.
    Exception,
    /// Fill out-of-range cells with a constant value.
    Fill(f64),
    /// Wrap query points modulo the domain length (periodic extension).
    ///
    /// A query at `t_min - delta` returns the same value as `t_max - delta`.
    /// Uses the guarded-modulo recipe `((t - t_min) % L + L) % L` to handle
    /// negative remainders for `t < t_min`.
    Periodic,
}

/// Interpolate functional data to a new grid with explicit extrapolation control.
///
/// Like [`fdata_interpolate`] but applies `policy` for any query point that falls
/// outside the domain `[argvals[0], argvals[m-1]]` instead of silently clamping.
/// In-range queries produce identical values to the [`fdata_interpolate`] path.
///
/// # Arguments
/// * `data`       — Functional data matrix (`n × m`)
/// * `argvals`    — Original evaluation points (length `m`, must be sorted)
/// * `new_argvals`— New evaluation points (length `m_new`)
/// * `method`     — Interpolation method for in-range (and `Boundary`/`Periodic`) points
/// * `policy`     — Extrapolation policy for out-of-range query points
///
/// # Returns
/// Interpolated matrix `(n × m_new)`
///
/// # Errors
/// * `FdarError::InvalidDimension` — `argvals.len() != data.ncols()`
/// * `FdarError::InvalidParameter` — a query point is out of range and `policy ==
///   ExtrapolationPolicy::Exception`
pub fn fdata_interpolate_with_policy(
    data: &crate::matrix::FdMatrix,
    argvals: &[f64],
    new_argvals: &[f64],
    method: InterpolationMethod,
    policy: ExtrapolationPolicy,
) -> Result<crate::matrix::FdMatrix, crate::FdarError> {
    let (n, m) = data.shape();
    if argvals.len() != m {
        return Err(crate::FdarError::InvalidDimension {
            parameter: "argvals",
            expected: format!("{m}"),
            actual: format!("{}", argvals.len()),
        });
    }
    let m_new = new_argvals.len();
    if n == 0 || m < 2 || m_new == 0 {
        return Ok(crate::matrix::FdMatrix::zeros(n.max(1), m_new.max(1)));
    }
    let t_min = argvals[0];
    let t_max = argvals[m - 1];
    let domain_len = t_max - t_min;

    // CR-01: Guard degenerate domain before the loop — Periodic wraps via modulo domain_len
    // and produces NaN when domain_len == 0 (IEEE 754: x % 0.0 = NaN).  Other policies do
    // not divide by domain_len so only Periodic needs this guard.
    if domain_len <= 0.0 && matches!(policy, ExtrapolationPolicy::Periodic) {
        return Err(crate::FdarError::InvalidParameter {
            parameter: "argvals",
            message: "Periodic extrapolation requires a positive domain length \
                      (argvals[0] < argvals[m-1])"
                .to_string(),
        });
    }

    let mut result = crate::matrix::FdMatrix::zeros(n, m_new);
    for i in 0..n {
        let y: Vec<f64> = (0..m).map(|j| data[(i, j)]).collect();
        interp_curve_with_policy(
            &y,
            argvals,
            new_argvals,
            m_new,
            t_min,
            t_max,
            domain_len,
            method,
            &policy,
            i,
            &mut result,
        )?;
    }
    Ok(result)
}

/// Interpolate a single pre-gathered curve `y` over all new query points, applying the
/// extrapolation policy for out-of-range values.  Writes into row `curve_idx` of `result`.
///
/// Returns `Err` only for `ExtrapolationPolicy::Exception` with an OOB query point.
/// FP-accumulation order verbatim.
fn interp_curve_with_policy(
    y: &[f64],
    argvals: &[f64],
    new_argvals: &[f64],
    m_new: usize,
    t_min: f64,
    t_max: f64,
    domain_len: f64,
    method: InterpolationMethod,
    policy: &ExtrapolationPolicy,
    curve_idx: usize,
    result: &mut crate::matrix::FdMatrix,
) -> Result<(), crate::FdarError> {
    for (j, &t) in new_argvals.iter().enumerate() {
        result[(curve_idx, j)] =
            interp_at_point(y, argvals, t, t_min, t_max, domain_len, method, policy)?;
    }
    let _ = m_new; // used by caller for matrix sizing; not needed here
    Ok(())
}

/// Compute the interpolated value at a single query point `t`, applying the extrapolation
/// policy when `t` is outside `[t_min, t_max]`.
///
/// Returns `Err(InvalidParameter)` only for `ExtrapolationPolicy::Exception` with OOB `t`.
/// FP-accumulation order verbatim.
fn interp_at_point(
    y: &[f64],
    argvals: &[f64],
    t: f64,
    t_min: f64,
    t_max: f64,
    domain_len: f64,
    method: InterpolationMethod,
    policy: &ExtrapolationPolicy,
) -> Result<f64, crate::FdarError> {
    let in_range = t >= t_min && t <= t_max;
    if in_range {
        return Ok(match method {
            InterpolationMethod::Linear => linear_interp(argvals, y, t),
            InterpolationMethod::CubicHermite => cubic_hermite_interp(argvals, y, t),
        });
    }
    match policy {
        ExtrapolationPolicy::Boundary => {
            let t_clamped = t.clamp(t_min, t_max);
            Ok(match method {
                InterpolationMethod::Linear => linear_interp(argvals, y, t_clamped),
                InterpolationMethod::CubicHermite => cubic_hermite_interp(argvals, y, t_clamped),
            })
        }
        ExtrapolationPolicy::Exception => Err(crate::FdarError::InvalidParameter {
            parameter: "new_argvals",
            message: format!("query {t} is outside domain [{t_min}, {t_max}]"),
        }),
        ExtrapolationPolicy::Fill(v) => Ok(*v),
        ExtrapolationPolicy::Periodic => {
            let wrapped = t_min + ((t - t_min) % domain_len + domain_len) % domain_len;
            Ok(match method {
                InterpolationMethod::Linear => linear_interp(argvals, y, wrapped),
                InterpolationMethod::CubicHermite => cubic_hermite_interp(argvals, y, wrapped),
            })
        }
    }
}

// ── FEAT-03: NaN imputation ────────────────────────────────────────────────

/// Strategy for in-grid NaN imputation in a regular `FdMatrix`.
///
/// Used with [`impute_missing_values`] to specify how NaN entries are replaced
/// in each curve.
///
/// Leading or trailing NaN values (no neighbor on one side) are filled with
/// the nearest valid value (boundary extension) for the `Linear` strategy.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum ImputationMethod {
    /// Linear interpolation between the nearest non-NaN neighbors.
    ///
    /// For gaps at the boundary (leading or trailing NaN), the nearest valid
    /// value is used as boundary extension.
    Linear,
    /// Replace each NaN with the curve's mean of its non-NaN values.
    Mean,
    /// Replace each NaN with a user-supplied constant value.
    Constant(f64),
}

/// Impute NaN values in a regular functional data matrix.
///
/// Returns a new `FdMatrix` with NaN entries replaced according to `method`.
/// Non-NaN entries are copied through unchanged.
///
/// For `Linear`, gaps at the curve boundary (no neighbor on one side) are
/// filled with the nearest valid value (boundary extension).
///
/// # Arguments
/// * `data`    — Functional data matrix (`n × m`) with possible NaN entries
/// * `argvals` — Evaluation points (length `m`, must be sorted)
/// * `method`  — Imputation strategy
///
/// # Errors
/// * `FdarError::InvalidDimension` if `argvals.len() != data.ncols()`
/// * `FdarError::InvalidParameter` if any curve consists entirely of NaN values
pub fn impute_missing_values(
    data: &crate::matrix::FdMatrix,
    argvals: &[f64],
    method: ImputationMethod,
) -> Result<crate::matrix::FdMatrix, crate::FdarError> {
    let (n, m) = data.shape();
    if argvals.len() != m {
        return Err(crate::FdarError::InvalidDimension {
            parameter: "argvals",
            expected: format!("{m}"),
            actual: format!("{}", argvals.len()),
        });
    }
    // WR-01: A zero-column matrix has no evaluation points and is degenerate.
    // Without this guard the per-curve loop would report "curve 0 contains only NaN values",
    // which is factually incorrect (the curve has no values at all).
    if m == 0 {
        return Err(crate::FdarError::InvalidDimension {
            parameter: "data",
            expected: "m >= 1".to_string(),
            actual: "m=0".to_string(),
        });
    }
    let mut out_data = vec![0.0_f64; n * m]; // column-major output buffer
    for i in 0..n {
        let row: Vec<f64> = data.row(i);
        let valid_count = row.iter().filter(|v| !v.is_nan()).count();
        if valid_count == 0 {
            return Err(crate::FdarError::InvalidParameter {
                parameter: "data",
                message: format!("curve {i} contains only NaN values"),
            });
        }
        let imputed = impute_row(&row, argvals, &method);
        for j in 0..m {
            out_data[i + j * n] = imputed[j]; // column-major write
        }
    }
    crate::matrix::FdMatrix::from_column_major(out_data, n, m)
}

/// Impute a single row (curve) of NaN values using the given strategy.
fn impute_row(row: &[f64], argvals: &[f64], method: &ImputationMethod) -> Vec<f64> {
    let mut result = row.to_vec();
    match method {
        ImputationMethod::Mean => {
            let sum: f64 = row.iter().filter(|v| !v.is_nan()).sum();
            let count = row.iter().filter(|v| !v.is_nan()).count();
            let mean = sum / count as f64;
            for v in &mut result {
                if v.is_nan() {
                    *v = mean;
                }
            }
        }
        ImputationMethod::Constant(c) => {
            for v in &mut result {
                if v.is_nan() {
                    *v = *c;
                }
            }
        }
        ImputationMethod::Linear => {
            let valid_idxs: Vec<usize> = (0..row.len()).filter(|&j| !row[j].is_nan()).collect();
            for j in 0..row.len() {
                if result[j].is_nan() {
                    let left = valid_idxs.iter().rev().find(|&&k| k < j).copied();
                    let right = valid_idxs.iter().find(|&&k| k > j).copied();
                    result[j] = match (left, right) {
                        (Some(l), Some(r)) => {
                            linear_interp(&[argvals[l], argvals[r]], &[row[l], row[r]], argvals[j])
                        }
                        (Some(l), None) => row[l], // boundary fill (trailing NaN)
                        (None, Some(r)) => row[r], // boundary fill (leading NaN)
                        (None, None) => unreachable!(), // all-NaN already rejected
                    };
                }
            }
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_simpsons_weights_uniform() {
        let argvals = vec![0.0, 0.25, 0.5, 0.75, 1.0];
        let weights = simpsons_weights(&argvals);
        let sum: f64 = weights.iter().sum();
        assert!((sum - 1.0).abs() < NUMERICAL_EPS);
    }

    #[test]
    fn test_simpsons_weights_2d() {
        let argvals_s = vec![0.0, 0.5, 1.0];
        let argvals_t = vec![0.0, 0.5, 1.0];
        let weights = simpsons_weights_2d(&argvals_s, &argvals_t);
        let sum: f64 = weights.iter().sum();
        assert!((sum - 1.0).abs() < NUMERICAL_EPS);
    }

    #[test]
    fn test_extract_curves() {
        // Column-major data: 2 observations, 3 points
        // obs 0: [1, 2, 3], obs 1: [4, 5, 6]
        let data = vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0];
        let mat = crate::matrix::FdMatrix::from_column_major(data, 2, 3).unwrap();
        let curves = extract_curves(&mat);
        assert_eq!(curves.len(), 2);
        assert_eq!(curves[0], vec![1.0, 2.0, 3.0]);
        assert_eq!(curves[1], vec![4.0, 5.0, 6.0]);
    }

    #[test]
    fn test_l2_distance_identical() {
        let curve = vec![1.0, 2.0, 3.0];
        let weights = vec![0.25, 0.5, 0.25];
        let dist = l2_distance(&curve, &curve, &weights);
        assert!(dist.abs() < NUMERICAL_EPS);
    }

    #[test]
    fn test_l2_distance_different() {
        let curve1 = vec![0.0, 0.0, 0.0];
        let curve2 = vec![1.0, 1.0, 1.0];
        let weights = vec![0.25, 0.5, 0.25]; // sum = 1
        let dist = l2_distance(&curve1, &curve2, &weights);
        // dist^2 = 0.25*1 + 0.5*1 + 0.25*1 = 1.0, so dist = 1.0
        assert!((dist - 1.0).abs() < NUMERICAL_EPS);
    }

    // ---------------------------------------------------------------------------
    // GEN-01 tracer tests: parity, forward-mode Dual, reverse-mode Var
    // ---------------------------------------------------------------------------

    /// Bit-identical parity: l2_distance<f64> reproduces the inlined f64 loop.
    #[test]
    fn test_l2_distance_parity() {
        let c1 = vec![1.0_f64, 2.0, 3.0];
        let c2 = vec![0.5_f64, 1.5, 2.5];
        let w = vec![0.25_f64, 0.5, 0.25];
        // Inline reference loop (exact pre-change body)
        let mut dist_sq_ref = 0.0_f64;
        for i in 0..c1.len() {
            let diff = c1[i] - c2[i];
            dist_sq_ref += diff * diff * w[i];
        }
        let expected = dist_sq_ref.sqrt();
        let got: f64 = l2_distance(&c1, &c2, &w);
        assert_eq!(
            got, expected,
            "l2_distance<f64> must be bit-identical to reference loop"
        );
    }

    /// Forward-mode gradient check: tangent extracted from l2_distance<Dual> matches
    /// central finite difference within 1e-5 * max(|fd|, 1e-10).
    #[test]
    fn test_l2_distance_dual() {
        use crate::autodiff::Dual;
        let c1_f64 = vec![1.0_f64, 2.0, 3.0];
        let c2_f64 = vec![0.5_f64, 1.5, 2.5];
        let w = vec![0.25_f64, 0.5, 0.25];
        let h = 1e-5_f64;
        // Differentiate with respect to c1[1] (index 1)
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
        let (_, tangent) = l2_distance(&c1_dual, &c2_dual, &w).extract();
        // Central finite difference
        let mut c1_plus = c1_f64.clone();
        let mut c1_minus = c1_f64.clone();
        c1_plus[idx] += h;
        c1_minus[idx] -= h;
        let fd = (l2_distance::<f64>(&c1_plus, &c2_f64, &w)
            - l2_distance::<f64>(&c1_minus, &c2_f64, &w))
            / (2.0 * h);
        let tol = 1e-5 * fd.abs().max(1e-10);
        assert!(
            (tangent - fd).abs() <= tol,
            "Dual tangent {tangent} vs FD {fd}, diff={}, tol={tol}",
            (tangent - fd).abs()
        );
    }

    /// Reverse-mode gradient check: vjp gradient on all c1 coordinates matches
    /// central finite difference within 1e-5 * max(|fd|, 1e-10).
    #[test]
    fn test_l2_distance_var() {
        use crate::autodiff::{vjp, Var};
        let c1_f64 = vec![1.0_f64, 2.0, 3.0];
        let c2_f64 = vec![0.5_f64, 1.5, 2.5];
        let w = vec![0.25_f64, 0.5, 0.25];
        let h = 1e-5_f64;
        // Lift c2 as Var constants (from_f64 gives sentinel/off-tape nodes)
        let c2_var: Vec<f64> = c2_f64.clone();
        let (_, grad) = vjp(
            |x: &[Var]| {
                let c2_lifted: Vec<Var> = c2_var
                    .iter()
                    .map(|&v| <Var as crate::autodiff::Scalar>::from_f64(v))
                    .collect();
                l2_distance(x, &c2_lifted, &w)
            },
            &c1_f64,
        );
        // Central FD for each coordinate
        for idx in 0..c1_f64.len() {
            let mut c1_plus = c1_f64.clone();
            let mut c1_minus = c1_f64.clone();
            c1_plus[idx] += h;
            c1_minus[idx] -= h;
            let fd = (l2_distance::<f64>(&c1_plus, &c2_f64, &w)
                - l2_distance::<f64>(&c1_minus, &c2_f64, &w))
                / (2.0 * h);
            let tol = 1e-5 * fd.abs().max(1e-10);
            assert!(
                (grad[idx] - fd).abs() <= tol,
                "Var grad[{idx}]={}, FD={fd}, diff={}, tol={tol}",
                grad[idx],
                (grad[idx] - fd).abs()
            );
        }
    }

    #[test]
    fn test_n1_weights() {
        // Single point: fallback weight is 1.0 (degenerate case)
        let w = simpsons_weights(&[0.5]);
        assert_eq!(w.len(), 1);
        assert!((w[0] - 1.0).abs() < 1e-12);
    }

    #[test]
    fn test_n2_weights() {
        let w = simpsons_weights(&[0.0, 1.0]);
        assert_eq!(w.len(), 2);
        // Trapezoidal: each weight should be 0.5
        assert!((w[0] - 0.5).abs() < 1e-12);
        assert!((w[1] - 0.5).abs() < 1e-12);
    }

    #[test]
    fn test_mismatched_l2_distance() {
        // Mismatched lengths should not panic but may give garbage
        let a = vec![1.0, 2.0, 3.0];
        let b = vec![1.0, 2.0, 3.0];
        let w = vec![0.5, 0.5, 0.5];
        let d = l2_distance(&a, &b, &w);
        assert!(d.abs() < 1e-12, "Same vectors should have zero distance");
    }

    // ── trapz ──

    /// Bit-identical parity: trapz<f64> reproduces the inlined f64 loop.
    #[test]
    fn test_trapz_parity() {
        let y = vec![1.0_f64, 4.0, 9.0, 16.0];
        let x = vec![0.0_f64, 1.0, 2.0, 3.0];
        // Inline reference loop (exact pre-change body)
        let mut sum_ref = 0.0_f64;
        for k in 1..y.len() {
            sum_ref += 0.5 * (y[k] + y[k - 1]) * (x[k] - x[k - 1]);
        }
        let got: f64 = trapz(&y, &x);
        assert_eq!(
            got, sum_ref,
            "trapz<f64> must be bit-identical to reference loop"
        );
    }

    /// Forward-mode gradient check: tangent from trapz<Dual> matches central FD.
    #[test]
    fn test_trapz_dual() {
        use crate::autodiff::Dual;
        let y_f64 = vec![1.0_f64, 4.0, 9.0, 16.0];
        let x = vec![0.0_f64, 1.0, 2.0, 3.0];
        let h = 1e-5_f64;
        // Differentiate w.r.t. y[2] (index 2)
        let idx = 2;
        let y_dual: Vec<Dual> = y_f64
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
        let (_, tangent) = trapz(&y_dual, &x).extract();
        // Central finite difference
        let mut y_plus = y_f64.clone();
        let mut y_minus = y_f64.clone();
        y_plus[idx] += h;
        y_minus[idx] -= h;
        let fd = (trapz::<f64>(&y_plus, &x) - trapz::<f64>(&y_minus, &x)) / (2.0 * h);
        let tol = 1e-5 * fd.abs().max(1e-10);
        assert!(
            (tangent - fd).abs() <= tol,
            "Dual tangent {tangent} vs FD {fd}, diff={}, tol={tol}",
            (tangent - fd).abs()
        );
    }

    #[test]
    fn test_trapz_sine() {
        // ∫₀^π sin(x) dx = 2
        let m = 1000;
        let x: Vec<f64> = (0..m)
            .map(|i| std::f64::consts::PI * i as f64 / (m - 1) as f64)
            .collect();
        let y: Vec<f64> = x.iter().map(|&xi| xi.sin()).collect();
        let result = trapz(&y, &x);
        assert!(
            (result - 2.0).abs() < 1e-4,
            "∫ sin(x) dx over [0,π] should be ~2, got {result}"
        );
    }

    // ── cumulative_trapz ──

    #[test]
    fn test_cumulative_trapz_matches_final() {
        let m = 100;
        let x: Vec<f64> = (0..m).map(|i| i as f64 / (m - 1) as f64).collect();
        let y: Vec<f64> = x.iter().map(|&xi| 2.0 * xi).collect();
        let cum = cumulative_trapz(&y, &x);
        let total = trapz(&y, &x);
        assert!(
            (cum[m - 1] - total).abs() < 1e-12,
            "Final cumulative value should match trapz"
        );
    }

    // ── linear_interp ──

    #[test]
    fn test_linear_interp_boundary_clamp() {
        let x = vec![0.0, 0.5, 1.0];
        let y = vec![10.0, 20.0, 30.0];
        assert!((linear_interp(&x, &y, -1.0) - 10.0).abs() < 1e-12);
        assert!((linear_interp(&x, &y, 2.0) - 30.0).abs() < 1e-12);
        assert!((linear_interp(&x, &y, 0.25) - 15.0).abs() < 1e-12);
    }

    // ── gradient_uniform ──

    #[test]
    fn test_gradient_uniform_linear() {
        // f(x) = 3x → f'(x) = 3 everywhere
        let m = 50;
        let h = 1.0 / (m - 1) as f64;
        let y: Vec<f64> = (0..m).map(|i| 3.0 * i as f64 * h).collect();
        let g = gradient_uniform(&y, h);
        for i in 0..m {
            assert!(
                (g[i] - 3.0).abs() < 1e-10,
                "gradient of 3x should be 3 at i={i}, got {}",
                g[i]
            );
        }
    }

    // ── fdata_interpolate ──

    #[test]
    fn test_gaussian_kernel() {
        assert!((gaussian_kernel(0.0, 1.0) - 1.0).abs() < 1e-12);
        assert!(gaussian_kernel(3.0, 1.0) < 0.02); // far from center
        assert!((gaussian_kernel(1.0, 0.0)).abs() < 1e-12); // zero bandwidth
    }

    #[test]
    fn test_bandwidth_candidates() {
        let n = 5;
        let mut dists = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..n {
                dists[i * n + j] = (i as f64 - j as f64).abs();
            }
        }
        let cands = bandwidth_candidates_from_dists(&dists, n, 10);
        assert!(!cands.is_empty());
        assert!(cands.iter().all(|&h| h > 0.0));
        // Should be sorted
        for w in cands.windows(2) {
            assert!(w[1] >= w[0]);
        }
    }

    #[test]
    fn test_quantile_sorted() {
        let data = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        assert!((quantile_sorted(&data, 0.0) - 1.0).abs() < 1e-12);
        assert!((quantile_sorted(&data, 1.0) - 5.0).abs() < 1e-12);
        assert!((quantile_sorted(&data, 0.5) - 3.0).abs() < 1e-12);
        assert!((quantile_sorted(&data, 0.25) - 2.0).abs() < 1e-12);
    }

    #[test]
    fn test_r_squared_perfect() {
        let y = vec![1.0, 2.0, 3.0, 4.0];
        let resid = vec![0.0, 0.0, 0.0, 0.0];
        assert!((r_squared(&y, &resid) - 1.0).abs() < 1e-12);
    }

    #[test]
    fn test_r_squared_mean_model() {
        let y = vec![1.0, 2.0, 3.0, 4.0];
        let mean = 2.5;
        let resid: Vec<f64> = y.iter().map(|&yi| yi - mean).collect();
        assert!(r_squared(&y, &resid).abs() < 1e-12); // R²=0 for mean model
    }

    #[test]
    fn test_aic_bic() {
        let a = aic(100, 50.0, 5);
        let b = bic(100, 50.0, 5);
        assert!(a.is_finite());
        assert!(b.is_finite());
        assert!(b > a); // BIC penalizes more for n > ~8
    }

    #[test]
    fn fdata_interpolate_linear_identity() {
        let t: Vec<f64> = (0..20).map(|i| i as f64 / 19.0).collect();
        let vals: Vec<f64> = t.iter().map(|&x| x.sin()).collect();
        let data = crate::matrix::FdMatrix::from_column_major(vals, 1, 20).unwrap();
        let result = fdata_interpolate(&data, &t, &t, InterpolationMethod::Linear);
        for j in 0..20 {
            assert!((result[(0, j)] - data[(0, j)]).abs() < 1e-12);
        }
    }

    #[test]
    fn fdata_interpolate_cubic_hermite_smooth() {
        let t: Vec<f64> = (0..20).map(|i| i as f64 / 19.0).collect();
        let vals: Vec<f64> = t.iter().map(|&x| x.sin()).collect();
        let data = crate::matrix::FdMatrix::from_column_major(vals, 1, 20).unwrap();

        let t_fine: Vec<f64> = (0..100).map(|i| i as f64 / 99.0).collect();
        let result = fdata_interpolate(&data, &t, &t_fine, InterpolationMethod::CubicHermite);

        // Values should approximate sin(t) well
        for (j, &tj) in t_fine.iter().enumerate() {
            assert!(
                (result[(0, j)] - tj.sin()).abs() < 0.02,
                "at t={tj:.2}: got {:.4}, expected {:.4}",
                result[(0, j)],
                tj.sin()
            );
        }
    }

    #[test]
    fn fdata_interpolate_multiple_curves() {
        let t: Vec<f64> = (0..30).map(|i| i as f64 / 29.0).collect();
        let n = 5;
        let m = 30;
        // Build column-major data: n curves, each sin((i+1)*x)
        let mut col_major = vec![0.0; n * m];
        for i in 0..n {
            for j in 0..m {
                col_major[i + j * n] = ((i + 1) as f64 * t[j]).sin();
            }
        }
        let data = crate::matrix::FdMatrix::from_column_major(col_major, n, m).unwrap();

        let t_new: Vec<f64> = (0..50).map(|i| i as f64 / 49.0).collect();
        let result = fdata_interpolate(&data, &t, &t_new, InterpolationMethod::Linear);
        assert_eq!(result.shape(), (n, 50));
        // All values should be finite
        for i in 0..n {
            for j in 0..50 {
                assert!(result[(i, j)].is_finite());
            }
        }
    }

    // ── spline_interpolate ──

    #[test]
    fn spline_interpolate_reproduces_argvals() {
        use crate::test_helpers::uniform_grid;
        let t = uniform_grid(20);
        let vals: Vec<f64> = t.iter().map(|&x| x.powi(3)).collect();
        // column-major: 1 row, 20 columns
        let data = crate::matrix::FdMatrix::from_column_major(vals, 1, 20).unwrap();
        let result = spline_interpolate(&data, &t, &t, 4).unwrap();
        for j in 0..20 {
            assert!(
                (result[(0, j)] - data[(0, j)]).abs() < 1e-10,
                "at j={j}: got {}, expected {}",
                result[(0, j)],
                data[(0, j)]
            );
        }
    }

    #[test]
    fn spline_interpolate_cubic_offgrid() {
        // A cubic polynomial y = 2t^3 - t^2 + 0.5t - 0.1 lies exactly in the
        // order-4 B-spline space; an order-4 interpolant should reproduce it
        // within 1e-10 at off-grid midpoints.
        use crate::test_helpers::uniform_grid;
        let t = uniform_grid(20); // 20 evaluation points in [0, 1]
        let poly = |x: f64| 2.0 * x.powi(3) - x.powi(2) + 0.5 * x - 0.1;
        let vals: Vec<f64> = t.iter().map(|&x| poly(x)).collect();
        let data = crate::matrix::FdMatrix::from_column_major(vals, 1, 20).unwrap();

        // Query at off-grid midpoints between consecutive t values
        let q: Vec<f64> = t.windows(2).map(|w| (w[0] + w[1]) / 2.0).collect();
        let result = spline_interpolate(&data, &t, &q, 4).unwrap();

        for (j, &qj) in q.iter().enumerate() {
            let expected = poly(qj);
            let got = result[(0, j)];
            assert!(
                (got - expected).abs() < 1e-10,
                "off-grid at q={qj:.4}: got {got}, expected {expected}"
            );
        }
    }

    #[test]
    fn spline_interpolate_rejects_out_of_range() {
        use crate::test_helpers::uniform_grid;
        let t = uniform_grid(20);
        let vals: Vec<f64> = t.to_vec();
        let data = crate::matrix::FdMatrix::from_column_major(vals, 1, 20).unwrap();

        // Query point below argvals[0]
        let q_below = vec![-0.1_f64];
        let err = spline_interpolate(&data, &t, &q_below, 4).unwrap_err();
        assert!(
            matches!(
                err,
                crate::FdarError::InvalidParameter {
                    parameter: "query_points",
                    ..
                }
            ),
            "expected InvalidParameter for query below domain, got {err:?}"
        );

        // Query point above argvals[m-1]
        let q_above = vec![1.1_f64];
        let err2 = spline_interpolate(&data, &t, &q_above, 4).unwrap_err();
        assert!(
            matches!(
                err2,
                crate::FdarError::InvalidParameter {
                    parameter: "query_points",
                    ..
                }
            ),
            "expected InvalidParameter for query above domain, got {err2:?}"
        );
    }

    #[test]
    fn spline_interpolate_rejects_bad_order() {
        use crate::test_helpers::uniform_grid;
        let t = uniform_grid(20);
        let vals: Vec<f64> = t.to_vec();
        let data = crate::matrix::FdMatrix::from_column_major(vals, 1, 20).unwrap();
        let q = vec![0.5_f64];

        // order == 0
        let err = spline_interpolate(&data, &t, &q, 0).unwrap_err();
        assert!(
            matches!(
                err,
                crate::FdarError::InvalidParameter {
                    parameter: "order",
                    ..
                }
            ),
            "expected InvalidParameter for order=0, got {err:?}"
        );

        // order >= m (m=20)
        let err2 = spline_interpolate(&data, &t, &q, 20).unwrap_err();
        assert!(
            matches!(
                err2,
                crate::FdarError::InvalidParameter {
                    parameter: "order",
                    ..
                }
            ),
            "expected InvalidParameter for order=20 (>=m=20), got {err2:?}"
        );
    }

    #[test]
    fn spline_interpolate_rejects_dim_mismatch() {
        use crate::test_helpers::uniform_grid;
        let t = uniform_grid(20);
        let vals: Vec<f64> = t.to_vec();
        let data = crate::matrix::FdMatrix::from_column_major(vals, 1, 20).unwrap();

        // argvals.len() != data.ncols()
        let bad_argvals: Vec<f64> = (0..15).map(|i| i as f64 / 14.0).collect();
        let q = vec![0.5_f64];
        let err = spline_interpolate(&data, &bad_argvals, &q, 4).unwrap_err();
        assert!(
            matches!(
                err,
                crate::FdarError::InvalidDimension {
                    parameter: "argvals",
                    ..
                }
            ),
            "expected InvalidDimension for argvals mismatch, got {err:?}"
        );

        // empty query_points
        let err2 = spline_interpolate(&data, &t, &[], 4).unwrap_err();
        assert!(
            matches!(
                err2,
                crate::FdarError::InvalidDimension {
                    parameter: "query_points",
                    ..
                }
            ),
            "expected InvalidDimension for empty query_points, got {err2:?}"
        );
    }

    // ── spline_interpolate: true interpolant (GH #110) ──

    /// Growth-curve ages from GH #110: 1, 1.25, …, 2, 3, 4, …, 18 (21 non-uniform sites).
    fn gh110_ages() -> Vec<f64> {
        (0..5)
            .map(|i| 1.0 + 0.25 * f64::from(i))
            .chain((3..=18).map(f64::from))
            .collect()
    }

    fn identity_interp_max_err(t: &[f64], order: usize) -> f64 {
        let m = t.len();
        let mut eye = vec![0.0; m * m];
        for i in 0..m {
            eye[i + i * m] = 1.0;
        }
        let id = crate::matrix::FdMatrix::from_column_major(eye, m, m).unwrap();
        let at = spline_interpolate(&id, t, t, order).unwrap();
        let mut err = 0.0_f64;
        for i in 0..m {
            for j in 0..m {
                let target = if i == j { 1.0 } else { 0.0 };
                err = err.max((at[(i, j)] - target).abs());
            }
        }
        err
    }

    #[test]
    fn spline_interpolate_gh110_identity_is_interpolated_exactly() {
        // Old code: rank m − 2 least-squares fit, max error 0.32–0.34 (issue repro (b)).
        let uniform: Vec<f64> = (0..21).map(|j| f64::from(j) / 20.0).collect();
        let nonuniform = gh110_ages();
        for order in 1..=5 {
            for (name, t) in [("uniform", &uniform), ("non-uniform", &nonuniform)] {
                let err = identity_interp_max_err(t, order);
                assert!(
                    err < 1e-10,
                    "{name} grid, order {order}: max |f(t_j) - y_j| = {err}"
                );
            }
        }
    }

    #[test]
    fn spline_interpolate_gh110_no_blowup_on_nonuniform_grid() {
        // Old code: order 2 gave values in [-3061, 3725] for data in [98.13, 177.27].
        let age = gh110_ages();
        let y: Vec<f64> = age
            .iter()
            .map(|&a| 180.0 - 100.0 * (-0.2 * a).exp())
            .collect();
        let (lo, hi) = (y[0], y[y.len() - 1]);
        let data = crate::matrix::FdMatrix::from_column_major(y.clone(), 1, age.len()).unwrap();
        let q: Vec<f64> = (0..200)
            .map(|j| 1.0 + 17.0 * f64::from(j) / 199.0)
            .collect();
        for order in 1..=5 {
            let out = spline_interpolate(&data, &age, &q, order).unwrap();
            for j in 0..q.len() {
                let v = out[(0, j)];
                // Smooth monotone data: the interpolant stays inside the data range
                // (up to a 1e-9 rounding margin).
                assert!(
                    v >= lo - 1e-9 && v <= hi + 1e-9,
                    "order {order}: f({}) = {v} outside data range [{lo}, {hi}]",
                    q[j]
                );
            }
            let at_sites = spline_interpolate(&data, &age, &age, order).unwrap();
            for (j, &yj) in y.iter().enumerate() {
                assert!((at_sites[(0, j)] - yj).abs() < 1e-10 * yj.abs());
            }
        }
    }

    #[test]
    fn spline_interpolate_reproduces_polynomials_up_to_degree() {
        // An order-k interpolant reproduces every polynomial of degree ≤ k − 1 exactly,
        // on any strictly increasing grid.
        let t = vec![
            0.0, 0.03, 0.1, 0.12, 0.3, 0.31, 0.5, 0.62, 0.8, 0.85, 0.97, 1.0,
        ];
        let q: Vec<f64> = (0..=50).map(|j| f64::from(j) / 50.0).collect();
        for order in 1..=5 {
            let deg = order - 1;
            let poly = |x: f64| (0..=deg).fold(0.0, |acc, p| acc * x + (1.0 + p as f64) * 0.7);
            let y: Vec<f64> = t.iter().map(|&x| poly(x)).collect();
            let data = crate::matrix::FdMatrix::from_column_major(y, 1, t.len()).unwrap();
            let out = spline_interpolate(&data, &t, &q, order).unwrap();
            for (j, &qj) in q.iter().enumerate() {
                assert!(
                    (out[(0, j)] - poly(qj)).abs() < 1e-10,
                    "order {order}: f({qj}) = {}, expected {}",
                    out[(0, j)],
                    poly(qj)
                );
            }
        }
    }

    #[test]
    fn spline_interpolate_matches_scipy_make_interp_spline() {
        // Reference: SciPy 1.17.1 (NumPy 2.3.5),
        //   age = np.r_[1 + 0.25*np.arange(5), np.arange(3, 19.)]
        //   make_interp_spline(age, y, k=order-1)(q)       (default bc = not-a-knot)
        // with q = [1.1, 1.6, 2.5, 3.7, 7.3, 12.5, 17.9, 18.0]. For order 4 this also equals
        // CubicSpline(age, y)(q) to ≤ 3e-14.
        let age = gh110_ages();
        let q = [1.1, 1.6, 2.5, 3.7, 7.3, 12.5, 17.9, 18.0];
        let growth: Vec<f64> = age
            .iter()
            .map(|&a| 180.0 - 100.0 * (-0.2 * a).exp())
            .collect();
        let wiggly: Vec<f64> = age
            .iter()
            .map(|&a| (1.3 * a).sin() + 0.05 * a * a)
            .collect();
        #[rustfmt::skip]
        let growth_ref: [[f64; 8]; 5] = [
            [98.12692469220181, 105.91817793182821, 112.96799539643607, 125.11883639059735, 155.34030360583935, 170.92820467105875, 176.6626730039674, 177.26762775527075],
            [99.72412349246488, 107.36338317034838, 119.04341589351671, 132.0826234289737, 156.68131698424787, 171.75042342481268, 177.2071322801404, 177.26762775527075],
            [99.74766207140975, 107.3851589521914, 119.34529478163614, 132.28612949804386, 156.77802124542956, 171.79160224318355, 177.2129702315264, 177.26762775527075],
            [99.74810825489422, 107.3851005393267, 119.34727536027023, 132.2887431754532, 156.77643440598732, 171.79153420887258, 177.21235214476388, 177.26762775527075],
            [99.74811974653485, 107.38509622963872, 119.34693937348442, 132.2886091443495, 156.7763707329453, 171.79149986007477, 177.21244225770343, 177.26762775527075],
        ];
        #[rustfmt::skip]
        let wiggly_ref: [[f64; 8]; 5] = [
            [1.013558185417193, 1.0414597150038691, 0.7155013718214642, -0.2377661591839741, 2.7690983623493524, 7.307753652299443, 14.34136340457592, 15.21308444187935],
            [1.0387974474662485, 0.9909767717732023, 0.23886760631874507, -0.12974810675929938, 2.650020912918851, 7.414314819782537, 15.125912338149005, 15.21308444187935],
            [1.0506997133933, 1.001248125429329, 0.1950415547289537, -0.29241815894019474, 2.62247769009583, 7.309737910340308, 15.102264688840153, 15.21308444187935],
            [1.0509069318268578, 1.0011099819885632, 0.20168286632515428, -0.30212805614409355, 2.6033200976599336, 7.3023249985152985, 15.058800138041333, 15.21308444187935],
            [1.0506148500613846, 1.0011325234046116, 0.20291780157868045, -0.3088651893592708, 2.60072158232342, 7.298003085460773, 15.030398536122988, 15.21308444187935],
        ];
        // Both curves in one matrix (row 0 = growth, row 1 = wiggly), column-major.
        let m = age.len();
        let mut vals = vec![0.0; 2 * m];
        for j in 0..m {
            vals[2 * j] = growth[j];
            vals[2 * j + 1] = wiggly[j];
        }
        let data = crate::matrix::FdMatrix::from_column_major(vals, 2, m).unwrap();
        for order in 1..=5 {
            let out = spline_interpolate(&data, &age, &q, order).unwrap();
            for j in 0..q.len() {
                for (row, reference) in [(0, &growth_ref), (1, &wiggly_ref)] {
                    let r = reference[order - 1][j];
                    let got = out[(row, j)];
                    assert!(
                        (got - r).abs() <= 1e-10 * r.abs().max(1.0),
                        "order {order}, row {row}, q={}: got {got}, scipy {r}",
                        q[j]
                    );
                }
            }
        }
    }

    #[test]
    fn spline_interpolate_rejects_non_increasing_argvals() {
        let data =
            crate::matrix::FdMatrix::from_column_major(vec![1.0, 2.0, 3.0, 4.0], 1, 4).unwrap();
        for bad in [
            vec![0.0, 0.5, 0.5, 1.0],
            vec![0.0, 0.6, 0.5, 1.0],
            vec![0.0, f64::NAN, 0.5, 1.0],
        ] {
            let err = spline_interpolate(&data, &bad, &[0.2], 2).unwrap_err();
            assert!(
                matches!(
                    err,
                    crate::FdarError::InvalidParameter {
                        parameter: "argvals",
                        ..
                    }
                ),
                "expected InvalidParameter(argvals) for {bad:?}, got {err:?}"
            );
        }
    }

    #[test]
    fn spline_with_policy_nonuniform_matches_plain_and_interpolates() {
        let age = gh110_ages();
        let y: Vec<f64> = age.iter().map(|&a| (0.7 * a).cos() * a).collect();
        let data = crate::matrix::FdMatrix::from_column_major(y.clone(), 1, age.len()).unwrap();
        let plain = spline_interpolate(&data, &age, &age, 4).unwrap();
        let pol =
            spline_interpolate_with_policy(&data, &age, &age, 4, ExtrapolationPolicy::Exception)
                .unwrap();
        for j in 0..age.len() {
            assert_eq!(plain[(0, j)].to_bits(), pol[(0, j)].to_bits());
            assert!((pol[(0, j)] - y[j]).abs() < 1e-10 * y[j].abs().max(1.0));
        }
    }

    // ── spline_interpolate_with_policy tests ──────────────────────────────

    #[test]
    fn test_spline_with_policy_in_range_matches_spline() {
        // In-range queries must match spline_interpolate exactly regardless of policy.
        use crate::test_helpers::uniform_grid;
        let t = uniform_grid(20);
        let poly = |x: f64| 2.0 * x.powi(3) - x.powi(2) + 0.5 * x - 0.1;
        let vals: Vec<f64> = t.iter().map(|&x| poly(x)).collect();
        let data = crate::matrix::FdMatrix::from_column_major(vals, 1, 20).unwrap();
        // Off-grid midpoints (all in-range)
        let q: Vec<f64> = t.windows(2).map(|w| (w[0] + w[1]) / 2.0).collect();
        let expected = spline_interpolate(&data, &t, &q, 4).unwrap();
        let actual =
            spline_interpolate_with_policy(&data, &t, &q, 4, ExtrapolationPolicy::Boundary)
                .unwrap();
        for j in 0..q.len() {
            assert!(
                (actual[(0, j)] - expected[(0, j)]).abs() < 1e-10,
                "in-range mismatch at j={j}: policy={} vs plain={}",
                actual[(0, j)],
                expected[(0, j)]
            );
        }
    }

    #[test]
    fn test_spline_with_policy_boundary() {
        // OOB queries clamped to nearest boundary value.
        use crate::test_helpers::uniform_grid;
        let t = uniform_grid(20); // [0, 1]
        let vals: Vec<f64> = t.iter().map(|&x| x.powi(2)).collect(); // y = x^2
        let data = crate::matrix::FdMatrix::from_column_major(vals, 1, 20).unwrap();
        // Query below (should clamp to t_min=0 → y=0) and above (clamp to t_max=1 → y≈1).
        let q = vec![-0.5_f64, 0.5, 1.5];
        let result =
            spline_interpolate_with_policy(&data, &t, &q, 4, ExtrapolationPolicy::Boundary)
                .unwrap();
        // Clamped to 0 → y = 0^2 = 0 (within spline tolerance)
        assert!(
            result[(0, 0)].abs() < 1e-9,
            "below boundary should clamp, got {}",
            result[(0, 0)]
        );
        // Clamped to 1 → y = 1^2 = 1 (within spline tolerance)
        assert!(
            (result[(0, 2)] - 1.0).abs() < 1e-9,
            "above boundary should clamp, got {}",
            result[(0, 2)]
        );
        // In-range 0.5 → y ≈ 0.25
        assert!(
            (result[(0, 1)] - 0.25).abs() < 1e-9,
            "in-range should be ~0.25, got {}",
            result[(0, 1)]
        );
    }

    #[test]
    fn test_spline_with_policy_exception() {
        // Exception policy errors on OOB, matches spline_interpolate behavior.
        use crate::test_helpers::uniform_grid;
        let t = uniform_grid(20);
        let vals: Vec<f64> = t.to_vec();
        let data = crate::matrix::FdMatrix::from_column_major(vals, 1, 20).unwrap();
        let q_oob = vec![1.5_f64];
        let err =
            spline_interpolate_with_policy(&data, &t, &q_oob, 4, ExtrapolationPolicy::Exception)
                .unwrap_err();
        assert!(
            matches!(
                err,
                crate::FdarError::InvalidParameter {
                    parameter: "query_points",
                    ..
                }
            ),
            "Exception policy should error on OOB, got {err:?}"
        );
        // In-range queries with Exception policy should succeed.
        let q_ok = vec![0.0_f64, 0.5, 1.0];
        let ok =
            spline_interpolate_with_policy(&data, &t, &q_ok, 4, ExtrapolationPolicy::Exception);
        assert!(
            ok.is_ok(),
            "Exception policy should succeed for in-range queries"
        );
    }

    #[test]
    fn test_spline_with_policy_fill() {
        // Fill policy: OOB cells get constant fill value; in-range cells use spline.
        use crate::test_helpers::uniform_grid;
        let t = uniform_grid(20); // [0, 1]
        let vals: Vec<f64> = t.iter().map(|&x| x.powi(2)).collect();
        let data = crate::matrix::FdMatrix::from_column_major(vals, 1, 20).unwrap();
        let fill_val = 42.0_f64;
        let q = vec![-0.5_f64, 0.5, 2.0];
        let result =
            spline_interpolate_with_policy(&data, &t, &q, 4, ExtrapolationPolicy::Fill(fill_val))
                .unwrap();
        assert!(
            (result[(0, 0)] - fill_val).abs() < 1e-10,
            "OOB below should be fill value, got {}",
            result[(0, 0)]
        );
        assert!(
            (result[(0, 2)] - fill_val).abs() < 1e-10,
            "OOB above should be fill value, got {}",
            result[(0, 2)]
        );
        // In-range: y ≈ 0.25
        assert!(
            (result[(0, 1)] - 0.25).abs() < 1e-9,
            "in-range should be ~0.25, got {}",
            result[(0, 1)]
        );
    }

    #[test]
    fn test_spline_with_policy_periodic() {
        // Periodic policy: OOB queries wrap modulo domain length.
        // Use y = x (linear) on [0, 1]; a query at 1.3 should wrap to 0.3.
        use crate::test_helpers::uniform_grid;
        let t = uniform_grid(20); // [0, 1]
        let vals: Vec<f64> = t.to_vec(); // y = x
        let data = crate::matrix::FdMatrix::from_column_major(vals, 1, 20).unwrap();
        let q = vec![1.3_f64];
        let result =
            spline_interpolate_with_policy(&data, &t, &q, 4, ExtrapolationPolicy::Periodic)
                .unwrap();
        // Expected: wrap 1.3 → 0.3, spline of y=x at 0.3 ≈ 0.3
        assert!(
            (result[(0, 0)] - 0.3).abs() < 1e-9,
            "Periodic wrap of 1.3 should give ~0.3, got {}",
            result[(0, 0)]
        );
        // t = -0.2 → wrap to 0.8
        let q2 = vec![-0.2_f64];
        let result2 =
            spline_interpolate_with_policy(&data, &t, &q2, 4, ExtrapolationPolicy::Periodic)
                .unwrap();
        assert!(
            (result2[(0, 0)] - 0.8).abs() < 1e-9,
            "Periodic wrap of -0.2 should give ~0.8, got {}",
            result2[(0, 0)]
        );
    }

    #[test]
    fn test_spline_with_policy_periodic_zero_length_domain_errors() {
        // Periodic + zero-length domain must error (same guard as fdata_interpolate_with_policy).
        let argvals = vec![3.0_f64, 3.0, 3.0];
        let vals = vec![1.0_f64, 1.0, 1.0];
        let data = crate::matrix::FdMatrix::from_column_major(vals, 1, 3).unwrap();
        let q = vec![4.0_f64]; // OOB
        let err =
            spline_interpolate_with_policy(&data, &argvals, &q, 1, ExtrapolationPolicy::Periodic)
                .unwrap_err();
        assert!(
            matches!(
                err,
                crate::FdarError::InvalidParameter {
                    parameter: "argvals",
                    ..
                }
            ),
            "Periodic + zero-length domain should error, got {err:?}"
        );
    }

    // ── ExtrapolationPolicy tests ──────────────────────────────────────────

    /// Build a 1-curve FdMatrix: y = x on [0, 1] with `n_pts` points.
    fn make_linear_curve(n_pts: usize) -> (crate::matrix::FdMatrix, Vec<f64>) {
        use crate::test_helpers::uniform_grid;
        let t = uniform_grid(n_pts);
        let vals: Vec<f64> = t.to_vec();
        let mat = crate::matrix::FdMatrix::from_column_major(vals, 1, n_pts).unwrap();
        (mat, t)
    }

    #[test]
    fn test_extrapolation_boundary() {
        let (data, t) = make_linear_curve(11); // y=x on [0,1]
                                               // Query at t=-0.2 (below) and t=1.3 (above)
        let q = vec![-0.2_f64, 0.5, 1.3];
        let result = fdata_interpolate_with_policy(
            &data,
            &t,
            &q,
            InterpolationMethod::Linear,
            ExtrapolationPolicy::Boundary,
        )
        .unwrap();
        // Clamped to t_min=0.0 → y=0.0
        assert!(
            (result[(0, 0)] - 0.0).abs() < 1e-10,
            "below boundary should clamp to 0"
        );
        // In-range: y=0.5
        assert!(
            (result[(0, 1)] - 0.5).abs() < 1e-10,
            "in-range should interpolate correctly"
        );
        // Clamped to t_max=1.0 → y=1.0
        assert!(
            (result[(0, 2)] - 1.0).abs() < 1e-10,
            "above boundary should clamp to 1"
        );
    }

    #[test]
    fn test_extrapolation_exception() {
        let (data, t) = make_linear_curve(11);
        let q_bad = vec![1.5_f64]; // out of range
        let err = fdata_interpolate_with_policy(
            &data,
            &t,
            &q_bad,
            InterpolationMethod::Linear,
            ExtrapolationPolicy::Exception,
        )
        .unwrap_err();
        assert!(
            matches!(
                err,
                crate::FdarError::InvalidParameter {
                    parameter: "new_argvals",
                    ..
                }
            ),
            "expected InvalidParameter for OOB query, got {err:?}"
        );

        // In-range should still work with Exception policy
        let q_ok = vec![0.0_f64, 0.5, 1.0];
        let result = fdata_interpolate_with_policy(
            &data,
            &t,
            &q_ok,
            InterpolationMethod::Linear,
            ExtrapolationPolicy::Exception,
        )
        .unwrap();
        assert!((result[(0, 1)] - 0.5).abs() < 1e-10);
    }

    #[test]
    fn test_extrapolation_fill() {
        let (data, t) = make_linear_curve(11);
        let fill_val = 99.0_f64;
        let q = vec![-0.5_f64, 0.5, 2.0];
        let result = fdata_interpolate_with_policy(
            &data,
            &t,
            &q,
            InterpolationMethod::Linear,
            ExtrapolationPolicy::Fill(fill_val),
        )
        .unwrap();
        assert!(
            (result[(0, 0)] - fill_val).abs() < 1e-10,
            "below range should be fill value"
        );
        assert!(
            (result[(0, 1)] - 0.5).abs() < 1e-10,
            "in-range should interpolate"
        );
        assert!(
            (result[(0, 2)] - fill_val).abs() < 1e-10,
            "above range should be fill value"
        );
    }

    #[test]
    fn test_extrapolation_periodic() {
        let (data, t) = make_linear_curve(11); // y=x on [0,1], domain_len=1
                                               // t = -0.1 should wrap to 0.9 (y=0.9)
        let q = vec![-0.1_f64, 0.5, 1.1];
        let result = fdata_interpolate_with_policy(
            &data,
            &t,
            &q,
            InterpolationMethod::Linear,
            ExtrapolationPolicy::Periodic,
        )
        .unwrap();
        // wrapped: ((−0.1 − 0) % 1 + 1) % 1 = (−0.1 + 1) % 1 = 0.9 % 1 = 0.9
        assert!(
            (result[(0, 0)] - 0.9).abs() < 1e-9,
            "t=-0.1 should wrap to 0.9, got {}",
            result[(0, 0)]
        );
        assert!(
            (result[(0, 1)] - 0.5).abs() < 1e-10,
            "in-range point unchanged"
        );
        // t=1.1 → ((1.1 − 0) % 1 + 1) % 1 = (0.1 + 1) % 1 = 0.1
        assert!(
            (result[(0, 2)] - 0.1).abs() < 1e-9,
            "t=1.1 should wrap to 0.1, got {}",
            result[(0, 2)]
        );
    }

    #[test]
    fn test_extrapolation_in_range_equivalence() {
        // In-range queries must match fdata_interpolate exactly
        let (data, t) = make_linear_curve(21);
        let q: Vec<f64> = (0..=10).map(|i| i as f64 / 10.0).collect();
        let expected = fdata_interpolate(&data, &t, &q, InterpolationMethod::Linear);
        let actual = fdata_interpolate_with_policy(
            &data,
            &t,
            &q,
            InterpolationMethod::Linear,
            ExtrapolationPolicy::Boundary,
        )
        .unwrap();
        let (_, m_new) = actual.shape();
        for j in 0..m_new {
            assert!(
                (actual[(0, j)] - expected[(0, j)]).abs() < 1e-12,
                "in-range mismatch at j={j}: policy={} vs plain={}",
                actual[(0, j)],
                expected[(0, j)]
            );
        }
    }

    #[test]
    fn test_extrapolation_policy_dim_guard() {
        let (data, _t) = make_linear_curve(11);
        let bad_argvals: Vec<f64> = (0..5).map(|i| i as f64 / 4.0).collect(); // len=5, ncols=11
        let q = vec![0.5_f64];
        let err = fdata_interpolate_with_policy(
            &data,
            &bad_argvals,
            &q,
            InterpolationMethod::Linear,
            ExtrapolationPolicy::Boundary,
        )
        .unwrap_err();
        assert!(
            matches!(
                err,
                crate::FdarError::InvalidDimension {
                    parameter: "argvals",
                    ..
                }
            ),
            "expected InvalidDimension for argvals mismatch, got {err:?}"
        );
    }

    // ── ImputationMethod / impute_missing_values tests ────────────────────

    /// Build a 1-curve FdMatrix from given values and a uniform grid.
    fn make_curve_with_vals(vals: Vec<f64>) -> (crate::matrix::FdMatrix, Vec<f64>) {
        let m = vals.len();
        let argvals: Vec<f64> = (0..m).map(|i| i as f64 / (m - 1) as f64).collect();
        let mat = crate::matrix::FdMatrix::from_column_major(vals, 1, m).unwrap();
        (mat, argvals)
    }

    #[test]
    fn test_impute_linear() {
        // Curve: [0.0, NaN, 1.0] on argvals [0.0, 0.5, 1.0]
        // Linear between (0,0.0) and (1.0,1.0): at t=0.5 → 0.5
        let (data, argvals) = make_curve_with_vals(vec![0.0_f64, f64::NAN, 1.0]);
        let result = impute_missing_values(&data, &argvals, ImputationMethod::Linear).unwrap();
        // Hand-computed: linear_interp([0.0,1.0],[0.0,1.0],0.5) = 0.5
        assert!(
            (result[(0, 1)] - 0.5).abs() < 1e-10,
            "linear imputation should give 0.5, got {}",
            result[(0, 1)]
        );
        // Non-NaN entries unchanged
        assert!((result[(0, 0)] - 0.0).abs() < 1e-10);
        assert!((result[(0, 2)] - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_impute_mean() {
        // Curve: [1.0, NaN, 3.0] → mean of non-NaN = 2.0
        let (data, argvals) = make_curve_with_vals(vec![1.0_f64, f64::NAN, 3.0]);
        let result = impute_missing_values(&data, &argvals, ImputationMethod::Mean).unwrap();
        assert!(
            (result[(0, 1)] - 2.0).abs() < 1e-10,
            "mean imputation should give 2.0, got {}",
            result[(0, 1)]
        );
    }

    #[test]
    fn test_impute_constant() {
        // Curve: [1.0, NaN, 3.0] → constant 99.0
        let (data, argvals) = make_curve_with_vals(vec![1.0_f64, f64::NAN, 3.0]);
        let result =
            impute_missing_values(&data, &argvals, ImputationMethod::Constant(99.0)).unwrap();
        assert!(
            (result[(0, 1)] - 99.0).abs() < 1e-10,
            "constant imputation should give 99.0, got {}",
            result[(0, 1)]
        );
        // Non-NaN entries unchanged
        assert!((result[(0, 0)] - 1.0).abs() < 1e-10);
        assert!((result[(0, 2)] - 3.0).abs() < 1e-10);
    }

    #[test]
    fn test_impute_all_nan() {
        // An all-NaN curve should return Err(InvalidParameter)
        let (data, argvals) = make_curve_with_vals(vec![f64::NAN, f64::NAN, f64::NAN]);
        let err = impute_missing_values(&data, &argvals, ImputationMethod::Linear).unwrap_err();
        assert!(
            matches!(
                err,
                crate::FdarError::InvalidParameter {
                    parameter: "data",
                    ..
                }
            ),
            "expected InvalidParameter for all-NaN curve, got {err:?}"
        );
    }

    #[test]
    fn test_impute_boundary_nan() {
        // Curve: [NaN, 0.5, 1.0] → leading NaN → boundary fill with 0.5
        let (data, argvals) = make_curve_with_vals(vec![f64::NAN, 0.5_f64, 1.0]);
        let result = impute_missing_values(&data, &argvals, ImputationMethod::Linear).unwrap();
        assert!(
            (result[(0, 0)] - 0.5).abs() < 1e-10,
            "leading NaN should be filled with nearest valid (0.5), got {}",
            result[(0, 0)]
        );

        // Curve: [0.0, 0.5, NaN] → trailing NaN → boundary fill with 0.5
        let (data2, argvals2) = make_curve_with_vals(vec![0.0_f64, 0.5, f64::NAN]);
        let result2 = impute_missing_values(&data2, &argvals2, ImputationMethod::Linear).unwrap();
        assert!(
            (result2[(0, 2)] - 0.5).abs() < 1e-10,
            "trailing NaN should be filled with nearest valid (0.5), got {}",
            result2[(0, 2)]
        );
    }

    // ── CR-01: Periodic + zero-length domain must error (not produce NaN) ────

    #[test]
    fn test_extrapolation_periodic_zero_length_domain_errors() {
        // Domain [5.0, 5.0] has length 0 — Periodic would compute x % 0.0 = NaN without the guard.
        let degenerate_argvals = vec![5.0_f64, 5.0, 5.0];
        let vals = vec![1.0_f64, 1.0, 1.0];
        let data = crate::matrix::FdMatrix::from_column_major(vals, 1, 3).unwrap();
        // Any OOB query with Periodic on a zero-length domain must return Err.
        let q = vec![6.0_f64]; // outside [5.0, 5.0]
        let err = fdata_interpolate_with_policy(
            &data,
            &degenerate_argvals,
            &q,
            InterpolationMethod::Linear,
            ExtrapolationPolicy::Periodic,
        )
        .unwrap_err();
        assert!(
            matches!(
                err,
                crate::FdarError::InvalidParameter {
                    parameter: "argvals",
                    ..
                }
            ),
            "expected InvalidParameter for zero-length domain + Periodic, got {err:?}"
        );
    }

    // ── WR-01: m=0 guard in impute_missing_values ─────────────────────────

    #[test]
    fn test_impute_zero_columns_errors() {
        // A matrix with m=0 columns is degenerate; should return InvalidDimension, not "all-NaN".
        let data = crate::matrix::FdMatrix::zeros(2, 0);
        let argvals: Vec<f64> = vec![];
        let err = impute_missing_values(&data, &argvals, ImputationMethod::Linear).unwrap_err();
        assert!(
            matches!(
                err,
                crate::FdarError::InvalidDimension {
                    parameter: "data",
                    ..
                }
            ),
            "expected InvalidDimension for m=0 matrix, got {err:?}"
        );
    }

    #[test]
    fn test_impute_dim_mismatch() {
        // argvals length != ncols
        let (data, _argvals) = make_curve_with_vals(vec![1.0, 2.0, 3.0]);
        let bad_argvals = vec![0.0_f64, 1.0]; // len=2, ncols=3
        let err = impute_missing_values(&data, &bad_argvals, ImputationMethod::Linear).unwrap_err();
        assert!(
            matches!(
                err,
                crate::FdarError::InvalidDimension {
                    parameter: "argvals",
                    ..
                }
            ),
            "expected InvalidDimension for argvals mismatch, got {err:?}"
        );
    }

    #[test]
    fn distribution_function_never_decreases_and_keeps_its_total() {
        // A peak narrower than the step of 1 / 40, at several positions (GH #146).
        let x: Vec<f64> = (0..41).map(|j| f64::from(j) / 40.0).collect();
        let mut dips = 0;
        for shift in 0..20 {
            let center = 0.4 + f64::from(shift) / 400.0;
            let f: Vec<f64> = x
                .iter()
                .map(|x| (-0.5 * ((x - center) / 0.015).powi(2)).exp())
                .collect();
            let total = trapz(&f, &x);
            let f: Vec<f64> = f.iter().map(|v| v / total).collect();
            let raw = cumulative_integral_positive(&f, &x);
            let cdf = distribution_function(&f, &x, f64::INFINITY);
            assert!(cdf.windows(2).all(|w| w[1] >= w[0]));
            assert_eq!((cdf[0], cdf[40]), (0.0, raw[40]));
            if raw.windows(2).all(|w| w[1] >= w[0]) {
                assert_eq!(cdf, raw);
            } else {
                dips += 1;
            }
            assert_eq!(distribution_function(&f, &x, 0.0)[40], 1.0);
        }
        assert!(dips > 5, "{dips}");
    }
}
