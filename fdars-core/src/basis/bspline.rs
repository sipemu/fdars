//! B-spline basis functions.

use crate::autodiff::Scalar;
use crate::error::FdarError;
use crate::linalg::check_finite_input;
use crate::new_data::{check_finite_curve, is_finite_scalar, nan_scalar};

/// Require a knot vector that defines at least one B-spline of the given order.
fn check_knots(knots: &[f64], order: usize) -> Result<(), FdarError> {
    if order == 0 {
        return Err(bad_count("order", 1, order));
    }
    if knots.len() < order + 2 {
        return Err(FdarError::InvalidDimension {
            parameter: "knots",
            expected: format!("at least {} knots for order {order}", order + 2),
            actual: knots.len().to_string(),
        });
    }
    check_finite_input(knots, "knots")?;
    if knots.windows(2).any(|w| w[1] < w[0]) {
        return Err(FdarError::InvalidParameter {
            parameter: "knots",
            message: "must not decrease".to_string(),
        });
    }
    Ok(())
}

fn bad_count(parameter: &'static str, min: usize, value: usize) -> FdarError {
    FdarError::InvalidParameter {
        parameter,
        message: format!("must be at least {min}, got {value}"),
    }
}

/// Require points for a basis: at least one, all finite.
pub(super) fn check_basis_points<T: Scalar>(t: &[T]) -> Result<(), FdarError> {
    if t.is_empty() {
        return Err(FdarError::InvalidDimension {
            parameter: "t",
            expected: "at least 1 point".to_string(),
            actual: "0".to_string(),
        });
    }
    check_finite_curve(t, "t")
}

/// Construct B-spline knot vector with extended boundary knots.
pub fn construct_bspline_knots(t_min: f64, t_max: f64, nknots: usize, order: usize) -> Vec<f64> {
    let dt = (t_max - t_min) / (nknots - 1) as f64;
    let mut knots = Vec::with_capacity(nknots + 2 * order);
    for i in 0..order {
        knots.push(t_min - (order - i) as f64 * dt);
    }
    for i in 0..nknots {
        knots.push(t_min + i as f64 * dt);
    }
    for i in 1..=order {
        knots.push(t_max + i as f64 * dt);
    }
    knots
}

/// Evaluate order-zero B-spline basis at a single point.
pub(super) fn evaluate_order_zero<T: Scalar>(
    t_val: T,
    knots: &[f64],
    t_max_knot_idx: usize,
) -> Vec<T> {
    let mut b0 = vec![T::zero(); knots.len() - 1];
    for j in 0..(knots.len() - 1) {
        let in_interval = if j == t_max_knot_idx - 1 {
            t_val >= T::from_f64(knots[j]) && t_val <= T::from_f64(knots[j + 1])
        } else {
            t_val >= T::from_f64(knots[j]) && t_val < T::from_f64(knots[j + 1])
        };
        if in_interval {
            b0[j] = T::one();
            break;
        }
    }
    b0
}

/// Compute one order of B-spline recurrence from the previous order.
pub(super) fn bspline_recurrence_step<T: Scalar>(
    b: &[T],
    knots: &[f64],
    t_val: T,
    k: usize,
) -> Vec<T> {
    // Repeated knots, whatever the units of the grid.
    let limit = 1e-10 * (knots[knots.len() - 1] - knots[0]).min(1.0);
    (0..(knots.len() - k))
        .map(|j| {
            let d1 = knots[j + k - 1] - knots[j]; // f64 — stays f64
            let d2 = knots[j + k] - knots[j + 1]; // f64 — stays f64
            let left = if d1.abs() > limit {
                // division THEN multiply — preserves operation order for bit-identical f64 parity
                (t_val - T::from_f64(knots[j])) / T::from_f64(d1) * b[j]
            } else {
                T::zero()
            };
            let right = if d2.abs() > limit {
                (T::from_f64(knots[j + k]) - t_val) / T::from_f64(d2) * b[j + 1]
            } else {
                T::zero()
            };
            left + right
        })
        .collect()
}

/// Evaluate B-spline basis matrix using a pre-computed knot vector.
///
/// Unlike [`bspline_basis`], this function uses the provided knot vector
/// directly, allowing evaluation on a different grid than the one used
/// to construct the knots.
///
/// The row of a NaN or infinite point is NaN. A knot vector that is too short, not finite or
/// decreasing, or `order == 0`, gives NaN everywhere (nothing if there are fewer knots than
/// `order`). [`try_bspline_basis_from_knots`] returns an error instead.
pub fn bspline_basis_from_knots<T: Scalar>(t: &[T], knots: &[f64], order: usize) -> Vec<T> {
    if check_knots(knots, order).is_err() {
        let nbasis = knots.len().saturating_sub(order);
        return vec![T::from_f64(f64::NAN); t.len() * nbasis];
    }
    compute_bspline_basis_from_knots(t, knots, order)
}

/// Fallible counterpart of [`bspline_basis_from_knots`]: same result on valid input.
///
/// # Errors
///
/// [`FdarError::InvalidDimension`] if `t` is empty or there are fewer than `order + 2` knots, and
/// [`FdarError::InvalidParameter`] if `t` or `knots` is not finite, `knots` decreases or `order` is
/// zero.
pub fn try_bspline_basis_from_knots<T: Scalar>(
    t: &[T],
    knots: &[f64],
    order: usize,
) -> Result<Vec<T>, FdarError> {
    check_basis_points(t)?;
    check_knots(knots, order)?;
    Ok(compute_bspline_basis_from_knots(t, knots, order))
}

fn compute_bspline_basis_from_knots<T: Scalar>(t: &[T], knots: &[f64], order: usize) -> Vec<T> {
    let n = t.len();
    let nbasis = knots.len() - order;
    // Find the index of the last interior knot for boundary handling
    let t_max_knot_idx = knots.len() - order - 1;

    let mut basis = vec![T::zero(); n * nbasis];

    for (ti, &t_val) in t.iter().enumerate() {
        if !is_finite_scalar(t_val) {
            for j in 0..nbasis {
                basis[ti + j * n] = nan_scalar(&[t_val]);
            }
            continue;
        }
        let mut b = evaluate_order_zero(t_val, knots, t_max_knot_idx);

        for k in 2..=order {
            b = bspline_recurrence_step(&b, knots, t_val, k);
        }

        for j in 0..nbasis {
            basis[ti + j * n] = b[j];
        }
    }

    basis
}

/// Compute B-spline basis matrix for given knots and grid points.
///
/// Creates a B-spline basis with uniformly spaced knots extended beyond the data range.
/// For order k and nknots interior knots, produces nknots + order basis functions.
///
/// The knots are placed over `[min(t), max(t)]` of the grid passed in, so the same
/// `nknots` on a sub-grid gives a different (stretched) basis. To evaluate a basis
/// built on a fixed domain at arbitrary points, use [`construct_bspline_knots`] +
/// [`bspline_basis_from_knots`].
///
/// The row of a NaN point is NaN. An infinite point, `nknots < 2` or `order == 0` gives NaN
/// everywhere. [`try_bspline_basis`] returns an error instead.
///
/// # Examples
///
/// ```
/// use fdars_core::basis::bspline::bspline_basis;
///
/// let t: Vec<f64> = (0..20).map(|i| i as f64 / 19.0).collect();
/// let basis = bspline_basis(&t, 5, 4);
/// // nbasis = nknots + order = 5 + 4 = 9
/// assert_eq!(basis.len(), 20 * 9);
/// ```
pub fn bspline_basis(t: &[f64], nknots: usize, order: usize) -> Vec<f64> {
    if nknots < 2 || order == 0 || t.iter().any(|v| v.is_infinite()) {
        return vec![f64::NAN; t.len() * (nknots + order)];
    }
    compute_bspline_basis(t, nknots, order)
}

/// Fallible counterpart of [`bspline_basis`]: same result on valid input.
///
/// # Errors
///
/// [`FdarError::InvalidDimension`] if `t` is empty, and [`FdarError::InvalidParameter`] if `t` is not
/// finite, `nknots < 2` or `order` is zero.
///
/// # Examples
///
/// ```
/// use fdars_core::basis::try_bspline_basis;
///
/// let t = [0.0, 0.5, 1.0];
/// assert_eq!(try_bspline_basis(&t, 5, 4).unwrap().len(), 3 * 9);
/// assert!(try_bspline_basis(&[0.0, f64::INFINITY], 5, 4).is_err());
/// ```
pub fn try_bspline_basis(t: &[f64], nknots: usize, order: usize) -> Result<Vec<f64>, FdarError> {
    check_basis_points(t)?;
    if nknots < 2 {
        return Err(bad_count("nknots", 2, nknots));
    }
    if order == 0 {
        return Err(bad_count("order", 1, order));
    }
    Ok(compute_bspline_basis(t, nknots, order))
}

fn compute_bspline_basis(t: &[f64], nknots: usize, order: usize) -> Vec<f64> {
    let n = t.len();
    let nbasis = nknots + order;

    let t_min = t.iter().copied().fold(f64::INFINITY, f64::min);
    let t_max = t.iter().copied().fold(f64::NEG_INFINITY, f64::max);

    let knots = construct_bspline_knots(t_min, t_max, nknots, order);
    let t_max_knot_idx = order + nknots - 1;

    let mut basis = vec![0.0; n * nbasis];

    for (ti, &t_val) in t.iter().enumerate() {
        if t_val.is_nan() {
            for j in 0..nbasis {
                basis[ti + j * n] = f64::NAN;
            }
            continue;
        }
        let mut b = evaluate_order_zero(t_val, &knots, t_max_knot_idx);

        for k in 2..=order {
            b = bspline_recurrence_step(&b, &knots, t_val, k);
        }

        for j in 0..nbasis {
            basis[ti + j * n] = b[j];
        }
    }

    basis
}
