//! Evaluation-grid helpers shared by the FPC-based models (GH #116).

use crate::error::FdarError;
use crate::helpers::simpsons_weights;

/// Uniform grid on `[0, 1]` with `m` points: the grid assumed by the functions
/// that take no `argvals`.
pub(crate) fn unit_grid(m: usize) -> Vec<f64> {
    (0..m).map(|j| j as f64 / (m - 1).max(1) as f64).collect()
}

/// Require `argvals` to have length `m` and to be finite and strictly increasing.
pub(crate) fn validate_argvals(argvals: &[f64], m: usize) -> Result<(), FdarError> {
    if argvals.len() != m {
        return Err(FdarError::InvalidDimension {
            parameter: "argvals",
            expected: format!("{m} elements (matching data columns)"),
            actual: format!("{} elements", argvals.len()),
        });
    }
    crate::linalg::check_finite_input(argvals, "argvals")?;
    if let Some(j) = argvals.windows(2).position(|w| w[1] <= w[0]) {
        return Err(FdarError::InvalidParameter {
            parameter: "argvals",
            message: format!(
                "must be strictly increasing, got {} followed by {} at index {j}",
                argvals[j],
                argvals[j + 1]
            ),
        });
    }
    Ok(())
}

/// Require `argvals` to have length `m`, to be finite and never decreasing, and to cover an
/// interval of positive length.
///
/// The weaker form of [`validate_argvals`] for functions that also give correct results on a grid
/// with repeated points. On a decreasing grid the integration weights are negative.
pub(crate) fn validate_weight_grid(argvals: &[f64], m: usize) -> Result<(), FdarError> {
    if argvals.len() != m {
        return Err(FdarError::InvalidDimension {
            parameter: "argvals",
            expected: format!("{m} elements (matching data columns)"),
            actual: format!("{} elements", argvals.len()),
        });
    }
    crate::linalg::check_finite_input(argvals, "argvals")?;
    let decreasing = argvals.windows(2).any(|w| w[1] < w[0]);
    if decreasing || (m > 1 && argvals[m - 1] <= argvals[0]) {
        return Err(FdarError::InvalidParameter {
            parameter: "argvals",
            message: "must be increasing".to_string(),
        });
    }
    Ok(())
}

/// Integration weights for FPCA, which needs `sqrt(w)`: Simpson weights, or
/// trapezoidal ones where Simpson's rule gives a weight that is not positive.
///
/// The generalized Simpson rule does so when neighbouring spacings differ by a
/// factor of 2 or more, e.g. on the grid `t_j = (j / (m - 1))^2`. Trapezoidal
/// weights are positive on every strictly increasing grid. Other grids keep the
/// Simpson weights, so the caller still reports a decreasing or non-finite one.
pub(crate) fn fpca_weights(argvals: &[f64]) -> Vec<f64> {
    let weights = simpsons_weights(argvals);
    let increasing = argvals.windows(2).all(|w| w[1] > w[0]);
    if !increasing || weights.iter().all(|&w| w > 0.0) {
        return weights;
    }
    let m = argvals.len();
    (0..m)
        .map(|j| 0.5 * (argvals[(j + 1).min(m - 1)] - argvals[j.saturating_sub(1)]))
        .collect()
}

/// Width of the domain cell around each grid point relative to the mean spacing,
/// or `None` if the grid is uniform (every ratio is 1).
///
/// Turns an unweighted sum over grid points into a sum over the domain. End cells
/// are as wide as the end spacing, so a uniform grid gives equal weights.
pub(crate) fn relative_cell_widths(argvals: &[f64]) -> Option<Vec<f64>> {
    let m = argvals.len();
    if m < 3 {
        return None;
    }
    let mean = (argvals[m - 1] - argvals[0]) / (m - 1) as f64;
    let ratios: Vec<f64> = (0..m)
        .map(|j| {
            let width = if j == 0 {
                argvals[1] - argvals[0]
            } else if j == m - 1 {
                argvals[m - 1] - argvals[m - 2]
            } else {
                0.5 * (argvals[j + 1] - argvals[j - 1])
            };
            width / mean
        })
        .collect();
    let uniform = argvals
        .windows(2)
        .all(|w| ((w[1] - w[0]) / mean - 1.0).abs() < 1e-9);
    (!uniform).then_some(ratios)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fpca_weights_positive_and_integrate_on_quadratic_grid() {
        let t: Vec<f64> = (0..101).map(|j| (j as f64 / 100.0).powi(2)).collect();
        assert!(simpsons_weights(&t).iter().any(|&w| w < 0.0));
        let w = fpca_weights(&t);
        assert!(w.iter().all(|&w| w > 0.0));
        assert!((w.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        // Trapezoidal rule is exact for f(t) = t.
        let first: f64 = w.iter().zip(&t).map(|(w, t)| w * t).sum();
        assert!((first - 0.5).abs() < 1e-12);
    }

    #[test]
    fn fpca_weights_keep_simpson_where_valid() {
        let decreasing = vec![3.0, 2.0, 1.0, 0.0];
        let mild: Vec<f64> = (0..21).map(|j| 1.0 + (j as f64 / 20.0).powf(1.1)).collect();
        for t in [unit_grid(11), unit_grid(12), mild, decreasing] {
            assert_eq!(fpca_weights(&t), simpsons_weights(&t));
        }
    }

    #[test]
    fn relative_cell_widths_none_only_on_uniform_grids() {
        assert!(relative_cell_widths(&unit_grid(37)).is_none());
        let shifted: Vec<f64> = (0..37).map(|j| 5.0 + 0.3 * j as f64).collect();
        assert!(relative_cell_widths(&shifted).is_none());
        // Spacings 1, 3, 2 with mean 2: cells 1, 2, 2.5, 2.
        let r = relative_cell_widths(&[0.0, 1.0, 4.0, 6.0]).unwrap();
        assert_eq!(r, vec![0.5, 1.0, 1.25, 1.0]);
    }

    #[test]
    fn validate_argvals_rejects_bad_grids() {
        assert!(validate_argvals(&unit_grid(5), 5).is_ok());
        assert!(validate_argvals(&unit_grid(5), 6).is_err());
        assert!(validate_argvals(&[0.0, f64::NAN, 1.0], 3).is_err());
        assert!(validate_argvals(&[0.0, 1.0, f64::INFINITY], 3).is_err());
        assert!(validate_argvals(&[0.0, 0.5, 0.5], 3).is_err());
        assert!(validate_argvals(&[1.0, 0.5, 0.0], 3).is_err());
    }
}
