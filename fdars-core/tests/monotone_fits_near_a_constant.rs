//! `smooth_monotone` for data whose plain Gauss-Newton steps stay near a constant (GH #172).

use fdars_core::smooth_basis::{smooth_monotone, SmoothMonotoneResult};

/// Reproducible value in [-1, 1).
fn noise(i: usize, k: usize) -> f64 {
    let v = ((i * 97 + k * 389 + 1) as f64 * 12.9898).sin() * 43_758.545_3;
    2.0 * (v - v.floor()) - 1.0
}

/// A step that is flat at both ends, and its grid.
fn step(k: usize) -> (Vec<f64>, Vec<f64>) {
    let t: Vec<f64> = (0..41).map(|i| i as f64 / 40.0).collect();
    let y = (0..41)
        .map(|i| 1.0 / (1.0 + (-10.0 * (t[i] - 0.5)).exp()) + 0.05 * noise(i, k))
        .collect();
    (t, y)
}

fn sse(fit: &SmoothMonotoneResult, y: &[f64]) -> f64 {
    let squares = fit.fitted.iter().zip(y).map(|(f, y)| (f - y).powi(2));
    squares.sum()
}

/// Smallest sums of squares with 6 functions and no penalty, for the noise 0, 1, .... They come from a separate program
/// that eliminates the intercept and the scale and takes the best of 20 random starts.
const MINIMA: [f64; 8] = [
    0.033764, 0.024795, 0.022821, 0.033034, 0.027863, 0.030499, 0.037846, 0.023372,
];

#[test]
fn fits_reach_the_minimum() {
    for (k, minimum) in MINIMA.iter().enumerate() {
        let (t, y) = step(k);
        let fit = smooth_monotone(&y, &t, 6, 4, 0.0, 200).unwrap();
        let ratio = sse(&fit, &y) / minimum;
        assert!((ratio - 1.0).abs() < 1e-3, "{k}: {ratio}");
        assert!(fit.converged && fit.iterations <= 200, "{k}");
        // Falling data give the same fit upside down.
        let down: Vec<f64> = y.iter().map(|y| 3.0 - 2.0 * y).collect();
        let fit = smooth_monotone(&down, &t, 6, 4, 0.0, 200).unwrap();
        let ratio = sse(&fit, &down) / (4.0 * minimum);
        assert!((ratio - 1.0).abs() < 1e-3, "{k}: {ratio}");
        assert!(fit.beta1 < 0.0);
    }
}

#[test]
fn unfinished_fits_are_reported_and_improve() {
    for (k, minimum) in MINIMA.iter().enumerate() {
        let (t, y) = step(k);
        let mut previous = f64::INFINITY;
        for max_iter in [1, 3, 10, 30] {
            let fit = smooth_monotone(&y, &t, 6, 4, 0.0, max_iter).unwrap();
            let error = sse(&fit, &y);
            assert!(fit.iterations <= max_iter);
            assert!(!fit.converged || error < 1.001 * minimum, "{k} {max_iter}");
            assert!(error <= previous, "{k} {max_iter}");
            previous = error;
        }
        assert!(previous < 0.2, "{k}: {previous}");
    }
}
