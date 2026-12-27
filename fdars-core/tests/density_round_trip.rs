//! Densities through the log-quantile-density transform and quantile functions (GH #146), against
//! closed forms.

use fdars_core::density_fda::{
    inverse_lqd, lqd_transform, normalize_density, wasserstein_barycenter,
};
use fdars_core::frechet::{frechet_global_reg, wasserstein2_distance};
use fdars_core::matrix::FdMatrix;

fn grid(m: usize) -> Vec<f64> {
    (0..m).map(|j| j as f64 / (m - 1) as f64).collect()
}

fn density(t: &[f64], f: impl Fn(f64) -> f64) -> Vec<f64> {
    normalize_density(&t.iter().map(|&t| f(t)).collect::<Vec<_>>(), t).unwrap()
}

fn normal(mean: f64, sd: f64) -> impl Fn(f64) -> f64 {
    move |t| (-0.5 * ((t - mean) / sd).powi(2)).exp()
}

fn largest_error(x: &[f64], y: &[f64]) -> f64 {
    assert_eq!(x.len(), y.len());
    x.iter()
        .zip(y)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f64::max)
}

fn round_trip_error(f: impl Fn(f64) -> f64, m: usize, n_quantiles: usize) -> f64 {
    let t = grid(m);
    let f = density(&t, f);
    let psi = lqd_transform(&f, &t, Some(n_quantiles)).unwrap();
    let back = inverse_lqd(&psi, &grid(n_quantiles), &t).unwrap();
    largest_error(&f, &back)
}

/// The quantile function was integrated with Simpson's rule over values up to 1e20 at its ends.
#[test]
fn steep_densities_come_back() {
    // Heights 8, 4, 4, 5 and 20. The errors were 6.6, 2.6, 41, 0.007 and 376.
    let cases = [
        (
            "normal 0.05",
            round_trip_error(normal(0.5, 0.05), 201, 2001),
            0.3,
        ),
        (
            "normal 0.1",
            round_trip_error(normal(0.5, 0.1), 201, 2001),
            0.02,
        ),
        (
            "half normal",
            round_trip_error(normal(0.0, 0.2), 201, 2001),
            0.02,
        ),
        (
            "exponential 5",
            round_trip_error(|t| (-5.0 * t).exp(), 201, 2001),
            1e-4,
        ),
        (
            "exponential 20",
            round_trip_error(|t| (-20.0 * t).exp(), 201, 2001),
            0.05,
        ),
        (
            "beta(2, 2) mixture",
            round_trip_error(|t| 6.0 * t * (1.0 - t) + 0.01, 201, 2001),
            0.03,
        ),
        ("uniform", round_trip_error(|_| 1.0, 201, 2001), 1e-12),
    ];
    for (name, error, bound) in cases {
        assert!(error < bound, "{name}: {error}");
    }
}

/// What is left is the resolution: it falls with more points.
#[test]
fn round_trip_error_falls_with_the_number_of_points() {
    let error = |m, n| round_trip_error(normal(0.5, 0.05), m, n);
    let errors = [error(201, 201), error(2001, 2001), error(2001, 20001)];
    for (e, bound) in errors.iter().zip([0.8, 0.1, 0.02]) {
        assert!(*e < bound, "{errors:?}");
    }
}

/// ψ of the exponential density with rate r on [0, 1]: f(Q(t)) = r (1 / (1 - e^-r) - t).
#[test]
fn lqd_of_the_exponential_density() {
    for (rate, m, n, bound) in [
        (1.0, 201, 201, 1e-4),
        // The distribution function ends at 0.99995, which is not corrected.
        (5.0, 201, 201, 0.01),
        // Many quantiles close to the end had the value at the end, 17 instead of 5.
        (20.0, 201, 2001, 0.02),
    ] {
        let t = grid(m);
        let psi = lqd_transform(&density(&t, |t| (-rate * t).exp()), &t, Some(n)).unwrap();
        for (p, t) in psi.iter().zip(grid(n)).take(n - 1) {
            let expected = -(rate * (1.0 / (1.0 - (-rate).exp()) - t)).ln();
            assert!(
                (p - expected).abs() < bound,
                "rate {rate} at {t}: {p} vs {expected}"
            );
        }
    }
}

/// The value at probability 1 is that of the last point. It was that of a point before it if
/// Simpson's rule gave a total above 1.
#[test]
fn lqd_at_the_ends_of_the_support() {
    let t = grid(41);
    let mixture = |t: f64| 6.0 * t * (1.0 - t) + 0.01;
    for f in [density(&t, mixture), density(&t, normal(0.4, 0.1))] {
        let psi = lqd_transform(&f, &t, None).unwrap();
        assert!((psi[0] + f[0].ln()).abs() < 1e-12, "{}", psi[0]);
        assert!(
            (psi[psi.len() - 1] + f[40].ln()).abs() < 1e-12,
            "{}",
            psi[psi.len() - 1]
        );
    }
}

/// The inverse transform rescales to the support, so a constant added to ψ has no effect.
#[test]
fn a_constant_in_psi_has_no_effect() {
    let t = grid(101);
    let psi = lqd_transform(&density(&t, normal(0.4, 0.06)), &t, None).unwrap();
    let shifted: Vec<f64> = psi.iter().map(|p| p + 0.7).collect();
    let (a, b) = (
        inverse_lqd(&psi, &t, &t).unwrap(),
        inverse_lqd(&shifted, &t, &t).unwrap(),
    );
    assert!(largest_error(&a, &b) < 1e-9);
}

/// The distribution function reached 1 by rounding far before the last point, and the quantile
/// function was stretched from there to the end of the grid.
#[test]
fn barycenter_and_distance_of_narrow_densities() {
    // The errors were 4.6 and 19.9.
    for (sd, m, bound) in [(0.05, 2001, 0.1), (0.02, 201, 1.0)] {
        let t = grid(m);
        let f = density(&t, normal(0.5, sd));
        let one = FdMatrix::from_column_major(f.clone(), 1, m).unwrap();
        let mean = wasserstein_barycenter(&one, &t, None).unwrap();
        let error = largest_error(&f, &mean);
        assert!(error < bound, "sd {sd}: {error}");
        // The distance of two normal densities with the same sd is that of their means.
        let shifted = density(&t, normal(0.55, sd));
        let distance = wasserstein2_distance(&f, &shifted, &t).unwrap();
        assert!((distance - 0.05).abs() < 2e-4, "sd {sd}: {distance}");
    }
}

/// Means that move with x: the prediction is the normal density in between.
#[test]
fn regression_on_narrow_densities() {
    let t = grid(201);
    let mut y = FdMatrix::zeros(5, 201);
    for i in 0..5 {
        let f = density(&t, normal(0.4 + 0.05 * i as f64, 0.05));
        (0..201).for_each(|j| y[(i, j)] = f[j]);
    }
    let x = FdMatrix::from_column_major((0..5).map(f64::from).collect(), 5, 1).unwrap();
    let at = FdMatrix::from_column_major(vec![1.5], 1, 1).unwrap();
    let fit = frechet_global_reg(&x, &y, &t, &at).unwrap();
    let error = largest_error(&fit.predicted.row(0), &density(&t, normal(0.475, 0.05)));
    assert!(error < 0.5, "{error}");
}
