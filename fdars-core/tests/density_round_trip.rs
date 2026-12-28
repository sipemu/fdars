//! Densities through the log-quantile-density transform and quantile functions (GH #146), against
//! closed forms.

use fdars_core::density_fda::{
    inverse_lqd, lqd_transform, normalize_density, wasserstein_barycenter,
};
use fdars_core::frechet::{frechet_anova, frechet_global_reg, wasserstein2_distance};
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

/// Extrapolation moves several quantiles beyond the grid, where they are set to its end. One that missed the end by a
/// rounding error made the density there 1e6, so that all other values were nearly 0.
#[test]
fn extrapolation_beyond_the_grid_has_no_spike() {
    let m = 1001;
    let t: Vec<f64> = grid(m).iter().map(|t| 1.0 + t).collect();
    let triangle = |i: usize, t: f64| {
        let (center, width) = (0.44 + 0.02 * i as f64, 0.5 + 0.04 * i as f64);
        (1.0 - (t - center).abs() / width).max(0.0)
    };
    let x = FdMatrix::from_column_major((0..6).map(f64::from).collect(), 6, 1).unwrap();
    for mirrored in [false, true] {
        let mut y = FdMatrix::zeros(6, m);
        for i in 0..6 {
            for j in 0..m {
                let at = if mirrored { m - 1 - j } else { j };
                y[(i, j)] = triangle(i, at as f64 / (m - 1) as f64);
            }
        }
        for at in [4.0, 4.5, 5.0] {
            let at = FdMatrix::from_column_major(vec![at], 1, 1).unwrap();
            let fit = frechet_global_reg(&x, &y, &t, &at).unwrap();
            let predicted = fit.predicted.row(0);
            // Closely the density of the last response, with a height of about 1.5.
            let error = largest_error(&predicted[100..900], &{
                let row = normalize_density(&y.row(5), &t).unwrap();
                row[100..900].to_vec()
            });
            assert!(error < 0.3, "mirrored {mirrored}: {error}");
        }
    }
}

/// Two groups of 12 normal densities plus 1e-6 on [-3, 3]. The reference is computed from their exact quantile
/// functions (NumPy, 600001 points and 400000 probabilities).
#[test]
fn anova_statistic_converges_to_that_of_exact_quantiles() {
    const STATISTIC: f64 = 16331.88;
    const GROUP_VARIANCES: [f64; 2] = [0.021_665_07, 0.024_300_55];
    const POOLED_VARIANCE: f64 = 0.276_944_46;
    // With 20 points the statistic was 1173, and the variance of the first group 0.088.
    for (m, bound) in [(20, 0.15), (101, 0.06), (1001, 0.003)] {
        let t: Vec<f64> = grid(m).iter().map(|t| 6.0 * t - 3.0).collect();
        let mut y = FdMatrix::zeros(24, m);
        for i in 0..24 {
            let mean = if i < 12 { -0.5 } else { 0.5 } + 0.2 * (i as f64 * 1.7).sin();
            let sd = 0.7 + 0.2 * (i as f64 * 1.3).sin().abs();
            for j in 0..m {
                y[(i, j)] = normal(mean, sd)(t[j]) / sd + 1e-6;
            }
        }
        let labels: Vec<usize> = (0..24).map(|i| i / 12).collect();
        let fit = frechet_anova(&y, &t, &labels, 1, 1).unwrap();
        let mut pairs = vec![
            (fit.statistic, STATISTIC),
            (fit.pooled_frechet_variance, POOLED_VARIANCE),
        ];
        pairs.extend(
            fit.group_frechet_variances
                .iter()
                .copied()
                .zip(GROUP_VARIANCES),
        );
        for (value, exact) in pairs {
            assert!(
                (value / exact - 1.0).abs() < bound,
                "{m} points: {value} vs {exact}"
            );
        }
    }
}
