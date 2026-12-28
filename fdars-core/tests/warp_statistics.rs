//! `warp_statistics` against closed forms (GH #134).

use fdars_core::alignment::warp_statistics;
use fdars_core::matrix::FdMatrix;

const M: usize = 201;

/// Points of [10, 15] and the warps `t^p` there, with `t` in [0, 1]
fn warps(powers: &[f64]) -> (FdMatrix, Vec<f64>) {
    let axis = |u: f64| 10.0 + 5.0 * u;
    let t: Vec<f64> = (0..M).map(|j| j as f64 / (M - 1) as f64).collect();
    let mut gammas = FdMatrix::zeros(powers.len(), M);
    for (i, p) in powers.iter().enumerate() {
        for (j, u) in t.iter().enumerate() {
            gammas[(i, j)] = axis(u.powf(*p));
        }
    }
    (gammas, t.into_iter().map(axis).collect())
}

/// The square root slopes of `t^p` and `t^q` have the angle `arccos(2 sqrt(p q) / (p + q))`.
fn angle(p: f64, q: f64) -> f64 {
    (2.0 * (p * q).sqrt() / (p + q)).acos()
}

#[test]
fn distances_are_those_to_the_mean_warp() {
    // Two warps have the same distance to their mean, half of the distance between them, and that does not
    // depend on where the identity is.
    let (gammas, t) = warps(&[1.5, 2.5]);
    let s = warp_statistics(&gammas, &t, 0.95).unwrap();
    let half = angle(1.5, 2.5) / 2.0;
    for d in &s.geodesic_distances {
        assert!((d - half).abs() < 0.01 * half, "{d} instead of {half}");
    }
    // Warps that are all the same have the distance 0.
    let (gammas, t) = warps(&[2.0, 2.0, 2.0]);
    let s = warp_statistics(&gammas, &t, 0.95).unwrap();
    assert!(
        s.geodesic_distances.iter().all(|&d| d < 1e-6),
        "{:?}",
        s.geodesic_distances
    );
}

/// The mean of `t` and `t^2`: the slopes have the square roots 1 and `sqrt(2 t)`, and the square of their sum has the
/// integral `t + 4 sqrt(2) / 3 t^1.5 + t^2`.
#[test]
fn mean_warp_of_two_warps() {
    let (gammas, t) = warps(&[1.0, 2.0]);
    let s = warp_statistics(&gammas, &t, 0.95).unwrap();
    let c = 4.0 * 2.0f64.sqrt() / 3.0;
    for (g, t) in s.karcher_mean_warp.iter().zip(&t) {
        let u = (t - 10.0) / 5.0;
        let mean = (u + c * u.powf(1.5) + u * u) / (2.0 + c);
        assert!((g - (10.0 + 5.0 * mean)).abs() < 0.01, "{t}: {g}");
    }
    assert_eq!(
        (s.karcher_mean_warp[0], s.karcher_mean_warp[M - 1]),
        (10.0, 15.0)
    );
}

#[test]
fn pointwise_statistics_by_hand() {
    let t = [0.0, 1.0, 2.0];
    let g = vec![0.0, 0.0, 0.0, 0.5, 0.8, 1.7, 2.0, 2.0, 2.0];
    let gammas = FdMatrix::from_column_major(g, 3, 3).unwrap();
    // Mean 1, squares of the differences 0.25, 0.04 and 0.49
    let sd = 0.39f64.sqrt();
    // The quantiles are an approximation with errors up to 4.5e-4.
    for (level, z) in [
        (0.95, 1.959_964),
        (0.5, 0.674_490),
        (0.99, 2.575_829),
        (0.1, 0.125_661),
    ] {
        let s = warp_statistics(&gammas, &t, level).unwrap();
        assert!((s.mean[1] - 1.0).abs() < 1e-15 && (s.variance[1] - 0.39).abs() < 1e-15);
        assert!((s.std_dev[1] - sd).abs() < 1e-15);
        let half = z * sd / 3.0f64.sqrt();
        assert!((s.upper_band[1] - (1.0 + half)).abs() < 5e-4, "{level}");
        assert!((s.lower_band[1] - (1.0 - half)).abs() < 5e-4, "{level}");
        assert_eq!((s.lower_band[2], s.upper_band[2]), (2.0, 2.0));
    }
}

#[test]
fn limits_of_the_input() {
    let (gammas, t) = warps(&[1.0, 2.0]);
    for level in [0.0, 1.0, -0.5, 1.5] {
        assert!(warp_statistics(&gammas, &t, level).is_err());
    }
    let one = warps(&[2.0]).0;
    assert!(warp_statistics(&one, &t, 0.9).is_err());
    assert!(warp_statistics(&gammas, &t[1..], 0.9).is_err());
    let ends = FdMatrix::from_column_major(vec![0.0, 0.0, 1.0, 1.0], 2, 2).unwrap();
    assert!(warp_statistics(&ends, &[0.0, 1.0], 0.9).is_ok());
    let point = FdMatrix::zeros(2, 1);
    assert!(warp_statistics(&point, &[0.0], 0.9).is_err());
}
