//! Shapes of curves against hand calculations and other routes to the same number (GH #134)

#![allow(clippy::field_reassign_with_default)]

use super::geometry::{self, Grid};
use super::*;
use crate::alignment::wfda::quantile_type7;
use crate::alignment::OutlierThreshold;
use std::f64::consts::PI;

const M: usize = 61;

/// Arcs of different heights and speeds
fn arcs(n: usize) -> FdCurveSet {
    let curves: Vec<FdMatrix> = (0..n)
        .map(|i| {
            let mut b = FdMatrix::zeros(2, M);
            for j in 0..M {
                let t = j as f64 / (M - 1) as f64;
                let u = t + 0.03 * ((i * 5) % n) as f64 / n as f64 * (2.0 * PI * t).sin();
                b[(0, j)] = u;
                b[(1, j)] = (0.3 + 0.1 * i as f64) * (PI * u).sin()
                    + 0.02 * i as f64 * (3.0 * PI * u).sin();
            }
            b
        })
        .collect();
    curves_to_set(&curves).unwrap()
}

#[test]
fn covariance_and_modes_of_the_shooting_vectors() {
    let mean = curve_shape_karcher_mean(&arcs(4), &CurveShapeConfig::default(), 4, 1e-6).unwrap();
    let cov = curve_shape_karcher_covariance(&mean).unwrap();
    let v = &mean.shooting_vectors;
    let sum = |a: usize| v.column(a).iter().sum::<f64>();
    for (a, b) in [(3, 3), (10, 75), (75, 10), (40, 41), (121, 90)] {
        let products: f64 = v
            .column(a)
            .iter()
            .zip(v.column(b))
            .map(|(x, y)| x * y)
            .sum();
        let expected = (products - sum(a) * sum(b) / 4.0) / 3.0;
        assert!((cov[(a, b)] - expected).abs() < 1e-12, "{a} {b}");
    }
    // The mode with the coefficient c is c standard deviations away from the mean on the sphere,
    // up to the differences that make a velocity of the curve again.
    let pca = curve_shape_pca(&mean, 2).unwrap();
    let grid = Grid::new(M);
    let centre = pca.mode_shape(&mean, 0, 0.0).unwrap();
    let centre = curve_srvf(&centre, true).unwrap();
    for k in 0..2 {
        let q = curve_srvf(&pca.mode_shape(&mean, k, 2.0).unwrap(), true).unwrap();
        let angle = geometry::inner(&q, &centre, &grid).min(1.0).acos();
        let expected = 2.0 * pca.eigenvalues[k].sqrt();
        assert!(
            (angle / expected - 1.0).abs() < 0.15,
            "{k}: {angle} {expected}"
        );
    }
}

#[test]
fn fence_and_phase_distances_of_the_outlier_detection() {
    let mut cfg = CurveShapeOutlierConfig::default();
    cfg.threshold_method = OutlierThreshold::TukeyFence { k: 0.7 };
    let res = curve_shape_outlier_detection(&arcs(7), &cfg).unwrap();
    let (q1, q3) = (
        quantile_type7(&res.distances, 0.25),
        quantile_type7(&res.distances, 0.75),
    );
    let fence = q3 + 0.7 * (q3 - q1);
    assert!(
        (res.threshold - fence).abs() < 1e-12,
        "{} {fence}",
        res.threshold
    );
    // The angle between the square root slope of the warp and 1
    for i in 0..7 {
        let g = res.centre.gammas.row(i);
        let inner: f64 = g
            .windows(2)
            .map(|w| ((w[1] - w[0]) / (M - 1) as f64).sqrt())
            .sum();
        let angle = inner.min(1.0).acos();
        assert!(
            (res.phase_distances[i] - angle).abs() < 0.02,
            "{} {angle}",
            res.phase_distances[i]
        );
    }
    assert!(res.phase_distances.iter().any(|d| *d > 0.05));
    // The distances are those to the centre that is asked for.
    cfg.max_iter = 1;
    cfg.centre = CurveShapeCentre::Median;
    let res = curve_shape_outlier_detection(&arcs(3), &cfg).unwrap();
    let median = curve_shape_karcher_median(&arcs(3), &cfg.shape, 1, cfg.tol).unwrap();
    assert_eq!(res.distances, median.distances);
    let mean = curve_shape_karcher_mean(&arcs(3), &cfg.shape, 1, cfg.tol).unwrap();
    assert_ne!(res.distances, mean.distances);
}

/// Angle 3 and log length ratio ln(4) / 2 of the roots
#[test]
fn distance_with_the_lengths() {
    let mut cfg = CurveShapeConfig::default();
    assert_eq!(total_distance(3.0, 4.0, 1.0, &cfg), 3.0);
    cfg.include_length = true;
    let expected = 3.0f64.hypot(2.0f64.ln());
    assert!((total_distance(3.0, 4.0, 1.0, &cfg) - expected).abs() < 1e-12);
}

#[test]
fn branch_and_penalty_factor_by_hand() {
    let grid = Grid::new(M);
    let mut q1 = FdMatrix::zeros(2, M);
    for j in 0..M {
        (q1[(0, j)], q1[(1, j)]) = (1.0, 0.02 * j as f64);
    }
    for k in [-1.0, 0.0, 1.0] {
        // q2 is q1 turned back by the angle that is looked for.
        let angle = 2.0 * PI * 0.3 * k;
        let turn = |angle: f64| {
            let (s, c) = angle.sin_cos();
            FdMatrix::from_column_major(vec![c, s, -s, c], 2, 2).unwrap()
        };
        let found = best_branch(&q1, &geometry::rotate(&turn(-angle), &q1), 0.3, &grid);
        for (a, b) in found.as_slice().iter().zip(turn(angle).as_slice()) {
            assert!((a - b).abs() < 1e-12, "{k}");
        }
    }
    // Sums of squares 9 and 16
    let q1 = FdMatrix::from_column_major(vec![1.0, 2.0, 0.0, 2.0], 2, 2).unwrap();
    let q2 = FdMatrix::from_column_major(vec![2.0, 2.0, 2.0, 2.0], 2, 2).unwrap();
    let mut opt = crate::alignment::WarpOptimConfig::default();
    opt.scl = 1;
    let factor = geometry::curve_lambda_factor(&q1, &q2, &opt);
    assert!((factor - 1.0 / 12.0).abs() < 1e-14, "{factor}");
}

#[test]
fn quartile_pairs_by_hand() {
    for (curves, pair) in crate::alignment::elastic_boxplot::PAIRS_BY_HAND {
        let dirs: Vec<FdMatrix> = curves
            .iter()
            .map(|(a, r)| {
                let point = [r * a.to_radians().cos(), r * a.to_radians().sin()];
                FdMatrix::from_column_major(point.repeat(2), 2, 2).unwrap()
            })
            .collect();
        let dist: Vec<f64> = curves.iter().map(|c| c.1).collect();
        let region: Vec<usize> = (0..curves.len()).collect();
        let found = boxplot::quartile_pair(&region, &dirs, &dist, &geometry::Grid::new(2));
        assert_eq!(found, pair);
    }
}
