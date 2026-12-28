//! Registration with shifts, linear warps and synchronisation against hand calculations (GH #134).

#![allow(clippy::field_reassign_with_default)]

use super::affine::{max_warp_change, mean_template, metric_value, warp_dissimilarity, Warp};
use super::continuous::rel_change;
use super::shift::l2_shift_objective;
use super::shift_iterative::eval_extrapolated;
use super::wfda::{default_lambda, quantile_type7, warp_cost};
use super::*;
use crate::matrix::FdMatrix;

fn near(a: f64, b: f64) {
    assert!(
        (a - b).abs() <= 1e-12 * (1.0 + b.abs()),
        "{a} instead of {b}"
    );
}

fn close(a: &[f64], b: &[f64], tol: f64) {
    assert_eq!(a.len(), b.len());
    for (j, (x, y)) in a.iter().zip(b).enumerate() {
        assert!((x - y).abs() <= tol, "{j}: {x} instead of {y}");
    }
}

/// `n` bumps with different places on `m` points of [0, 1], and the points
fn bumps(n: usize, m: usize) -> (FdMatrix, Vec<f64>) {
    let t: Vec<f64> = (0..m).map(|j| j as f64 / (m - 1) as f64).collect();
    let mut x = FdMatrix::zeros(n, m);
    for i in 0..n {
        let center = 0.42 + 0.16 * ((i * 3) % n) as f64 / n as f64;
        for (j, u) in t.iter().enumerate() {
            x[(i, j)] = (1.0 + 0.1 * i as f64) * (-((u - center) / 0.13).powi(2)).exp() + 0.2 * u;
        }
    }
    (x, t)
}

fn map(v: &[f64]) -> Vec<f64> {
    v.iter().map(|s| 10.0 + 5.0 * s).collect()
}

#[test]
fn values_outside_of_the_domain() {
    // Slopes 2 and -3, period 3
    let (t, y) = ([10.0, 11.0, 13.0], [1.0, 3.0, -3.0]);
    use ShiftExtrapolation::{Boundary, Linear, Periodic, Zeros};
    for (ext, below, above) in [
        (Boundary, 1.0, -3.0),
        (Zeros, 0.0, 0.0),
        (Linear, -1.0, -4.5),
        // 9 is 12, and 13.5 is 10.5.
        (Periodic, 0.0, 2.0),
    ] {
        near(eval_extrapolated(&t, &y, 9.0, ext), below);
        near(eval_extrapolated(&t, &y, 13.5, ext), above);
        near(eval_extrapolated(&t, &y, 12.0, ext), 0.0);
    }
    // The curve at t - 1: 1, 1, 0. Differences to the mean: 1, -1, 2
    let d = l2_shift_objective(&y, &t, &[0.0, 2.0, -2.0], &[0.5, 3.0, 2.0], 1.0);
    near(d, 0.5 + 3.0 + 8.0);
}

#[test]
fn dissimilarities_by_hand() {
    let (v1, v2) = ([1.0, 2.0, 2.0], [0.0, 0.0, 2.0]);
    let even = [0.0, 1.0, 2.0];
    near(
        metric_value(AffineMetric::L2, &even, &v1, &v2),
        4.5f64.sqrt(),
    );
    // Squared norms 6.5 and 2
    let norms = 6.5f64.sqrt() + 2.0f64.sqrt();
    near(
        metric_value(AffineMetric::NormalizedL2, &even, &v1, &v2),
        4.5f64.sqrt() / norms,
    );
    // fdakma leaves out the first point: mean squares 4 and 2, differences 1 and 1 - sqrt(2)
    let pearson = ((1.0 + (1.0 - 2.0f64.sqrt()).powi(2)) / 2.0).sqrt() / 2.0;
    near(
        metric_value(AffineMetric::Pearson, &even, &v1, &v2),
        pearson,
    );
    // Uneven points have the weights 0.5, 1, 1.5: mean squares 3.5 and 2
    let (r1, r2) = (3.5f64.sqrt(), 2.0f64.sqrt());
    let sum = 0.5 / 3.5 + 4.0 / 3.5 + 1.5 * (2.0 / r1 - 2.0 / r2).powi(2);
    let uneven = [0.0, 1.0, 4.0];
    near(
        metric_value(AffineMetric::Pearson, &uneven, &v1, &v2),
        (sum / 3.0).sqrt() / 2.0,
    );
}

/// The curve `2 t` and the template `t` on 10, 10.5, ..., 15, compared where the warped curve is known. The
/// trapezoidal rule for `a^2 (x - c)^2` with the step h has the error `a^2 h^2 / 6` times the length.
#[test]
fn dissimilarity_on_the_common_domain() {
    let t: Vec<f64> = (0..11).map(|j| 10.0 + 0.5 * j as f64).collect();
    let curve: Vec<f64> = t.iter().map(|s| 2.0 * s).collect();
    let mut cfg = AffineRegistrationConfig::default();
    (cfg.metric, cfg.domain) = (AffineMetric::L2, AffineDomain::Overlap);
    let d = |a: f64, b: f64| warp_dissimilarity(&curve, &t, &t, Warp { a, b }, &cfg).powi(2);
    // t + 2 on [12, 15]: 2 (x - 2) - x
    near(d(1.0, 2.0), 273.0 + 0.045);
    // t - 2 on [10, 13]: 2 (x + 2) - x, (17^3 - 14^3) / 3
    near(d(1.0, -2.0), 723.0 + 0.045);
    // t / 2 + 8 on [13, 15]: 4 (x - 8) - x = 3 x - 32
    near(d(0.5, 8.0), 206.0 + 0.12);
    assert_eq!(
        warp_dissimilarity(&curve, &t, &t, Warp { a: 1.0, b: 5.0 }, &cfg),
        f64::MAX
    );
}

#[test]
fn template_of_the_common_domain() {
    let t = [10.0, 11.0, 12.0, 13.0];
    let curves = [vec![0.0, 1.0, 2.0, 3.0], vec![20.0, 21.0, 22.0, 23.0]];
    // The second curve is moved to 11, ..., 14, its value at 10 is not known.
    let warps = [Warp::IDENTITY, Warp { a: 1.0, b: 1.0 }];
    let mut cfg = AffineRegistrationConfig::default();
    cfg.extrapolation = ShiftExtrapolation::Boundary;
    assert_eq!(
        mean_template(&curves, &[0, 1], &t, &warps, &cfg),
        [10.0, 10.5, 11.5, 12.5]
    );
    cfg.domain = AffineDomain::Overlap;
    assert_eq!(
        mean_template(&curves, &[0, 1], &t, &warps, &cfg),
        [0.0, 10.5, 11.5, 12.5]
    );
    // At a point without any value the extrapolated ones are used.
    assert_eq!(
        mean_template(&curves, &[1], &t, &warps, &cfg),
        [20.0, 20.0, 21.0, 22.0]
    );
    let moved = [Warp { a: 1.2, b: 0.0 }, Warp { a: 1.0, b: 4.0 }];
    near(max_warp_change(&warps, &moved, 5.0), 0.6);
}

#[test]
fn costs_of_the_synchronisation_by_hand() {
    // The second curve at the warp: 0, 1, 4. Differences to the first one: -1, 0, 1. The warp is 0.25 off.
    let w = [0.0, 0.5, 1.0];
    let cost = warp_cost(
        &[1.0, 1.0, 3.0],
        &[0.0, 2.0, 4.0],
        &w,
        &[0.0, 0.25, 1.0],
        8.0,
    );
    near(cost, 2.0 + 8.0 * 0.0625);
    // Mean (1, 2), squared differences 1 and 4 for both, with the integral 2.5 over a unit
    near(
        default_lambda(&[vec![0.0, 0.0], vec![2.0, 4.0]], &[3.0, 4.0]),
        1e-4 * 5.0f64.sqrt(),
    );
    // `quantile(c(3, 1, 2, 10), p)` in R
    for (p, q) in [
        (0.0, 1.0),
        (0.25, 1.75),
        (0.5, 2.5),
        (0.9, 7.9),
        (1.0, 10.0),
    ] {
        near(quantile_type7(&[3.0, 1.0, 2.0, 10.0], p), q);
    }
    near(rel_change(&[3.0, 7.0], &[3.0, 4.0]), 0.6);
    near(rel_change(&[3.0, 4.0], &[0.0, 0.0]), 5.0);
}

/// The time axis has no meaning for these methods, with a penalty that is given for warps of [0, 1] or none.
#[test]
fn registrations_on_a_shifted_and_stretched_time_axis() {
    let (x, t) = bumps(4, 41);
    let s = map(&t);
    let cfg = WfdaConfig::default();
    let run = |t: &[f64]| pairwise_synchronization(&x, t, &cfg).unwrap();
    let (a, b) = (run(&t), run(&s));
    assert!((0..4).any(|i| (a.warps[(i, 20)] - 0.5).abs() > 0.02));
    for i in 0..4 {
        close(&b.warps.row(i), &map(&a.warps.row(i)), 0.01);
        close(&b.aligned.row(i), &a.aligned.row(i), 0.01);
    }

    let mut cfg = ContinuousRegistrationConfig::default();
    cfg.lambda = 0.0;
    let run = |t: &[f64]| continuous_registration(&x, t, None, &cfg).unwrap();
    let (a, b) = (run(&t), run(&s));
    assert!((0..4).any(|i| (a.warps[(i, 20)] - 0.5).abs() > 0.02));
    for i in 0..4 {
        close(&b.warps.row(i), &map(&a.warps.row(i)), 0.01);
        close(&b.registered_data.row(i), &a.registered_data.row(i), 0.01);
    }

    for domain in [AffineDomain::Full, AffineDomain::Overlap] {
        let mut cfg = AffineRegistrationConfig::default();
        cfg.domain = domain;
        let run = |t: &[f64]| {
            affine_registration(&x, t, LinearWarpClass::Shift, ShiftTemplate::Mean, &cfg).unwrap()
        };
        let (a, b) = (run(&t), run(&s));
        assert!(a.shifts.iter().any(|b| b.abs() > 0.02));
        let five: Vec<f64> = a.shifts.iter().map(|b| 5.0 * b).collect();
        close(&b.shifts, &five, 1e-3);
        close(&b.template, &a.template, 1e-3);
    }
}
