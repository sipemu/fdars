//! REML of `peer` and `lpeer` for penalties whose eigenvalues differ (GH #172), against mgcv 1.9-4 (R 4.6.2) and for a
//! known function.

use fdars_core::matrix::FdMatrix;
use fdars_core::peer::{lpeer, peer, LambdaChoice, PeerConfig, PeerPenalty};
use std::f64::consts::PI;

/// Deterministic values in (-1, 1) without structure.
fn noise(i: usize, k: usize) -> f64 {
    let v = ((i * 97 + k * 389 + 1) as f64 * 12.9898).sin() * 43758.5453;
    2.0 * (v - v.floor()) - 1.0
}

fn grid(m: usize) -> Vec<f64> {
    (0..m).map(|j| j as f64 / (m - 1) as f64).collect()
}

/// `n` curves on 11 points and a response that is linear in them.
fn sample(n: usize) -> (Vec<f64>, FdMatrix, Vec<f64>) {
    let t = grid(11);
    let mut x = FdMatrix::zeros(n, 11);
    let mut y = vec![2.0; n];
    for i in 0..n {
        for (j, &s) in t.iter().enumerate() {
            let smooth: f64 = (0..5)
                .map(|k| noise(i, k) * ((k + 1) as f64 * 1.7 * s + k as f64).sin())
                .sum();
            x[(i, j)] = smooth + 0.2 * noise(i, 100 + j);
            y[i] += 2.0 * x[(i, j)] * (2.0 * PI * s).sin() / 11.0;
        }
        y[i] += 0.3 * noise(i, 81);
    }
    (t, x, y)
}

fn reml(penalty: PeerPenalty) -> PeerConfig {
    let mut config = PeerConfig::default();
    config.penalty = penalty;
    config.lambda = LambdaChoice::Reml;
    config
}

/// `D'D` for the differences with these coefficients, plus `ridge` on the diagonal.
fn differences(m: usize, row: &[f64], ridge: f64) -> PeerPenalty {
    let mut q = vec![0.0; m * m];
    for i in 0..=m - row.len() {
        for (a, ra) in row.iter().enumerate() {
            for (b, rb) in row.iter().enumerate() {
                q[(i + a) * m + i + b] += ra * rb;
            }
        }
    }
    for i in 0..m {
        q[i * m + i] += ridge;
    }
    PeerPenalty::Decree(q, m)
}

const SECOND: [f64; 3] = [1.0, -2.0, 1.0];

#[track_caller]
fn assert_close(a: &[f64], b: &[f64], tolerance: f64) {
    assert_eq!(a.len(), b.len());
    for (a, b) in a.iter().zip(b) {
        assert!((a - b).abs() < tolerance, "{a} {b}");
    }
}

/// `gam(y ~ W, paraPen = list(W = list(Q)), method = "REML")`: `sp` and the coefficients of W, the centred and weighted
/// curves.
#[test]
fn peer_agrees_with_mgcv() {
    let (t, x, y) = sample(40);
    let second = [
        0.003721364,
        0.902360548,
        1.540914735,
        1.582447899,
        1.004883335,
        0.024671162,
        -1.015797577,
        -1.645917555,
        -1.667690115,
        -1.385492014,
        -0.868297159,
    ];
    let with_ridge = [
        0.257726921,
        0.962093281,
        1.481998983,
        1.520975188,
        0.982800532,
        0.051881117,
        -0.954021903,
        -1.608569920,
        -1.686769573,
        -1.411239509,
        -0.938919887,
    ];
    let first = [
        0.373685421,
        0.860552607,
        1.511031797,
        1.572696340,
        0.991617937,
        0.096222543,
        -1.067846467,
        -1.746279413,
        -1.437554858,
        -1.383899309,
        -0.991353771,
    ];
    for (penalty, lambda, beta) in [
        (PeerPenalty::default(), 0.050751316, second),
        (differences(11, &SECOND, 0.0), 0.050751316, second),
        (differences(11, &SECOND, 0.01), 0.096119094, with_ridge),
        (differences(11, &[1.0, -1.0], 0.0), 0.031907442, first),
    ] {
        let fit = peer(&x, &y, &t, &reml(penalty)).unwrap();
        assert!((fit.lambda / lambda - 1.0).abs() < 1e-6, "{}", fit.lambda);
        assert_close(&fit.beta, &beta, 1e-6);
    }
}

/// The same with the scores of 10 components instead of W and `Phi' Q Phi` instead of Q, both multiplied by the square
/// root of the inverse covariance of the response for the variances of the fit.
#[test]
fn lpeer_agrees_with_mgcv() {
    let (t, x, mut y) = sample(48);
    let subjects: Vec<usize> = (0..48).map(|i| i % 12).collect();
    for (y, &s) in y.iter_mut().zip(&subjects) {
        *y += 0.6 * noise(s, 80);
    }
    let beta = [
        0.426483319,
        1.126168440,
        1.538039005,
        1.526472373,
        0.880415730,
        0.015455156,
        -0.954791800,
        -1.574817594,
        -1.661463818,
        -1.342321029,
        -0.814640372,
    ];
    for penalty in [PeerPenalty::default(), differences(11, &SECOND, 0.0)] {
        let fit = lpeer(&x, &y, &t, &subjects, &reml(penalty)).unwrap();
        assert!(
            (fit.lambda / 2.341411257 - 1.0).abs() < 1e-5,
            "{}",
            fit.lambda
        );
        assert_close(&fit.beta, &beta, 1e-5);
    }
}

/// 80 curves with 25 waves each; the response is `∫ x β` with little noise.
fn waves(m: usize, beta: impl Fn(f64) -> f64) -> (Vec<f64>, FdMatrix, Vec<f64>) {
    let t = grid(m);
    let wave = |k: usize, s: f64| (k as f64 * (PI * s + 1.0 + k as f64)).cos();
    let steps = 400;
    let middle = |q: usize| (q as f64 + 0.5) / steps as f64;
    let integrals: Vec<f64> = (0..25)
        .map(|k| {
            (0..steps)
                .map(|q| wave(k, middle(q)) * beta(middle(q)))
                .sum::<f64>()
        })
        .map(|sum| sum / steps as f64)
        .collect();
    let size = |i: usize, k: usize| 2.0 * noise(i, k) / (1.0 + k as f64).powf(0.7);
    let mut x = FdMatrix::zeros(80, m);
    let mut y = vec![0.0; 80];
    for i in 0..80 {
        for (j, &s) in t.iter().enumerate() {
            x[(i, j)] = (0..25).map(|k| size(i, k) * wave(k, s)).sum();
        }
        y[i] = (0..25).map(|k| size(i, k) * integrals[k]).sum::<f64>() + 0.05 * noise(i, 90);
    }
    (t, x, y)
}

fn largest_error(t: &[f64], beta: &[f64], truth: impl Fn(f64) -> f64) -> f64 {
    let errors = t.iter().zip(beta).map(|(t, b)| (b - truth(*t)).abs());
    errors.fold(0.0, f64::max)
}

/// β was much too rough, and rougher on finer grids.
#[test]
fn a_smooth_function_is_found_on_every_grid() {
    let truth = |t: f64| (2.0 * PI * t).sin() + t;
    for m in [31, 101, 201] {
        let (t, x, y) = waves(m, truth);
        let fit = peer(&x, &y, &t, &reml(PeerPenalty::default())).unwrap();
        let error = largest_error(&t, &fit.beta, truth);
        assert!(error < 0.35, "{m} points: {error}");
        // On an even grid the integral of the squared second derivative is the same penalty, except at the ends.
        let curvature = peer(&x, &y, &t, &reml(PeerPenalty::Curvature)).unwrap();
        assert_close(&fit.beta, &curvature.beta, 0.02);
    }
}

/// Without signal or with a straight line λ is huge, and the lines are not lost in rounding.
#[test]
fn straight_lines_survive_a_large_penalty() {
    for m in [31, 201] {
        for slope in [0.0, 2.0] {
            let truth = |t: f64| slope * (t - 0.3);
            let (t, x, y) = waves(m, truth);
            for penalty in [PeerPenalty::default(), differences(m, &SECOND, 0.0)] {
                let fit = peer(&x, &y, &t, &reml(penalty)).unwrap();
                let error = largest_error(&t, &fit.beta, truth);
                assert!(error < 0.15, "{m} points, slope {slope}: {error}");
            }
        }
    }
}
