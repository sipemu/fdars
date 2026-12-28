//! Curvature penalty of `peer` and `lpeer`, `fosr` with a very large penalty and the smoother of `fast_fmm` (GH #173).

use fdars_core::famm::{fast_fmm, fast_fmm_with_argvals, FastFmmConfig};
use fdars_core::function_on_scalar::fosr;
use fdars_core::matrix::FdMatrix;
use fdars_core::peer::{lpeer, peer, LambdaChoice, PeerConfig, PeerPenalty};
use fdars_core::FdarError;
use std::f64::consts::PI;

fn grid(m: usize) -> Vec<f64> {
    (0..m).map(|j| j as f64 / (m - 1) as f64).collect()
}

fn uneven(m: usize) -> Vec<f64> {
    grid(m).iter().map(|u| 0.5 * u * (1.0 + u)).collect()
}

/// Reproducible values in (-1, 1).
fn noise(i: usize, k: usize) -> f64 {
    let mut z = (i as u64 * 1009 + k as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 52) as f64 - 1.0
}

fn curves(n: usize, t: &[f64], f: impl Fn(usize, f64) -> f64) -> FdMatrix {
    let values = t.iter().flat_map(|&t| (0..n).map(move |i| (i, t)));
    FdMatrix::from_column_major(values.map(|(i, t)| f(i, t)).collect(), n, t.len()).unwrap()
}

/// Value at `q` by linear interpolation.
fn at(t: &[f64], v: &[f64], q: f64) -> f64 {
    let j = t.partition_point(|x| *x < q).clamp(1, t.len() - 1);
    v[j - 1] + (q - t[j - 1]) / (t[j] - t[j - 1]) * (v[j] - v[j - 1])
}

// ---------------------------------------------------------------------------
// peer and lpeer
// ---------------------------------------------------------------------------

const N: usize = 80;

fn curve(i: usize, t: f64) -> f64 {
    (0..6)
        .map(|k| noise(i, k) * (k as f64 * (PI * t + 1.0)).cos())
        .sum()
}

/// `∫ x_i β` for β(t) = sin(2πt) + t, with a little noise, and a level per subject.
fn responses(level: f64) -> (Vec<f64>, Vec<usize>) {
    let subjects: Vec<usize> = (0..N).map(|i| i / 8).collect();
    let steps = 2000;
    let integral = |i: usize| -> f64 {
        let f = |t: f64| curve(i, t) * ((2.0 * PI * t).sin() + t);
        (0..steps)
            .map(|k| f((k as f64 + 0.5) / steps as f64))
            .sum::<f64>()
            / steps as f64
    };
    let y = (0..N).map(|i| integral(i) + 0.05 * noise(i, 77) + level * noise(subjects[i], 5000));
    (y.collect(), subjects)
}

fn config(penalty: PeerPenalty, lambda: LambdaChoice) -> PeerConfig {
    let mut config = PeerConfig::default();
    config.penalty = penalty;
    config.lambda = lambda;
    config
}

/// Largest difference between grids at some points, for `peer` and `lpeer`.
fn spread(penalty: &PeerPenalty, lambda: &LambdaChoice) -> (f64, f64) {
    let config = config(penalty.clone(), lambda.clone());
    let (y, _) = responses(0.0);
    let (ys, subjects) = responses(0.5);
    let mut values = Vec::new();
    for t in [grid(51), grid(141), uneven(101)] {
        let x = curves(N, &t, curve);
        let one = peer(&x, &y, &t, &config).unwrap().beta;
        let two = lpeer(&x, &ys, &t, &subjects, &config).unwrap().beta;
        let points = [0.1, 0.25, 0.5, 0.75, 0.9];
        values.push((
            points.map(|q| at(&t, &one, q)),
            points.map(|q| at(&t, &two, q)),
        ));
    }
    let mut largest = (0.0_f64, 0.0_f64);
    for v in &values[1..] {
        for k in 0..5 {
            largest.0 = largest.0.max((v.0[k] - values[0].0[k]).abs());
            largest.1 = largest.1.max((v.1[k] - values[0].1[k]).abs());
        }
    }
    largest
}

#[test]
fn curvature_penalty_gives_the_same_function_on_every_grid() {
    for lambda in [
        LambdaChoice::Fixed(1e-4),
        LambdaChoice::Gcv,
        LambdaChoice::Reml,
    ] {
        let (one, two) = spread(&PeerPenalty::Curvature, &lambda);
        assert!(one < 0.01, "peer, {lambda:?}: {one}");
        assert!(two < 0.03, "lpeer, {lambda:?}: {two}");
    }
    // The differences of neighbouring points do not.
    let default = spread(&PeerPenalty::default(), &LambdaChoice::Fixed(1.0));
    assert!(default.0 > 0.1 && default.1 > 0.5, "{default:?}");
}

/// The minimiser of `Σ (y_i − ȳ − ∫ x_i β)² + λ ∫ β''²` from a dense solution on a grid that is even.
#[test]
fn curvature_penalty_solves_the_normal_equations() {
    let (m, lambda) = (13, 1e-3);
    let t = grid(m);
    let h = 1.0 / 12.0;
    let (y, _) = responses(0.0);
    let x = curves(N, &t, curve);
    let fit = peer(
        &x,
        &y,
        &t,
        &config(PeerPenalty::Curvature, LambdaChoice::Fixed(lambda)),
    )
    .unwrap();
    // Gradient of the criterion, with Simpson's rule for the first integral.
    let w: Vec<f64> = (0..m)
        .map(|j| {
            h / 3.0
                * if j == 0 || j == m - 1 {
                    1.0
                } else if j % 2 == 1 {
                    4.0
                } else {
                    2.0
                }
        })
        .collect();
    let second: Vec<f64> = fit
        .beta
        .windows(3)
        .map(|b| (b[0] - 2.0 * b[1] + b[2]) / (h * h))
        .collect();
    let cell = |i: usize| if i == 0 || i == m - 3 { 1.5 * h } else { h };
    for j in 0..m {
        let mean = (0..N).map(|i| x[(i, j)]).sum::<f64>() / N as f64;
        let data: f64 = (0..N)
            .map(|i| (x[(i, j)] - mean) * w[j] * (y[i] - fit.fitted_values[i]))
            .sum();
        let mut penalty = 0.0;
        for (i, s) in second.iter().enumerate() {
            let c = if j == i + 1 {
                -2.0
            } else if j == i || j == i + 2 {
                1.0
            } else {
                0.0
            };
            penalty += lambda * cell(i) * s * c / (h * h);
        }
        assert!((data - penalty).abs() < 1e-8, "{j}: {data} {penalty}");
    }
}

#[test]
fn a_large_curvature_penalty_gives_a_straight_line_in_t() {
    let (y, _) = responses(0.0);
    for t in [grid(201), uneven(101)] {
        let x = curves(N, &t, curve);
        let mut last: Option<Vec<f64>> = None;
        for lambda in [1e8, 1e14] {
            let config = config(PeerPenalty::Curvature, LambdaChoice::Fixed(lambda));
            let fit = peer(&x, &y, &t, &config).unwrap();
            assert!(
                (fit.effective_df - 2.0).abs() < 1e-6,
                "{}",
                fit.effective_df
            );
            let (a, b) = (fit.beta[0], fit.beta[t.len() - 1]);
            for (t, v) in t.iter().zip(&fit.beta) {
                assert!((v - a - (b - a) * t).abs() < 1e-6, "{v}");
            }
            if let Some(last) = last {
                assert!((last[0] - a).abs() < 1e-6);
            }
            last = Some(fit.beta);
        }
    }
}

#[test]
fn selection_with_the_curvature_penalty_does_not_depend_on_the_units() {
    let t = grid(51);
    let (y, _) = responses(0.0);
    for lambda in [LambdaChoice::Gcv, LambdaChoice::Reml] {
        let config = config(PeerPenalty::Curvature, lambda);
        let expected = peer(&curves(N, &t, curve), &y, &t, &config).unwrap();
        for (a, b) in [(1000.0, 1.0), (1.0, 100.0), (1e-6, 1e-4)] {
            let x = curves(N, &t, |i, t| a * curve(i, t));
            let scaled: Vec<f64> = t.iter().map(|t| b * t).collect();
            let fit = peer(&x, &y, &scaled, &config).unwrap();
            for (v, e) in fit.beta.iter().zip(&expected.beta) {
                assert!((v * a * b - e).abs() < 1e-5, "{a} {b}: {} {e}", v * a * b);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// fosr
// ---------------------------------------------------------------------------

/// The coefficient of a straight line was off by up to 0.016, and from about 1e16 the fit failed.
#[test]
fn fosr_keeps_straight_lines_with_any_penalty() {
    let n = 30;
    let z = curves(n, &[0.0, 1.0], |i, t| noise(i, 500 + t as usize));
    for m in [3, 101, 1001] {
        let t = grid(m);
        let y = curves(n, &t, |i, t| {
            t.cos() + z[(i, 0)] * (1.0 + 2.0 * t) + z[(i, 1)] * (1.0 - 3.0 * t)
        });
        for lambda in [1e3, 1e6, 1e8, 1e12, 1e15, 1e20, 1e100] {
            let fit = fosr(&y, &z, lambda).unwrap();
            for (j, t) in t.iter().enumerate() {
                let error = (fit.beta[(0, j)] - 1.0 - 2.0 * t)
                    .abs()
                    .max((fit.beta[(1, j)] - 1.0 + 3.0 * t).abs());
                assert!(error < 1e-8, "{m} points, lambda {lambda}: {error}");
            }
        }
    }
}

/// Both forms of the system agree where the normal equations are still accurate.
#[test]
fn fosr_is_continuous_where_the_form_of_the_system_changes() {
    let (n, m) = (30, 41);
    let t = grid(m);
    let z = curves(n, &[0.0], |i, _| noise(i, 500));
    let y = curves(n, &t, |i, t| {
        z[(i, 0)] * (5.0 * t).sin() + 0.3 * noise(i, (t * 997.0) as usize)
    });
    let size: f64 = {
        let mean = (0..n).map(|i| z[(i, 0)]).sum::<f64>() / n as f64;
        (0..n).map(|i| (z[(i, 0)] - mean).powi(2)).sum()
    };
    let fit = |factor: f64| fosr(&y, &z, factor * size * 1e6).unwrap();
    let (below, above) = (fit(1.0 - 1e-9), fit(1.0 + 1e-9));
    for j in 0..m {
        assert!((below.beta[(0, j)] - above.beta[(0, j)]).abs() < 1e-7);
        assert!((below.beta_se[(0, j)] / above.beta_se[(0, j)] - 1.0).abs() < 1e-6);
    }
    assert!((below.gcv / above.gcv - 1.0).abs() < 1e-7);
}

// ---------------------------------------------------------------------------
// fast_fmm
// ---------------------------------------------------------------------------

/// Curves of 10 subjects with a covariate whose effect is a peak of height 1 at t = 0.5.
fn peak_data(t: &[f64]) -> (FdMatrix, Vec<usize>, FdMatrix) {
    let n = 60;
    let z = curves(n, &[0.0], |i, _| noise(i, 900));
    let peak = |t: f64| (-((t - 0.5) / 0.06).powi(2)).exp();
    let y = curves(n, t, |i, t| {
        z[(i, 0)] * peak(t) + noise(i / 6, 4) * (1.0 + t) + 0.001 * curve(i, t)
    });
    (y, (0..n).map(|i| i / 6).collect(), z)
}

#[test]
fn fast_fmm_smooths_over_a_width_in_units_of_t() {
    let config = FastFmmConfig {
        smooth_window: 5,
        ..FastFmmConfig::default()
    };
    // Mean of the peak over [0.4, 0.6] and, at the end of the domain, over [0, 0.1].
    let mean = |a: f64, b: f64| {
        let f = |t: f64| (-((t - 0.5) / 0.06).powi(2)).exp();
        (0..1000)
            .map(|k| f(a + (b - a) * (k as f64 + 0.5) / 1000.0))
            .sum::<f64>()
            / 1000.0
    };
    let mut heights = Vec::new();
    for t in [grid(51), grid(401), uneven(101)] {
        let (y, subjects, z) = peak_data(&t);
        let fit = fast_fmm_with_argvals(&y, &subjects, &t, Some(&z), 0.2, &config).unwrap();
        let beta: Vec<f64> = (0..t.len()).map(|j| fit.beta_matrix[(0, j)]).collect();
        for (q, expected) in [
            (0.5, mean(0.4, 0.6)),
            (0.4, mean(0.3, 0.5)),
            (0.0, mean(0.0, 0.1)),
        ] {
            let found = at(&t, &beta, q);
            assert!(
                (found - expected).abs() < 0.01,
                "at {q}: {found} {expected}"
            );
        }
        let old = fast_fmm(&y, &subjects, Some(&z), &config).unwrap();
        let old: Vec<f64> = (0..t.len()).map(|j| old.beta_matrix[(0, j)]).collect();
        heights.push(at(&t, &old, 0.5));
    }
    // 5 points are a tenth of the coarse grid, and a hundredth of the fine one.
    assert!(heights[1] - heights[0] > 0.1, "{heights:?}");
}

#[test]
fn fast_fmm_without_smoothing_is_the_same_in_both_forms() {
    let t = uneven(21);
    let (y, subjects, z) = peak_data(&t);
    let config = FastFmmConfig {
        smooth_window: 1,
        ..FastFmmConfig::default()
    };
    let old = fast_fmm(&y, &subjects, Some(&z), &config).unwrap();
    let new = fast_fmm_with_argvals(&y, &subjects, &t, Some(&z), 0.0, &config).unwrap();
    assert_eq!(old, new);
}

#[test]
fn fast_fmm_checks_its_input() {
    let t = grid(11);
    let (y, subjects, z) = peak_data(&t);
    let config = FastFmmConfig::default();
    for width in [-0.1, f64::NAN, f64::INFINITY] {
        let result = fast_fmm_with_argvals(&y, &subjects, &t, Some(&z), width, &config);
        assert!(matches!(
            result,
            Err(FdarError::InvalidParameter {
                parameter: "smooth_width",
                ..
            })
        ));
    }
    assert!(fast_fmm_with_argvals(&y, &subjects, &t[1..], None, 0.1, &config).is_err());
    let mut repeated = t.clone();
    repeated[4] = repeated[3];
    assert!(fast_fmm_with_argvals(&y, &subjects, &repeated, None, 0.1, &config).is_err());
    // Too few rows panicked.
    for rows in [0, 5, 61] {
        let short = FdMatrix::zeros(rows, 1);
        for result in [
            fast_fmm(&y, &subjects, Some(&short), &config),
            fast_fmm_with_argvals(&y, &subjects, &t, Some(&short), 0.1, &config),
        ] {
            assert!(matches!(
                result,
                Err(FdarError::InvalidDimension {
                    parameter: "covariates",
                    ..
                })
            ));
        }
    }
}
