//! Elastic regression does not depend on the units of the response, NaN stays visible in explanations
//! and scores, and rounding errors are not taken for data (GH #168).

use fdars_core::elastic_pcr_attribution;
use fdars_core::elastic_regression::{
    elastic_pcr, elastic_regression, scalar_on_shape, ElasticRegressionResult, IndexMethod,
    PcaMethod, ScalarOnShapeConfig,
};
use fdars_core::explain::{conditional_permutation_importance, fpc_permutation_importance};
use fdars_core::explain_generic::generic_conditional_permutation_importance;
use fdars_core::inference::two_sample_mean_test;
use fdars_core::matrix::FdMatrix;
use fdars_core::outliers::{sequential_transform_outliers, SeqTransform, SeqTransformConfig};
use fdars_core::scalar_on_function::fregre_lm;
use fdars_core::scoring::functional_explained_variance;
use fdars_core::smooth_basis::smooth_monotone;

/// Deterministic values in (-1, 1) without structure.
fn noise(i: usize, k: usize) -> f64 {
    let v = ((i * 97 + k * 389 + 1) as f64 * 12.9898).sin() * 43758.5453;
    2.0 * (v - v.floor()) - 1.0
}

fn grid(m: usize) -> Vec<f64> {
    (0..m).map(|j| j as f64 / (m - 1) as f64).collect()
}

fn matrix(n: usize, m: usize, f: impl Fn(usize, usize) -> f64) -> FdMatrix {
    let mut x = FdMatrix::zeros(n, m);
    for i in 0..n {
        for j in 0..m {
            x[(i, j)] = f(i, j);
        }
    }
    x
}

/// Curves with random phase, and responses from 5 to 16 that depend on their amplitude.
fn elastic_sample(n: usize, shift: usize) -> (FdMatrix, Vec<f64>, Vec<f64>) {
    let t = grid(25);
    let amplitude = |i: usize| 1.25 + 0.75 * (1.7 * (i + shift) as f64).sin();
    let x = matrix(n, 25, |i, j| {
        let u = (i + shift) as f64;
        let s = t[j].powf(1.0 + 0.4 * (2.9 * u + 0.4).sin());
        amplitude(i) * (6.0 * s).sin() + 0.3 * u.cos() * s
    });
    let y = (0..n)
        .map(|i| 5.0 + 2.75 * amplitude(i).powi(2) + 0.1 * (5.3 * (i + shift) as f64).sin())
        .collect();
    (x, y, t)
}

fn scaled(y: &[f64], c: f64) -> Vec<f64> {
    y.iter().map(|v| v * c).collect()
}

/// `b = factor * a` up to `tolerance` times the largest value.
#[track_caller]
fn assert_scaled(a: &[f64], b: &[f64], factor: f64, tolerance: f64) {
    assert_eq!(a.len(), b.len());
    let size = a.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    for (p, q) in a.iter().zip(b) {
        let error = (p - q / factor).abs();
        assert!(error <= tolerance * size, "{p} {} {factor}", q / factor);
    }
}

#[test]
fn elastic_regression_does_not_depend_on_the_units_of_y() {
    for shift in [0, 100] {
        let (x, y, t) = elastic_sample(10, shift);
        for lambda in [0.0, 1e-2] {
            let fit = |c: f64| -> ElasticRegressionResult {
                elastic_regression(&x, &scaled(&y, c), &t, 8, lambda, 5, 1e-4).unwrap()
            };
            let base = fit(1.0);
            for c in [1e-12, 1e-6, 1e-3, 1e3] {
                let other = fit(c);
                assert_eq!(base.n_iter, other.n_iter);
                assert_scaled(&base.beta, &other.beta, c, 1e-9);
                assert_scaled(&[base.alpha], &[other.alpha], c, 1e-9);
                assert_scaled(&base.fitted_values, &other.fitted_values, c, 1e-9);
                assert_scaled(base.gammas.as_slice(), other.gammas.as_slice(), 1.0, 1e-9);
            }
        }
    }
}

/// The squares of these responses overflow, but not the coefficients.
#[test]
fn elastic_regression_has_finite_coefficients_for_huge_responses() {
    let (x, y, t) = elastic_sample(10, 0);
    let base = elastic_regression(&x, &y, &t, 8, 1e-2, 5, 1e-4).unwrap();
    let huge = elastic_regression(&x, &scaled(&y, 1e160), &t, 8, 1e-2, 5, 1e-4).unwrap();
    assert_scaled(&base.beta, &huge.beta, 1e160, 1e-9);
    assert_scaled(&base.fitted_values, &huge.fitted_values, 1e160, 1e-9);
}

/// The link of these index methods has a scale of its own. That of `Identity` has none.
#[test]
fn scalar_on_shape_with_a_fitted_link_does_not_depend_on_the_units_of_y() {
    let (x, y, t) = elastic_sample(10, 0);
    for method in [
        IndexMethod::Polynomial(1),
        IndexMethod::Polynomial(2),
        IndexMethod::NadarayaWatson(0.2),
    ] {
        let mut config = ScalarOnShapeConfig::default();
        config.index_method = method;
        config.max_iter_outer = 3;
        config.max_iter_inner = 4;
        let base = scalar_on_shape(&x, &y, &t, &config).unwrap();
        for c in [1e-9, 1e3] {
            let other = scalar_on_shape(&x, &scaled(&y, c), &t, &config).unwrap();
            assert_scaled(&base.beta, &other.beta, 1.0, 1e-9);
            assert_scaled(&base.fitted_values, &other.fitted_values, c, 1e-9);
        }
    }
}

#[test]
fn conditional_permutation_importance_is_nan_for_curves_with_nan() {
    let (n, m) = (60, 15);
    let t = grid(m);
    let x = matrix(n, m, |i, j| {
        (0..4)
            .map(|k| noise(i, k) * ((k + 1) as f64 * 1.7 * t[j] + k as f64).sin())
            .sum()
    });
    let y: Vec<f64> = (0..n)
        .map(|i| x[(i, 3)] - x[(i, 9)] + 0.1 * noise(i, 9))
        .collect();
    let fit = fregre_lm(&x, &y, None, 3).unwrap();
    for spoiled in [vec![5], (0..n).step_by(3).collect(), (0..n).collect()] {
        let mut bad = x.clone();
        for i in spoiled {
            bad[(i, 7)] = f64::NAN;
        }
        // The neighbouring function shows what is expected.
        let plain = fpc_permutation_importance(&fit, &bad, &y, 3, 1).unwrap();
        assert!(plain.importance.iter().all(|v| v.is_nan()));
        for result in [
            conditional_permutation_importance(&fit, &bad, &y, None, 4, 3, 1).unwrap(),
            generic_conditional_permutation_importance(&fit, &bad, &y, None, 4, 3, 1).unwrap(),
        ] {
            assert!(result.baseline_metric.is_nan());
            assert!(result.importance.iter().all(|v| v.is_nan()));
            assert!(result.permuted_metric.iter().all(|v| v.is_nan()));
            assert!(result.unconditional_importance.iter().all(|v| v.is_nan()));
        }
    }
}

#[test]
fn elastic_attribution_is_nan_for_a_response_with_nan() {
    let (x, y, t) = elastic_sample(12, 0);
    for method in [PcaMethod::Vertical, PcaMethod::Horizontal, PcaMethod::Joint] {
        let fit = elastic_pcr(&x, &y, &t, 2, method, 0.0, 3, 1e-3).unwrap();
        for bad in [f64::NAN, f64::INFINITY] {
            let mut y = y.clone();
            y[4] = bad;
            let r = elastic_pcr_attribution(&fit, &y, 2, 5, 1).unwrap();
            // A component that is not in the model has the importance 0 for all responses.
            assert_eq!(
                r.amplitude_importance.is_nan(),
                method != PcaMethod::Horizontal
            );
            assert_eq!(r.phase_importance.is_nan(), method != PcaMethod::Vertical);
        }
    }
}

#[test]
fn functional_explained_variance_is_nan_for_values_that_are_not_finite() {
    let t = grid(11);
    let truth = matrix(3, 11, |i, j| (3.0 * t[j] + i as f64).sin());
    let near = matrix(3, 11, |i, j| 0.9 * truth[(i, j)]);
    let score = |a: &FdMatrix, b: &FdMatrix| functional_explained_variance(a, b, &t).unwrap();
    assert!((score(&truth, &near) - 0.99).abs() < 1e-12);
    for bad in [f64::NAN, f64::INFINITY] {
        let mut spoiled = truth.clone();
        spoiled[(1, 4)] = bad;
        assert!(score(&spoiled, &near).is_nan());
        assert!(score(&spoiled, &spoiled).is_nan());
        assert!(score(&near, &spoiled).is_nan());
        // Constant true curves have a rule of their own.
        assert!(score(&matrix(3, 11, |_, _| 0.7), &spoiled).is_nan());
    }
    // The squares overflow, so the score is not known.
    let huge = |x: &FdMatrix| matrix(3, 11, |i, j| 1e160 * x[(i, j)]);
    assert!(score(&huge(&truth), &huge(&near)).is_nan());
}

/// Least squares of `a + b exp(ct)`, the limit of the monotone smoother for a large penalty.
fn exponential_fit(t: &[f64], y: &[f64]) -> (f64, Vec<f64>) {
    let fit = |c: f64| -> (f64, Vec<f64>) {
        let e: Vec<f64> = t.iter().map(|s| (c * s).exp()).collect();
        let n = t.len() as f64;
        let (me, my) = (e.iter().sum::<f64>() / n, y.iter().sum::<f64>() / n);
        let sey: f64 = e.iter().zip(y).map(|(e, y)| (e - me) * (y - my)).sum();
        let see: f64 = e.iter().map(|e| (e - me).powi(2)).sum();
        let f: Vec<f64> = e.iter().map(|e| my + sey / see * (e - me)).collect();
        (y.iter().zip(&f).map(|(y, f)| (y - f).powi(2)).sum(), f)
    };
    // Golden-section search; c = 0 (a line) is not needed for these data.
    let (mut lo, mut hi) = (0.05, 8.0);
    for _ in 0..200 {
        let (a, b) = (hi - 0.618034 * (hi - lo), lo + 0.618034 * (hi - lo));
        if fit(a).0 < fit(b).0 {
            hi = b;
        } else {
            lo = a;
        }
    }
    fit(0.5 * (lo + hi))
}

#[test]
fn smooth_monotone_reports_convergence_for_a_large_penalty() {
    let t = grid(41);
    for k in 0..3 {
        let y: Vec<f64> = (0..41)
            .map(|i| t[i] * t[i] + 0.3 * k as f64 * t[i] + 0.03 * noise(i, k))
            .collect();
        let (sse, expected) = exponential_fit(&t, &y);
        for nbasis in [6, 8] {
            for lambda in [1e2, 1e3, 1e4, 1e5] {
                let fit = smooth_monotone(&y, &t, nbasis, 4, lambda, 60).unwrap();
                assert!(fit.converged, "{k} {nbasis} {lambda}");
                let s: f64 = y
                    .iter()
                    .zip(&fit.fitted)
                    .map(|(y, f)| (y - f).powi(2))
                    .sum();
                assert!((s / sse - 1.0).abs() < 1e-3, "{s} {sse}");
                if lambda > 5e4 {
                    assert_scaled(&expected, &fit.fitted, 1.0, 1e-4);
                }
                // The first iterations are not at the minimum.
                for max_iter in 1..4 {
                    let early = smooth_monotone(&y, &t, nbasis, 4, lambda, max_iter).unwrap();
                    assert!(!early.converged, "{k} {nbasis} {lambda} {max_iter}");
                }
            }
        }
    }
}

/// The plain steps stay near a constant for these data. Damped steps reach the minimum (GH #172), and a fit that has
/// not reached it is not reported as converged.
#[test]
fn smooth_monotone_reports_no_convergence_for_a_fit_that_is_stuck() {
    let t = grid(41);
    for (k, lambda) in [(2, 0.0), (17, 1e-6)] {
        let y: Vec<f64> = (0..41)
            .map(|i| 1.0 / (1.0 + (-10.0 * (t[i] - 0.5)).exp()) + 0.05 * noise(i, k))
            .collect();
        let sse = |max_iter: usize| {
            let fit = smooth_monotone(&y, &t, 6, 4, lambda, max_iter).unwrap();
            let s: f64 = y
                .iter()
                .zip(&fit.fitted)
                .map(|(y, f)| (y - f).powi(2))
                .sum();
            (s, fit.converged)
        };
        let minimum = sse(5000).0;
        assert!(sse(100).0 < 1.001 * minimum);
        let (early, converged) = sse(10);
        assert!(early > 5.0 * minimum);
        assert!(!converged);
    }
}

/// Curves of rank 2: further components have no variance and add nothing to the statistic.
#[test]
fn mean_test_ignores_components_without_variance() {
    let t = grid(15);
    let sample = |n: usize, first: usize, unit: f64, level: f64| {
        matrix(n, 15, |i, j| {
            let (a, b) = (noise(i + first, 1), noise(i + first, 2));
            level + unit * (a * (3.0 * t[j]).sin() + b * (5.0 * t[j]).cos())
        })
    };
    let statistic = |unit: f64, level: f64, ncomp: usize| {
        let (a, b) = (sample(12, 0, unit, level), sample(14, 30, unit, level));
        two_sample_mean_test(&a, &b, &t, ncomp).unwrap().statistic
    };
    let expected = statistic(1.0, 0.0, 2);
    for ncomp in [3, 6, 10] {
        for unit in [1e-9, 1e-3, 1.0, 1e3, 1e6, 1e9, 1e12] {
            let s = statistic(unit, 0.0, ncomp);
            assert!((s / expected - 1.0).abs() < 1e-10, "{unit} {ncomp} {s}");
        }
        // Here the curves themselves are only known to 1e-10 and 1e-7.
        for (level, tolerance) in [(1e6, 1e-9), (1e9, 1e-6)] {
            let s = statistic(1.0, level, ncomp);
            assert!(
                (s / expected - 1.0).abs() < tolerance,
                "{level} {ncomp} {s}"
            );
        }
    }
}

#[test]
fn sequential_transform_does_not_normalise_rounding_errors() {
    let steps = [SeqTransform::T1, SeqTransform::T2];
    let run =
        |x: &FdMatrix| sequential_transform_outliers(x, &steps, SeqTransformConfig::default());
    for level in [0.0, 0.1, 0.7, 1234.567, 1e5 + 0.1, 1e9 + 0.7] {
        let wave = |i: usize, j: usize| (0.3 * j as f64 + 0.1 * i as f64).sin();
        let with_constant = matrix(12, 20, |i, j| level + if i == 3 { 0.0 } else { wave(i, j) });
        assert!(run(&with_constant).is_err(), "{level}");
        assert!(run(&matrix(12, 20, |i, j| level + wave(i, j))).is_ok());
    }
}

#[test]
fn sequential_transform_normalises_small_curves() {
    let steps = [SeqTransform::T2];
    let run = |unit: f64| {
        let x = matrix(12, 20, |i, j| {
            unit * if i == 5 {
                (4.0 * j as f64).sin()
            } else {
                1.0 + 0.02 * noise(i, j)
            }
        });
        sequential_transform_outliers(&x, &steps, SeqTransformConfig::default()).unwrap()
    };
    assert_eq!(run(1.0).union_outliers, vec![5]);
    assert_eq!(run(1e-18), run(1.0));
}
