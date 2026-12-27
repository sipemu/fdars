//! GH #174: the elastic regressions do not depend on the number of points, the length of the domain or
//! the size of the curves, and `elastic_logistic` reaches the minimum of its criterion.
//!
//! References: the optimality conditions of the criterion, a separate optimiser, closed forms, and the
//! same curves in other units.

use fdars_core::alignment::elastic_align_pair;
use fdars_core::elastic_regression::{
    elastic_logistic, elastic_multinomial, elastic_regression, scalar_on_shape,
    ElasticLogisticResult, IndexMethod, ScalarOnShapeConfig,
};
use fdars_core::helpers::simpsons_weights;
use fdars_core::matrix::FdMatrix;

const N: usize = 12;

fn even(m: usize, start: f64, length: f64) -> Vec<f64> {
    let step = |j: usize| start + length * j as f64 / (m - 1) as f64;
    (0..m).map(step).collect()
}

fn bump(s: f64, centre: f64, width: f64) -> f64 {
    (-((s - centre) / width).powi(2)).exp()
}

/// Two peaks with random heights and phase; in class 1 the first one tends to be higher.
fn curves(m: usize) -> FdMatrix {
    let mut x = FdMatrix::zeros(N, m);
    for i in 0..N {
        let a = i as f64;
        let class = f64::from(labels()[i]);
        let first = 1.0 + 0.3 * class + 0.2 * (a * 2.4).sin();
        let second = 0.6 * (1.0 - 0.3 * class + 0.2 * (a * 3.1).cos());
        for (j, s) in even(m, 0.0, 1.0).into_iter().enumerate() {
            let warped = s + 0.6 * (a * 1.7).sin() * s * (1.0 - s);
            x[(i, j)] = first * bump(warped, 0.3, 0.12) + second * bump(warped, 0.72, 0.13);
        }
    }
    x
}

fn labels() -> Vec<i8> {
    (0..N).map(|i| if i % 2 == 0 { 1 } else { -1 }).collect()
}

fn times(x: &FdMatrix, factor: f64) -> FdMatrix {
    let (n, m) = x.shape();
    FdMatrix::from_column_major(scaled(x.as_slice(), factor), n, m).unwrap()
}

fn scaled(values: &[f64], factor: f64) -> Vec<f64> {
    values.iter().map(|v| v * factor).collect()
}

fn rms(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    let sum: f64 = a.iter().zip(b).map(|(x, y)| (x - y).powi(2)).sum();
    (sum / a.len() as f64).sqrt()
}

fn relative_rms(a: &[f64], b: &[f64]) -> f64 {
    rms(a, b) / rms(b, &vec![0.0; b.len()])
}

fn logistic(x: &FdMatrix, t: &[f64], lambda: f64, max_iter: usize) -> ElasticLogisticResult {
    elastic_logistic(x, &labels(), t, 10, lambda, max_iter, 1e-4).unwrap()
}

// ─── Logistic regression ────────────────────────────────────────────────────

/// The accuracy was 1.0, 0.75 and 0.63 with 31, 61 and 121 points in one data set.
#[test]
fn logistic_fit_does_not_depend_on_the_number_of_points() {
    let probabilities = |lambda: f64, m: usize| {
        let fit = logistic(&curves(m), &even(m, 0.0, 1.0), lambda, 6);
        assert_eq!(fit.accuracy, 1.0, "lambda {lambda}, {m} points");
        (fit.probabilities, fit.loss)
    };
    for lambda in [0.0, 0.1] {
        let (fine, loss_fine) = probabilities(lambda, 91);
        for m in [31, 61] {
            let (p, loss) = probabilities(lambda, m);
            let error = rms(&p, &fine);
            assert!(error < 0.015, "lambda {lambda}, {m} points: {error}");
            let error = (loss - loss_fine).abs();
            assert!(error < 0.02, "lambda {lambda}, {m} points: loss {error}");
        }
    }
}

#[test]
fn logistic_fit_does_not_depend_on_the_unit_of_time() {
    let x = curves(41);
    for lambda in [0.0, 0.1] {
        let unit = logistic(&x, &even(41, 0.0, 1.0), lambda, 6);
        for (start, length) in [(10.0, 4.0), (0.0, 1e-6), (0.0, 1e3), (1.7e9, 86_400.0)] {
            let fit = logistic(&x, &even(41, start, length), lambda, 6);
            // The integral of q * beta has no unit of time, and q has the unit 1 / sqrt(time).
            let error = relative_rms(&scaled(&fit.beta, length.sqrt()), &unit.beta);
            assert!(error < 1e-6, "[{start}, +{length}]: beta {error}");
            assert!((fit.alpha - unit.alpha).abs() < 1e-6 * unit.alpha.abs().max(1.0));
            assert!(rms(&fit.probabilities, &unit.probabilities) < 1e-8);
        }
    }
}

#[test]
fn logistic_fit_without_penalty_does_not_depend_on_the_size_of_the_curves() {
    let (x, t) = (curves(41), even(41, 0.0, 1.0));
    let unit = logistic(&x, &t, 0.0, 6);
    for factor in [1e-20, 1e-6, 1e6, 1e20] {
        let fit = logistic(&times(&x, factor), &t, 0.0, 6);
        let error = relative_rms(&scaled(&fit.beta, factor.sqrt()), &unit.beta);
        assert!(error < 1e-6, "times {factor}: beta {error}");
        assert!(rms(&fit.probabilities, &unit.probabilities) < 1e-8);
    }
}

/// Setting the derivative of the criterion to 0 gives `lambda * beta(t) = mean_i y_i r_i q_i(t)` at each
/// point and `mean_i y_i r_i = 0`, where `r_i` is the probability of the wrong class.
#[test]
fn logistic_fit_is_stationary_for_the_returned_warps() {
    let (x, y, t) = (curves(41), labels(), even(41, 0.0, 2.0));
    for lambda in [0.003, 0.1, 5.0] {
        // One iteration does not converge, forty do.
        for max_iter in [1, 40] {
            let fit = logistic(&x, &t, lambda, max_iter);
            let wrong: Vec<f64> = (0..N)
                .map(|i| match y[i] {
                    1 => 1.0 - fit.probabilities[i],
                    _ => -fit.probabilities[i],
                })
                .collect();
            assert!(wrong.iter().sum::<f64>().abs() < 1e-9);
            let from_condition: Vec<f64> = (0..41)
                .map(|j| {
                    let terms = (0..N).map(|i| wrong[i] * fit.aligned_srsfs[(i, j)]);
                    terms.sum::<f64>() / (N as f64 * lambda)
                })
                .collect();
            let error = relative_rms(&fit.beta, &from_condition);
            assert!(error < 1e-7, "lambda {lambda}, {max_iter}: {error}");
        }
    }
}

/// Accelerated gradient descent on the values of beta, which shares no code with the fit.
fn minimise(q: &FdMatrix, y: &[i8], w: &[f64], lambda: f64) -> (f64, Vec<f64>, f64) {
    let (n, m) = q.shape();
    let eta =
        |a: f64, b: &[f64], i: usize| a + (0..m).map(|j| q[(i, j)] * b[j] * w[j]).sum::<f64>();
    let size: f64 = (0..n)
        .map(|i| 1.0 + (0..m).map(|j| w[j] * q[(i, j)].powi(2)).sum::<f64>())
        .fold(0.0, f64::max);
    let step = 1.0 / (0.25 * size + lambda);
    let (mut a, mut b) = (0.0, vec![0.0; m]);
    let (mut a_old, mut b_old) = (a, b.clone());
    for k in 0..20_000 {
        let momentum = (k as f64 / (k as f64 + 3.0)).min(0.98);
        let a_try = a + momentum * (a - a_old);
        let b_try: Vec<f64> = b
            .iter()
            .zip(&b_old)
            .map(|(u, v)| u + momentum * (u - v))
            .collect();
        let slope: Vec<f64> = (0..n)
            .map(|i| {
                let l = f64::from(y[i]);
                -l / (1.0 + (l * eta(a_try, &b_try, i)).exp()) / n as f64
            })
            .collect();
        (a_old, b_old) = (a, b);
        a = a_try - step * slope.iter().sum::<f64>();
        // The gradient in the space of functions, not of the values at the points.
        b = (0..m)
            .map(|j| {
                let g: f64 = (0..n).map(|i| slope[i] * q[(i, j)]).sum();
                b_try[j] - step * (g + lambda * b_try[j])
            })
            .collect();
    }
    let loss = (0..n).map(|i| (1.0 + (-f64::from(y[i]) * eta(a, &b, i)).exp()).ln());
    let penalty: f64 = (0..m).map(|j| w[j] * b[j] * b[j]).sum();
    let value = loss.sum::<f64>() / n as f64 + 0.5 * lambda * penalty;
    (a, b, value)
}

#[test]
fn logistic_fit_agrees_with_a_separate_optimiser() {
    let (x, y, t) = (curves(31), labels(), even(31, 0.0, 1.0));
    for lambda in [0.05, 0.5] {
        let fit = logistic(&x, &t, lambda, 3);
        let (alpha, beta, value) = minimise(&fit.aligned_srsfs, &y, &simpsons_weights(&t), lambda);
        assert!((fit.alpha - alpha).abs() < 1e-6, "{} {alpha}", fit.alpha);
        assert!(relative_rms(&fit.beta, &beta) < 1e-6);
        assert!((fit.loss - value).abs() < 1e-10, "{} {value}", fit.loss);
    }
}

/// With 2 points the only warp is the identity and `q` is a number, so without a penalty this is a
/// logistic regression on one covariate. The classes overlap.
#[test]
fn logistic_fit_without_penalty_is_the_maximum_likelihood_if_it_exists() {
    let q: [f64; 8] = [-2.0, -1.2, -0.4, 0.1, 0.5, 0.9, 1.6, 2.2];
    let y = [-1_i8, -1, 1, -1, 1, -1, 1, 1];
    let mut x = FdMatrix::zeros(8, 2);
    (0..8).for_each(|i| x[(i, 1)] = q[i] * q[i].abs());
    let fit = elastic_logistic(&x, &y, &[0.0, 1.0], 4, 0.0, 5, 1e-6).unwrap();

    let (mut a, mut b) = (0.0_f64, 0.0_f64);
    for _ in 0..30 {
        let p: Vec<f64> = q.iter().map(|q| 1.0 / (1.0 + (-a - b * q).exp())).collect();
        let sum = |f: &dyn Fn(usize) -> f64| (0..8).map(f).sum::<f64>();
        let residual = |i: usize| f64::from(u8::from(y[i] == 1)) - p[i];
        let weight = |i: usize| p[i] * (1.0 - p[i]);
        let (g0, g1) = (sum(&residual), sum(&|i| residual(i) * q[i]));
        let h0 = sum(&weight);
        let h1 = sum(&|i| weight(i) * q[i]);
        let h2 = sum(&|i| weight(i) * q[i] * q[i]);
        let det = h0 * h2 - h1 * h1;
        a += (h2 * g0 - h1 * g1) / det;
        b += (h0 * g1 - h1 * g0) / det;
    }
    assert!(fit.converged);
    assert!((fit.alpha - a).abs() < 1e-6, "{} {a}", fit.alpha);
    let slope = 0.5 * (fit.beta[0] + fit.beta[1]);
    assert!((slope - b).abs() < 1e-6, "{slope} {b}");
}

/// The widest margin between two SRSFs is in the direction of their difference.
#[test]
fn separable_curves_without_penalty_get_a_finite_beta_with_the_widest_margin() {
    let (all, t) = (curves(41), even(41, 0.0, 1.0));
    let mut x = FdMatrix::zeros(2, 41);
    for j in 0..41 {
        (x[(0, j)], x[(1, j)]) = (all[(0, j)], all[(1, j)]);
    }
    let fit = elastic_logistic(&x, &[1, -1], &t, 10, 0.0, 20, 1e-4).unwrap();
    assert!(fit.probabilities[0] > 1.0 - 1e-5 && fit.probabilities[1] < 1e-5);
    let q = &fit.aligned_srsfs;
    let difference: Vec<f64> = (0..41).map(|j| q[(0, j)] - q[(1, j)]).collect();
    let norm = |v: &[f64]| v.iter().map(|v| v * v).sum::<f64>().sqrt();
    let unit = |v: &[f64]| scaled(v, 1.0 / norm(v));
    assert!(rms(&unit(&fit.beta), &unit(&difference)) < 1e-9);
}

#[test]
fn converged_means_that_more_iterations_change_nothing() {
    let (x, t) = (curves(31), even(31, 0.0, 1.0));
    let first = logistic(&x, &t, 0.1, 1);
    assert!(!first.converged);
    assert_eq!(first.n_iter, 1);
    let fit = logistic(&x, &t, 0.1, 100);
    assert!(fit.converged && fit.n_iter < 100, "{}", fit.n_iter);
    let more = logistic(&x, &t, 0.1, 200);
    assert_eq!(fit, more);
}

#[test]
fn logistic_fit_with_one_class_or_flat_curves() {
    let (x, t) = (curves(21), even(21, 0.0, 1.0));
    let fit = elastic_logistic(&x, &[-1; N], &t, 5, 0.1, 5, 1e-4).unwrap();
    assert!(fit.probabilities.iter().all(|&p| p > 0.0 && p < 1e-6));
    assert!(fit.converged && fit.beta.iter().all(|&b| b == 0.0));

    // Without information the probability is the share of class 1.
    let mut y = [-1; N];
    y[..3].fill(1);
    let flat = FdMatrix::from_column_major(vec![2.0; N * 21], N, 21).unwrap();
    let fit = elastic_logistic(&flat, &y, &t, 5, 0.0, 5, 1e-4).unwrap();
    assert!(fit.probabilities.iter().all(|p| (p - 0.25).abs() < 1e-12));
}

#[test]
fn multinomial_labels_do_not_depend_on_the_grid_or_the_unit_of_time() {
    let classes: Vec<usize> = (0..N).map(|i| i % 3).collect();
    let curves = |m: usize| {
        let mut x = FdMatrix::zeros(N, m);
        for i in 0..N {
            let height = 1.0 + 0.2 * (i as f64 * 2.4).sin();
            for (j, s) in even(m, 0.0, 1.0).into_iter().enumerate() {
                x[(i, j)] = height * bump(s, 0.25 * (1.0 + classes[i] as f64), 0.08);
            }
        }
        x
    };
    for (m, length) in [(31, 1.0), (91, 1.0), (31, 1e-3), (31, 1e3)] {
        let t = even(m, 0.0, length);
        let fit = elastic_multinomial(&curves(m), &classes, &t, 5, 0.01, 5, 1e-4).unwrap();
        assert_eq!(fit.train_accuracy, 1.0, "{m} points, length {length}");
        assert_eq!(fit.predict(&curves(m), &t), classes);
        let p = &fit.train_probabilities;
        let smallest = (0..N).map(|i| p[(i, classes[i])]).fold(1.0, f64::min);
        assert!(smallest > 0.8, "{m} points, length {length}: {smallest}");
    }
}

// ─── Linear regression ──────────────────────────────────────────────────────

fn response() -> Vec<f64> {
    let y = |i: usize| (i as f64 * 2.4).sin() + 0.1 * (i as f64 * 5.1).cos();
    (0..N).map(y).collect()
}

/// Beta had 3 % of its size for curves times 1e-6.
#[test]
fn elastic_regression_does_not_depend_on_the_size_of_the_curves() {
    let (x, y, t) = (curves(41), response(), even(41, 0.0, 1.0));
    let fit = |c: f64| elastic_regression(&times(&x, c), &y, &t, 7, 0.0, 4, 1e-6).unwrap();
    let unit = fit(1.0);
    for factor in [1e-12, 1e-9, 1e-6, 1e-3, 1e3, 1e6, 1e12] {
        let f = fit(factor);
        let error = relative_rms(&scaled(&f.beta, factor.sqrt()), &unit.beta);
        assert!(error < 1e-6, "times {factor}: beta {error}");
        let error = rms(&f.fitted_values, &unit.fitted_values);
        assert!(error < 1e-6, "times {factor}: fitted {error}");
    }
}

#[test]
fn scalar_on_shape_beta_does_not_depend_on_the_size_of_the_curves() {
    let (x, y, t) = (curves(41), response(), even(41, 0.0, 1.0));
    let mut config = ScalarOnShapeConfig::default();
    // More functions than curves, so the system is singular and the limit matters.
    config.nbasis = 15;
    config.lambda = 0.0;
    config.g_degree = 0;
    config.max_iter_outer = 1;
    config.max_iter_inner = 3;
    config.index_method = IndexMethod::Polynomial(1);
    let fit = |c: f64| scalar_on_shape(&times(&x, c), &y, &t, &config).unwrap();
    let unit = fit(1.0);
    for factor in [1e-9, 1e-6, 1e-3, 1e3, 1e6, 1e9] {
        // beta has norm 1 in any unit.
        let error = relative_rms(&fit(factor).beta, &unit.beta);
        assert!(error < 1e-6, "times {factor}: beta {error}");
    }
}

/// The polynomials for the level and the shape score used a fixed ridge, which was too large for the
/// numbers of small curves.
#[test]
fn scalar_on_shape_fit_does_not_depend_on_the_size_of_the_curves() {
    let (x, y, t) = (curves(41), response(), even(41, 0.0, 1.0));
    let mut config = ScalarOnShapeConfig::default();
    config.nbasis = 5;
    config.lambda = 0.0;
    config.g_degree = 2;
    config.max_iter_outer = 2;
    config.max_iter_inner = 3;
    config.index_method = IndexMethod::Polynomial(2);
    let fit = |c: f64| scalar_on_shape(&times(&x, c), &y, &t, &config).unwrap();
    let unit = fit(1.0);
    for factor in [1e-12, 1e-9, 1e-6, 1e-3, 1e-2] {
        let f = fit(factor);
        let error = relative_rms(&f.beta, &unit.beta);
        assert!(error < 1e-4, "times {factor}: beta {error}");
        let error = rms(&f.fitted_values, &unit.fitted_values);
        assert!(error < 1e-4, "times {factor}: fitted {error}");
        let predicted = f.predict(&times(&x, factor), &t).unwrap();
        assert!(rms(&predicted, &f.fitted_values) < 1e-9);
    }
}

// ─── Penalty of the alignment ───────────────────────────────────────────────

/// Documents the convention of fdasrvf, which `elastic_pcr` explains: the penalty has the same effect on
/// another grid if `lambda` is inversely proportional to the number of intervals.
#[test]
fn alignment_penalty_is_relative_to_the_number_of_points() {
    let warp = |m: usize, lambda: f64| {
        let x = curves(m);
        let r = elastic_align_pair(&x.row(1), &x.row(4), &even(m, 0.0, 1.0), lambda);
        let every = (m - 1) / 20;
        (0..=20).map(|k| r.gamma[k * every]).collect::<Vec<f64>>()
    };
    let same_lambda = rms(&warp(61, 0.1), &warp(361, 0.1));
    let converted = rms(&warp(61, 0.1), &warp(361, 0.1 / 6.0));
    assert!(same_lambda > 0.02, "{same_lambda}");
    assert!(converted < 0.2 * same_lambda, "{converted} {same_lambda}");
}
