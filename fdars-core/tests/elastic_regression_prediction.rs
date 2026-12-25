//! GH #159: `elastic_regression`, `elastic_logistic` and `elastic_multinomial` align new curves.
//!
//! The fit aligns each training curve with the help of its response, which a new curve does not have.
//! As `elastic.prediction` of fdasrvf 2.6.0 does, a new curve gets the warp of the training curve
//! with the closest SRSF, so the predictions for the training curves are the fitted values.

use fdars_core::alignment::{reparameterize_curve, srsf_transform};
#[cfg(feature = "serde")]
use fdars_core::elastic_regression::ElasticLogisticResult;
use fdars_core::elastic_regression::{
    elastic_logistic, elastic_multinomial, elastic_regression, ElasticRegressionResult,
};
use fdars_core::helpers::{gradient_uniform, simpsons_weights};
use fdars_core::matrix::FdMatrix;

/// Two peaks with random heights and random phase; the responses depend on the heights.
fn sample(n: usize, t: &[f64], shift: usize) -> (FdMatrix, Vec<f64>) {
    let (t0, t1) = (t[0], t[t.len() - 1]);
    let mut data = FdMatrix::zeros(n, t.len());
    let mut y = vec![0.0; n];
    for i in 0..n {
        let u = (i + shift) as f64;
        let (a, b) = (2.0 + 0.8 * (1.7 * u).sin(), 1.0 + 0.7 * (2.3 * u).cos());
        let phase = 1.0 + 0.45 * (2.9 * u + 0.4).sin();
        for (j, &tj) in t.iter().enumerate() {
            let s = ((tj - t0) / (t1 - t0)).powf(phase);
            let peak = |c: f64| (-((s - c) / 0.1).powi(2) / 2.0).exp();
            data[(i, j)] = a * peak(0.3) + b * peak(0.7);
        }
        y[i] = 3.0 + 2.0 * (a - 2.0) - 1.5 * (b - 1.0);
    }
    (data, y)
}

fn even_grid(m: usize) -> Vec<f64> {
    (0..m).map(|j| j as f64 / (m - 1) as f64).collect()
}

fn grids() -> [Vec<f64>; 2] {
    let uneven = even_grid(31).iter().map(|s| 10.0 * s * s + s).collect();
    [even_grid(41), uneven]
}

fn largest_difference(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f64::max)
}

fn rmse(a: &[f64], b: &[f64]) -> f64 {
    let sse: f64 = a.iter().zip(b).map(|(x, y)| (x - y).powi(2)).sum();
    (sse / a.len() as f64).sqrt()
}

#[test]
fn regression_predictions_for_the_training_curves_are_the_fitted_values() {
    for t in grids() {
        let (data, y) = sample(16, &t, 0);
        for (lambda, max_iter) in [(1e-2, 1), (1e-2, 8), (1.0, 3)] {
            let fit = elastic_regression(&data, &y, &t, 8, lambda, max_iter, 1e-4).unwrap();
            let d = largest_difference(&fit.predict(&data, &t), &fit.fitted_values);
            assert!(d < 1e-10, "lambda {lambda}, max_iter {max_iter}: {d}");
        }
    }
}

#[test]
fn logistic_predictions_for_the_training_curves_are_the_fitted_probabilities() {
    for t in grids() {
        let (data, y) = sample(16, &t, 0);
        let y: Vec<i8> = y.iter().map(|&v| if v > 3.0 { 1 } else { -1 }).collect();
        let fit = elastic_logistic(&data, &y, &t, 8, 1e-2, 8, 1e-4).unwrap();
        let d = largest_difference(&fit.predict(&data, &t), &fit.probabilities);
        assert!(d < 1e-10, "{d}");
    }
}

#[test]
fn multinomial_predictions_for_the_training_curves_are_the_fitted_classes() {
    for t in grids() {
        let (data, y) = sample(18, &t, 0);
        let y: Vec<usize> = y
            .iter()
            .map(|&v| usize::from(v > 2.3) + usize::from(v > 3.7))
            .collect();
        let fit = elastic_multinomial(&data, &y, &t, 8, 1e-2, 6, 1e-4).unwrap();
        assert_eq!(fit.predict(&data, &t), fit.predicted_classes);
    }
}

/// `alpha + <(q o gamma_k) sqrt(gamma_k'), beta>` with the warp of training curve `k = warp_of(i)`,
/// computed from public functions on an even grid of [0, 1].
fn predictions_with(
    fit: &ElasticRegressionResult,
    data: &FdMatrix,
    t: &[f64],
    warp_of: impl Fn(usize) -> usize,
) -> Vec<f64> {
    let (m, weights, q) = (t.len(), simpsons_weights(t), srsf_transform(data, t));
    (0..data.nrows())
        .map(|i| {
            let warp = fit.gammas.row(warp_of(i));
            let warped = reparameterize_curve(&q.row(i), t, &warp);
            let slope = gradient_uniform(&warp, 1.0 / (m - 1) as f64);
            let products =
                (0..m).map(|j| warped[j] * slope[j].max(0.0).sqrt() * fit.beta[j] * weights[j]);
            fit.alpha + products.sum::<f64>()
        })
        .collect()
}

/// Row of `train` whose SRSF is closest to that of row `i` of `new`.
fn nearest(train: &FdMatrix, new: &FdMatrix, t: &[f64], i: usize) -> usize {
    let (q_train, q_new) = (srsf_transform(train, t), srsf_transform(new, t));
    let distance = |k: usize| -> f64 {
        (0..t.len())
            .map(|j| (q_train[(k, j)] - q_new[(i, j)]).powi(2))
            .sum()
    };
    (0..train.nrows())
        .min_by(|&a, &b| distance(a).total_cmp(&distance(b)))
        .unwrap()
}

#[test]
fn new_curves_get_the_warp_of_the_nearest_training_curve() {
    let t = even_grid(41);
    let (data, y) = sample(40, &t, 0);
    let (new, y_new) = sample(60, &t, 500);
    let fit = elastic_regression(&data, &y, &t, 8, 1e-2, 8, 1e-4).unwrap();
    let p = fit.try_predict(&new, &t).unwrap();
    let reference = predictions_with(&fit, &new, &t, |i| nearest(&data, &new, &t, i));
    assert!(largest_difference(&p, &reference) < 1e-10);

    // Better than no alignment, which was the prediction before.
    let (q, w) = (srsf_transform(&new, &t), simpsons_weights(&t));
    let unaligned: Vec<f64> = (0..60)
        .map(|i| fit.alpha + (0..41).map(|j| q[(i, j)] * fit.beta[j] * w[j]).sum::<f64>())
        .collect();
    let (now, before) = (rmse(&p, &y_new), rmse(&unaligned, &y_new));
    assert!(now < 0.8 * before, "{now} {before}");
}

#[test]
fn a_curve_with_nan_has_no_prediction_and_does_not_change_the_others() {
    let t = even_grid(41);
    let (data, y) = sample(16, &t, 0);
    let mut new = data.clone();
    new[(3, 7)] = f64::NAN;
    let fit = elastic_regression(&data, &y, &t, 8, 1e-2, 3, 1e-4).unwrap();
    let p = fit.predict(&new, &t);
    assert!(p[3].is_nan());
    for i in (0..16).filter(|&i| i != 3) {
        assert!((p[i] - fit.fitted_values[i]).abs() < 1e-10);
    }
}

/// The fit warps each curve so that `alpha + <q, beta>` is its response, if a warp can do that. It can
/// if the warps of the training curves give values on both sides of the response.
///
/// Centring the warps afterwards without moving beta changed the inner products again; fdasrvf moves
/// beta along (training RMSE 0.06 to 0.29 for sd(y) = 1.3 on similar data, against 0.6 here before).
#[test]
fn final_warps_belong_to_the_final_beta() {
    let (n, t) = (24, even_grid(41));
    for shift in [0, 300] {
        let (data, y) = sample(n, &t, shift);
        for max_iter in [2, 10] {
            let fit = elastic_regression(&data, &y, &t, 8, 1e-2, max_iter, 1e-4).unwrap();
            // values[k][i]: prediction for curve i with the warp of curve k.
            let values: Vec<Vec<f64>> = (0..n)
                .map(|k| predictions_with(&fit, &data, &t, |_| k))
                .collect();
            let attainable: Vec<usize> = (0..n)
                .filter(|&i| {
                    values.iter().any(|v| v[i] < y[i]) && values.iter().any(|v| v[i] > y[i])
                })
                .collect();
            assert!(attainable.len() >= n / 2, "{}", attainable.len());
            for i in attainable {
                let r = fit.residuals[i];
                assert!(
                    r.abs() < 0.01,
                    "shift {shift}, {max_iter} iterations, curve {i}: {r}"
                );
            }
        }
    }
}

/// A result saved by an older version has no training SRSFs: no prediction instead of a wrong one.
#[test]
fn a_fit_without_training_srsfs_has_no_predictions() {
    let t = even_grid(31);
    let (data, y) = sample(12, &t, 0);
    let mut fit = elastic_regression(&data, &y, &t, 8, 1e-2, 2, 1e-4).unwrap();
    fit.training_srsfs = None;
    assert!(fit.try_predict(&data, &t).is_err());
    assert!(fit.predict(&data, &t).iter().all(|p| p.is_nan()));

    let classes: Vec<usize> = (0..12).map(|i| i % 2).collect();
    let mut multi = elastic_multinomial(&data, &classes, &t, 8, 1e-2, 2, 1e-4).unwrap();
    multi.class_models[1].training_srsfs = None;
    assert!(multi.try_predict(&data, &t).is_err());
    assert_eq!(multi.predict(&data, &t), [usize::MAX; 12]);
    let logistic = &multi.class_models[1];
    assert!(logistic.try_predict(&data, &t).is_err());
    assert!(logistic.predict(&data, &t).iter().all(|p| p.is_nan()));
}

#[cfg(feature = "serde")]
#[test]
fn saved_logistic_results_load_with_and_without_training_srsfs() {
    let t = even_grid(31);
    let (data, y) = sample(12, &t, 0);
    let y: Vec<i8> = y.iter().map(|&v| if v > 3.0 { 1 } else { -1 }).collect();
    let fit = elastic_logistic(&data, &y, &t, 8, 1e-2, 2, 1e-4).unwrap();
    let mut json = serde_json::to_value(&fit).unwrap();
    let load = |v: &serde_json::Value| -> ElasticLogisticResult {
        serde_json::from_str(&v.to_string()).unwrap()
    };
    let d = largest_difference(&load(&json).predict(&data, &t), &fit.probabilities);
    assert!(d < 1e-10, "{d}");
    // As written by version 0.50.0.
    json.as_object_mut().unwrap().remove("training_srsfs");
    let old = load(&json);
    assert_eq!(old.probabilities.len(), 12);
    assert!(old.try_predict(&data, &t).is_err());
}
