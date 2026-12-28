//! GH #151: the predictions of `scalar_on_shape` for the training curves are its fitted values.
//!
//! In the model `y = h(max_gamma <q o gamma, beta>) + g(f0)` a curve has one shape score, whether it is
//! a training curve or not. fdasrsf computes the index of `elastic_glm_regression` with the same
//! function in the fit and in the prediction, and `elastic.regression` of fdasrvf moves beta along when
//! it centres the warps, so that centring changes no inner product.

use fdars_core::alignment::{reparameterize_curve, srsf_transform};
use fdars_core::elastic_regression::{
    predict_scalar_on_shape, scalar_on_shape, IndexMethod, ScalarOnShapeConfig,
};
use fdars_core::helpers::{gradient_uniform, simpsons_weights};
use fdars_core::matrix::FdMatrix;

/// Curves with random phase, and responses from 5 to 16 that depend on their amplitude.
fn sample(n: usize, m: usize, shift: usize) -> (FdMatrix, Vec<f64>, Vec<f64>) {
    let t: Vec<f64> = (0..m).map(|j| j as f64 / (m - 1) as f64).collect();
    let mut data = FdMatrix::zeros(n, m);
    let mut y = vec![0.0; n];
    for i in 0..n {
        let u = (i + shift) as f64;
        let a = 1.25 + 0.75 * (1.7 * u).sin();
        let phase = 1.0 + 0.4 * (2.9 * u + 0.4).sin();
        for j in 0..m {
            let s = t[j].powf(phase);
            data[(i, j)] = a * (6.0 * s).sin() + 0.3 * u.cos() * s;
        }
        y[i] = 5.0 + 2.75 * a * a + 0.1 * (5.3 * u).sin();
    }
    (data, y, t)
}

fn config(index_method: IndexMethod, dp_lambda: f64) -> ScalarOnShapeConfig {
    let mut c = ScalarOnShapeConfig::default();
    c.nbasis = 7;
    c.lambda = 1e-2;
    c.max_iter_inner = 5;
    c.max_iter_outer = 4;
    c.index_method = index_method;
    c.dp_lambda = dp_lambda;
    c
}

fn largest_difference(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f64::max)
}

fn check_all_links(data: &FdMatrix, y: &[f64], t: &[f64], dp_lambda: f64) {
    for method in [
        IndexMethod::Identity,
        IndexMethod::Polynomial(2),
        IndexMethod::NadarayaWatson(0.2),
    ] {
        let fit = scalar_on_shape(data, y, t, &config(method.clone(), dp_lambda)).unwrap();
        let p = predict_scalar_on_shape(&fit, data, t).unwrap();
        let d = largest_difference(&p, &fit.fitted_values);
        assert!(d < 1e-10, "{method:?}, dp_lambda {dp_lambda}: {d}");
    }
}

#[test]
fn predictions_for_the_training_curves_are_the_fitted_values() {
    for shift in [0, 100] {
        let (data, y, t) = sample(14, 31, shift);
        check_all_links(&data, &y, &t, 0.0);
    }
}

#[test]
fn predictions_use_the_alignment_penalty_of_the_fit() {
    let (data, y, t) = sample(14, 31, 0);
    for dp_lambda in [0.05, 1.0] {
        check_all_links(&data, &y, &t, dp_lambda);
    }
}

#[test]
fn predictions_agree_on_an_uneven_grid_and_without_iterations() {
    let (_, y, t) = sample(14, 31, 0);
    let t: Vec<f64> = t.iter().map(|s| 10.0 * s * s + s).collect();
    let mut data = FdMatrix::zeros(14, 31);
    for i in 0..14 {
        for j in 0..31 {
            data[(i, j)] = (1.0 + 0.1 * i as f64) * (0.6 * t[j] + 0.2 * i as f64).sin();
        }
    }
    check_all_links(&data, &y, &t, 0.0);

    let mut c = config(IndexMethod::Identity, 0.0);
    c.max_iter_outer = 0;
    let fit = scalar_on_shape(&data, &y, &t, &c).unwrap();
    let p = fit.predict(&data, &t).unwrap();
    assert!(largest_difference(&p, &fit.fitted_values) < 1e-10);
}

/// The score of a curve is the largest inner product with beta over the warps, so the warp of another
/// curve cannot give a larger one (up to the discretisation).
#[test]
fn shape_scores_are_the_largest_inner_products() {
    let (n, m) = (14, 61);
    let (data, y, t) = sample(n, m, 0);
    let fit = scalar_on_shape(&data, &y, &t, &config(IndexMethod::Identity, 0.0)).unwrap();
    let q = srsf_transform(&data, &t);
    let weights = simpsons_weights(&t);
    let h = 1.0 / (m - 1) as f64;
    let score = |i: usize, k: usize| {
        let warp = fit.gammas.row(k);
        let warped = reparameterize_curve(&q.row(i), &t, &warp);
        let slope = gradient_uniform(&warp, h);
        (0..m)
            .map(|j| warped[j] * slope[j].max(0.0).sqrt() * fit.beta[j] * weights[j])
            .sum::<f64>()
    };
    // beta has the size of the effect.
    let size = (0..m)
        .map(|j| fit.beta[j].powi(2) * weights[j])
        .sum::<f64>()
        .sqrt();
    let mut mean_gain = 0.0;
    for i in 0..n {
        let own = score(i, i);
        assert!((own - fit.shape_scores[i]).abs() < 1e-10);
        // By the Cauchy-Schwarz inequality no score is larger than the norm of q times that of beta.
        let norm = (0..m)
            .map(|j| q[(i, j)].powi(2) * weights[j])
            .sum::<f64>()
            .sqrt();
        let best = (0..n).map(|k| score(i, k)).fold(own, f64::max);
        mean_gain += (best - own) / (norm * size) / n as f64;
    }
    // The alignment runs on a grid.
    assert!(mean_gain < 0.02, "{mean_gain}");
}
