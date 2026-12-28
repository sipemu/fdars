//! `scalar_on_shape` with `IndexMethod::Identity`: β has the size of the effect (GH #172).

use fdars_core::alignment::srsf_transform;
use fdars_core::elastic_regression::{
    scalar_on_shape, IndexMethod, ScalarOnShapeConfig, ScalarOnShapeResult,
};
use fdars_core::helpers::simpsons_weights;
use fdars_core::matrix::FdMatrix;
use std::f64::consts::PI;

const M: usize = 25;

fn noise(i: usize, k: usize) -> f64 {
    let v = ((i * 97 + k * 389 + 1) as f64 * 12.9898).sin() * 43758.5453;
    2.0 * (v - v.floor()) - 1.0
}

fn grid() -> Vec<f64> {
    (0..M).map(|j| j as f64 / (M - 1) as f64).collect()
}

fn curves(n: usize, first: usize) -> FdMatrix {
    let t = grid();
    let mut x = FdMatrix::zeros(n, M);
    for i in 0..n {
        for j in 0..M {
            x[(i, j)] = (0..6)
                .map(|k| noise(i + first, k) * ((k + 1) as f64 * 1.7 * t[j] + k as f64).sin())
                .sum();
        }
    }
    x
}

/// `∫ q β` for the SRSFs q of the curves, without alignment.
fn inner_products(x: &FdMatrix, beta: &[f64]) -> Vec<f64> {
    let t = grid();
    let (q, w) = (srsf_transform(x, &t), simpsons_weights(&t));
    (0..x.nrows())
        .map(|i| (0..M).map(|j| q[(i, j)] * beta[j] * w[j]).sum())
        .collect()
}

fn largest_difference(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    let differences = a.iter().zip(b).map(|(a, b)| (a - b).abs());
    differences.fold(0.0, f64::max)
}

/// A large alignment penalty leaves no warping. The model is then linear in β, and a response without noise gives
/// the true β, whatever its size is.
#[test]
fn without_warping_the_true_function_is_found_with_its_size() {
    let (x, new, t) = (curves(20, 0), curves(5, 500), grid());
    for size in [1e-9, 0.02, 300.0] {
        let truth: Vec<f64> = t
            .iter()
            .map(|t| size * (3.0 + 2.0 * (2.0 * PI * t).sin() - (4.0 * PI * t).cos()))
            .collect();
        let y = inner_products(&x, &truth);
        let mut config = ScalarOnShapeConfig::default();
        config.nbasis = 5;
        config.lambda = 0.0;
        config.g_degree = 0;
        config.dp_lambda = 1e9;
        config.max_iter_outer = 2;
        config.max_iter_inner = 2;
        let fit = scalar_on_shape(&x, &y, &t, &config).unwrap();
        assert!(matches!(fit.index_method, IndexMethod::Identity));
        assert_eq!(fit.h_coefficients, [1.0]);
        assert!(fit.r_squared > 1.0 - 1e-9, "{size}: {}", fit.r_squared);
        assert!(largest_difference(&fit.beta, &truth) < 1e-6 * size);
        assert!(largest_difference(&fit.shape_scores, &y) < 1e-6 * size);
        let predicted = fit.predict(&new, &t).unwrap();
        assert!(largest_difference(&predicted, &inner_products(&new, &truth)) < 1e-6 * size);
    }
}

fn aligned_fit(x: &FdMatrix, y: &[f64]) -> ScalarOnShapeResult {
    let mut config = ScalarOnShapeConfig::default();
    config.nbasis = 5;
    config.max_iter_outer = 2;
    config.max_iter_inner = 3;
    scalar_on_shape(x, y, &grid(), &config).unwrap()
}

/// Curves with nearly the same shape after alignment: without a penalty the coefficients of the regression are not
/// determined well, and their size does not belong to the new warps. R² was -200 with this size.
#[test]
fn curves_of_one_shape_give_a_useful_fit_without_a_penalty() {
    let t = grid();
    let bump = |s: f64, centre: f64, width: f64| (-((s - centre) / width).powi(2)).exp();
    let mut x = FdMatrix::zeros(8, M);
    let mut y = vec![0.0; 8];
    for i in 0..8 {
        let wave = (i as f64 * 2.4).sin();
        let phase = (i as f64 + 0.5) / 8.0 - 0.5;
        for j in 0..M {
            let s = t[j] + phase * t[j] * (1.0 - t[j]);
            let shape = bump(s, 0.3, 0.12) + 0.6 * bump(s, 0.72, 0.13) + 0.3 * s;
            x[(i, j)] = (1.0 + 0.25 * wave) * shape;
        }
        y[i] = wave + 1.5 * phase + 0.1 * (i as f64 * 5.1).cos();
    }
    let mut config = ScalarOnShapeConfig::default();
    config.nbasis = 5;
    config.lambda = 0.0;
    config.max_iter_outer = 2;
    config.max_iter_inner = 3;
    let fit = scalar_on_shape(&x, &y, &t, &config).unwrap();
    assert!(fit.r_squared > 0.6, "{}", fit.r_squared);
}

/// The fit was only useful if the response happened to have the size of the SRSFs: R² was -5e9 for 1e-5.
#[test]
fn the_fit_does_not_depend_on_the_units_of_the_response() {
    let (x, new) = (curves(12, 0), curves(3, 500));
    // The score of an SRSF that is aligned to β is about its norm times that of β.
    let (q, w) = (srsf_transform(&x, &grid()), simpsons_weights(&grid()));
    let norm = |i: usize| (0..M).map(|j| q[(i, j)].powi(2) * w[j]).sum::<f64>().sqrt();
    let y: Vec<f64> = (0..12)
        .map(|i| 7.0 * norm(i) + 0.5 * noise(i, 50))
        .collect();
    let base = aligned_fit(&x, &y);
    let total: f64 = y.iter().map(|y| y * y).sum();
    assert!(base.sse < 0.05 * total, "{} {total}", base.sse);
    let base_new = base.predict(&new, &grid()).unwrap();
    for c in [1e-100, 1e-20, 1e-5, 1e100] {
        let scaled: Vec<f64> = y.iter().map(|y| c * y).collect();
        let fit = aligned_fit(&x, &scaled);
        assert!((fit.r_squared - base.r_squared).abs() < 1e-8, "{c}");
        let new = fit.predict(&new, &grid()).unwrap();
        for (found, expected) in [
            (&fit.beta, &base.beta),
            (&fit.beta_coefficients, &base.beta_coefficients),
            (&fit.shape_scores, &base.shape_scores),
            (&fit.g_coefficients, &base.g_coefficients),
            (&fit.fitted_values, &base.fitted_values),
            (&new, &base_new),
        ] {
            let found: Vec<f64> = found.iter().map(|v| v / c).collect();
            let size = expected.iter().fold(0.0_f64, |a, v| a.max(v.abs()));
            assert!(largest_difference(&found, expected) < 1e-7 * size, "{c}");
        }
        // For the training curves the predictions are the fitted values.
        let again = fit.predict(&x, &grid()).unwrap();
        assert!(largest_difference(&again, &fit.fitted_values) < 1e-9 * c);
    }
}

#[test]
fn a_response_of_zeros_gives_no_effect() {
    let fit = aligned_fit(&curves(10, 0), &[0.0; 10]);
    assert!(fit.beta.iter().all(|&b| b == 0.0));
    assert!(fit.fitted_values.iter().all(|&v| v == 0.0));
}
