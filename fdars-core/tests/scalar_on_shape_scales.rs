//! `scalar_on_shape` with responses that are very small compared with the curves (GH #174).

use fdars_core::elastic_regression::{
    scalar_on_shape, IndexMethod, ScalarOnShapeConfig, ScalarOnShapeResult,
};
use fdars_core::matrix::FdMatrix;

const N: usize = 16;
const M: usize = 41;

fn wave(i: usize, k: usize) -> f64 {
    ((i * 37 + k * 101 + 3) as f64 * 1.618).sin()
}

/// Curves times `a` and responses times `b`; `penalty` belongs to the squared SRSFs, that is to `a`.
fn fit(a: f64, b: f64, index_method: IndexMethod) -> ScalarOnShapeResult {
    let t: Vec<f64> = (0..M).map(|j| j as f64 / (M - 1) as f64).collect();
    let mut x = FdMatrix::zeros(N, M);
    for i in 0..N {
        let centre = 0.5 + 0.08 * wave(i, 1);
        for j in 0..M {
            let peak = (-((t[j] - centre) / 0.12).powi(2)).exp();
            x[(i, j)] =
                a * ((1.0 + 0.4 * wave(i, 2)) * peak + 0.3 * wave(i, 3) * (3.0 * t[j]).sin());
        }
    }
    let y: Vec<f64> = (0..N)
        .map(|i| b * (2.0 + wave(i, 2) + 0.1 * wave(i, 4)))
        .collect();
    let mut config = ScalarOnShapeConfig::default();
    config.lambda = 1e-3 * a;
    config.nbasis = 5;
    config.max_iter_outer = 2;
    config.max_iter_inner = 3;
    config.index_method = index_method;
    scalar_on_shape(&x, &y, &t, &config).unwrap()
}

/// β has norm 1 in every unit of y and of the curves. It was divided by 1e-15 if its size before that was smaller,
/// and was 0 if its squares were out of range.
#[test]
fn beta_has_norm_one_for_tiny_responses_and_huge_curves() {
    let expected = fit(1.0, 1.0, IndexMethod::Polynomial(1));
    for (a, b) in [
        (1.0, 1e-16),
        (1.0, 1e-20),
        (1.0, 1e-100),
        (1.0, 1e-200),
        (1.0, 1e145),
        (1e40, 1.0),
    ] {
        let found = fit(a, b, IndexMethod::Polynomial(1));
        for (f, e) in found.beta.iter().zip(&expected.beta) {
            assert!((f - e).abs() < 1e-6, "{a} {b}: {f} {e}");
        }
        for (f, e) in found.fitted_values.iter().zip(&expected.fitted_values) {
            assert!((f / b - e).abs() < 1e-6, "{a} {b}: {} {e}", f / b);
        }
    }
}

#[test]
fn no_response_gives_no_beta() {
    let found = fit(1.0, 0.0, IndexMethod::Polynomial(1));
    assert!(found.beta.iter().all(|&b| b == 0.0));
    assert!(found.fitted_values.iter().all(|&v| v == 0.0));
}
