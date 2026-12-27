//! Variance components, FPC coefficients and roughness penalties that do not depend on the number and
//! spacing of the grid points (GH #125).

use fdars_core::famm::{dense_flmm_with_argvals, fmm_with_argvals, multi_famm_with_argvals};
use fdars_core::famm::{DenseFlmmConfig, MultiFammConfig};
use fdars_core::function_on_scalar::{fosr, fosr_fpc_with_argvals, fosr_with_argvals, FosrResult};
use fdars_core::function_on_scalar_2d::{fosr_2d_argvals_penalty, Grid2d};
use fdars_core::matrix::FdMatrix;
use fdars_core::spm::{
    profile_monitor, profile_phase1, profile_phase1_argvals_penalty, ProfileMonitorConfig,
};
use fdars_core::FdarError;
use nalgebra::{DMatrix, DVector, Matrix2, Vector2};
use std::f64::consts::PI;

/// Deterministic values in (-1, 1) without structure.
fn noise(i: usize, k: usize) -> f64 {
    let v = ((i * 97 + k * 389 + 1) as f64 * 12.9898).sin() * 43758.5453;
    2.0 * (v - v.floor()) - 1.0
}

/// `m` points from `a` to `a + length`; dense at the start for `power > 1`.
fn grid(a: f64, length: f64, m: usize, power: f64) -> Vec<f64> {
    let u = |j: usize| (j as f64 / (m - 1) as f64).powf(power);
    (0..m).map(|j| a + length * u(j)).collect()
}

fn curves(n: usize, t: &[f64], f: impl Fn(usize, f64) -> f64) -> FdMatrix {
    let mut x = FdMatrix::zeros(n, t.len());
    for i in 0..n {
        for j in 0..t.len() {
            x[(i, j)] = f(i, t[j]);
        }
    }
    x
}

fn max_error(values: &[f64], t: &[f64], truth: impl Fn(f64) -> f64) -> f64 {
    assert_eq!(values.len(), t.len());
    let errors = values.iter().zip(t).map(|(v, &t)| (v - truth(t)).abs());
    errors.fold(0.0, f64::max)
}

fn max_difference(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    let errors = a.iter().zip(b).map(|(a, b)| (a - b).abs());
    errors.fold(0.0, f64::max)
}

fn is_parameter_error<T>(result: Result<T, FdarError>, name: &str) -> bool {
    matches!(result, Err(FdarError::InvalidParameter { parameter, .. }) if parameter == name)
}

// ---------------------------------------------------------------------------
// Variance components and coefficients of the scores
// ---------------------------------------------------------------------------

/// Column `k > 0` of the 8 x 8 Hadamard matrix: contrasts that are orthogonal to each other.
fn contrast(k: usize, i: usize) -> f64 {
    if (k & i).count_ones() % 2 == 0 {
        1.0
    } else {
        -1.0
    }
}

/// Orthonormal in L² of an interval of the given length; `x` is the distance from its start.
fn cosine(k: usize, x: f64, length: f64) -> f64 {
    (2.0 / length).sqrt() * ((k + 1) as f64 * PI * x / length).cos()
}

/// Start, length and points of a coarse, a fine and an uneven grid for the domain [2, 5].
fn grids_on_2_5() -> Vec<Vec<f64>> {
    vec![
        grid(2.0, 3.0, 51, 1.0),
        grid(2.0, 3.0, 401, 1.0),
        grid(2.0, 3.0, 301, 1.6),
    ]
}

/// Scores of the random effects (between 8 subjects) and of the residuals (8 visits each).
const BETWEEN: [f64; 3] = [2.0, 1.2, 0.8];
const WITHIN: [f64; 3] = [0.6, 0.5, 0.2];

fn repeated_curves(t: &[f64]) -> FdMatrix {
    curves(64, t, |i, x| {
        let score =
            |k: usize| BETWEEN[k] * contrast(k + 1, i / 8) + WITHIN[k] * contrast(k + 1, i % 8);
        (0..3).map(|k| score(k) * cosine(k, x - 2.0, 3.0)).sum()
    })
}

/// Maximum likelihood estimates of the balanced one-way model with mean 0, by hand: the mean square
/// within subjects, and the mean square of the subject means less the share of the residuals.
fn one_way_variances(k: usize) -> (f64, f64) {
    let within = WITHIN[k].powi(2) * 64.0 / (64.0 - 8.0);
    (BETWEEN[k].powi(2) - within / 8.0, within)
}

#[test]
fn mixed_model_variances_on_the_l2_scale_do_not_depend_on_the_grid() {
    let ids: Vec<usize> = (0..64).map(|i| i / 8).collect();
    let eps = (0..3).map(|k| one_way_variances(k).1).sum::<f64>() / 3.0;
    let mut published = Vec::new();
    for t in grids_on_2_5() {
        let y = repeated_curves(&t);
        let a = fmm_with_argvals(&y, &ids, &t, None, 3).unwrap();
        let b = dense_flmm_with_argvals(&y, &ids, &t, None, &DenseFlmmConfig::default()).unwrap();
        let both = [y.clone(), y.clone()];
        let c = multi_famm_with_argvals(&both, &ids, &t, None, &MultiFammConfig::default());
        let c = &c.unwrap().components[1];
        for (u, e) in [
            (&a.sigma2_u_l2, a.sigma2_eps_l2),
            (&b.sigma2_u_l2, b.sigma2_eps_l2),
            (&c.sigma2_u_l2, c.sigma2_eps_l2),
        ] {
            assert_eq!(u.len(), 3);
            for (k, u) in u.iter().enumerate() {
                let truth = one_way_variances(k).0;
                assert!((u / truth - 1.0).abs() < 2e-3, "{u} {truth}");
            }
            assert!((e / eps - 1.0).abs() < 2e-3, "{e} {eps}");
        }
        let factor = (t.len() - 1) as f64;
        assert_eq!(a.sigma2_u_l2[1], a.sigma2_u[1] * factor);
        assert_eq!(a.sigma2_eps_l2, a.sigma2_eps * factor);
        published.push(a.sigma2_u[0]);
    }
    // The published scale does depend on it: 400 / 50 intervals.
    assert!((published[0] / published[1] - 8.0).abs() < 0.02);
}

/// What the documentation says about errors that are independent at each point.
#[test]
fn pointwise_errors_have_no_l2_variance_without_the_grid() {
    let ids: Vec<usize> = (0..64).map(|i| i / 8).collect();
    let variance = 0.09 / 3.0;
    for m in [51, 401] {
        let t = grid(2.0, 3.0, m, 1.0);
        let mut y = curves(64, &t, |i, x| {
            let score = |k: usize| BETWEEN[k] * contrast(k + 1, i / 8);
            (0..3).map(|k| score(k) * cosine(k, x - 2.0, 3.0)).sum()
        });
        for i in 0..64 {
            for j in 0..m {
                y[(i, j)] += 0.3 * noise(i, 10 + j);
            }
        }
        let fit = fmm_with_argvals(&y, &ids, &t, None, 3).unwrap();
        let integral = variance * 3.0 / (m - 1) as f64;
        let ratio = fit.sigma2_eps_l2 / integral;
        assert!((0.8..1.4).contains(&ratio), "{m} {ratio}");
        let residuals = fit.residuals.as_slice();
        let mean_square = residuals.iter().map(|r| r * r).sum::<f64>() / residuals.len() as f64;
        assert!((mean_square / variance - 1.0).abs() < 0.1, "{mean_square}");
    }
}

#[test]
fn fpc_coefficients_on_the_l2_scale_do_not_depend_on_the_grid() {
    // β_j = Σ_k B[j][k] φ_k, and errors that are orthogonal to the predictors.
    const B: [[f64; 3]; 2] = [[2.0, -1.0, 0.5], [0.3, 1.5, 1.0]];
    let z = curves(64, &[0.0, 1.0], |i, j| contrast(1 + j as usize, i % 8));
    let mut first: Option<Vec<Vec<f64>>> = None;
    for t in grids_on_2_5() {
        let y = curves(64, &t, |i, x| {
            let score =
                |k: usize| z[(i, 0)] * B[0][k] + z[(i, 1)] * B[1][k] + 0.4 * contrast(k + 4, i % 8);
            (0..3).map(|k| score(k) * cosine(k, x - 2.0, 3.0)).sum()
        });
        let fit = fosr_fpc_with_argvals(&y, &z, &t, 3).unwrap();
        let s = &fit.beta_scores_l2;
        // Inner products of the coefficient functions, whatever the components are.
        for (a, b) in [(0, 0), (0, 1), (1, 1)] {
            let dot = |x: &[f64], y: &[f64]| x.iter().zip(y).map(|(x, y)| x * y).sum::<f64>();
            let error = dot(&s[a], &s[b]) - dot(&B[a], &B[b]);
            assert!(error.abs() < 0.01, "{error}");
        }
        let root = ((t.len() - 1) as f64).sqrt();
        assert!((fit.beta_scores[1][2] * root - s[1][2]).abs() < 1e-12);
        // Each coefficient, up to the sign of the component.
        let first = first.get_or_insert_with(|| s.clone());
        for k in 0..3 {
            let sign = (first[0][k] * s[0][k]).signum();
            for j in 0..2 {
                assert!((first[j][k] - sign * s[j][k]).abs() < 0.01);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// fosr_with_argvals
// ---------------------------------------------------------------------------

/// Vibration modes of a free beam on [0, 1]: `f'''' = κ⁴ f` with `f'' = f''' = 0` at both ends. They are
/// the functions that a penalty on `∫ f''²` only shrinks: `∫ (y − f)² + α ∫ f''²` is smallest at
/// `f = y / (1 + α κ⁴)`.
const KAPPA: [f64; 2] = [4.730040744862704, 7.853204624095838];

fn beam(mode: usize, x: f64) -> f64 {
    let k = KAPPA[mode];
    let ratio = (k.cosh() - k.cos()) / (k.sinh() - k.sin());
    (k * x).cosh() + (k * x).cos() - ratio * ((k * x).sinh() + (k * x).sin())
}

/// Two correlated predictors.
fn predictors(n: usize) -> FdMatrix {
    curves(n, &[0.0, 1.0], |i, j| {
        2.0 + noise(i, 0) + j * (0.5 * noise(i, 0) + noise(i, 1) - 1.0)
    })
}

fn centred_cross_products(z: &FdMatrix) -> Matrix2<f64> {
    let mean = |j: usize| z.column(j).iter().sum::<f64>() / z.nrows() as f64;
    let c = [mean(0), mean(1)];
    Matrix2::from_fn(|a, b| {
        (0..z.nrows())
            .map(|i| (z[(i, a)] - c[a]) * (z[(i, b)] - c[b]))
            .sum()
    })
}

/// Coarse, fine and two uneven grids that start at `a`.
fn grids(a: f64, length: f64) -> Vec<Vec<f64>> {
    let mut jittered = grid(a, length, 401, 1.0);
    for (j, t) in jittered.iter_mut().enumerate().take(400).skip(1) {
        *t += 0.35 * length / 400.0 * noise(j, 3);
    }
    vec![
        grid(a, length, 101, 1.0),
        grid(a, length, 801, 1.0),
        grid(a, length, 301, 2.0),
        jittered,
    ]
}

#[test]
fn fosr_shrinks_beam_modes_by_the_analytic_factor_on_every_grid() {
    let n = 40;
    let z = predictors(n);
    let s = centred_cross_products(&z);
    for (a, length) in [(0.0, 1.0), (-3.0, 12.0)] {
        let x = |t: f64| (t - a) / length;
        // Coefficients of the mode, and straight lines that the penalty does not touch.
        let c = Vector2::new(2.0, -1.0);
        let line = |j: usize, t: f64| [1.0 + x(t), 0.5 - 2.0 * x(t)][j];
        for strength in [0.1, 3.0] {
            // λ κ⁴ / length⁴ is `strength` times the mean eigenvalue of Z_c'Z_c.
            let curvature = strength * s.trace() / 2.0;
            let lambda = curvature * (length / KAPPA[0]).powi(4);
            let shrunk = (s + Matrix2::identity() * curvature).try_inverse().unwrap() * s * c;
            for t in grids(a, length) {
                let y = curves(n, &t, |i, t| {
                    (0..2)
                        .map(|j| z[(i, j)] * (c[j] * beam(0, x(t)) + line(j, t)))
                        .sum::<f64>()
                        + (5.0 * x(t)).sin()
                });
                let fit = fosr_with_argvals(&y, &z, &t, lambda).unwrap();
                assert_eq!(fit.lambda, lambda);
                let truth = |j: usize, t: f64| shrunk[j] * beam(0, x(t)) + line(j, t);
                for j in 0..2 {
                    let error = max_error(&fit.beta.row(j), &t, |t| truth(j, t));
                    assert!(error < 4e-3, "{length} {strength} {}: {error}", t.len());
                }
                // μ(t) = mean curve − Σ_j z̄_j β_j(t)
                for (q, &t) in t.iter().enumerate() {
                    let mean = |v: &[f64]| v.iter().sum::<f64>() / n as f64;
                    let mu = mean(y.column(q))
                        - (0..2)
                            .map(|j| mean(z.column(j)) * fit.beta[(j, q)])
                            .sum::<f64>();
                    assert!((fit.intercept[q] - mu).abs() < 1e-10, "{t}");
                }
            }
        }
    }
}

/// The index penalty of `fosr` agrees on an even grid with step h if `lambda` is divided by h⁴.
#[test]
fn fosr_lambda_converts_with_the_fourth_power_of_the_step() {
    let z = predictors(40);
    let t = grid(0.0, 2.0, 801, 1.0);
    let y = curves(40, &t, |i, t| z[(i, 0)] * (4.0 * t).sin() + z[(i, 1)] * t);
    let new = fosr_with_argvals(&y, &z, &t, 0.05).unwrap();
    let old = fosr(&y, &z, 0.05 / (2.0f64 / 800.0).powi(4)).unwrap();
    let difference = max_difference(new.beta.as_slice(), old.beta.as_slice());
    assert!(difference < 0.02, "{difference}");
    let ols = fosr(&y, &z, 0.0).unwrap();
    assert!(max_difference(new.beta.as_slice(), ols.beta.as_slice()) > 0.2);
}

#[test]
fn fosr_with_a_huge_penalty_keeps_straight_lines() {
    let z = predictors(40);
    for t in [grid(1.7e9, 5000.0, 1501, 1.0), grid(0.0, 1.0, 1501, 2.0)] {
        let x = |s: f64| (s - t[0]) / (t[1500] - t[0]);
        let y = curves(40, &t, |i, s| z[(i, 0)] * (100.0 + x(s)) - z[(i, 1)] * x(s));
        for lambda in [1e3, 1e8, 1e14] {
            let lambda = lambda * (t[1500] - t[0]).powi(4);
            let fit = fosr_with_argvals(&y, &z, &t, lambda).unwrap();
            let error = max_error(&fit.beta.row(0), &t, |s| 100.0 + x(s));
            assert!(error < 1e-6, "{lambda} {error}");
        }
    }
}

/// Standard errors, degrees of freedom and means over the domain against dense matrices.
#[test]
fn fosr_diagnostics_agree_with_a_dense_implementation() {
    let (n, m) = (30, 25);
    let t = grid(1.0, 2.0, m, 1.7);
    let z = curves(n, &[0.0], |i, _| noise(i, 1));
    let mut y = curves(n, &t, |i, t| z[(i, 0)] * (3.0 * t).sin());
    for i in 0..n {
        for j in 0..m {
            y[(i, j)] += (0.2 + 0.02 * j as f64) * noise(i, 20 + j);
        }
    }
    let lambda = 0.02;

    let mut w = DVector::zeros(m);
    let mut k = DMatrix::zeros(m, m);
    for j in 1..m {
        w[j - 1] += (t[j] - t[j - 1]) / 2.0;
        w[j] += (t[j] - t[j - 1]) / 2.0;
    }
    for j in 1..m - 1 {
        // Second derivative of the parabola through three points.
        let mut d = DVector::zeros(m);
        for a in j - 1..=j + 1 {
            let others = (j - 1..=j + 1).filter(|&b| b != a);
            d[a] = 2.0 / others.map(|b| t[a] - t[b]).product::<f64>();
        }
        let from = if j == 1 {
            t[0]
        } else {
            (t[j - 1] + t[j]) / 2.0
        };
        let to = if j == m - 2 {
            t[m - 1]
        } else {
            (t[j] + t[j + 1]) / 2.0
        };
        k += &d * d.transpose() * (to - from);
    }
    let mean = z.column(0).iter().sum::<f64>() / n as f64;
    let ss: f64 = z.column(0).iter().map(|v| (v - mean).powi(2)).sum();
    let ols =
        |q: usize| -> f64 { (0..n).map(|i| (z[(i, 0)] - mean) * y[(i, q)]).sum::<f64>() / ss };
    let w_matrix = DMatrix::from_diagonal(&w);
    let s = (&w_matrix * ss + k * lambda).try_inverse().unwrap() * &w_matrix * ss;
    let beta = &s * DVector::from_fn(m, |q, _| ols(q));

    let fit = fosr_with_argvals(&y, &z, &t, lambda).unwrap();
    assert!(max_difference(&fit.beta.row(0), beta.as_slice()) < 1e-10);
    let sum_squares = |q: usize| fit.residuals.column(q).iter().map(|r| r * r).sum::<f64>();
    let over_domain = |f: &dyn Fn(usize) -> f64| (0..m).map(|q| w[q] * f(q)).sum::<f64>() / 2.0;
    for q in 0..m {
        let variance: f64 = (0..m)
            .map(|r| s[(q, r)].powi(2) * sum_squares(r) / (n - 2) as f64 / ss)
            .sum();
        assert!((fit.beta_se[(0, q)] - variance.sqrt()).abs() < 1e-10);
    }
    let df = 1.0 + over_domain(&|q| s[(q, q)]);
    let gcv = over_domain(&sum_squares) / n as f64 / (1.0 - df / n as f64).powi(2);
    assert!((fit.gcv / gcv - 1.0).abs() < 1e-10);
    assert!((fit.r_squared - over_domain(&|q| fit.r_squared_t[q])).abs() < 1e-12);
}

#[test]
fn fosr_without_penalty_is_pointwise_least_squares() {
    let z = predictors(12);
    for m in [1, 2, 30] {
        let t: Vec<f64> = (0..m).map(|j| (j as f64).powi(2)).collect();
        let mut y = curves(12, &t, |i, t| z[(i, 0)] * t.cos());
        y[(3, 0)] += 0.5;
        let old = fosr(&y, &z, 0.0).unwrap();
        let new = fosr_with_argvals(&y, &z, &t, 0.0).unwrap();
        assert_eq!(new.beta, old.beta);
        assert_eq!(new.beta_se, old.beta_se);
        assert_eq!(new.intercept, old.intercept);
        // Fewer than three points have no second derivative.
        if m < 3 {
            for lambda in [1.0, -1.0] {
                let fit = fosr_with_argvals(&y, &z, &t, lambda).unwrap();
                assert!(max_difference(fit.beta.as_slice(), old.beta.as_slice()) < 1e-12);
            }
        }
    }
    let y = curves(12, &[0.0, 1.0, 3.0], |i, t| noise(i, 5) + t);
    let none = FdMatrix::zeros(12, 0);
    let fit = fosr_with_argvals(&y, &none, &[0.0, 1.0, 3.0], 1.0).unwrap();
    assert_eq!(fit.beta.shape(), (0, 3));
}

/// Integrated squared error of the first coefficient function, trapezoidal rule.
fn squared_error(fit: &FosrResult, t: &[f64], truth: impl Fn(f64) -> f64) -> f64 {
    let e: Vec<f64> = (0..t.len())
        .map(|q| (fit.beta[(0, q)] - truth(t[q])).powi(2))
        .collect();
    (1..t.len())
        .map(|q| (e[q] + e[q - 1]) / 2.0 * (t[q] - t[q - 1]))
        .sum()
}

#[test]
fn fosr_selects_the_penalty_by_gcv() {
    let z = predictors(40);
    let truth = |t: f64| (2.0 * PI * t).sin();
    for t in [grid(0.0, 1.0, 101, 1.0), grid(0.0, 1.0, 101, 2.0)] {
        let mut y = curves(40, &t, |i, t| z[(i, 0)] * truth(t) + z[(i, 1)] * t);
        for i in 0..40 {
            for j in 0..101 {
                y[(i, j)] += noise(i, 30 + j);
            }
        }
        let error = |lambda: f64| {
            let fit = fosr_with_argvals(&y, &z, &t, lambda).unwrap();
            (squared_error(&fit, &t, truth), fit.gcv, fit.lambda)
        };
        let (selected, gcv, lambda) = error(-1.0);
        let (none, gcv_none, _) = error(0.0);
        assert!(lambda > 0.0 && gcv < gcv_none);
        assert!(selected < 0.3 * none, "{selected} {none}");
        // The selected value is one of the best: no other one is much better.
        for factor in [1e-4, 1e-2, 1e2, 1e4] {
            let (other, other_gcv, _) = error(lambda * factor);
            assert!(gcv <= other_gcv && selected < 1.5 * other);
        }
    }
}

#[test]
fn fosr_with_argvals_rejects_bad_input() {
    let z = predictors(12);
    let t = grid(0.0, 1.0, 10, 1.0);
    let y = curves(12, &t, |i, t| noise(i, 2) * t);
    assert!(matches!(
        fosr_with_argvals(&y, &z, &t[..9], 1.0),
        Err(FdarError::InvalidDimension {
            parameter: "argvals",
            ..
        })
    ));
    let mut repeated = t.clone();
    repeated[4] = repeated[3];
    let mut with_nan = t.clone();
    with_nan[4] = f64::NAN;
    let decreasing: Vec<f64> = t.iter().rev().copied().collect();
    for bad in [repeated, with_nan, decreasing] {
        assert!(is_parameter_error(
            fosr_with_argvals(&y, &z, &bad, 1.0),
            "argvals"
        ));
    }
    for lambda in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(is_parameter_error(
            fosr_with_argvals(&y, &z, &t, lambda),
            "lambda"
        ));
    }
    let constant = FdMatrix::from_column_major(vec![1.0; 12], 12, 1).unwrap();
    assert!(is_parameter_error(
        fosr_with_argvals(&y, &constant, &t, 1.0),
        "predictors"
    ));
    assert!(fosr_with_argvals(&y, &predictors(11), &t, 1.0).is_err());
    // A value that is not finite stays visible.
    let mut y = y;
    y[(2, 4)] = f64::NAN;
    let fit = fosr_with_argvals(&y, &z, &t, 1.0).unwrap();
    assert!(fit.beta.as_slice().iter().all(|v| v.is_nan()));
}

// ---------------------------------------------------------------------------
// fosr_2d_argvals_penalty
// ---------------------------------------------------------------------------

/// Surfaces `z_i f(s, t)` with `s` in [0, 1] and `t` in [0, 2].
fn surfaces(z: &FdMatrix, grid: &Grid2d, f: impl Fn(f64, f64) -> f64) -> FdMatrix {
    let m1 = grid.m1();
    let mut y = FdMatrix::zeros(z.nrows(), grid.total());
    for g in 0..grid.total() {
        let value = f(grid.argvals_s[g % m1], grid.argvals_t[g / m1]);
        for i in 0..z.nrows() {
            y[(i, g)] = z[(i, 0)] * value;
        }
    }
    y
}

#[test]
fn fosr_2d_shrinks_products_of_beam_modes_by_the_analytic_factor() {
    let z = curves(20, &[0.0], |i, _| noise(i, 0));
    let (lambda_s, lambda_t) = (0.5 / KAPPA[0].powi(4), 1.5 * (2.0 / KAPPA[1]).powi(4));
    let grids = [
        Grid2d::new(grid(0.0, 1.0, 31, 1.0), grid(0.0, 2.0, 41, 1.0)),
        Grid2d::new(grid(0.0, 1.0, 60, 1.0), grid(0.0, 2.0, 70, 1.0)),
        Grid2d::new(grid(0.0, 1.0, 60, 1.7), grid(0.0, 2.0, 70, 1.4)),
    ];
    for g in grids {
        // Factor of each part: only s bends, only t bends, both.
        let part = |s: f64, t: f64| {
            let (a, b) = (beam(0, s), beam(1, t / 2.0));
            [a, b, a * b, 1.0 + s * t]
        };
        let y = surfaces(&z, &g, |s, t| part(s, t).iter().sum());
        let fit = fosr_2d_argvals_penalty(&y, &z, &g, lambda_s, lambda_t).unwrap();
        let mut error = 0.0f64;
        for (q, value) in fit.beta.row(0).iter().enumerate() {
            let p = part(g.argvals_s[q % g.m1()], g.argvals_t[q / g.m1()]);
            let truth = p[0] / 1.5 + p[1] / 2.5 + p[2] / 3.0 + p[3];
            error = error.max((value - truth).abs());
        }
        assert!(error < 0.03, "{} {error}", g.m1());
    }
}

#[test]
fn fosr_2d_selects_the_penalties_by_gcv() {
    let z = curves(20, &[0.0], |i, _| noise(i, 0));
    let g = Grid2d::new(grid(0.0, 1.0, 15, 1.5), grid(0.0, 2.0, 12, 1.0));
    let truth = |s: f64, t: f64| (3.0 * s).sin() + t;
    let mut y = surfaces(&z, &g, truth);
    for i in 0..20 {
        for q in 0..g.total() {
            y[(i, q)] += 0.5 * noise(i, 50 + q);
        }
    }
    let run = |a: f64, b: f64| {
        let fit = fosr_2d_argvals_penalty(&y, &z, &g, a, b).unwrap();
        let error: f64 = (0..g.total())
            .map(|q| {
                let t = truth(g.argvals_s[q % 15], g.argvals_t[q / 15]);
                (fit.beta[(0, q)] - t).powi(2)
            })
            .sum();
        (error, fit)
    };
    let (none, _) = run(0.0, 0.0);
    let (selected, fit) = run(-1.0, -1.0);
    assert!(fit.lambda_s > 0.0 && fit.lambda_t > 0.0);
    assert!(selected < 0.3 * none, "{selected} {none}");
    let (_, fixed) = run(1e-3, -1.0);
    assert_eq!(fixed.lambda_s, 1e-3);
    assert!(fixed.gcv >= fit.gcv * (1.0 - 1e-9));
}

#[test]
fn fosr_2d_argvals_penalty_rejects_bad_input() {
    let z = curves(20, &[0.0], |i, _| noise(i, 0));
    let good = Grid2d::new(grid(0.0, 1.0, 5, 1.0), grid(0.0, 1.0, 4, 1.0));
    let y = surfaces(&z, &good, |s, t| s * t);
    let run = |g: &Grid2d, a: f64, b: f64| fosr_2d_argvals_penalty(&y, &z, g, a, b);
    assert!(run(&good, 0.1, 0.1).is_ok());
    let mut bad = good.clone();
    bad.argvals_s[2] = bad.argvals_s[1];
    assert!(is_parameter_error(run(&bad, 0.1, 0.1), "argvals_s"));
    let mut bad = good.clone();
    bad.argvals_t[2] = f64::NAN;
    assert!(is_parameter_error(run(&bad, 0.1, 0.1), "argvals_t"));
    assert!(is_parameter_error(run(&good, f64::NAN, 0.1), "lambda_s"));
    assert!(is_parameter_error(
        run(&good, 0.1, f64::INFINITY),
        "lambda_t"
    ));
    // Axes with one or two points have no curvature.
    let line = Grid2d::new(vec![0.5], grid(0.0, 1.0, 20, 1.0));
    assert!(run(&line, -1.0, -1.0).is_ok());
}

// ---------------------------------------------------------------------------
// Profile monitoring
// ---------------------------------------------------------------------------

fn profile_config(lambda: f64) -> ProfileMonitorConfig {
    let mut config = ProfileMonitorConfig::default();
    config.fosr_lambda = lambda;
    (config.window_size, config.step_size, config.ncomp) = (10, 5, 3);
    config
}

/// Curves whose regression function changes from window to window.
fn profile_curves(t: &[f64], shift: f64) -> (FdMatrix, FdMatrix) {
    let z = curves(120, &[0.0], |i, _| noise(i, 1));
    let y = curves(120, t, |i, t| {
        let c = |k: usize| 0.5 * noise(i / 10, 2 + k) * ((k + 1) as f64 * PI * t).cos();
        let beta = 1.0 + shift * t * t + (0..4).map(c).sum::<f64>();
        noise(i, 1) * beta + 0.1 * noise(i, 30) * (3.0 * t).cos()
    });
    (y, z)
}

#[test]
fn profile_chart_with_the_argvals_penalty_does_not_depend_on_the_grid() {
    let fine = grid(0.0, 1.0, 401, 1.0);
    let others = [grid(0.0, 1.0, 201, 1.0), grid(0.0, 1.0, 201, 2.0)];
    let config = profile_config(0.01);
    let t2 = |t: &[f64]| {
        let (y, z) = profile_curves(t, 0.0);
        let chart = profile_phase1_argvals_penalty(&y, &z, t, &config).unwrap();
        let (new, z) = profile_curves(t, 0.7);
        profile_monitor(&chart, &new, &z, t, &config).unwrap().t2
    };
    let reference = t2(&fine);
    assert!(reference.iter().any(|&v| v > 5.0));
    // T² goes up to 21. The error decreases with the square of the step: with half as many points it
    // is four times as large.
    for t in &others {
        let d = max_difference(&t2(t), &reference);
        assert!(d < 0.02, "{d}");
    }
}

#[test]
fn profile_monitoring_uses_the_penalty_of_the_chart() {
    let t = grid(0.0, 1.0, 41, 1.6);
    let (y, z) = profile_curves(&t, 0.0);
    let config = profile_config(0.01);
    let window = |start: usize| {
        let rows = |x: &FdMatrix| {
            let mut w = FdMatrix::zeros(10, x.ncols());
            for i in 0..10 {
                for j in 0..x.ncols() {
                    w[(i, j)] = x[(start + i, j)];
                }
            }
            w
        };
        (rows(&y), rows(&z))
    };
    let chart = profile_phase1_argvals_penalty(&y, &z, &t, &config).unwrap();
    assert!(chart.argvals_penalty);
    let full = fosr_with_argvals(&y, &z, &t, 0.01).unwrap();
    assert_eq!(chart.reference_fosr, full);
    let betas = profile_monitor(&chart, &y, &z, &t, &config).unwrap().betas;
    let (yw, zw) = window(15);
    let expected = fosr_with_argvals(&yw, &zw, &t, 0.01).unwrap().beta;
    assert_eq!(betas.row(3), expected.row(0));

    let chart = profile_phase1(&y, &z, &t, &config).unwrap();
    assert!(!chart.argvals_penalty);
    let betas = profile_monitor(&chart, &y, &z, &t, &config).unwrap().betas;
    assert_eq!(betas.row(3), fosr(&yw, &zw, 0.01).unwrap().beta.row(0));

    let mut bad = t.clone();
    bad[4] = bad[3];
    let error = profile_phase1_argvals_penalty(&y, &z, &bad, &config);
    assert!(is_parameter_error(error, "argvals"));
}

/// Results that were saved before the new fields existed can still be read.
#[cfg(feature = "serde")]
#[test]
fn dense_flmm_result_reads_old_files() {
    let t = grid(2.0, 3.0, 21, 1.0);
    let ids: Vec<usize> = (0..64).map(|i| i / 8).collect();
    let config = DenseFlmmConfig::default();
    let fit = dense_flmm_with_argvals(&repeated_curves(&t), &ids, &t, None, &config).unwrap();
    let mut json = serde_json::to_value(&fit).unwrap();
    let read: fdars_core::famm::DenseFlmmResult = serde_json::from_value(json.clone()).unwrap();
    assert_eq!(read, fit);
    let fields = json.as_object_mut().unwrap();
    fields.remove("sigma2_u_l2").unwrap();
    fields.remove("sigma2_eps_l2").unwrap();
    let old: fdars_core::famm::DenseFlmmResult = serde_json::from_value(json).unwrap();
    assert!(old.sigma2_u_l2.is_empty() && old.sigma2_eps_l2.is_nan());
    assert_eq!(old.sigma2_u, fit.sigma2_u);
}
