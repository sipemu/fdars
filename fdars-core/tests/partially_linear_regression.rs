//! `fregre_plm` against fda.usc and `lm` in R, refits without one curve, and simulations (GH #131).

use fdars_core::matrix::FdMatrix;
use fdars_core::scalar_on_function::{fregre_plm, predict_fregre_plm};
use fdars_core::FdarError;
use rand::prelude::*;
use rand_distr::StandardNormal;
use std::f64::consts::TAU;

struct Example {
    x: FdMatrix,
    z: FdMatrix,
    y: Vec<f64>,
    t: Vec<f64>,
}

/// The data of the R script below.
fn example(n: usize) -> Example {
    let m = 21;
    let t: Vec<f64> = (0..m).map(|j| j as f64 / 20.0).collect();
    let (mut x, mut z, mut y) = (FdMatrix::zeros(n, m), FdMatrix::zeros(n, 2), vec![0.0; n]);
    for i in 0..n {
        let u = i as f64;
        let (a, b) = ((1.3 * u).sin(), 0.5 * (2.1 * u).cos());
        for j in 0..m {
            x[(i, j)] = a * (TAU * t[j]).sin() + b * t[j] * t[j];
        }
        z[(i, 0)] = a + (3.7 * u).cos();
        z[(i, 1)] = 10.0 * (5.1 * u).sin();
        y[i] = 4.0 + 1.5 * z[(i, 0)] - 0.2 * z[(i, 1)] + 2.0 * a * a + b + 0.3 * (17.0 * u).sin();
    }
    Example { x, z, y, t }
}

fn assert_close(actual: &[f64], expected: &[f64], tol: f64) {
    assert_eq!(actual.len(), expected.len());
    for (a, e) in actual.iter().zip(expected) {
        assert!(
            (a - e).abs() <= tol * (1.0 + e.abs()),
            "{actual:?} {expected:?}"
        );
    }
}

fn without_row(x: &FdMatrix, i: usize) -> FdMatrix {
    let mut out = FdMatrix::zeros(x.nrows() - 1, x.ncols());
    for k in 0..x.nrows() - 1 {
        for j in 0..x.ncols() {
            out[(k, j)] = x[(k + usize::from(k >= i), j)];
        }
    }
    out
}

fn row(x: &FdMatrix, i: usize) -> FdMatrix {
    FdMatrix::from_column_major(x.row(i), 1, x.ncols()).unwrap()
}

/// fda.usc 2.2.0: `fregre.plm(y ~ z1 + z2 + X, d, h = 0.3, metric = sm)`, where `sm` is the L2 distance with
/// Simpson's rule on all 21 points. The standard errors are `sqrt(s2 * diag(A %*% t(A)))` with
/// `W = S.NW(sm(X), 0.3)`, `Zt = (I - W) Z`, `A = solve(Zt'Zt) Zt' (I - W)`, `H = W + Zt A` and
/// `s2 = sum(((I - H) y)^2) / sum((I - H)^2)`.
#[test]
fn agrees_with_fda_usc() {
    let e = example(30);
    let fit = fregre_plm(&e.x, &e.y, &e.t, &e.z, Some(&[0.3])).unwrap();
    assert_close(
        &fit.coefficients,
        &[0.8857412326202, -0.2024889142946],
        1e-10,
    );
    assert_close(
        &fit.fitted_values[..4],
        &[
            5.663142167525,
            7.436323140457,
            7.471076841582,
            3.456693684504,
        ],
        1e-10,
    );
    assert_close(
        &[fit.df_residual, fit.sigma2],
        &[24.30086314744278, 0.22532611562203],
        1e-10,
    );
    assert_close(
        &fit.std_errors,
        &[0.13019081117862, 0.01262611151727],
        1e-10,
    );

    let mut new = FdMatrix::zeros(2, 21);
    for j in 0..21 {
        new[(0, j)] = 0.4 * (TAU * e.t[j]).sin() + 0.1 * e.t[j] * e.t[j];
        new[(1, j)] = -0.8 * (TAU * e.t[j]).sin();
    }
    let new_z = FdMatrix::from_column_major(vec![0.3, -1.0, 0.5, 0.1], 2, 2).unwrap();
    let p = predict_fregre_plm(&fit, &new, &new_z).unwrap();
    assert_close(&p, &[5.239750912046, 3.734317552088], 1e-10);
    // At the curves of the fit the prediction is the fitted value.
    let p = predict_fregre_plm(&fit, &e.x, &e.z).unwrap();
    assert_close(&p, &fit.fitted_values, 1e-10);
}

/// With equal weights for all curves the model is `lm(y ~ z1 + z2)`; numbers from R 4.
#[test]
fn infinite_bandwidth_is_linear_regression() {
    let e = example(30);
    let fit = fregre_plm(&e.x, &e.y, &e.t, &e.z, Some(&[f64::INFINITY])).unwrap();
    assert_close(
        &fit.coefficients,
        &[1.0278707493019, -0.1967096322738],
        1e-10,
    );
    assert_close(
        &fit.std_errors,
        &[0.11987407735322, 0.01727411757538],
        1e-10,
    );
    assert_close(
        &[fit.sigma2, fit.df_residual],
        &[0.4295228033974, 27.0],
        1e-10,
    );
    assert_close(&fit.curve_effects, &[4.9767977669811; 30], 1e-10);

    // Equal curves have equal weights at every bandwidth.
    let same = FdMatrix::from_column_major(vec![2.5; 30 * 21], 30, 21).unwrap();
    let equal = fregre_plm(&same, &e.y, &e.t, &e.z, None).unwrap();
    assert_close(&equal.coefficients, &fit.coefficients, 1e-12);
    assert_close(&equal.std_errors, &fit.std_errors, 1e-12);
}

/// The fast leave-one-out formula against real refits.
#[test]
fn cross_validation_leaves_the_curve_out_completely() {
    let e = example(18);
    for h in [0.02, 0.3, 2.0] {
        let fit = fregre_plm(&e.x, &e.y, &e.t, &e.z, Some(&[h])).unwrap();
        let refits: Vec<f64> = (0..18)
            .map(|i| {
                let mut y = e.y.clone();
                y.remove(i);
                let (x, z) = (without_row(&e.x, i), without_row(&e.z, i));
                let f = fregre_plm(&x, &y, &e.t, &z, Some(&[h])).unwrap();
                predict_fregre_plm(&f, &row(&e.x, i), &row(&e.z, i)).unwrap()[0]
            })
            .collect();
        assert_close(&fit.loo_predictions, &refits, 1e-8);
        let mse = refits
            .iter()
            .zip(&e.y)
            .map(|(p, y)| (p - y).powi(2))
            .sum::<f64>()
            / 18.0;
        assert_close(&fit.cv_errors, &[mse], 1e-8);
    }
}

#[test]
fn bandwidth_with_the_smallest_error_is_used() {
    let e = example(30);
    let fit = fregre_plm(&e.x, &e.y, &e.t, &e.z, None).unwrap();
    assert_eq!((fit.bandwidths.len(), fit.cv_errors.len()), (20, 20));
    let best = fit
        .bandwidths
        .iter()
        .position(|&h| h == fit.h_func)
        .unwrap();
    assert!(fit.cv_errors.iter().all(|&c| fit.cv_errors[best] <= c));
    let single = fregre_plm(&e.x, &e.y, &e.t, &e.z, Some(&[fit.h_func])).unwrap();
    assert_eq!(single.coefficients, fit.coefficients);
    assert_eq!(single.loo_predictions, fit.loo_predictions);
}

/// Units of the curves, the covariates and the response, and their levels, change the results as they must.
#[test]
fn equivariant_to_units_and_levels() {
    let e = example(30);
    let fit = fregre_plm(&e.x, &e.y, &e.t, &e.z, None).unwrap();
    for unit in [1e-60, 1e-9, 1e9] {
        let scaled = |v: &FdMatrix, level: f64| {
            let v = v.as_slice().iter().map(|a| unit * (a + level)).collect();
            FdMatrix::from_column_major(v, 30, e.x.ncols()).unwrap()
        };
        let x = scaled(&e.x, 0.0);
        let mut z = e.z.clone();
        z.column_mut(0)
            .iter_mut()
            .for_each(|v| *v = unit * (*v + 100.0));
        let y: Vec<f64> = e.y.iter().map(|v| v / unit).collect();
        let f = fregre_plm(&x, &y, &e.t, &z, None).unwrap();
        assert_close(&[f.h_func / unit], &[fit.h_func], 1e-9);
        let b = [f.coefficients[0] * unit * unit, f.coefficients[1] * unit];
        assert_close(&b, &fit.coefficients, 1e-8);
        let s = [f.std_errors[0] * unit * unit, f.std_errors[1] * unit];
        assert_close(&s, &fit.std_errors, 1e-8);
    }
}

/// The distances are integrals, so the same curves on an uneven grid give nearly the same fit.
#[test]
fn uneven_grid() {
    let e = example(30);
    let t: Vec<f64> = (0..60).map(|j| (j as f64 / 59.0).powf(1.5)).collect();
    let mut x = FdMatrix::zeros(30, 60);
    for i in 0..30 {
        let u = i as f64;
        for j in 0..60 {
            x[(i, j)] = (1.3 * u).sin() * (TAU * t[j]).sin() + 0.5 * (2.1 * u).cos() * t[j] * t[j];
        }
    }
    let even = fregre_plm(&e.x, &e.y, &e.t, &e.z, Some(&[0.3])).unwrap();
    let uneven = fregre_plm(&x, &e.y, &t, &e.z, Some(&[0.3])).unwrap();
    assert_close(&uneven.coefficients, &even.coefficients, 1e-3);
}

/// Standard errors with a curve effect that is linear in the scores: the estimates scatter as reported.
#[test]
fn standard_errors_in_a_simulation() {
    let (n, reps) = (40, 200);
    let t: Vec<f64> = (0..9).map(|j| j as f64 / 8.0).collect();
    let (mut estimates, mut mean_se, mut covered) = (Vec::new(), 0.0, 0);
    for rep in 0..reps {
        let mut rng = StdRng::seed_from_u64(500 + rep);
        let mut normal = || rng.sample::<f64, _>(StandardNormal);
        let (mut x, mut z, mut y) = (FdMatrix::zeros(n, 9), FdMatrix::zeros(n, 1), vec![0.0; n]);
        for i in 0..n {
            let a = normal();
            for j in 0..9 {
                x[(i, j)] = a * t[j];
            }
            z[(i, 0)] = a + normal();
            y[i] = 2.0 * z[(i, 0)] + a.sin() + normal();
        }
        let fit = fregre_plm(&x, &y, &t, &z, Some(&[0.2])).unwrap();
        estimates.push(fit.coefficients[0]);
        mean_se += fit.std_errors[0] / reps as f64;
        covered += usize::from((fit.coefficients[0] - 2.0).abs() < 2.0 * fit.std_errors[0]);
    }
    let mean = estimates.iter().sum::<f64>() / reps as f64;
    let var = estimates.iter().map(|b| (b - mean).powi(2)).sum::<f64>() / (reps - 1) as f64;
    assert!((mean - 2.0).abs() < 0.08, "{mean}");
    let ratio = mean_se / var.sqrt();
    assert!((0.8..1.25).contains(&ratio), "{ratio}");
    assert!(covered > 175, "{covered}");
}

#[test]
fn invalid_input_is_an_error() {
    let e = example(12);
    let fit = |x: &FdMatrix, y: &[f64], z: &FdMatrix, h: Option<&[f64]>| {
        fregre_plm(x, y, &e.t, z, h).unwrap_err()
    };
    let is_parameter =
        |err: FdarError, name: &str| assert!(err.to_string().contains(name), "{err} {name}");

    for bad in [f64::NAN, f64::INFINITY] {
        let mut x = e.x.clone();
        x[(3, 4)] = bad;
        is_parameter(fit(&x, &e.y, &e.z, None), "data");
        let mut z = e.z.clone();
        z[(3, 1)] = bad;
        is_parameter(fit(&e.x, &e.y, &z, None), "scalar_covariates");
        let mut y = e.y.clone();
        y[0] = bad;
        is_parameter(fit(&e.x, &y, &e.z, None), "y");
    }
    for h in [&[][..], &[0.0], &[-1.0], &[f64::NAN], &[0.3, 0.0]] {
        is_parameter(fit(&e.x, &e.y, &e.z, Some(h)), "bandwidths");
    }
    // Constant and collinear covariates, and a covariate that is a function of the curve.
    let mut z = e.z.clone();
    z.column_mut(1).fill(7.7);
    is_parameter(fit(&e.x, &e.y, &z, None), "constant");
    for i in 0..12 {
        z[(i, 1)] = 5.0 - 3.0 * z[(i, 0)];
    }
    for h in [None, Some(&[0.3][..])] {
        assert!(matches!(
            fit(&e.x, &e.y, &z, h),
            FdarError::ComputationFailed { .. }
        ));
    }
    assert!(matches!(
        fit(&e.x, &e.y, &e.z, Some(&[1e-9])),
        FdarError::ComputationFailed { .. }
    ));
    // Sizes.
    assert!(fregre_plm(&e.x, &e.y[..11], &e.t, &e.z, None).is_err());
    assert!(fregre_plm(&e.x, &e.y, &e.t[..20], &e.z, None).is_err());
    assert!(fregre_plm(&e.x, &e.y, &e.t, &FdMatrix::zeros(12, 0), None).is_err());
    assert!(fregre_plm(&e.x, &e.y, &e.t, &without_row(&e.z, 0), None).is_err());
    let small = example(4);
    assert!(fregre_plm(&small.x, &small.y, &small.t, &small.z, None).is_err());

    let ok = fregre_plm(&e.x, &e.y, &e.t, &e.z, None).unwrap();
    assert!(predict_fregre_plm(&ok, &e.x, &without_row(&e.z, 0)).is_err());
    assert!(predict_fregre_plm(&ok, &FdMatrix::zeros(12, 5), &e.z).is_err());
    let mut x = e.x.clone();
    x[(0, 0)] = f64::NAN;
    assert!(predict_fregre_plm(&ok, &x, &e.z).is_err());
}

/// A new curve far away gets the effect of the nearest curve, also where all kernel weights are 0.
#[test]
fn prediction_far_from_all_curves() {
    let t = [0.0, 0.5, 1.0];
    let x = FdMatrix::from_column_major([0.0, 0.0, 0.0, 5.0, 5.0, 5.0].repeat(3), 6, 3).unwrap();
    let z = FdMatrix::from_column_major([0.0, 1.0, 2.0].repeat(2), 6, 1).unwrap();
    let y = [0.0, -2.0, -4.0, 10.0, 8.0, 6.0];
    let fit = fregre_plm(&x, &y, &t, &z, Some(&[0.1])).unwrap();
    let new = FdMatrix::from_column_major(vec![1e3; 3], 1, 3).unwrap();
    let new_z = FdMatrix::from_column_major(vec![1.0], 1, 1).unwrap();
    assert_close(
        &predict_fregre_plm(&fit, &new, &new_z).unwrap(),
        &[8.0],
        1e-12,
    );
}
