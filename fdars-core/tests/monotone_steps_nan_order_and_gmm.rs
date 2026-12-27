//! Tests for GH #169 (`smooth_monotone` with a large penalty, NaN in sorts) and GH #170 (`predict_gmm` for
//! curves with NaN and on coarse grids, SPE with repeated points).
//!
//! References: a grid search for the limit `a + b exp(ct)` of the monotone fit, true groups, integrals of
//! piecewise linear curves, and hand calculation.

use fdars_core::basis::{fdata_to_basis, ProjectionBasisType};
use fdars_core::conformal::{conformal_generic_regression, jackknife_plus_regression};
use fdars_core::density_fda::wasserstein_barycenter;
use fdars_core::explain::{
    anchor_explanation, anchor_explanation_logistic, conformal_prediction_residuals,
};
use fdars_core::explain_generic::{generic_ale, generic_anchor};
use fdars_core::frechet::{frechet_global_reg, frechet_local_reg, wasserstein2_distance};
use fdars_core::gmm::{gmm_cluster, predict_gmm, CovType, GmmFitResult};
use fdars_core::inference::{itp_flm, itp_one_pop, itp_two_pop};
use fdars_core::irreg_fdata::{metric_lp_irreg, IrregFdata};
use fdars_core::matrix::FdMatrix;
use fdars_core::scalar_on_function::{fregre_lm, functional_logistic};
use fdars_core::smooth_basis::smooth_monotone;
use fdars_core::spm::{
    mf_spm_monitor, mf_spm_phase1, spe_limit_robust, spe_multivariate, spe_univariate,
    t2_limit_robust, ControlLimitMethod, SpmConfig,
};
use fdars_core::tolerance::{elastic_conformal_anomaly, ConformalAnomalyConfig};
use fdars_core::FdarError;

/// Reproducible value in [-1, 1).
fn noise(i: usize, k: usize) -> f64 {
    let v = ((i * 97 + k * 389 + 1) as f64 * 12.9898).sin() * 43_758.545_3;
    2.0 * (v - v.floor()) - 1.0
}

fn grid(m: usize) -> Vec<f64> {
    (0..m).map(|j| j as f64 / (m - 1) as f64).collect()
}

fn curves(n: usize, t: &[f64], f: impl Fn(usize, f64) -> f64) -> FdMatrix {
    let mut x = FdMatrix::zeros(n, t.len());
    for i in 0..n {
        for (j, &t) in t.iter().enumerate() {
            x[(i, j)] = f(i, t);
        }
    }
    x
}

fn is_invalid<T: std::fmt::Debug>(result: Result<T, FdarError>, name: &str) {
    match result {
        Err(FdarError::InvalidParameter { parameter, .. }) => assert_eq!(parameter, name),
        other => panic!("expected an invalid {name}, got {other:?}"),
    }
}

// ---------------------------------------------------------------------------
// smooth_monotone
// ---------------------------------------------------------------------------

/// Residual sum of squares of the regression of `y` on `x`.
fn line_sse(x: &[f64], y: &[f64]) -> f64 {
    let n = y.len() as f64;
    let (mx, my) = (x.iter().sum::<f64>() / n, y.iter().sum::<f64>() / n);
    let (mut sxx, mut sxy, mut syy) = (0.0, 0.0, 0.0);
    for (x, y) in x.iter().zip(y) {
        sxx += (x - mx).powi(2);
        sxy += (x - mx) * (y - my);
        syy += (y - my).powi(2);
    }
    syy - sxy * sxy / sxx
}

/// Smallest sum of squares of `a + b exp(ct)`: search over `c`, regression for `a` and `b`.
fn exponential_sse(t: &[f64], y: &[f64]) -> f64 {
    let at = |c: f64| {
        let x: Vec<f64> = t.iter().map(|t| (c * t).exp_m1() / c).collect();
        line_sse(&x, y)
    };
    (0..60_000)
        .map(|i| -30.0 + (f64::from(i) + 0.5) * 1e-3)
        .map(at)
        .fold(f64::INFINITY, f64::min)
}

fn sse(fitted: &[f64], y: &[f64]) -> f64 {
    fitted.iter().zip(y).map(|(f, y)| (f - y).powi(2)).sum()
}

#[test]
fn smooth_monotone_reaches_the_limit_for_a_large_penalty() {
    let t = grid(41);
    let y: Vec<f64> = (0..41)
        .map(|i| (2.0 * t[i]).exp() + 0.3 * (5.0 * t[i]).sin() + 0.05 * noise(i, 3))
        .collect();
    let limit = exponential_sse(&t, &y);
    for nbasis in [6, 8, 12] {
        for lambda in [1e6, 1e8, 1e9, 1e10, 1e12] {
            for max_iter in [60, 5000] {
                let fit = smooth_monotone(&y, &t, nbasis, 4, lambda, max_iter).unwrap();
                let ratio = sse(&fit.fitted, &y) / limit;
                let what = format!("{nbasis} functions, lambda {lambda}, {max_iter}: {ratio}");
                assert!((ratio - 1.0).abs() < 1e-4, "{what}");
                assert!(fit.converged, "{what}");
            }
        }
    }
}

/// More iterations must not make a fit worse, and no fit may be worse than a straight line between the
/// first and the last value, where the iterations start.
#[test]
fn smooth_monotone_does_not_get_worse_with_more_iterations() {
    let t = grid(41);
    for seed in 0..12 {
        let y: Vec<f64> = (0..41).map(|i| 0.05 * noise(i, 100 + seed)).collect();
        let line: Vec<f64> = t.iter().map(|t| y[0] + (y[40] - y[0]) * t).collect();
        for lambda in [0.0, 1e-4, 1.0, 100.0, 1e6, 1e9] {
            let mut previous = f64::INFINITY;
            for max_iter in [1, 20, 200, 2000] {
                let fit = smooth_monotone(&y, &t, 12, 4, lambda, max_iter).unwrap();
                let error = sse(&fit.fitted, &y);
                assert!(
                    error <= sse(&line, &y) * (1.0 + 1e-9),
                    "{seed} {lambda}: {error}"
                );
                // The penalty is part of the criterion, but negligible here only for lambda = 0.
                if lambda == 0.0 {
                    assert!(
                        error <= previous * (1.0 + 1e-9),
                        "{seed}: {error} {previous}"
                    );
                }
                previous = error;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// NaN in sorts
// ---------------------------------------------------------------------------

/// 60 curves and a response; the slice functions of the standard library check the order from about 20.
fn regression_data() -> (Vec<f64>, FdMatrix, Vec<f64>) {
    let t = grid(21);
    let x = curves(60, &t, |i, t| {
        noise(i, 0) + noise(i, 1) * (3.0 * t).sin() + noise(i, 2) * (7.0 * t).cos()
    });
    let y = (0..60)
        .map(|i| x[(i, 3)] - x[(i, 9)] + 0.1 * noise(i, 5))
        .collect();
    (t, x, y)
}

fn with_nan(x: &FdMatrix, rows: &[usize]) -> FdMatrix {
    let mut x = x.clone();
    for &i in rows {
        x[(i, 7)] = f64::NAN;
    }
    x
}

#[test]
fn bins_of_scores_reject_curves_with_nan() {
    let (_, x, y) = regression_data();
    let fit = fregre_lm(&x, &y, None, 3).unwrap();
    let classes: Vec<f64> = y.iter().map(|&y| f64::from(u8::from(y > 0.0))).collect();
    let logistic = functional_logistic(&x, &classes, None, 3, 50, 1e-6).unwrap();
    let every_third: Vec<usize> = (0..60).step_by(3).collect();
    for rows in [&[5][..], &every_third] {
        let bad = with_nan(&x, rows);
        is_invalid(anchor_explanation(&fit, &bad, None, 1, 0.9, 4), "data");
        is_invalid(generic_anchor(&fit, &bad, None, 1, 0.9, 4), "data");
        is_invalid(generic_ale(&fit, &bad, None, 0, 5), "data");
        assert!(anchor_explanation_logistic(&logistic, &bad, None, 1, 0.9, 4).is_err());
    }
}

#[test]
fn split_conformal_rejects_nan_in_the_calibration_curves() {
    let (_, x, y) = regression_data();
    let fit = fregre_lm(&x, &y, None, 3).unwrap();
    let test = curves(5, &grid(21), |i, t| noise(i, 40) + t);
    let calibration: Vec<usize> = (30..60).collect();
    let run = |x: &FdMatrix, y: &[f64], test: &FdMatrix| {
        let rows = Some(&calibration[..]);
        conformal_generic_regression(&fit, x, y, test, None, None, rows, 0.4, 0.1, 1)
    };
    let expected = run(&x, &y, &test).unwrap();
    // Rows that are not used for the calibration do not matter.
    let unused = run(&with_nan(&x, &[3]), &y, &test).unwrap();
    assert_eq!(unused.lower, expected.lower);
    is_invalid(run(&with_nan(&x, &[33]), &y, &test), "data");
    let mut bad = y.clone();
    bad[40] = f64::NAN;
    is_invalid(run(&x, &bad, &test), "data");
    // A test curve with a NaN gets a NaN interval.
    let r = run(&x, &y, &with_nan(&test, &[2])).unwrap();
    assert!(r.lower[2].is_nan() && r.upper[2].is_nan());
    assert_eq!(r.lower[1], expected.lower[1]);

    for seed in 0..5 {
        let bad = with_nan(&x, &[5]);
        let r = conformal_prediction_residuals(&fit, &bad, &y, &test, None, None, 0.4, 0.1, seed);
        assert!(r.is_err());
    }
}

/// Some of the leave-one-out models have no prediction for the first test curve.
#[test]
fn jackknife_intervals_never_get_narrower_by_a_nan() {
    let (_, x, y) = regression_data();
    let test = curves(3, &grid(21), |i, t| noise(i, 40) + t);
    let run = |has_nan: &dyn Fn(usize) -> bool| {
        let model = |train: &FdMatrix,
                     _: &[f64],
                     _: Option<&FdMatrix>,
                     new: &FdMatrix,
                     _: Option<&FdMatrix>| {
            let left_out = (0..59).find(|&i| train[(i, 0)] != x[(i, 0)]).unwrap_or(59);
            let mut p: Vec<f64> = (0..new.nrows())
                .map(|i| new[(i, 3)] - new[(i, 9)] + 0.01 * left_out as f64)
                .collect();
            if p.len() == 3 && has_nan(left_out) {
                p[0] = f64::NAN;
            }
            Some((p, vec![]))
        };
        jackknife_plus_regression(&x, &y, &test, None, None, model, 0.2).unwrap()
    };
    let clean = run(&|_| false);
    let one = run(&|i| i == 20);
    assert!(one.lower[0] <= clean.lower[0] && one.upper[0] >= clean.upper[0]);
    let many = run(&|i| i % 3 == 0);
    assert!(many.lower[0].is_nan() && many.upper[0].is_nan());
    for r in [one, many] {
        assert!(r.predictions[0].is_nan());
        assert_eq!(r.lower[1..], clean.lower[1..]);
        assert_eq!(r.upper[1..], clean.upper[1..]);
    }
}

#[test]
fn control_limits_reject_nan() {
    let mut v: Vec<f64> = (0..60).map(|i| 1.0 + noise(i, 1)).collect();
    let bootstrap = ControlLimitMethod::Bootstrap {
        n_bootstrap: 50,
        seed: 1,
    };
    let kde = ControlLimitMethod::KernelDensity { bandwidth: None };
    let methods = [ControlLimitMethod::Empirical, bootstrap, kde];
    for method in &methods {
        assert!(spe_limit_robust(&v, 0.05, method).is_ok());
    }
    v[7] = f64::NAN;
    for method in &methods {
        is_invalid(spe_limit_robust(&v, 0.05, method), "values");
        is_invalid(t2_limit_robust(&v, 3, 0.05, method), "values");
    }
    // The chi-squared limit of T² does not use the values.
    assert!(t2_limit_robust(&v, 3, 0.05, &ControlLimitMethod::Parametric).is_ok());
}

/// A NaN statistic compared as smaller than all others, so its p-value was the smallest possible one.
#[test]
fn interval_wise_tests_reject_nan() {
    let (t, x, y) = regression_data();
    let basis = ProjectionBasisType::Bspline;
    let bad = with_nan(&x, &[5]);
    is_invalid(itp_one_pop(&bad, &t, None, basis, 6, 20, 1), "data");
    let mu = bad.row(5);
    is_invalid(itp_one_pop(&x, &t, Some(&mu), basis, 6, 20, 1), "mu0");
    is_invalid(itp_two_pop(&bad, &x, &t, basis, 6, 20, 1), "data_a");
    is_invalid(itp_two_pop(&x, &bad, &t, basis, 6, 20, 1), "data_b");
    is_invalid(itp_flm(&bad, &y, &t, basis, 6, 20, 1), "data");
    let mut y = y;
    y[3] = f64::INFINITY;
    is_invalid(itp_flm(&x, &y, &t, basis, 6, 20, 1), "y");
}

/// A NaN gave a finite, wrong distance or density.
#[test]
fn densities_with_nan_are_errors() {
    let t = grid(21);
    let density = |i: usize, t: f64| 1.0 + 0.8 * (i as f64 / 11.0 - 0.5) * (t - 0.5);
    let x = curves(12, &t, density);
    let p = curves(12, &[0.0], |i, _| i as f64 / 11.0);
    let (a, b) = (x.row(0), x.row(1));
    assert!(wasserstein2_distance(&a, &b, &t).is_ok());
    for value in [f64::NAN, f64::INFINITY] {
        let mut bad = a.clone();
        bad[7] = value;
        is_invalid(wasserstein2_distance(&bad, &b, &t), "a");
        is_invalid(wasserstein2_distance(&b, &bad, &t), "b");
        let mut y = x.clone();
        y[(4, 7)] = value;
        is_invalid(wasserstein_barycenter(&y, &t, None), "density_matrix");
        is_invalid(frechet_global_reg(&p, &y, &t, &p), "responses");
        is_invalid(frechet_local_reg(&p, &y, &t, &p, 0.3), "responses");
        let mut q = p.clone();
        q[(2, 0)] = value;
        is_invalid(frechet_global_reg(&q, &x, &t, &p), "predictors");
        is_invalid(frechet_global_reg(&p, &x, &t, &q), "xout");
        is_invalid(frechet_local_reg(&p, &x, &t, &q, 0.3), "xout");
    }
}

#[test]
fn irregular_distance_with_a_nan_time_is_nan() {
    let t = grid(21);
    let mut bad = t.clone();
    bad.iter_mut()
        .skip(2)
        .step_by(3)
        .for_each(|t| *t = f64::NAN);
    let values: Vec<Vec<f64>> = (0..3)
        .map(|i| t.iter().map(|t| i as f64 * t).collect())
        .collect();
    let clean = metric_lp_irreg(&IrregFdata::from_lists(&vec![t.clone(); 3], &values), 2.0);
    let d = metric_lp_irreg(&IrregFdata::from_lists(&[t.clone(), bad, t], &values), 2.0);
    assert!(d[(0, 1)].is_nan() && d[(2, 1)].is_nan());
    assert_eq!(d[(0, 2)], clean[(0, 2)]);
}

/// With a NaN score every new curve was flagged, or the NaN was left out of the p-values.
#[test]
fn anomaly_detection_rejects_nan_in_the_calibration_curves() {
    let t = grid(15);
    let x = curves(30, &t, |i, t| (6.0 * t).sin() * (1.0 + 0.2 * noise(i, 1)));
    let mut config = ConformalAnomalyConfig::default();
    config.template = Some(t.iter().map(|t| (6.0 * t).sin()).collect());
    assert!(elastic_conformal_anomaly(&x, &x, &t, &config).is_ok());
    is_invalid(
        elastic_conformal_anomaly(&with_nan(&x, &[4]), &x, &t, &config),
        "calibration",
    );
}

// ---------------------------------------------------------------------------
// predict_gmm
// ---------------------------------------------------------------------------

/// Three groups that differ in level and slope.
fn group_curve(i: usize, t: f64) -> f64 {
    let c = |k: usize| 0.2 * noise(i, k);
    let wave = 2.0 * std::f64::consts::PI * t;
    (i % 3) as f64 * (2.0 - 1.5 * t) + c(1) + c(2) * t + c(3) * wave.sin() + c(4) * wave.cos()
}

fn fit_groups(m: usize, nbasis: usize, cov: CovType) -> GmmFitResult {
    let t = grid(m);
    let x = curves(150, &t, group_curve);
    let basis = ProjectionBasisType::Bspline;
    gmm_cluster(
        &x,
        &t,
        None,
        &[3],
        nbasis,
        basis,
        cov,
        1.0,
        200,
        1e-8,
        3,
        1,
        false,
    )
    .unwrap()
    .best
}

/// Curves of `n` that are not in the cluster of the training curves of their group.
fn misplaced(fit: &GmmFitResult, m: usize, nbasis: usize, cov: CovType) -> usize {
    let t = grid(m);
    let x = curves(150, &t, |i, t| group_curve(i + 300, t));
    let basis = ProjectionBasisType::Bspline;
    let (labels, membership) = predict_gmm(&x, &t, None, fit, nbasis, basis, 1.0, cov).unwrap();
    for i in 0..150 {
        let sum: f64 = (0..3).map(|k| membership[(i, k)]).sum();
        assert!((sum - 1.0).abs() < 1e-9);
    }
    (0..150)
        .filter(|&i| labels[i] != fit.cluster[i % 3])
        .count()
}

#[test]
fn gmm_prediction_works_with_fewer_points_than_basis_functions() {
    for cov in [CovType::Diagonal, CovType::Full] {
        for nbasis in [8, 12] {
            let fit = fit_groups(41, nbasis, cov);
            assert!(fit.coefficients_determined);
            for m in [4, 5, 6, 8, 41] {
                let wrong = misplaced(&fit, m, nbasis, cov);
                assert!(wrong <= 3, "{nbasis} functions, {m} points: {wrong} of 150");
            }
        }
    }
}

/// A fit of coarse curves still suits new curves on the same grid.
#[test]
fn gmm_of_coarse_curves_works_on_its_own_grid() {
    let fit = fit_groups(5, 8, CovType::Diagonal);
    assert!(!fit.coefficients_determined);
    assert!(misplaced(&fit, 5, 8, CovType::Diagonal) <= 3);
}

#[test]
fn gmm_prediction_gives_no_cluster_to_a_curve_with_nan() {
    let t = grid(41);
    let fit = fit_groups(41, 8, CovType::Diagonal);
    let x = curves(6, &t, group_curve);
    let basis = ProjectionBasisType::Bspline;
    let run =
        |x: &FdMatrix| predict_gmm(x, &t, None, &fit, 8, basis, 1.0, CovType::Diagonal).unwrap();
    let (labels, membership) = run(&x);
    for value in [f64::NAN, f64::INFINITY] {
        let mut bad = x.clone();
        bad[(2, 20)] = value;
        let (l, m) = run(&bad);
        for i in 0..6 {
            assert_eq!(l[i], if i == 2 { usize::MAX } else { labels[i] });
            for k in 0..3 {
                if i == 2 {
                    assert!(m[(i, k)].is_nan());
                } else {
                    assert_eq!(m[(i, k)], membership[(i, k)]);
                }
            }
        }
    }
    // The projection itself reports the NaN too.
    let mut bad = x;
    bad[(2, 20)] = f64::NAN;
    let coefficients = fdata_to_basis(&bad, &t, 8, basis).unwrap().coefficients;
    assert!(coefficients.row(2).iter().any(|c| c.is_nan()));
}

// ---------------------------------------------------------------------------
// SPE with repeated points
// ---------------------------------------------------------------------------

#[test]
fn spe_with_a_repeated_point_is_the_integral() {
    // The curve jumps from 1 to 2 at t = 0.5: the integral of its square is 0.5 + 2.
    let t = [0.0, 0.1, 0.3, 0.5, 0.5, 0.8, 1.0];
    let x = curves(1, &t, |_, _| 0.0);
    let mut y = x.clone();
    for j in 0..7 {
        y[(0, j)] = if j < 4 { 1.0 } else { 2.0 };
    }
    let one = spe_univariate(&y, &x, &t).unwrap()[0];
    let two = spe_multivariate(&[&y, &y], &[&x, &x], &[&t, &t]).unwrap()[0];
    assert!((one - 2.5).abs() < 1e-12, "{one}");
    assert!((two - 5.0).abs() < 1e-12, "{two}");
    // Bad grids still give no number.
    let mut bad = t;
    bad[2] = f64::NAN;
    assert!(!matches!(spe_univariate(&y, &x, &bad), Ok(v) if v[0].is_finite()));
}

#[test]
fn chart_of_several_variables_works_with_a_repeated_point() {
    let clean = grid(41);
    let mut t = clean.clone();
    t.insert(11, t[10]);
    let value = |i: usize, t: f64| {
        (0..5)
            .map(|k| noise(i, k) * ((k + 1) as f64 * 2.0 * t).sin())
            .sum::<f64>()
    };
    let other = curves(60, &clean, |i, t| value(i + 500, t));
    let mut config = SpmConfig::default();
    config.ncomp = 2;
    let run = |t: &[f64]| {
        let x = curves(60, t, value);
        let grids: [&[f64]; 2] = [t, &clean];
        let chart = mf_spm_phase1(&[&x, &other], &grids, &config).unwrap();
        let monitor = mf_spm_monitor(&chart, &[&x, &other], &grids).unwrap();
        (chart.spe_limit.ucl, monitor.spe)
    };
    let ((limit, spe), (expected_limit, expected)) = (run(&t), run(&clean));
    assert!(
        (limit / expected_limit - 1.0).abs() < 0.05,
        "{limit} {expected_limit}"
    );
    for (a, b) in spe.iter().zip(&expected) {
        assert!((a / b - 1.0).abs() < 0.1, "{a} {b}");
    }
}
