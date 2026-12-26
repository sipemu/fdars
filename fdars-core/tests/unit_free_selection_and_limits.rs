//! Selected penalties, stopping rules and limits do not depend on the units of the data, and R² of a
//! constant response is 0 (GH #163). References: mgcv, fda, closed forms and the fit in ordinary units.

use fdars_core::clustering_advanced::{
    funfem_cluster, kcfc_cluster, FunFemConfig, FunFemResult, KcfcConfig,
};
use fdars_core::covariance::{generate_gaussian_process, CovKernel};
use fdars_core::elastic_regression::{
    elastic_pcr, elastic_regression, scalar_on_shape, PcaMethod, ScalarOnShapeConfig,
};
use fdars_core::explain::{fpc_permutation_importance, loo_cv_press, sobol_indices};
use fdars_core::explain_generic::{
    generic_lime, generic_permutation_importance, generic_sobol_indices,
};
use fdars_core::fof_regression::fof_regression;
use fdars_core::inference::{flm_gof_test, oneway_anova_vstat, two_sample_mean_test};
use fdars_core::matrix::FdMatrix;
use fdars_core::metric::{
    try_soft_dtw_barycenter, try_soft_dtw_barycenter_with_config, SoftDtwBarycenterConfig,
};
use fdars_core::outliers::{muod, try_outliers_threshold_lrt, MuodConfig};
use fdars_core::peer::{lpeer, peer, LambdaChoice, PeerConfig, PeerPenalty};
use fdars_core::scalar_on_function::{fregre_lm, fregre_pls};
use fdars_core::smooth_basis::{bspline_penalty_matrix, smooth_monotone, SmoothMonotoneResult};
use fdars_core::spm::{spm_monitor_partial, spm_phase1, PartialDomainConfig, SpmConfig};

const SCALES: [f64; 6] = [1e-9, 1e-6, 1e-3, 1e3, 1e6, 1e9];

/// Deterministic values in (-1, 1) without structure.
fn noise(i: usize, k: usize) -> f64 {
    let v = ((i * 97 + k * 389 + 1) as f64 * 12.9898).sin() * 43758.5453;
    2.0 * (v - v.floor()) - 1.0
}

fn grid(m: usize) -> Vec<f64> {
    (0..m).map(|j| j as f64 / (m - 1) as f64).collect()
}

/// `n` curves of full rank on 11 points and a response that is linear in them.
fn sample(n: usize) -> (Vec<f64>, FdMatrix, Vec<f64>) {
    let t = grid(11);
    let mut x = FdMatrix::zeros(n, 11);
    let mut y = vec![2.0; n];
    for i in 0..n {
        for (j, &s) in t.iter().enumerate() {
            let smooth: f64 = (0..5)
                .map(|k| noise(i, k) * ((k + 1) as f64 * 1.7 * s + k as f64).sin())
                .sum();
            x[(i, j)] = smooth + 0.2 * noise(i, 100 + j);
            y[i] += 2.0 * x[(i, j)] * (2.0 * std::f64::consts::PI * s).sin() / 11.0;
        }
        y[i] += 0.3 * noise(i, 81);
    }
    (t, x, y)
}

fn scaled_vec(x: &[f64], c: f64) -> Vec<f64> {
    x.iter().map(|v| v * c).collect()
}

fn scaled(x: &FdMatrix, c: f64) -> FdMatrix {
    FdMatrix::from_column_major(scaled_vec(x.as_slice(), c), x.nrows(), x.ncols()).unwrap()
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

fn config(penalty: PeerPenalty, lambda: LambdaChoice) -> PeerConfig {
    let mut config = PeerConfig::default();
    config.penalty = penalty;
    config.lambda = lambda;
    config
}

const PENALTIES: [PeerPenalty; 2] = [PeerPenalty::Ridge, PeerPenalty::Difference { order: 2 }];

/// mgcv 1.9-4: `gam(y ~ Z0 + Z1, paraPen = list(Z1 = list(diag(ncol(Z1)))), method = "REML")$sp`, with
/// the centred, weighted curves projected onto the null space (Z0) and the range (Z1) of the penalty.
#[test]
fn reml_of_peer_agrees_with_mgcv() {
    let (t, x, y) = sample(40);
    for (penalty, expected) in PENALTIES.into_iter().zip([0.010549809, 0.016443489]) {
        let fit = peer(&x, &y, &t, &config(penalty, LambdaChoice::Reml)).unwrap();
        assert!(
            (fit.lambda / expected - 1.0).abs() < 1e-5,
            "{} {expected}",
            fit.lambda
        );
    }
}

#[test]
fn reml_of_peer_does_not_depend_on_units() {
    let (t, x, y) = sample(40);
    for penalty in PENALTIES {
        let reml = config(penalty, LambdaChoice::Reml);
        let fit = peer(&x, &y, &t, &reml).unwrap();
        for c in SCALES {
            let units = [(c, 1.0, 1.0), (1.0, c, 1.0), (1.0, 1.0, c)];
            for (x_unit, y_unit, t_unit) in units {
                let (x2, y2) = (scaled(&x, x_unit), scaled_vec(&y, y_unit));
                let other = peer(&x2, &y2, &scaled_vec(&t, t_unit), &reml).unwrap();
                let curve_unit = x_unit * t_unit;
                assert_scaled(&fit.beta, &other.beta, y_unit / curve_unit, 1e-9);
                assert_scaled(&fit.fitted_values, &other.fitted_values, y_unit, 1e-9);
                assert_scaled(&[fit.lambda], &[other.lambda], curve_unit.powi(2), 1e-9);
            }
        }
    }
}

#[test]
fn reml_of_peer_is_finite_without_signal_and_without_noise() {
    let (t, x, y) = sample(40);
    let reml = config(PeerPenalty::Ridge, LambdaChoice::Reml);
    let constant = peer(&x, &[0.1; 40], &t, &reml).unwrap();
    assert!(constant.beta.iter().all(|b| b.abs() < 1e-12));
    // Fewer curves than points: they can be fitted exactly.
    let first: Vec<usize> = (0..8).collect();
    let mut few = FdMatrix::zeros(8, 11);
    for &i in &first {
        for j in 0..11 {
            few[(i, j)] = x[(i, j)];
        }
    }
    let fit = peer(&few, &y[..8], &t, &reml).unwrap();
    assert!(fit.lambda.is_finite() && fit.lambda > 0.0);
    assert!(fit.beta.iter().all(|b| b.is_finite()));
}

#[test]
fn lpeer_does_not_depend_on_units() {
    let (t, x, mut y) = sample(48);
    let subjects: Vec<usize> = (0..48).map(|i| i % 12).collect();
    for (y, &s) in y.iter_mut().zip(&subjects) {
        *y += 0.6 * noise(s, 80);
    }
    for (penalty, choice) in [
        (PeerPenalty::Ridge, LambdaChoice::Gcv),
        (PENALTIES[1].clone(), LambdaChoice::Gcv),
        (PeerPenalty::Ridge, LambdaChoice::Reml),
        (PENALTIES[1].clone(), LambdaChoice::Reml),
    ] {
        let select = config(penalty.clone(), choice.clone());
        let fit = lpeer(&x, &y, &t, &subjects, &select).unwrap();
        for c in SCALES {
            let other = lpeer(&x, &scaled_vec(&y, c), &t, &subjects, &select).unwrap();
            assert_scaled(&fit.beta, &other.beta, c, 1e-8);
            assert_scaled(&fit.fitted_values, &other.fitted_values, c, 1e-8);
            assert_scaled(&[fit.lambda], &[other.lambda], c.powi(-2), 1e-8);
            // The grid of GCV is fixed in the units of the curves.
            if choice == LambdaChoice::Reml {
                let other = lpeer(&scaled(&x, c), &y, &t, &subjects, &select).unwrap();
                assert_scaled(&fit.beta, &other.beta, 1.0 / c, 1e-8);
                let other = lpeer(&x, &y, &scaled_vec(&t, c), &subjects, &select).unwrap();
                assert_scaled(&fit.beta, &other.beta, 1.0 / c, 1e-8);
            }
        }
        let fixed = config(penalty, LambdaChoice::Fixed(fit.lambda));
        let refit = lpeer(&x, &y, &t, &subjects, &fixed).unwrap();
        assert_scaled(&fit.beta, &refit.beta, 1.0, 1e-12);
    }
}

/// Larger differences between subjects are no reason for a stronger penalty: the mixed model removes them.
#[test]
fn lpeer_selects_the_penalty_without_the_subject_effects() {
    let (t, x, y) = sample(48);
    let subjects: Vec<usize> = (0..48).map(|i| i % 12).collect();
    let lambda = |size: f64, choice: LambdaChoice| {
        let y: Vec<f64> = (0..48).map(|i| y[i] + size * noise(i % 12, 80)).collect();
        let select = config(PENALTIES[1].clone(), choice);
        lpeer(&x, &y, &t, &subjects, &select).unwrap().lambda
    };
    for choice in [LambdaChoice::Gcv, LambdaChoice::Reml] {
        let ratio = lambda(20.0, choice.clone()) / lambda(5.0, choice);
        assert!((ratio - 1.0).abs() < 0.05, "{ratio}");
    }
}

fn monotone_sample() -> (Vec<f64>, Vec<f64>) {
    let t = grid(41);
    let y = t
        .iter()
        .enumerate()
        .map(|(j, t)| t + 0.8 * t * t + 0.15 * (5.0 * t).sin() + 0.08 * noise(j, 1))
        .collect();
    (t, y)
}

/// fda 6.3.0: `smooth.monotone` with `Lfdobj = 2` and `lambda / 41`, because it divides the sum of squares
/// by the number of points. Its 6 cubic B-splines span the same functions on the domain as 8 here, where
/// the knots go on outside. It integrates `exp(w)` more finely than the trapezoidal rule.
#[test]
fn penalised_monotone_smoothing_agrees_with_fda() {
    let (t, y) = monotone_sample();
    let expected = [
        (
            1e-4,
            [
                -0.025735238,
                0.430219886,
                0.808232639,
                1.131200619,
                1.668773522,
            ],
        ),
        (
            1e-2,
            [
                0.0066997001,
                0.4108658836,
                0.7931310943,
                1.1736134786,
                1.5789405071,
            ],
        ),
    ];
    for (lambda, values) in expected {
        let fit = smooth_monotone(&y, &t, 8, 4, lambda, 200).unwrap();
        assert!(fit.converged);
        for (k, v) in values.into_iter().enumerate() {
            let error = (fit.fitted[10 * k] - v).abs();
            assert!(error < 5e-5, "{lambda} {k}: {} {v}", fit.fitted[10 * k]);
        }
    }
}

/// Σ (y − f)² + λ w'Rw.
fn monotone_criterion(fit: &SmoothMonotoneResult, t: &[f64], y: &[f64], lambda: f64) -> f64 {
    let penalty = bspline_penalty_matrix(t, 8, 4, 2);
    let w = &fit.w_coefficients;
    let k = w.len();
    let rough: f64 = (0..k * k).map(|c| w[c % k] * penalty[c] * w[c / k]).sum();
    let rss: f64 = y
        .iter()
        .zip(&fit.fitted)
        .map(|(a, b)| (a - b).powi(2))
        .sum();
    rss + lambda * rough
}

/// The minimum of one criterion among the minima for other penalties, and the limit `a + b·exp(ct)`.
#[test]
fn monotone_smoothing_minimises_the_penalised_criterion() {
    let (t, y) = monotone_sample();
    let lambdas = [0.0, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0];
    let fits: Vec<SmoothMonotoneResult> = lambdas
        .iter()
        .map(|&l| smooth_monotone(&y, &t, 8, 4, l, 300).unwrap())
        .collect();
    for (&lambda, fit) in lambdas.iter().zip(&fits) {
        let best = monotone_criterion(fit, &t, &y, lambda);
        for other in &fits {
            assert!(best <= monotone_criterion(other, &t, &y, lambda) + 1e-9);
        }
    }

    let limit = smooth_monotone(&y, &t, 8, 4, 100.0, 300).unwrap();
    let least_squares = |c: f64| {
        let e: Vec<f64> = t.iter().map(|t| (c * t).exp()).collect();
        let (e_mean, y_mean) = (e.iter().sum::<f64>() / 41.0, y.iter().sum::<f64>() / 41.0);
        let product = |a: &[f64], a_mean: f64, b: &[f64], b_mean: f64| -> f64 {
            a.iter()
                .zip(b)
                .map(|(a, b)| (a - a_mean) * (b - b_mean))
                .sum()
        };
        let see = product(&e, e_mean, &e, e_mean);
        let sey = product(&e, e_mean, &y, y_mean);
        product(&y, y_mean, &y, y_mean) - sey * sey / see
    };
    let best = (1..4000)
        .map(|i| least_squares(-2.0 + 0.001 * i as f64 + 0.0001))
        .fold(f64::INFINITY, f64::min);
    let rss: f64 = y
        .iter()
        .zip(&limit.fitted)
        .map(|(a, b)| (a - b).powi(2))
        .sum();
    assert!((rss / best - 1.0).abs() < 1e-4, "{rss} {best}");
}

/// The mean of equal values is not always exact, so that the sum of squares around it is a rounding error.
#[test]
fn r_squared_of_a_constant_response_is_zero() {
    let (t, x, _) = sample(23);
    for level in [0.1, 0.7, 1.1e5, 1e-7] {
        let y = vec![level; 23];
        let lm = fregre_lm(&x, &y, None, 3).unwrap();
        assert_eq!(lm.r_squared, 0.0, "lm {level}");
        assert_eq!(
            fregre_pls(&x, &y, &t, 3, None).map_or(0.0, |f| f.r_squared),
            0.0
        );
        let pcr = elastic_pcr(&x, &y, &t, 2, PcaMethod::Vertical, 0.0, 2, 1e-4);
        assert_eq!(pcr.unwrap().r_squared, 0.0, "pcr {level}");
        let elastic = elastic_regression(&x, &y, &t, 4, 1e-3, 2, 1e-4);
        assert_eq!(elastic.unwrap().r_squared, 0.0, "elastic {level}");
        let mut shape = ScalarOnShapeConfig::default();
        shape.nbasis = 3;
        shape.max_iter_outer = 1;
        let shape = scalar_on_shape(&x, &y, &t, &shape);
        assert_eq!(shape.unwrap().r_squared, 0.0, "shape {level}");

        let mut curves = FdMatrix::zeros(23, 11);
        for i in 0..23 {
            for j in 0..11 {
                curves[(i, j)] = if j < 4 {
                    level
                } else {
                    level * (2.0 + x[(i, j)])
                };
            }
        }
        let fof = fof_regression(&x, &curves, &t, &t, 3, 3).unwrap();
        assert_eq!(fof.r_squared_t[..4], [0.0; 4], "fof {level}");

        assert!(sobol_indices(&lm, &x, &y, None).is_err());
        assert!(loo_cv_press(&lm, &x, &y, None).is_err());
        let importance = generic_permutation_importance(&lm, &x, &y, 5, 1).unwrap();
        assert_eq!(importance.baseline_metric, 0.0);
        assert!(generic_sobol_indices(&lm, &x, None, 50, 1).is_err());
        let lime = generic_lime(&lm, &x, None, 0, 50, 1.0, 1).unwrap();
        assert_eq!(lime.local_r_squared, 0.0);
    }
}

#[cfg(feature = "linalg")]
#[test]
fn r_squared_of_ridge_regression_with_a_constant_response_is_zero() {
    let (_, x, _) = sample(23);
    for level in [0.1, 0.7, 1.1e5, 1e-7] {
        let fit = fdars_core::regression::try_ridge_regression_fit(&x, &[level; 23], 0.1, true);
        assert_eq!(fit.unwrap().r_squared, 0.0, "{level}");
    }
}

#[test]
fn clusters_do_not_depend_on_units() {
    let (t, x, _) = sample(60);
    let mut x = x;
    for i in 0..60 {
        for j in 0..11 {
            x[(i, j)] += 1.5 * (i % 3) as f64;
        }
    }
    let mut em = FunFemConfig::default();
    em.k = 3;
    em.ncomp = 5;
    let mut kc = KcfcConfig::default();
    kc.k = 3;
    let reference: FunFemResult = funfem_cluster(&x, &t, &em).unwrap();
    let labels = kcfc_cluster(&x, &t, &kc).unwrap().cluster;
    for c in SCALES {
        let x2 = scaled(&x, c);
        let fit = funfem_cluster(&x2, &t, &em).unwrap();
        assert_eq!(fit.cluster, reference.cluster, "{c}");
        assert_eq!(fit.iterations, reference.iterations);
        assert_scaled(
            reference.membership.as_slice(),
            fit.membership.as_slice(),
            1.0,
            1e-9,
        );
        // Density of 60 scores in 2 dimensions.
        let shifted = reference.log_likelihood - 120.0 * c.ln();
        assert!((fit.log_likelihood / shifted - 1.0).abs() < 1e-9);
        assert_eq!(kcfc_cluster(&x2, &t, &kc).unwrap().cluster, labels, "{c}");
    }
}

#[test]
fn outliers_and_tests_do_not_depend_on_units() {
    let (t, x, y) = sample(60);
    let groups: Vec<usize> = (0..60).map(|i| i / 20).collect();
    let half = |x: &FdMatrix, first: usize| {
        let mut part = FdMatrix::zeros(30, 11);
        for i in 0..30 {
            for j in 0..11 {
                part[(i, j)] = x[(first + i, j)];
            }
        }
        part
    };
    let statistics = |c: f64| {
        let x = scaled(&x, c);
        let indices = muod(&x, MuodConfig::default()).unwrap();
        let hotelling = two_sample_mean_test(&half(&x, 0), &half(&x, 30), &t, 4).unwrap();
        let mut all = vec![
            try_outliers_threshold_lrt(&x, 30, 0.05, 0.1, 1, 0.9).unwrap(),
            hotelling.statistic,
            hotelling.p_value,
            oneway_anova_vstat(&x, &groups, &t).unwrap().p_value,
        ];
        all.extend(indices.shape_index);
        all.extend(indices.amplitude_index);
        all
    };
    let reference = statistics(1.0);
    let lm = fregre_lm(&x, &y, None, 4).unwrap();
    let sobol = generic_sobol_indices(&lm, &x, None, 100, 1).unwrap();
    for c in SCALES {
        assert_scaled(&reference, &statistics(c), 1.0, 1e-9);
        let lm = fregre_lm(&x, &scaled_vec(&y, c), None, 4).unwrap();
        let other = generic_sobol_indices(&lm, &x, None, 100, 1).unwrap();
        assert_scaled(&sobol.first_order, &other.first_order, 1.0, 1e-9);
    }
}

/// Residuals that are rounding errors are no evidence against the linear model, whatever their size.
#[test]
fn goodness_of_fit_ignores_rounding_errors() {
    let (_, x, y) = sample(40);
    let exact = fregre_lm(&x, &y, None, 4).unwrap().fitted_values;
    for c in [1.0, 1e3, 1e6, 1e9] {
        let fit = fregre_lm(&x, &scaled_vec(&exact, c), None, 4).unwrap();
        assert_eq!(flm_gof_test(&fit).unwrap().p_value, 1.0, "{c}");
        let constant = fregre_lm(&x, &[0.1 * c; 40], None, 4).unwrap();
        assert!(flm_gof_test(&constant).is_err(), "{c}");
    }
}

#[test]
fn soft_dtw_barycenters_do_not_depend_on_units() {
    let (_, x, _) = sample(12);
    let mut config = SoftDtwBarycenterConfig::default();
    config.gamma = 0.5;
    config.n_restarts = 3;
    let one = try_soft_dtw_barycenter(&x, 0.5, 200, 1e-6).unwrap();
    let best = try_soft_dtw_barycenter_with_config(&x, &config).unwrap();
    for c in SCALES {
        let x = scaled(&x, c);
        let other = try_soft_dtw_barycenter(&x, 0.5 * c * c, 200, 1e-6).unwrap();
        assert_eq!((one.n_iter, one.converged), (other.n_iter, other.converged));
        assert_scaled(&one.barycenter, &other.barycenter, c, 1e-9);
        config.gamma = 0.5 * c * c;
        let other = try_soft_dtw_barycenter_with_config(&x, &config).unwrap();
        assert_scaled(&best.barycenter, &other.barycenter, c, 1e-9);
    }
}

#[test]
fn completed_curves_do_not_depend_on_units() {
    let (t, x, _) = sample(60);
    let mut spm = SpmConfig::default();
    spm.ncomp = 3;
    let mut partial = PartialDomainConfig::default();
    partial.ncomp = 3;
    let complete = |c: f64, t_unit: f64| {
        let (x, t) = (scaled(&x, c), scaled_vec(&t, t_unit));
        let chart = spm_phase1(&x, &t, &spm).unwrap();
        let curve: Vec<f64> = (0..11).map(|j| x[(1, j)]).collect();
        let result = spm_monitor_partial(&chart, &curve, &t, 5, &partial).unwrap();
        (result.completed_curve.unwrap(), result.t2)
    };
    let (curve, t2) = complete(1.0, 1.0);
    for c in SCALES {
        for (x_unit, t_unit) in [(c, 1.0), (1.0, c)] {
            let (other, other_t2) = complete(x_unit, t_unit);
            assert_scaled(&curve, &other, x_unit, 1e-9);
            assert_scaled(&[t2], &[other_t2], 1.0, 1e-9);
        }
    }
}

#[test]
fn gaussian_processes_work_for_all_variances() {
    let t = grid(31);
    for kernel in [0, 1] {
        let sample = |variance: f64| {
            let length_scale = 0.2;
            let kernel = if kernel == 0 {
                CovKernel::Gaussian {
                    length_scale,
                    variance,
                }
            } else {
                CovKernel::Exponential {
                    length_scale,
                    variance,
                }
            };
            generate_gaussian_process(3, &kernel, &t, None, Some(1)).unwrap()
        };
        let reference = sample(1.0);
        for c in SCALES {
            let other = sample(c * c);
            assert_scaled(
                reference.samples.as_slice(),
                other.samples.as_slice(),
                c,
                1e-4,
            );
        }
    }
}

/// A missing or overflowing response is not a constant one: it has to stay visible.
#[test]
fn nan_and_overflowing_responses_are_not_constant() {
    let (_, x, y) = sample(40);
    let fit = fregre_lm(&x, &y, None, 3).unwrap();
    let mut missing = y.clone();
    missing[7] = f64::NAN;
    let importance = |y: &[f64]| generic_permutation_importance(&fit, &x, y, 5, 1).unwrap();
    let result = importance(&missing);
    assert!(result.baseline_metric.is_nan());
    assert!(result.importance.iter().all(|v| v.is_nan()));
    assert!(importance(&scaled_vec(&y, 1e160)).baseline_metric.is_nan());

    let constant = "total sum of squares is zero";
    for y in [missing, scaled_vec(&y, 1e160)] {
        if let Err(e) = fpc_permutation_importance(&fit, &x, &y, 5, 1) {
            assert!(!e.to_string().contains(constant), "{e}");
        }
        match loo_cv_press(&fit, &x, &y, None) {
            Ok(press) => assert!(!press.press.is_finite()),
            Err(e) => assert!(!e.to_string().contains(constant), "{e}"),
        }
        match sobol_indices(&fit, &x, &y, None) {
            Ok(sobol) => assert!(!sobol.var_y.is_finite()),
            Err(e) => assert!(!e.to_string().contains("variance of y is zero"), "{e}"),
        }
    }
}
