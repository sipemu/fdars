//! GH #158: the stability analysis compares coefficients for the same components, and labels that are
//! not classes of the model are an error.
//!
//! Reference values: least squares on fixed scores with the same resamples, the standard errors of the
//! linear and the logistic model, and repeated samples.

use fdars_core::classification::fclassif_lda_fit;
use fdars_core::conformal::{cv_conformal_classification, ClassificationScore};
use fdars_core::explain::*;
use fdars_core::explain_generic::*;
use fdars_core::matrix::FdMatrix;
use fdars_core::regression::{fdata_to_pc, FpcaResult};
use fdars_core::scalar_on_function::{fregre_lm, functional_logistic};
use fdars_core::FdarError;
use nalgebra::{DMatrix, DVector};
use rand::prelude::*;
use rand_distr::StandardNormal;

const M: usize = 21;
const K: usize = 3;
const NOISE: f64 = 0.5;
const GAMMA: [f64; K] = [2.0, -1.0, 0.3];

fn grid() -> Vec<f64> {
    (0..M).map(|j| j as f64 / (M - 1) as f64).collect()
}

struct Sample {
    x: FdMatrix,
    z: FdMatrix,
    y: Vec<f64>,
    y01: Vec<f64>,
}

/// Curves with exactly three components, whose variances 1.2, 1.1 and 1.0 are so close that refits
/// change their order. The curves of all refits span the same space.
fn sample(n: usize, seed: u64) -> Sample {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut s = Sample {
        x: FdMatrix::zeros(n, M),
        z: FdMatrix::zeros(n, 1),
        y: vec![0.0; n],
        y01: vec![0.0; n],
    };
    let t = grid();
    for i in 0..n {
        let mut normal = || -> f64 { rng.sample(StandardNormal) };
        let a = [1.2, 1.1, 1.0].map(|v: f64| v.sqrt() * normal());
        for j in 0..M {
            s.x[(i, j)] = 1.0 + (0..K).map(|k| a[k] * phi(k, t[j])).sum::<f64>();
        }
        s.z[(i, 0)] = normal() + 0.5 * a[0];
        let eta: f64 = (0..K).map(|k| GAMMA[k] * a[k]).sum();
        s.y[i] = 1.0 + eta + NOISE * normal();
        s.y01[i] = f64::from(rng.gen::<f64>() < 1.0 / (1.0 + (-0.5 * eta).exp()));
    }
    s
}

fn phi(k: usize, t: f64) -> f64 {
    2.0_f64.sqrt() * (std::f64::consts::PI * (k + 1) as f64 * t).sin()
}

/// Intercept, scores of the components of all curves, and covariates.
fn design(fpca: &FpcaResult, z: Option<&FdMatrix>) -> DMatrix<f64> {
    let p = z.map_or(0, FdMatrix::ncols);
    DMatrix::from_fn(fpca.scores.nrows(), 1 + K + p, |i, c| match c {
        0 => 1.0,
        c if c <= K => fpca.scores[(i, c - 1)],
        c => z.unwrap()[(i, c - 1 - K)],
    })
}

fn sd(v: &[f64]) -> f64 {
    let mean = v.iter().sum::<f64>() / v.len() as f64;
    (v.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (v.len() - 1) as f64).sqrt()
}

/// Standard deviation of the coefficients of least squares on fixed scores, with the resamples of the
/// functions.
fn fixed_component_std(s: &Sample, z: Option<&FdMatrix>, n_boot: usize, seed: u64) -> Vec<f64> {
    let fpca = fdata_to_pc(&s.x, K, &grid()).unwrap();
    let d = design(&fpca, z);
    let n = d.nrows();
    let mut rng = StdRng::seed_from_u64(seed);
    let coefs: Vec<DVector<f64>> = (0..n_boot)
        .map(|_| {
            let idx: Vec<usize> = (0..n).map(|_| rng.gen_range(0..n)).collect();
            let db = d.select_rows(&idx);
            let yb = DVector::from_iterator(n, idx.iter().map(|&i| s.y[i]));
            (db.transpose() * &db)
                .cholesky()
                .unwrap()
                .solve(&(db.transpose() * yb))
        })
        .collect();
    (1..=K)
        .map(|k| sd(&coefs.iter().map(|c| c[k]).collect::<Vec<_>>()))
        .collect()
}

fn assert_close(actual: &[f64], expected: &[f64], rel: f64, what: &str) {
    assert_eq!(actual.len(), expected.len(), "{what}");
    for (a, e) in actual.iter().zip(expected) {
        assert!(
            (a - e).abs() <= rel * e.abs(),
            "{what}: {actual:?} instead of {expected:?}"
        );
    }
}

#[test]
fn coefficient_std_is_that_of_fixed_components() {
    let s = sample(60, 1);
    for z in [None, Some(&s.z)] {
        let expected = fixed_component_std(&s, z, 50, 7);
        let a = explanation_stability(&s.x, &s.y, z, K, 50, 7).unwrap();
        assert_close(&a.coefficient_std, &expected, 1e-8, "explanation_stability");
        let task = TaskType::Regression;
        let g = generic_stability(&s.x, &s.y, z, K, 50, 7, task).unwrap();
        assert_eq!(a, g);
    }
}

#[test]
fn coefficient_std_agrees_with_the_standard_error() {
    let n = 300;
    let s = sample(n, 2);
    let fpca = fdata_to_pc(&s.x, K, &grid()).unwrap();
    let analytic: Vec<f64> = (0..K)
        .map(|k| {
            NOISE
                / fpca
                    .scores
                    .column(k)
                    .iter()
                    .map(|v| v * v)
                    .sum::<f64>()
                    .sqrt()
        })
        .collect();
    let a = explanation_stability(&s.x, &s.y, None, K, 1000, 3).unwrap();
    assert_close(&a.coefficient_std, &analytic, 0.15, "standard error");
}

/// Standard deviation of the coefficients over new samples, for the components `phi` of the
/// simulation, against the mean of the bootstrap estimates.
#[test]
fn coefficient_std_agrees_with_repeated_samples() {
    let (n, reps) = (60, 300);
    let mut coefs = vec![Vec::new(); K];
    let mut estimates = Vec::new();
    for r in 0..reps {
        let s = sample(n, 1000 + r);
        let fit = fregre_lm(&s.x, &s.y, None, K).unwrap();
        let t = grid();
        for (k, c) in coefs.iter_mut().enumerate() {
            // The trapezoidal rule is exact for products of these sines.
            let sum: f64 = (0..M).map(|j| fit.beta_t[j] * phi(k, t[j])).sum();
            c.push(sum / (M - 1) as f64);
        }
        if r < 10 {
            let a = explanation_stability(&s.x, &s.y, None, K, 50, r).unwrap();
            estimates.extend(a.coefficient_std);
        }
    }
    // All components have nearly the same variance, and so do their coefficients.
    let simulated = coefs.iter().map(|c| sd(c)).sum::<f64>() / K as f64;
    let estimated = estimates.iter().sum::<f64>() / estimates.len() as f64;
    assert_close(&[estimated], &[simulated], 0.1, "repeated samples");
}

#[test]
fn logistic_coefficient_std_agrees_with_the_standard_error() {
    let s = sample(200, 4);
    let fit = functional_logistic(&s.x, &s.y01, None, K, 50, 1e-9).unwrap();
    let d = design(&fit.fpca, None);
    let w = DMatrix::from_diagonal(&DVector::from_iterator(
        d.nrows(),
        fit.probabilities.iter().map(|p| p * (1.0 - p)),
    ));
    let covariance = (d.transpose() * w * &d).try_inverse().unwrap();
    let analytic: Vec<f64> = (1..=K).map(|k| covariance[(k, k)].sqrt()).collect();
    let a = explanation_stability_logistic(&s.x, &s.y01, None, K, 150, 5).unwrap();
    assert_close(&a.coefficient_std, &analytic, 0.15, "logistic");
    let task = TaskType::BinaryClassification;
    let g = generic_stability(&s.x, &s.y01, None, K, 150, 5, task).unwrap();
    assert_eq!(a, g);
}

/// Uncorrelated scores with variances 1.2, 1.1 and 1.0: the components of all curves are `phi`, with
/// coefficients many standard errors apart. Refits have the components in another order or rotated, but
/// each ranks the effects of `phi` alike.
#[test]
fn importance_ranking_is_stable_for_clear_effects() {
    let n = 200;
    let mut rng = StdRng::seed_from_u64(6);
    let raw = DMatrix::from_fn(n, 1 + K, |_, c| match c {
        0 => 1.0,
        _ => rng.sample::<f64, _>(StandardNormal),
    });
    let q = raw.qr().q();
    let score = |i: usize, k: usize| q[(i, k + 1)] * ([1.2, 1.1, 1.0][k] * n as f64).sqrt();
    let t = grid();
    let mut x = FdMatrix::zeros(n, M);
    let mut y = vec![0.0; n];
    for i in 0..n {
        for j in 0..M {
            x[(i, j)] = (0..K).map(|k| score(i, k) * phi(k, t[j])).sum();
        }
        y[i] = (0..K).map(|k| GAMMA[k] * score(i, k)).sum::<f64>()
            + NOISE * rng.sample::<f64, _>(StandardNormal);
    }
    let fit = fregre_lm(&x, &y, None, K).unwrap();
    for (c, g) in fit.coefficients[1..=K].iter().zip(GAMMA) {
        assert!((c.abs() - g.abs()).abs() < 0.15, "{:?}", fit.coefficients);
    }
    let a = explanation_stability(&x, &y, None, K, 100, 8).unwrap();
    assert!(a.importance_stability > 0.999, "{}", a.importance_stability);
}

/// The fits use at most as many components as there are points.
#[test]
fn more_components_than_points() {
    let s = sample(40, 9);
    let mut x = FdMatrix::zeros(40, 3);
    for j in 0..3 {
        x.column_mut(j).copy_from_slice(s.x.column(3 + 7 * j));
    }
    let a = explanation_stability(&x, &s.y, None, 5, 10, 1).unwrap();
    assert_eq!(a, explanation_stability(&x, &s.y, None, 3, 10, 1).unwrap());
    let l = explanation_stability_logistic(&x, &s.y01, None, 5, 10, 1).unwrap();
    assert_eq!(l.coefficient_std.len(), 3);
}

// ─── Labels ──────────────────────────────────────────────────────────────────

fn assert_labels_rejected<T: std::fmt::Debug>(r: Result<T, FdarError>, what: &str) {
    match r {
        Err(FdarError::InvalidParameter { parameter, message }) => {
            assert_eq!(parameter, "y", "{what}");
            assert!(message.contains("labels must be"), "{what}: {message}");
        }
        other => panic!("{what}: {other:?}"),
    }
}

#[test]
fn logistic_functions_reject_other_labels() {
    let s = sample(60, 10);
    let fit = functional_logistic(&s.x, &s.y01, None, K, 50, 1e-9).unwrap();
    let sign: Vec<f64> = s.y01.iter().map(|v| 2.0 * v - 1.0).collect();
    let mut one_wrong = s.y01.clone();
    one_wrong[59] = 2.0;
    let binary = TaskType::BinaryClassification;
    let depth = DepthType::FraimanMuniz;
    let call = |y: &[f64]| -> Vec<(&'static str, Result<(), FdarError>)> {
        let x = &s.x;
        vec![
            (
                "importance",
                fpc_permutation_importance_logistic(&fit, x, y, 2, 1).map(drop),
            ),
            (
                "importance with covariates",
                fpc_permutation_importance_logistic_with_covariates(&fit, x, y, None, 2, 1)
                    .map(drop),
            ),
            (
                "conditional importance",
                conditional_permutation_importance_logistic(&fit, x, y, None, 3, 2, 1).map(drop),
            ),
            (
                "generic importance",
                generic_permutation_importance(&fit, x, y, 2, 1).map(drop),
            ),
            (
                "generic conditional importance",
                generic_conditional_permutation_importance(&fit, x, y, None, 3, 2, 1).map(drop),
            ),
            (
                "depth",
                regression_depth_logistic(&fit, x, y, None, 5, depth, 1).map(drop),
            ),
            (
                "stability",
                explanation_stability_logistic(x, y, None, K, 5, 1).map(drop),
            ),
            (
                "generic stability",
                generic_stability(x, y, None, K, 5, 1, binary).map(drop),
            ),
            ("calibration", calibration_diagnostics(&fit, y, 5).map(drop)),
            ("ece", expected_calibration_error(&fit, y, 5).map(drop)),
        ]
    };
    for (name, r) in call(&s.y01) {
        r.unwrap_or_else(|e| panic!("{name}: {e}"));
    }
    for y in [&sign, &one_wrong] {
        for (name, r) in call(y) {
            assert_labels_rejected(r, name);
        }
    }
}

#[test]
fn generic_importance_rejects_labels_that_are_not_classes() {
    let s = sample(60, 11);
    for g in [2usize, 3] {
        // Classes by the size of the response; a classifier numbers its classes from 0.
        let class = |i: usize| (((s.y[i] + 4.0) / 8.0 * g as f64) as usize).min(g - 1);
        let from_one: Vec<usize> = (0..60).map(|i| class(i) + 1).collect();
        let fit = fclassif_lda_fit(&s.x, &from_one, None, K).unwrap();
        let y: Vec<f64> = (0..60).map(|i| class(i) as f64).collect();
        let r = generic_permutation_importance(&fit, &s.x, &y, 2, 1).unwrap();
        assert_eq!(r.baseline_metric, fit.result.accuracy);
        for shift in [1.0, -1.0, 0.5] {
            let other: Vec<f64> = y.iter().map(|v| v + shift).collect();
            let r = generic_permutation_importance(&fit, &s.x, &other, 2, 1);
            assert_labels_rejected(r, "generic importance");
            let r = generic_conditional_permutation_importance(&fit, &s.x, &other, None, 3, 2, 1);
            assert_labels_rejected(r, "generic conditional importance");
        }
    }
}

/// Labels 1 and 2 with two probabilities per curve: class 1 got the probability of class 2.
#[test]
fn cross_conformal_rejects_labels_without_a_probability() {
    let s = sample(60, 12);
    let run = |shift: usize| {
        let y: Vec<usize> = s.y01.iter().map(|&v| v as usize + shift).collect();
        let (x, lac) = (&s.x, ClassificationScore::Lac);
        let probs = |a: &FdMatrix,
                     b: &[usize],
                     _: Option<&FdMatrix>,
                     c: &FdMatrix,
                     _: Option<&FdMatrix>| {
            let y: Vec<f64> = b.iter().map(|&v| (v - shift) as f64).collect();
            let fit = functional_logistic(a, &y, None, K, 25, 1e-6).ok()?;
            let p = fit.predict(c, None);
            Some((p.iter().map(|&p| vec![1.0 - p, p]).collect(), vec![]))
        };
        cv_conformal_classification(x, &y, x, None, None, probs, 5, lac, 0.1, 1)
    };
    assert_eq!(run(0).unwrap().predicted_classes.len(), 60);
    assert_labels_rejected(run(1), "cv_conformal_classification");
}
