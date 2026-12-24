//! GH #124: explanations of models with scalar covariates.
//!
//! Reference values come from models with known answers and from the public predict functions.

use fdars_core::classification::fclassif_lda_fit;
use fdars_core::explain::*;
use fdars_core::explain_generic::*;
use fdars_core::matrix::FdMatrix;
use fdars_core::scalar_on_function::{
    fregre_lm, functional_logistic, predict_fregre_lm, predict_functional_logistic, FregreLmResult,
    FunctionalLogisticResult,
};
use fdars_core::FdarError;
use rand::prelude::*;

const N: usize = 40;
const M: usize = 15;
const K: usize = 3;

struct Fits {
    x: FdMatrix,
    z: FdMatrix,
    y: Vec<f64>,
    y01: Vec<f64>,
    lm: FregreLmResult,
    logit: FunctionalLogisticResult,
}

fn wave(i: usize, freq: f64) -> f64 {
    (freq * i as f64 + 0.3).sin()
}

/// Curves with three free scores.
fn curves(n: usize, shift: usize) -> FdMatrix {
    let mut x = FdMatrix::zeros(n, M);
    for i in 0..n {
        let u = i + shift;
        let (a, b, c) = (wave(u, 1.7), wave(u, 2.9), wave(u, 4.3));
        for j in 0..M {
            let t = j as f64 / (M - 1) as f64;
            x[(i, j)] = a * (3.0 * t).sin() + 0.8 * b * (5.0 * t).cos() + 0.5 * c * (9.0 * t).sin();
        }
    }
    x
}

/// Fits with two covariates. The first one is correlated with the scores.
fn fits() -> Fits {
    let x = curves(N, 0);
    let mut z = FdMatrix::zeros(N, 2);
    let mut y = vec![0.0; N];
    let mut y01 = vec![0.0; N];
    for i in 0..N {
        let (a, b) = (wave(i, 1.7), wave(i, 2.9));
        z[(i, 0)] = 0.7 * a + wave(i, 0.9) + 1.0;
        z[(i, 1)] = wave(i, 0.5);
        let noise = wave(i, 12.3);
        y[i] = a - b + 3.0 * z[(i, 0)] - 2.0 * z[(i, 1)] + 0.2 * noise;
        y01[i] = f64::from(a - b + 2.0 * (z[(i, 0)] - 1.0) + 1.5 * noise > 0.0);
    }
    let lm = fregre_lm(&x, &y, Some(&z), K).unwrap();
    let logit = functional_logistic(&x, &y01, Some(&z), K, 50, 1e-8).unwrap();
    Fits {
        x,
        z,
        y,
        y01,
        lm,
        logit,
    }
}

fn assert_close(a: f64, b: f64, tol: f64) {
    assert!((a - b).abs() <= tol, "{a} != {b}");
}

fn assert_needs_covariates<T>(r: Result<T, FdarError>, what: &str) {
    match r {
        Err(FdarError::InvalidDimension { parameter, .. }) => {
            assert_eq!(parameter, "scalar_covariates", "{what}");
        }
        Err(e) => panic!("{what}: {e}"),
        Ok(_) => panic!("{what}: no error"),
    }
}

fn assert_not_finite<T>(r: Result<T, FdarError>, name: &str, what: &str) {
    match r {
        Err(FdarError::InvalidParameter { parameter, .. }) => {
            assert_eq!(parameter, name, "{what}");
        }
        Err(e) => panic!("{what}: {e}"),
        Ok(_) => panic!("{what}: no error"),
    }
}

fn with_nan(a: &FdMatrix, i: usize) -> FdMatrix {
    let mut a = a.clone();
    a[(i, 0)] = f64::NAN;
    a
}

// ─── Friedman's H ────────────────────────────────────────────────────────────

#[test]
fn friedman_h_of_a_linear_model_is_zero() {
    // A linear model has no interaction. H^2 was 0.99 because of the covariates.
    let f = fits();
    for (j, k) in [(0, 1), (1, 2), (2, 0)] {
        let h = friedman_h_statistic(&f.lm, &f.x, j, k, 6).unwrap();
        assert_close(h.h_squared, 0.0, 1e-20);
        let g = generic_friedman_h(&f.lm, &f.x, Some(&f.z), j, k, 6).unwrap();
        assert_close(g.h_squared, 0.0, 1e-20);

        // The covariate terms only shift the surface.
        let shift = g.pdp_2d[(0, 0)] - h.pdp_2d[(0, 0)];
        let mean_term: f64 = (0..2)
            .map(|c| f.lm.gamma[c] * f.z.column(c).iter().sum::<f64>() / N as f64)
            .sum();
        assert_close(shift, mean_term, 1e-10);
        for (a, b) in g.pdp_2d.as_slice().iter().zip(h.pdp_2d.as_slice()) {
            assert_close(a - b, shift, 1e-10);
        }
    }
    // Other curves than the training curves.
    let h = friedman_h_statistic(&f.lm, &curves(17, 100), 0, 1, 6).unwrap();
    assert_close(h.h_squared, 0.0, 1e-20);
}

// ─── Covariates that are missing ─────────────────────────────────────────────

#[test]
fn metrics_need_the_covariates_of_the_model() {
    let f = fits();
    let labels: Vec<usize> = f.y01.iter().map(|&v| v as usize).collect();
    let lda = fclassif_lda_fit(&f.x, &labels, Some(&f.z), K).unwrap();
    let (x, y, y01) = (&f.x, &f.y, &f.y01);

    assert_needs_covariates(fpc_permutation_importance(&f.lm, x, y, 3, 1), "linear");
    assert_needs_covariates(
        fpc_permutation_importance_logistic(&f.logit, x, y01, 3, 1),
        "logistic",
    );
    let models: [(&str, &dyn FpcPredictor, &[f64]); 3] = [
        ("generic linear", &f.lm, y),
        ("generic logistic", &f.logit, y01),
        ("generic LDA", &lda, y01),
    ];
    for (what, model, y) in models {
        assert_needs_covariates(generic_permutation_importance(model, x, y, 3, 1), what);
        assert_needs_covariates(
            generic_conditional_permutation_importance(model, x, y, None, 3, 3, 1),
            what,
        );
    }
    assert_needs_covariates(
        conditional_permutation_importance(&f.lm, x, y, None, 3, 3, 1),
        "conditional linear",
    );
    assert_needs_covariates(
        conditional_permutation_importance_logistic(&f.logit, x, y01, None, 3, 3, 1),
        "conditional logistic",
    );
}

#[test]
fn explanations_that_mix_fitted_and_new_predictions_need_the_covariates() {
    let f = fits();
    let (x, dt) = (&f.x, DepthType::FraimanMuniz);
    assert_needs_covariates(influence_diagnostics(&f.lm, x, None), "influence");
    assert_needs_covariates(dfbetas_dffits(&f.lm, x, None), "dfbetas");
    assert_needs_covariates(loo_cv_press(&f.lm, x, &f.y, None), "press");
    assert_needs_covariates(regression_depth(&f.lm, x, &f.y, None, 5, dt, 1), "depth");
    assert_needs_covariates(
        regression_depth_logistic(&f.logit, x, &f.y01, None, 5, dt, 1),
        "depth logistic",
    );
    assert_needs_covariates(anchor_explanation(&f.lm, x, None, 0, 0.9, 4), "anchor");
    assert_needs_covariates(
        anchor_explanation_logistic(&f.logit, x, None, 0, 0.9, 4),
        "anchor logistic",
    );
    assert_needs_covariates(
        counterfactual_logistic(&f.logit, x, None, 0, 100, 0.5),
        "counterfactual logistic",
    );
}

#[test]
fn stability_checks_the_rows_of_the_covariates() {
    let f = fits();
    for rows in [N - 1, N + 1] {
        let z = FdMatrix::zeros(rows, 1);
        for (y, task) in [
            (&f.y, TaskType::Regression),
            (&f.y01, TaskType::BinaryClassification),
        ] {
            assert_needs_covariates(
                generic_stability(&f.x, y, Some(&z), K, 5, 1, task),
                &format!("{rows} rows"),
            );
        }
    }
}

// ─── NaN and other curves in the logistic functions ──────────────────────────

#[test]
fn nan_is_not_class_0() {
    let f = fits();
    let plain = functional_logistic(&f.x, &f.y01, None, K, 50, 1e-8).unwrap();
    let (bad, bad_z) = (with_nan(&f.x, 3), with_nan(&f.z, 3));
    let (y01, logit, z) = (&f.y01, &f.logit, Some(&f.z));
    assert_not_finite(
        fpc_permutation_importance_logistic(&plain, &bad, y01, 3, 1),
        "data",
        "permutation",
    );
    for (x, z, name) in [(&bad, z, "data"), (&f.x, Some(&bad_z), "scalar_covariates")] {
        assert_not_finite(
            conditional_permutation_importance_logistic(logit, x, y01, z, 3, 3, 1),
            name,
            "conditional",
        );
        assert_not_finite(
            anchor_explanation_logistic(logit, x, z, 0, 0.9, 4),
            name,
            "anchor",
        );
        assert_not_finite(
            counterfactual_logistic(logit, x, z, 3, 100, 0.5),
            name,
            "counterfactual",
        );
        // The other curves do not matter for a counterfactual.
        assert_eq!(
            counterfactual_logistic(logit, x, z, 0, 100, 0.5),
            counterfactual_logistic(logit, &f.x, Some(&f.z), 0, 100, 0.5)
        );
    }
}

#[test]
fn baseline_accuracy_is_that_of_the_given_curves() {
    // It was the accuracy of the training curves, compared with the labels of the given ones.
    let f = fits();
    let fit = functional_logistic(&f.x, &f.y01, None, K, 50, 1e-8).unwrap();
    let x = curves(25, 200);
    let p = predict_functional_logistic(&fit, &x, None);
    let y: Vec<f64> = p.iter().map(|&p| f64::from(p >= 0.5)).collect();
    let r = fpc_permutation_importance_logistic(&fit, &x, &y, 5, 1).unwrap();
    assert_eq!(r.baseline_metric, 1.0);
}

// ─── Permutation importance against the public predict functions ─────────────

/// Curves `mean + sum_k scores_k phi_k`, whose scores are `scores`.
fn curves_from_scores(model: &dyn FpcPredictor, scores: &FdMatrix) -> FdMatrix {
    let mut x = FdMatrix::zeros(scores.nrows(), M);
    for i in 0..scores.nrows() {
        for j in 0..M {
            x[(i, j)] = model.fpca_mean()[j]
                + (0..K)
                    .map(|k| scores[(i, k)] * model.fpca_rotation()[(j, k)])
                    .sum::<f64>();
        }
    }
    x
}

/// Mean metric of the predictions for curves with permuted scores `k`.
fn permuted_metric(
    model: &dyn FpcPredictor,
    x: &FdMatrix,
    k: usize,
    n_perm: usize,
    rng: &mut StdRng,
    metric: &dyn Fn(&FdMatrix) -> f64,
) -> f64 {
    let scores = model.project(x);
    let mut sum = 0.0;
    for _ in 0..n_perm {
        let mut idx: Vec<usize> = (0..x.nrows()).collect();
        idx.shuffle(rng);
        let mut permuted = scores.clone();
        for (i, &j) in idx.iter().enumerate() {
            permuted[(i, k)] = scores[(j, k)];
        }
        sum += metric(&curves_from_scores(model, &permuted));
    }
    sum / n_perm as f64
}

fn r_squared(y: &[f64], p: &[f64]) -> f64 {
    let mean = y.iter().sum::<f64>() / y.len() as f64;
    let tot: f64 = y.iter().map(|v| (v - mean).powi(2)).sum();
    1.0 - y.iter().zip(p).map(|(v, p)| (v - p).powi(2)).sum::<f64>() / tot
}

fn accuracy(y: &[f64], p: &[f64]) -> f64 {
    let hits = y.iter().zip(p).filter(|(&y, &p)| (p >= 0.5) == (y > 0.5));
    hits.count() as f64 / y.len() as f64
}

fn assert_importance(
    r: &FpcPermutationImportance,
    baseline: f64,
    permuted: impl Fn(usize) -> f64,
    tol: f64,
) {
    assert_close(r.baseline_metric, baseline, tol);
    for k in 0..K {
        let p = permuted(k);
        assert_close(r.permuted_metric[k], p, tol);
        assert_close(r.importance[k], baseline - p, tol);
    }
}

#[test]
fn permutation_importance_agrees_with_the_predict_functions() {
    let f = fits();
    let (x, z, n_perm, seed) = (&f.x, Some(&f.z), 7, 11);
    let r2 = |x: &FdMatrix| r_squared(&f.y, &predict_fregre_lm(&f.lm, x, z));
    let acc = |x: &FdMatrix| accuracy(&f.y01, &predict_functional_logistic(&f.logit, x, z));

    // One random stream for all components.
    let stream = |model: &dyn FpcPredictor, metric: &dyn Fn(&FdMatrix) -> f64| -> Vec<f64> {
        let mut rng = StdRng::seed_from_u64(seed);
        (0..K)
            .map(|k| permuted_metric(model, x, k, n_perm, &mut rng, metric))
            .collect()
    };
    let want = stream(&f.lm, &r2);
    let r = fpc_permutation_importance_with_covariates(&f.lm, x, &f.y, z, n_perm, seed).unwrap();
    assert_importance(&r, r2(x), |k| want[k], 1e-10);
    assert_close(r.baseline_metric, f.lm.r_squared, 1e-10);

    let want = stream(&f.logit, &acc);
    let r =
        fpc_permutation_importance_logistic_with_covariates(&f.logit, x, &f.y01, z, n_perm, seed)
            .unwrap();
    assert_importance(&r, acc(x), |k| want[k], 1e-15);
    assert_eq!(r.baseline_metric, f.logit.accuracy);

    // One stream per component.
    let own = |model: &dyn FpcPredictor, k: usize, metric: &dyn Fn(&FdMatrix) -> f64| {
        let mut rng = StdRng::seed_from_u64(seed + k as u64);
        permuted_metric(model, x, k, n_perm, &mut rng, metric)
    };
    let r = generic_permutation_importance_with_covariates(&f.lm, x, &f.y, z, n_perm, seed);
    assert_importance(&r.unwrap(), r2(x), |k| own(&f.lm, k, &r2), 1e-10);
    let r = generic_permutation_importance_with_covariates(&f.logit, x, &f.y01, z, n_perm, seed);
    assert_importance(&r.unwrap(), acc(x), |k| own(&f.logit, k, &acc), 1e-15);
}

#[test]
fn permutation_importance_of_a_classifier_with_covariates() {
    let f = fits();
    let labels: Vec<usize> = f.y01.iter().map(|&v| v as usize).collect();
    let fit = fclassif_lda_fit(&f.x, &labels, Some(&f.z), K).unwrap();
    let r = generic_permutation_importance_with_covariates(&fit, &f.x, &f.y01, Some(&f.z), 7, 11);
    let r = r.unwrap();
    assert_eq!(r.baseline_metric, fit.result.accuracy);
    assert_eq!(r.permuted_metric.len(), K);
    for (k, &got) in r.permuted_metric.iter().enumerate() {
        let mut rng = StdRng::seed_from_u64(11 + k as u64);
        let want = permuted_metric(&fit, &f.x, k, 7, &mut rng, &|x| {
            let s = fit.project(x);
            let p: Vec<f64> = (0..N)
                .map(|i| fit.predict_from_scores(&s.row(i), Some(&f.z.row(i))))
                .collect();
            accuracy(&f.y01, &p)
        });
        assert_close(got, want, 1e-15);
    }
}

#[test]
fn with_covariates_versions_check_and_match_the_old_functions() {
    let f = fits();
    let (x, y, y01) = (&f.x, &f.y, &f.y01);
    for (r, c) in [(N, 1), (N, 3), (N - 1, 2), (N + 1, 2)] {
        let z = FdMatrix::zeros(r, c);
        let (z, what) = (Some(&z), format!("{r} x {c}"));
        assert_needs_covariates(
            fpc_permutation_importance_with_covariates(&f.lm, x, y, z, 3, 1),
            &what,
        );
        assert_needs_covariates(
            fpc_permutation_importance_logistic_with_covariates(&f.logit, x, y01, z, 3, 1),
            &what,
        );
        assert_needs_covariates(
            generic_permutation_importance_with_covariates(&f.lm, x, y, z, 3, 1),
            &what,
        );
        assert_needs_covariates(generic_exact_shap_values(&f.logit, x, z), &what);
    }
    assert_needs_covariates(generic_exact_shap_values(&f.lm, x, None), "SHAP");

    // Models without covariates.
    let lm = fregre_lm(x, y, None, K).unwrap();
    let logit = functional_logistic(x, y01, None, K, 50, 1e-8).unwrap();
    assert_eq!(
        fpc_permutation_importance(&lm, x, y, 9, 3),
        fpc_permutation_importance_with_covariates(&lm, x, y, None, 9, 3)
    );
    assert_eq!(
        fpc_permutation_importance_logistic(&logit, x, y01, 9, 3),
        fpc_permutation_importance_logistic_with_covariates(&logit, x, y01, None, 9, 3)
    );
    assert_eq!(
        generic_permutation_importance(&logit, x, y01, 9, 3),
        generic_permutation_importance_with_covariates(&logit, x, y01, None, 9, 3)
    );
}

// ─── Exact Shapley values ────────────────────────────────────────────────────

/// Shapley values by their definition: the mean change of the prediction when the scores of the
/// curve replace the mean scores one after the other, over all orders of the components.
fn shapley_by_orders(f: &dyn Fn(&[f64]) -> f64, curve: &[f64], mean: &[f64]) -> Vec<f64> {
    let orders = [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ];
    let mut phi = vec![0.0; 3];
    for order in orders {
        let mut s = mean.to_vec();
        for k in order {
            let before = f(&s);
            s[k] = curve[k];
            phi[k] += (f(&s) - before) / 6.0;
        }
    }
    phi
}

#[test]
fn exact_shap_values_are_the_shapley_values_and_add_up() {
    let f = fits();
    let labels: Vec<usize> = f.y01.iter().map(|&v| v as usize).collect();
    let lda = fclassif_lda_fit(&f.x, &labels, Some(&f.z), K).unwrap();
    let models: [&dyn FpcPredictor; 3] = [&f.lm, &f.logit, &lda];
    for model in models {
        let r = generic_exact_shap_values(model, &f.x, Some(&f.z)).unwrap();
        let scores = model.project(&f.x);
        for i in 0..N {
            let z = f.z.row(i);
            let predict = |s: &[f64]| model.predict_from_scores(s, Some(&z));
            let want = shapley_by_orders(&predict, &scores.row(i), &r.mean_scores);
            for k in 0..K {
                assert_close(r.values[(i, k)], want[k], 1e-12);
            }
            assert_close(r.base_values[i], predict(&r.mean_scores), 0.0);
            assert_close(r.predictions[i], predict(&scores.row(i)), 0.0);
            let sum = r.base_values[i] + r.values.row(i).iter().sum::<f64>();
            assert_close(sum, r.predictions[i], 1e-12);
        }
    }
    // Predictions of the public functions.
    let lm = generic_exact_shap_values(&f.lm, &f.x, Some(&f.z)).unwrap();
    let logit = generic_exact_shap_values(&f.logit, &f.x, Some(&f.z)).unwrap();
    let linear = fpc_shap_values(&f.lm, &f.x, Some(&f.z)).unwrap();
    for i in 0..N {
        assert_close(lm.predictions[i], f.lm.fitted_values[i], 1e-10);
        assert_close(logit.predictions[i], f.logit.probabilities[i], 1e-10);
        for k in 0..K {
            assert_close(lm.values[(i, k)], linear.values[(i, k)], 1e-10);
        }
    }
}

/// Model without covariates whose scores are the values of the curves.
struct Mock {
    mean: Vec<f64>,
    weights: Vec<f64>,
    rotation: FdMatrix,
    scores: FdMatrix,
    rule: fn(&[f64]) -> f64,
}

impl Mock {
    fn new(p: usize, rule: fn(&[f64]) -> f64) -> Self {
        let mut rotation = FdMatrix::zeros(p, p);
        for k in 0..p {
            rotation[(k, k)] = 1.0;
        }
        Self {
            mean: vec![0.0; p],
            weights: vec![1.0; p],
            rotation,
            scores: FdMatrix::zeros(1, p),
            rule,
        }
    }
}

impl FpcPredictor for Mock {
    fn fpca_mean(&self) -> &[f64] {
        &self.mean
    }
    fn fpca_rotation(&self) -> &FdMatrix {
        &self.rotation
    }
    fn ncomp(&self) -> usize {
        self.mean.len()
    }
    fn training_scores(&self) -> &FdMatrix {
        &self.scores
    }
    fn task_type(&self) -> TaskType {
        TaskType::Regression
    }
    fn fpca_weights(&self) -> &[f64] {
        &self.weights
    }
    fn predict_from_scores(&self, scores: &[f64], _: Option<&[f64]>) -> f64 {
        (self.rule)(scores)
    }
}

#[test]
fn exact_shap_values_of_known_games() {
    // Curves s and -s: the mean scores are 0. A product is shared equally by its factors.
    let x = FdMatrix::from_column_major(vec![1.0, -1.0, 2.0, -2.0, 3.0, -3.0, 5.0, -5.0], 2, 4)
        .unwrap();
    let model = Mock::new(4, |s| 7.0 + 10.0 * s[0] + s[1] * s[2] + s[0] * s[1] * s[3]);
    let r = generic_exact_shap_values(&model, &x, None).unwrap();
    // s = (1, 2, 3, 5): 10 + 10/3, 6/2 + 10/3, 6/2, 10/3.
    let third = 10.0 / 3.0;
    for (k, want) in [10.0 + third, 3.0 + third, 3.0, third].iter().enumerate() {
        assert_close(r.values[(0, k)], *want, 1e-12);
    }
    assert_eq!(r.base_values, vec![7.0; 2]);
    assert_eq!(r.predictions, vec![33.0, -7.0]);

    let one = Mock::new(1, |s| s[0].exp());
    let x = FdMatrix::from_column_major(vec![1.0, -1.0], 2, 1).unwrap();
    let r = generic_exact_shap_values(&one, &x, None).unwrap();
    assert_close(r.values[(0, 0)], 1.0_f64.exp() - 1.0, 1e-15);

    // 2^21 predictions per curve are refused.
    let big = Mock::new(21, |s| s[0]);
    let r = generic_exact_shap_values(&big, &FdMatrix::zeros(2, 21), None);
    assert!(matches!(
        r,
        Err(FdarError::InvalidParameter {
            parameter: "ncomp",
            ..
        })
    ));
    assert!(generic_exact_shap_values(&model, &FdMatrix::zeros(0, 4), None).is_err());
    assert!(generic_exact_shap_values(&model, &FdMatrix::zeros(2, 3), None).is_err());
}
