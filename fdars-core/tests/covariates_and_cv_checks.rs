//! GH #118: covariates in the explainability functions, cross-validation of all documented
//! classifiers, kernel predictions far from the training data, and merged domain windows.
//!
//! Expected values are computed by hand in the comments.

use fdars_core::classification::{fclassif_cv, fclassif_cv_with_config, ClassifCvConfig};
use fdars_core::conformal::conformal_fregre_np;
use fdars_core::explain::*;
use fdars_core::explain_generic::*;
use fdars_core::matrix::FdMatrix;
use fdars_core::scalar_on_function::{
    fregre_lm, functional_logistic, predict_fregre_np, predict_fregre_np_from_distances,
    try_predict_fregre_np, try_predict_fregre_np_from_distances, FregreLmResult,
    FunctionalLogisticResult,
};
use fdars_core::FdarError;

fn assert_dimension<T: std::fmt::Debug>(r: Result<T, FdarError>, what: &str) {
    assert!(
        matches!(r, Err(FdarError::InvalidDimension { .. })),
        "{what}: {r:?}"
    );
}

fn assert_parameter<T: std::fmt::Debug>(r: Result<T, FdarError>, what: &str) {
    assert!(
        matches!(r, Err(FdarError::InvalidParameter { .. })),
        "{what}: {r:?}"
    );
}

fn close(a: f64, b: f64, tol: f64) {
    assert!((a - b).abs() <= tol, "{a} != {b}");
}

fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

// ─── A model whose scores are the curve values ───────────────────────────────

type Rule = fn(&[f64], f64) -> f64;

/// Mean 0, weights 1 and identity rotation: the scores of a curve are its values. `rule` gets
/// the scores and the single covariate (0 if none is given).
struct Mock {
    mean: Vec<f64>,
    weights: Vec<f64>,
    rotation: FdMatrix,
    scores: FdMatrix,
    task: TaskType,
    rule: Rule,
}

impl Mock {
    fn new(p: usize, task: TaskType, rule: Rule) -> Self {
        let mut rotation = FdMatrix::zeros(p, p);
        for k in 0..p {
            rotation[(k, k)] = 1.0;
        }
        Self {
            mean: vec![0.0; p],
            weights: vec![1.0; p],
            rotation,
            scores: FdMatrix::zeros(1, p),
            task,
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
        self.task
    }
    fn fpca_weights(&self) -> &[f64] {
        &self.weights
    }
    fn n_scalar_covariates(&self) -> Option<usize> {
        Some(1)
    }
    fn predict_from_scores(&self, scores: &[f64], z: Option<&[f64]>) -> f64 {
        (self.rule)(scores, z.map_or(0.0, |z| z[0]))
    }
}

fn column(values: &[f64]) -> FdMatrix {
    FdMatrix::from_column_major(values.to_vec(), values.len(), 1).unwrap()
}

// ─── Generic explanations use the covariates ─────────────────────────────────

#[test]
fn generic_counterfactual_regression_uses_covariates() {
    // f = 1 + 2 s + 3 z. Curve 1 has s = 1, z = 4: f = 15. Reaching 17 needs s + 1.
    let model = Mock::new(1, TaskType::Regression, |s, z| 1.0 + 2.0 * s[0] + 3.0 * z);
    let x = column(&[0.0, 1.0]);
    let z = column(&[7.0, 4.0]);
    let r = generic_counterfactual(&model, &x, Some(&z), 1, 17.0, 10, 0.1).unwrap();
    close(r.original_prediction, 15.0, 1e-12);
    close(r.delta_scores[0], 1.0, 1e-8);
    close(r.counterfactual_prediction, 17.0, 1e-8);

    // Without covariates their term is left out, as before: f = 3.
    let r = generic_counterfactual(&model, &x, None, 1, 17.0, 10, 0.1).unwrap();
    close(r.original_prediction, 3.0, 1e-12);
    close(r.delta_scores[0], 7.0, 1e-6);
}

#[test]
fn generic_counterfactual_classification_uses_covariates() {
    // P = sigmoid(s + z) with s = -1, z = 2: sigmoid(1), class 1. The other class needs s < -2.
    let model = Mock::new(1, TaskType::BinaryClassification, |s, z| sigmoid(s[0] + z));
    let x = column(&[-1.0]);
    let z = column(&[2.0]);
    let r = generic_counterfactual(&model, &x, Some(&z), 0, 0.0, 1000, 1.0).unwrap();
    close(r.original_prediction, 0.731_058_578_630_004_9, 1e-15);
    assert!(r.found);
    assert!(r.counterfactual_scores[0] < -2.0, "{r:?}");
    close(
        r.counterfactual_prediction,
        sigmoid(r.counterfactual_scores[0] + 2.0),
        1e-15,
    );
}

#[test]
fn generic_lime_uses_covariates() {
    // f = z s is linear in s with slope z = 3 for curve 1, and f = 3 * 2 at the curve itself.
    let model = Mock::new(1, TaskType::Regression, |s, z| z * s[0]);
    let x = column(&[-1.0, 2.0, 0.5]);
    let z = column(&[5.0, 3.0, -1.0]);
    let r = generic_lime(&model, &x, Some(&z), 1, 200, 1.0, 1).unwrap();
    close(r.attributions[0], 3.0, 1e-6);
    close(r.local_intercept, 6.0, 1e-6);
}

#[test]
fn generic_conditional_permutation_uses_covariates() {
    // y = z: the model is exact with the covariate and does not use the scores at all.
    let x = FdMatrix::from_column_major(
        vec![0.3, -0.2, 0.8, 0.1, 0.5, 0.4, -0.6, 0.2, 0.9, -0.1],
        5,
        2,
    )
    .unwrap();
    let z = [0.0, 1.0, 1.0, 0.0, 1.0];
    let models: [(TaskType, Rule); 3] = [
        (TaskType::Regression, |_, z| z),
        (TaskType::BinaryClassification, |_, z| z),
        (TaskType::MulticlassClassification(2), |_, z| z),
    ];
    for (task, rule) in models {
        let model = Mock::new(2, task, rule);
        let r =
            generic_conditional_permutation_importance(&model, &x, &z, Some(&column(&z)), 2, 3, 1)
                .unwrap();
        assert_eq!(r.baseline_metric, 1.0, "{task:?}");
        assert_eq!(r.permuted_metric, vec![1.0; 2], "{task:?}");
        assert_eq!(r.importance, vec![0.0; 2], "{task:?}");
        assert_eq!(r.unconditional_importance, vec![0.0; 2], "{task:?}");
    }
}

#[test]
fn generic_explanations_check_covariate_shape() {
    let model = Mock::new(1, TaskType::Regression, |s, z| s[0] + z);
    let x = column(&[0.1, 0.9, 0.4]);
    let y = [0.0, 1.0, 2.0];
    for (r, c) in [(2, 1), (4, 1), (3, 2), (3, 0)] {
        let z = FdMatrix::zeros(r, c);
        let z = Some(&z);
        let what = format!("{r} x {c}");
        assert_dimension(generic_lime(&model, &x, z, 0, 50, 1.0, 1), &what);
        assert_dimension(generic_counterfactual(&model, &x, z, 0, 1.0, 5, 0.1), &what);
        assert_dimension(
            generic_conditional_permutation_importance(&model, &x, &y, z, 2, 2, 1),
            &what,
        );
    }
}

#[test]
fn merged_domain_windows_count_each_point_once() {
    // beta = (1, 2, 2, 1), beta^2 = (1, 4, 4, 1), total 10. The windows of two points have
    // 5, 8 and 5, all >= 0.4 * 10, and cover the domain once: importance 10, not 18.
    let model = Mock::new(4, TaskType::Regression, |s, _| {
        s[0] + 2.0 * s[1] + 2.0 * s[2] + s[3]
    });
    let mut x = FdMatrix::zeros(6, 4);
    for i in 0..6 {
        for j in 0..4 {
            x[(i, j)] = (1.3 * i as f64 + 2.1 * j as f64).sin();
        }
    }
    let r = generic_domain_selection(&model, &x, None, 2, 0.4, 500, 1).unwrap();
    assert_eq!(r.intervals.len(), 1);
    assert_eq!((r.intervals[0].start_idx, r.intervals[0].end_idx), (0, 3));
    close(r.intervals[0].importance, 10.0, 1e-3);

    // Only the middle window passes 0.7: nothing to merge.
    let r = generic_domain_selection(&model, &x, None, 2, 0.7, 500, 1).unwrap();
    assert_eq!((r.intervals[0].start_idx, r.intervals[0].end_idx), (1, 2));
    close(r.intervals[0].importance, 8.0, 1e-3);
}

// ─── Explanations of fitted models ───────────────────────────────────────────

const N: usize = 24;
const M: usize = 9;

struct Fits {
    x: FdMatrix,
    z: FdMatrix,
    y: Vec<f64>,
    y01: Vec<f64>,
    lm: FregreLmResult,
    logit: FunctionalLogisticResult,
}

/// Fits with two covariates that have a strong effect.
fn fits() -> Fits {
    let mut x = FdMatrix::zeros(N, M);
    let mut z = FdMatrix::zeros(N, 2);
    let mut y = vec![0.0; N];
    let mut y01 = vec![0.0; N];
    for i in 0..N {
        let u = i as f64;
        let (a, b) = ((1.7 * u).sin(), (2.9 * u).cos());
        for j in 0..M {
            let t = j as f64 / (M - 1) as f64;
            x[(i, j)] = a * (3.0 * t).sin() + b * (5.0 * t).cos() + 0.1 * (u * t * 7.0).sin();
        }
        z[(i, 0)] = (0.9 * u + 0.4).sin();
        z[(i, 1)] = (0.5 * u + 1.0).cos();
        let noise = (12.3 * u).sin();
        y[i] = a - b + 3.0 * z[(i, 0)] - 2.0 * z[(i, 1)] + 0.2 * noise;
        y01[i] = f64::from(a + 2.0 * z[(i, 0)] + 1.5 * noise > 0.0);
    }
    let lm = fregre_lm(&x, &y, Some(&z), 2).unwrap();
    let logit = functional_logistic(&x, &y01, Some(&z), 2, 50, 1e-8).unwrap();
    Fits {
        x,
        z,
        y,
        y01,
        lm,
        logit,
    }
}

#[test]
fn counterfactual_logistic_uses_covariates() {
    let f = fits();
    for i in 0..N {
        // No descent step: the counterfactual is the curve itself.
        let r = counterfactual_logistic(&f.logit, &f.x, Some(&f.z), i, 0, 0.5).unwrap();
        close(r.counterfactual_prediction, r.original_prediction, 1e-9);
        assert!(!r.found);

        let r = counterfactual_logistic(&f.logit, &f.x, Some(&f.z), i, 20_000, 0.5).unwrap();
        let mut eta = f.logit.intercept;
        for k in 0..2 {
            eta += f.logit.coefficients[1 + k] * r.counterfactual_scores[k];
            eta += f.logit.gamma[k] * f.z[(i, k)];
        }
        close(r.counterfactual_prediction, sigmoid(eta), 1e-12);
        if r.found {
            assert_ne!(
                r.original_prediction >= 0.5,
                r.counterfactual_prediction >= 0.5
            );
        }
    }
}

#[test]
fn conditional_permutation_of_fits_uses_covariates() {
    // With one curve per bin the conditional permutation changes nothing, so the metric stays
    // at the baseline of the fit and the importance is zero.
    let f = fits();
    let z = Some(&f.z);
    let r = conditional_permutation_importance(&f.lm, &f.x, &f.y, z, N, 2, 1).unwrap();
    for k in 0..2 {
        close(r.permuted_metric[k], r.baseline_metric, 1e-10);
        close(r.importance[k], 0.0, 1e-10);
    }
    let r =
        conditional_permutation_importance_logistic(&f.logit, &f.x, &f.y01, z, N, 2, 1).unwrap();
    assert_eq!(r.permuted_metric, vec![r.baseline_metric; 2]);
    assert_eq!(r.importance, vec![0.0; 2]);
}

#[test]
fn explanations_of_fits_check_covariate_shape() {
    let f = fits();
    let (lm, logit, x) = (&f.lm, &f.logit, &f.x);
    type Call<'a> = Box<dyn Fn(Option<&FdMatrix>) -> Result<(), FdarError> + 'a>;
    let depth = DepthType::FraimanMuniz;
    let calls: Vec<(&str, Call)> = vec![
        (
            "functional_pdp",
            Box::new(|z| functional_pdp(lm, x, z, 0, 5).map(drop)),
        ),
        (
            "functional_pdp_logistic",
            Box::new(|z| functional_pdp_logistic(logit, x, z, 0, 5).map(drop)),
        ),
        (
            "fpc_shap_values",
            Box::new(|z| fpc_shap_values(lm, x, z).map(drop)),
        ),
        (
            "fpc_shap_values_logistic",
            Box::new(|z| fpc_shap_values_logistic(logit, x, z, 20, 1).map(drop)),
        ),
        (
            "friedman_h_statistic_logistic",
            Box::new(|z| friedman_h_statistic_logistic(logit, x, z, 0, 1, 4).map(drop)),
        ),
        (
            "sobol_indices",
            Box::new(|z| sobol_indices(lm, x, &f.y, z).map(drop)),
        ),
        (
            "sobol_indices_logistic",
            Box::new(|z| sobol_indices_logistic(logit, x, z, 50, 1).map(drop)),
        ),
        (
            "functional_saliency",
            Box::new(|z| functional_saliency(lm, x, z).map(drop)),
        ),
        (
            "anchor_explanation",
            Box::new(|z| anchor_explanation(lm, x, z, 0, 0.8, 3).map(drop)),
        ),
        (
            "anchor_explanation_logistic",
            Box::new(|z| anchor_explanation_logistic(logit, x, z, 0, 0.8, 3).map(drop)),
        ),
        (
            "influence_diagnostics",
            Box::new(|z| influence_diagnostics(lm, x, z).map(drop)),
        ),
        (
            "dfbetas_dffits",
            Box::new(|z| dfbetas_dffits(lm, x, z).map(drop)),
        ),
        (
            "loo_cv_press",
            Box::new(|z| loo_cv_press(lm, x, &f.y, z).map(drop)),
        ),
        (
            "counterfactual_regression",
            Box::new(|z| counterfactual_regression(lm, x, z, 0, 1.0).map(drop)),
        ),
        (
            "counterfactual_logistic",
            Box::new(|z| counterfactual_logistic(logit, x, z, 0, 5, 0.1).map(drop)),
        ),
        (
            "conditional_permutation_importance",
            Box::new(|z| conditional_permutation_importance(lm, x, &f.y, z, 3, 2, 1).map(drop)),
        ),
        (
            "conditional_permutation_importance_logistic",
            Box::new(|z| {
                conditional_permutation_importance_logistic(logit, x, &f.y01, z, 3, 2, 1).map(drop)
            }),
        ),
        (
            "lime_explanation",
            Box::new(|z| lime_explanation(lm, x, z, 0, 50, 1.0, 1).map(drop)),
        ),
        (
            "lime_explanation_logistic",
            Box::new(|z| lime_explanation_logistic(logit, x, z, 0, 50, 1.0, 1).map(drop)),
        ),
        (
            "regression_depth",
            Box::new(|z| regression_depth(lm, x, &f.y, z, 5, depth, 1).map(drop)),
        ),
        (
            "regression_depth_logistic",
            Box::new(|z| regression_depth_logistic(logit, x, &f.y01, z, 5, depth, 1).map(drop)),
        ),
    ];
    for (name, call) in &calls {
        call(Some(&f.z)).unwrap_or_else(|e| panic!("{name}: {e}"));
        for (r, c) in [(N, 1), (N, 3), (N - 1, 2), (N + 1, 2)] {
            assert_dimension(
                call(Some(&FdMatrix::zeros(r, c))),
                &format!("{name}: {r} x {c}"),
            );
        }
    }

    // No fit to compare the columns with: one row per curve.
    let t: Vec<f64> = (0..M).map(|j| j as f64).collect();
    for r in [N - 1, N + 1] {
        let z = FdMatrix::zeros(r, 2);
        assert_dimension(
            explanation_stability_with_argvals(x, &f.y, &t, Some(&z), 2, 3, 1),
            "stability",
        );
        assert_dimension(
            explanation_stability_logistic_with_argvals(x, &f.y01, &t, Some(&z), 2, 3, 1),
            "stability logistic",
        );
    }
}

// ─── Cross-validation of the classifiers ─────────────────────────────────────

const GRID: [f64; 5] = [0.0, 0.25, 0.5, 0.75, 1.0];

fn constant_curves(levels: &[f64]) -> FdMatrix {
    FdMatrix::from_column_major(levels.repeat(GRID.len()), levels.len(), GRID.len()).unwrap()
}

const LEVELS: [f64; 10] = [0.0, 1.0, 2.0, 3.0, 4.0, 10.0, 11.0, 12.0, 13.0, 14.0];
const LABELS: [usize; 10] = [0, 0, 0, 0, 0, 1, 1, 1, 1, 1];

fn loo_error(x: &FdMatrix, z: Option<&FdMatrix>, method: &str) -> f64 {
    let r = fclassif_cv(x, &GRID, &LABELS, z, method, 1, 10, 3).unwrap();
    assert_eq!(r.fold_errors.len(), 10);
    r.error_rate
}

#[test]
fn fclassif_cv_kernel() {
    // Leave-one-out: every curve is nearest to its own class.
    let x = constant_curves(&LEVELS);
    assert_eq!(loo_error(&x, None, "kernel"), 0.0);

    // Identical curves have equal weights, so the class of the held-out curve loses 4 to 5.
    // The covariate separates the classes.
    let same = constant_curves(&[1.0; 10]);
    assert_eq!(loo_error(&same, None, "kernel"), 1.0);
    assert_eq!(loo_error(&same, Some(&column(&LEVELS)), "kernel"), 0.0);
}

#[test]
fn fclassif_cv_kernel_does_not_underflow() {
    // The held-out curve at 1e5 is far from everything: with the selected small bandwidth all
    // its weights exp(-d^2 / 2h^2) underflow, but class 0 (900 to 903) is nearer than class 1
    // (0 to 4).
    let x = constant_curves(&[900.0, 901.0, 902.0, 903.0, 1e5, 0.0, 1.0, 2.0, 3.0, 4.0]);
    assert_eq!(loo_error(&x, None, "kernel"), 0.0);
}

#[test]
fn fclassif_cv_dd() {
    // Fraiman-Muniz depth 1 - |1/2 - F(x)| of the held-out constant curve. Inner curves of a
    // class have 0 < F < 1 in their own class and F = 0 or 1 in the other one: correct. The
    // extremes 0, 4, 10, 14 have F = 0 or 1 in both classes; the tie goes to the class with the
    // nearest centre, as in fclassif_dd, which is right for all (GH #150).
    let x = constant_curves(&LEVELS);
    assert!((loo_error(&x, None, "dd") - 0.0).abs() < 1e-15);

    // Identical curves tie everywhere, also in the distances: the tie goes to the last class and all
    // of class 0 is wrong. With the covariate the rank depth min(F, 1 - F) decides, and its distance
    // for the extremes: none is wrong.
    let same = constant_curves(&[1.0; 10]);
    assert!((loo_error(&same, None, "dd") - 0.5).abs() < 1e-15);
    assert!((loo_error(&same, Some(&column(&LEVELS)), "dd") - 0.0).abs() < 1e-15);
}

#[test]
fn fclassif_cv_with_config_kernel() {
    let mut config = ClassifCvConfig::default();
    config.method = "kernel".to_string();
    config.nfold = 10;
    let r = fclassif_cv_with_config(&constant_curves(&LEVELS), &GRID, &LABELS, None, &config);
    assert_eq!(r.unwrap().error_rate, 0.0);
}

#[test]
fn fclassif_cv_checks_input() {
    let x = constant_curves(&LEVELS);
    let long = [&LABELS[..], &[0, 1]].concat();
    let mut z = column(&LEVELS);
    z[(3, 0)] = f64::NAN;
    for method in ["lda", "qda", "knn", "kernel", "dd"] {
        for y in [&LABELS[..9], &long] {
            assert_dimension(fclassif_cv(&x, &GRID, y, None, method, 1, 5, 1), method);
        }
        assert_parameter(
            fclassif_cv(&x, &GRID, &LABELS, Some(&z), method, 1, 5, 1),
            method,
        );
    }
    // Two curves in two folds: one training curve per fold, always of the other class.
    let two = constant_curves(&[0.0, 1.0]);
    for method in ["kernel", "dd"] {
        let r = fclassif_cv(&two, &GRID, &[0, 1], None, method, 1, 2, 1).unwrap();
        assert!((0.0..=1.0).contains(&r.error_rate), "{method}");
    }
}

// ─── Nadaraya-Watson predictions ─────────────────────────────────────────────

#[test]
fn np_prediction_far_from_training_data() {
    // d = 100, 101, h = 1: weights exp(-5000), exp(-5100.5) underflow; their ratio is
    // exp(-100.5) = 0 in double precision, so the prediction is the nearest response.
    // d = 40, 40: equal weights, so the mean 2.
    let d = [100.0, 101.0, 40.0, 40.0];
    let y = [1.0, 3.0];
    let p = predict_fregre_np_from_distances(&d, &y, None, 2, 1.0, 0.0);
    close(p[0], 1.0, 1e-14);
    close(p[1], 2.0, 1e-14);

    // Scalar distances decide between equal functional ones:
    // (1 + 3 exp(-1/2)) / (1 + exp(-1/2)) with log weights -800 and -800.5.
    let sd = [0.0, 1.0, 1.0, 1.0];
    let p = predict_fregre_np_from_distances(&d[2..], &y, Some(&sd[..2]), 1, 1.0, 1.0);
    let w = (-0.5f64).exp();
    close(p[0], (1.0 + 3.0 * w) / (1.0 + w), 1e-12);

    // Constant curves 0 and 1 on [0, 1]; the new curve 60 has L2 distances 60 and 59.
    let train = constant_curves(&[0.0, 1.0]);
    let new = constant_curves(&[60.0, 0.5]);
    let p = predict_fregre_np(&train, &y, None, &new, None, &GRID, 1.0, 0.0);
    close(p[0], 3.0, 1e-12);
    close(p[1], 2.0, 1e-12);
}

#[test]
fn np_prediction_checks_bandwidth_and_nan() {
    let y = [1.0, 3.0];
    let d = [1.0, 2.0];
    let train = constant_curves(&[0.0, 1.0]);
    let z = column(&[0.0, 1.0]);
    let zn = column(&[0.5]);
    let new = constant_curves(&[0.5]);
    for h in [0.0, -1.0, f64::NAN] {
        assert_parameter(
            try_predict_fregre_np_from_distances(&d, &y, None, 1, h, 1.0),
            "h_func",
        );
        assert_parameter(
            try_predict_fregre_np_from_distances(&d, &y, Some(&d), 1, 1.0, h),
            "h_scalar",
        );
        assert!(predict_fregre_np_from_distances(&d, &y, None, 1, h, 1.0)[0].is_nan());
        assert_parameter(
            try_predict_fregre_np(&train, &y, None, &new, None, &GRID, h, 1.0),
            "h_func",
        );
        assert_parameter(
            try_predict_fregre_np(&train, &y, Some(&z), &new, Some(&zn), &GRID, 1.0, h),
            "h_scalar",
        );
        assert!(predict_fregre_np(&train, &y, None, &new, None, &GRID, h, 1.0)[0].is_nan());
        // The scalar bandwidth is not used without covariates.
        let p = try_predict_fregre_np(&train, &y, None, &new, None, &GRID, 1.0, h).unwrap();
        close(p[0], 2.0, 1e-12);
    }
    // A NaN curve has no prediction, whereas the others keep theirs.
    let new = constant_curves(&[f64::NAN, 0.5]);
    let p = predict_fregre_np(&train, &y, None, &new, None, &GRID, 1.0, 0.0);
    assert!(p[0].is_nan());
    close(p[1], 2.0, 1e-12);
    let p = predict_fregre_np_from_distances(&[f64::NAN, 1.0], &y, None, 1, 1.0, 0.0);
    assert!(p[0].is_nan());
}

#[test]
fn conformal_np_uses_the_selected_bandwidths() {
    // Bandwidths of 0 mean automatic selection. All responses are 5, so any weighted mean is 5
    // and the calibration residuals are 0.
    let x = constant_curves(&LEVELS);
    let z = column(&LEVELS);
    let test = constant_curves(&[2.5, 11.5]);
    let z_test = column(&[2.5, 11.5]);
    for (z, z_test) in [(None, None), (Some(&z), Some(&z_test))] {
        let r = conformal_fregre_np(
            &x, &[5.0; 10], &test, &GRID, z, z_test, 0.0, 0.0, 0.3, 0.5, 1,
        )
        .unwrap();
        for i in 0..2 {
            close(r.predictions[i], 5.0, 1e-12);
            close(r.lower[i], 5.0, 1e-12);
            close(r.upper[i], 5.0, 1e-12);
        }
    }
}
