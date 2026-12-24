//! No silent fallback to an arbitrary class (GH #121): failed folds, underflowed kernel weights,
//! covariates in the explanations of a classifier, and labels that are not classes.

use fdars_core::classification::*;
use fdars_core::conformal::*;
use fdars_core::cv::*;
use fdars_core::elastic_regression::{elastic_logistic, elastic_multinomial};
use fdars_core::error::FdarError;
use fdars_core::explain_generic::*;
use fdars_core::matrix::FdMatrix;

const NAN: f64 = f64::NAN;
const GRID: [f64; 5] = [0.0, 0.25, 0.5, 0.75, 1.0];

/// One constant curve per level. Its only FPC score is `±(level - mean)`.
fn constant_curves(levels: &[f64]) -> FdMatrix {
    FdMatrix::from_column_major(levels.repeat(GRID.len()), levels.len(), GRID.len()).unwrap()
}

fn column(values: &[f64]) -> FdMatrix {
    FdMatrix::from_column_major(values.to_vec(), values.len(), 1).unwrap()
}

fn assert_dimension<T: std::fmt::Debug>(r: Result<T, FdarError>, what: &str) {
    let ok = matches!(r, Err(FdarError::InvalidDimension { .. }));
    assert!(ok, "{what}: {r:?}");
}

/// The input is rejected and the message names `parameter`.
fn assert_parameter<T: std::fmt::Debug>(r: Result<T, FdarError>, parameter: &str, what: &str) {
    match r {
        Err(FdarError::InvalidParameter { parameter: p, .. }) if p == parameter => {}
        r => panic!("{what}: {r:?}"),
    }
}

fn close(a: f64, b: f64, tol: f64, what: &str) {
    assert!((a - b).abs() <= tol, "{what}: {a} != {b}");
}

// ─── 1. Failed folds ─────────────────────────────────────────────────────────

const LEVELS: [f64; 10] = [0.0, 1.0, 2.0, 3.0, 4.0, 10.0, 11.0, 12.0, 13.0, 14.0];
const LABELS: [usize; 10] = [0, 0, 0, 0, 0, 1, 1, 1, 1, 1];

/// Two identical covariates, so large that the ridge of 1e-6 is lost in rounding.
fn collinear_covariates() -> FdMatrix {
    let z: Vec<f64> = [3.0, 1.0, 4.0, 1.0, 5.0, 9.0, 2.0, 6.0, 5.0, 3.0]
        .iter()
        .map(|v| v * 1e8)
        .collect();
    FdMatrix::from_column_major([z.clone(), z].concat(), 10, 2).unwrap()
}

#[test]
fn a_fold_with_a_singular_covariance_is_an_error() {
    let (x, z) = (constant_curves(&LEVELS), collinear_covariates());
    assert!(fclassif_lda(&x, &LABELS, Some(&z), 1).is_err());
    assert!(fclassif_qda(&x, &LABELS, Some(&z), 1).is_err());
    for method in ["lda", "qda"] {
        let r = fclassif_cv(&x, &GRID, &LABELS, Some(&z), method, 1, 5, 1);
        match r {
            Err(FdarError::ComputationFailed { operation, detail }) => {
                assert_eq!(operation, "fclassif_cv");
                assert!(detail.contains("fold"), "{detail}");
            }
            r => panic!("{method}: {r:?}"),
        }
        // The curves alone separate the classes.
        let r = fclassif_cv(&x, &GRID, &LABELS, None, method, 1, 5, 1).unwrap();
        assert_eq!(r.error_rate, 0.0);
    }
}

#[test]
fn cross_validation_needs_components() {
    let x = constant_curves(&LEVELS);
    for method in ["lda", "qda", "knn"] {
        let r = fclassif_cv(&x, &GRID, &LABELS, None, method, 0, 5, 1);
        assert_parameter(r, "ncomp", method);
    }
    for method in ["kernel", "dd"] {
        assert!(fclassif_cv(&x, &GRID, &LABELS, None, method, 0, 5, 1).is_ok());
    }
}

// ─── 4. Unknown method ───────────────────────────────────────────────────────

#[test]
fn an_unknown_method_is_an_error() {
    let x = constant_curves(&LEVELS);
    for method in ["bogus", "LDA", ""] {
        let r = fclassif_cv(&x, &GRID, &LABELS, None, method, 1, 5, 1);
        assert_parameter(r, "method", method);
        let mut config = ClassifCvConfig::default();
        config.method = method.to_string();
        let r = fclassif_cv_with_config(&x, &GRID, &LABELS, None, &config);
        assert_parameter(r, "method", method);
    }
}

// ─── 2. Covariates in the explanations of a classifier ───────────────────────

// Reference on the features (A, Z), which are the FPC score of a constant curve (up to a shift and a
// sign) and the covariate. lda() and qda() of R 4.6.2, MASS 7.3.66, which have the unbiased covariances
// that fdars uses (scikit-learn 1.9.1 divides by the number of curves), and
// KNeighborsClassifier(3) of scikit-learn 1.9.1.
const A: [f64; 12] = [0.0, 1.2, 0.7, 2.1, 1.5, 0.4, 1.9, 2.6, 0.9, 3.1, 2.2, 1.4];
const Z: [f64; 12] = [0.3, -0.5, 1.1, 0.2, -0.9, 0.6, 1.8, 0.9, 2.4, 1.2, 2.9, 2.0];
const Y2: [usize; 12] = [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1];
const Y3: [usize; 12] = [0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2];
const NEW_A: [f64; 4] = [1.0, 1.0, 2.0, 0.2];
const NEW_Z: [f64; 4] = [0.0, 2.0, 1.0, 1.5];

/// P(class 1) of the new curves for `Y2`.
const REF_PROBA: [[f64; 4]; 3] = [
    [
        0.0002976861294264563,
        0.9712687101884249,
        0.9088172568333525,
        0.0444392016425731,
    ],
    [
        0.0001148571282127521,
        0.9608781658062403,
        0.8727516045437339,
        0.03128274117506709,
    ],
    [0.0, 1.0, 2.0 / 3.0, 1.0 / 3.0],
];
/// Mean of P(class 1) over the 12 curves with the level set to `linspace(0, 3.1, 4)`.
const REF_PDP: [[f64; 4]; 3] = [
    [
        0.1764664333141821,
        0.3682316821240284,
        0.6410735096214801,
        0.8432662097239638,
    ],
    [
        0.1721698193121552,
        0.3531018171486004,
        0.6217396984154645,
        0.8414529962906236,
    ],
    [7.0 / 36.0, 14.0 / 36.0, 22.0 / 36.0, 0.75],
];
/// Class of the new curves for `Y3`.
const REF_CLASS: [[f64; 4]; 3] = [
    [0.0, 2.0, 0.0, 2.0],
    [0.0, 2.0, 1.0, 2.0],
    [1.0, 2.0, 0.0, 2.0],
];

fn fits(x: &FdMatrix, y: &[usize], z: Option<&FdMatrix>) -> [ClassifFit; 3] {
    [
        fclassif_lda_fit_with_argvals(x, y, &GRID, z, 1).unwrap(),
        fclassif_qda_fit_with_argvals(x, y, &GRID, z, 1).unwrap(),
        fclassif_knn_fit_with_argvals(x, y, &GRID, z, 1, 3).unwrap(),
    ]
}

#[test]
fn classifier_fits_use_covariates() {
    let (x, z) = (constant_curves(&A), column(&Z));
    let new = constant_curves(&NEW_A);
    for (y, expected, tol) in [(&Y2, &REF_PROBA, 2e-5), (&Y3, &REF_CLASS, 0.0)] {
        for (k, fit) in fits(&x, y, Some(&z)).iter().enumerate() {
            assert_eq!((fit.ncomp(), fit.n_scalar_covariates()), (1, Some(1)));
            assert_eq!(fit.training_scores().shape(), (12, 1));
            let scores = fit.project(&new);
            for i in 0..4 {
                let p = fit.predict_from_scores(&scores.row(i), Some(&[NEW_Z[i]]));
                close(p, expected[k][i], tol, &format!("model {k}, curve {i}"));
            }
        }
    }
}

#[test]
fn classifier_fits_agree_with_the_classifiers() {
    let (x, z) = (constant_curves(&A), column(&Z));
    for y in [&Y2, &Y3] {
        let direct = [
            fclassif_lda_with_argvals(&x, y, &GRID, Some(&z), 1).unwrap(),
            fclassif_qda_with_argvals(&x, y, &GRID, Some(&z), 1).unwrap(),
            fclassif_knn_with_argvals(&x, y, &GRID, Some(&z), 1, 3).unwrap(),
        ];
        for (fit, direct) in fits(&x, y, Some(&z)).iter().zip(&direct) {
            assert_eq!(&fit.result, direct);
        }
    }
}

#[test]
fn classifier_explanations_use_covariates() {
    let (x, z) = (constant_curves(&A), column(&Z));
    let y: Vec<f64> = Y2.iter().map(|&v| v as f64).collect();
    for (k, fit) in fits(&x, &Y2, Some(&z)).iter().enumerate() {
        let what = format!("model {k}");
        let predict = |i: usize| {
            let s = fit.training_scores().row(i);
            fit.predict_from_scores(&s, Some(&[Z[i]]))
        };
        let pdp = generic_pdp(fit, &x, Some(&z), 0, 4).unwrap();
        // The sign of the component is arbitrary; the reference is for increasing levels.
        let up = fit.training_scores()[(9, 0)] > fit.training_scores()[(0, 0)];
        for (g, &expected) in REF_PDP[k].iter().enumerate() {
            let at = if up { g } else { 3 - g };
            // fdars adds 1e-6 to the variances.
            close(pdp.pdp_curve[at], expected, 2e-5, &what);
        }
        let anchor = generic_anchor(fit, &x, Some(&z), 8, 0.8, 4).unwrap();
        assert_eq!(anchor.predicted_value, predict(8), "{what}");
        let cf = generic_counterfactual(fit, &x, Some(&z), 8, 0.0, 5, 0.1).unwrap();
        assert_eq!(cf.original_prediction, predict(8), "{what}");
        let shap = generic_shap_values(fit, &x, Some(&z), 20, 1).unwrap();
        let mean_z = Z.iter().sum::<f64>() / 12.0;
        let base = fit.predict_from_scores(&shap.mean_scores, Some(&[mean_z]));
        close(shap.base_value, base, 1e-15, &what);
        // Accuracy 1 with the covariate; 0.75, 0.75 and 0.67 (scikit-learn) without.
        let r = generic_conditional_permutation_importance(fit, &x, &y, Some(&z), 2, 5, 1);
        assert_eq!(r.unwrap().baseline_metric, 1.0, "{what}");
    }
}

/// Every explanation that evaluates the model, as its debug output.
fn explanations(
    fit: &ClassifFit,
    x: &FdMatrix,
    y: &[f64],
    z: Option<&FdMatrix>,
) -> Vec<Result<String, FdarError>> {
    fn text<T: std::fmt::Debug>(r: Result<T, FdarError>) -> Result<String, FdarError> {
        r.map(|v| format!("{v:?}"))
    }
    vec![
        text(generic_pdp(fit, x, z, 0, 5)),
        text(generic_ale(fit, x, z, 0, 4)),
        text(generic_shap_values(fit, x, z, 40, 1)),
        text(generic_lime(fit, x, z, 1, 60, 1.0, 1)),
        text(generic_sobol_indices(fit, x, z, 60, 1)),
        text(generic_friedman_h(fit, x, z, 0, 1, 4)),
        text(generic_anchor(fit, x, z, 1, 0.9, 3)),
        text(generic_counterfactual(fit, x, z, 1, 0.0, 20, 0.1)),
        text(generic_saliency(fit, x, z, 40, 1)),
        text(generic_domain_selection(fit, x, z, 2, 0.1, 40, 1)),
        text(generic_conditional_permutation_importance(
            fit, x, y, z, 2, 5, 1,
        )),
    ]
}

/// Curves with two components, classes that overlap in the curves, and a covariate that helps.
fn two_component_data() -> (FdMatrix, Vec<usize>, FdMatrix) {
    let n = 24;
    let mut x = FdMatrix::zeros(n, GRID.len());
    let mut z = vec![0.0; n];
    let y: Vec<usize> = (0..n).map(|i| i % 2).collect();
    for i in 0..n {
        let (a, b) = ((i as f64 * 1.7).sin(), (i as f64 * 2.9).cos());
        z[i] = (i as f64 * 0.8).sin() + y[i] as f64;
        for (j, t) in GRID.iter().enumerate() {
            x[(i, j)] = (2.0 * a + 0.8 * y[i] as f64) * t + b * (3.0 * t).cos();
        }
    }
    (x, y, column(&z))
}

#[test]
fn every_explanation_of_a_classifier_depends_on_its_covariates() {
    let (x, y, z) = two_component_data();
    let yf: Vec<f64> = y.iter().map(|&v| v as f64).collect();
    let mut shifted = z.clone();
    for (i, v) in shifted.column_mut(0).iter_mut().enumerate() {
        *v = 0.5 - 0.7 * *v + 0.1 * i as f64;
    }
    let models = [
        fclassif_lda_fit(&x, &y, Some(&z), 2).unwrap(),
        fclassif_qda_fit(&x, &y, Some(&z), 2).unwrap(),
        fclassif_knn_fit(&x, &y, Some(&z), 2, 3).unwrap(),
    ];
    for (k, fit) in models.iter().enumerate() {
        let with = explanations(fit, &x, &yf, Some(&z));
        let other = explanations(fit, &x, &yf, Some(&shifted));
        for (e, (a, b)) in with.iter().zip(&other).enumerate() {
            let what = format!("model {k}, explanation {e}");
            assert_ne!(a.as_ref().expect(&what), b.as_ref().expect(&what), "{what}");
        }
        // A classifier has no terms to leave out.
        for (e, r) in explanations(fit, &x, &yf, None).into_iter().enumerate() {
            assert_dimension(r, &format!("model {k}, explanation {e}"));
        }
        assert_dimension(generic_permutation_importance(fit, &x, &yf, 5, 1), "perm");
        assert!(fit.predict_from_scores(&[0.1, 0.2], None).is_nan());
        assert!(fit
            .predict_from_scores(&[0.1, 0.2], Some(&[0.1; 2]))
            .is_nan());
        assert_dimension(fit.try_predict_from_scores(&[0.1, 0.2], None), "try");
        // These two do not evaluate the model.
        assert!(generic_vif(fit, &x, None).is_ok());
        assert!(generic_prototype_criticism(fit, &x, 2, 2).is_ok());
    }
}

#[test]
fn conformal_sets_of_a_classifier_use_covariates() {
    // The curves carry no information, the covariate all of it.
    let n = 40;
    let y: Vec<usize> = (0..n).map(|i| i % 2).collect();
    let x = constant_curves(&(0..n).map(|i| ((i / 2) % 5) as f64).collect::<Vec<_>>());
    let zv: Vec<f64> = (0..n)
        .map(|i| 10.0 * y[i] as f64 + (i % 3) as f64)
        .collect();
    let (new, z, zn) = (
        constant_curves(&[1.0, 1.0]),
        column(&zv),
        column(&[0.5, 11.0]),
    );
    let lac = ClassificationScore::Lac;
    for method in ["lda", "qda", "knn"] {
        let run = |z: Option<&FdMatrix>, zn: Option<&FdMatrix>| {
            conformal_classif(&x, &y, &new, z, zn, 1, method, 3, lac, 0.3, 0.2, 1)
        };
        let r = run(Some(&z), Some(&zn)).unwrap();
        assert_eq!(r.predicted_classes, [0, 1], "{method}");
        assert_eq!(r.prediction_sets, [[0], [1]], "{method}");
        assert_dimension(run(Some(&z), None), method);
        assert_dimension(run(None, Some(&zn)), method);
        assert_dimension(run(Some(&z), Some(&z)), method);
    }
}

// ─── 3. Kernel weights that underflow ────────────────────────────────────────

const FAR: [f64; 4] = [0.0, 1.0, 10.0, 12.0];

fn distances(levels: &[f64]) -> Vec<f64> {
    let row = |a: &f64| levels.iter().map(|b| (a - b).abs()).collect::<Vec<_>>();
    levels.iter().flat_map(row).collect()
}

#[test]
fn kernel_classifier_does_not_underflow() {
    // h = 0.01 and distances >= 1: every weight is below exp(-5000) = 0 in double precision. The
    // nearest other curve is of the same class.
    let y = [0, 0, 1, 1];
    for h in [0.01, 1e-16] {
        let r = fclassif_kernel(&constant_curves(&FAR), &y, &GRID, None, h, 0.0).unwrap();
        assert_eq!(r.predicted, y, "h = {h}");
        let r = kernel_classify_from_distances(&distances(&FAR), &y, None, h, 0.0).unwrap();
        assert_eq!(r.predicted, y, "h = {h}");
    }
    // Only the covariate underflows, and it alone separates the classes.
    let (same, z) = (constant_curves(&[1.0; 4]), column(&FAR));
    let r = fclassif_kernel(&same, &y, &GRID, Some(&z), 1.0, 0.01).unwrap();
    assert_eq!(r.predicted, y);
    let r = kernel_classify_from_distances(&[0.0; 16], &y, Some(&z), 1.0, 0.01).unwrap();
    assert_eq!(r.predicted, y);
}

#[test]
fn kernel_classifier_with_selected_bandwidth_does_not_underflow() {
    let levels = [900.0, 901.0, 902.0, 903.0, 1e5, 0.0, 1.0, 2.0, 3.0, 4.0];
    let r = fclassif_kernel(&constant_curves(&levels), &LABELS, &GRID, None, 0.0, 0.0).unwrap();
    assert_eq!(r.predicted, LABELS);
    let r = kernel_classify_from_distances(&distances(&levels), &LABELS, None, 0.0, 0.0).unwrap();
    assert_eq!(r.predicted, LABELS);
}

#[test]
fn kernel_weights_that_lose_precision_do_not_tie() {
    // Weights exp(-744.1) and exp(-744.4), h = 1, both round to the smallest subnormal number.
    let (near, far) = (1488.2_f64.sqrt(), 1488.8_f64.sqrt());
    let mut d = vec![0.0; 9];
    for (i, j, v) in [(0, 1, near), (0, 2, far), (1, 2, 1.0)] {
        d[i * 3 + j] = v;
        d[j * 3 + i] = v;
    }
    let r = kernel_classify_from_distances(&d, &[0, 0, 1], None, 1.0, 0.0).unwrap();
    assert_eq!(r.predicted[0], 0);
}

#[test]
fn a_curve_without_neighbours_is_an_error() {
    let inf = f64::INFINITY;
    let mut d = distances(&FAR);
    for j in 1..4 {
        d[j] = inf;
        d[4 * j] = inf;
    }
    let r = kernel_classify_from_distances(&d, &[0, 0, 1, 1], None, 1.0, 0.0);
    assert!(
        matches!(r, Err(FdarError::ComputationFailed { .. })),
        "{r:?}"
    );
    // One infinite distance is a weight of 0.
    let mut d = distances(&FAR);
    d[3] = inf;
    d[12] = inf;
    let r = kernel_classify_from_distances(&d, &[0, 0, 1, 1], None, 1.0, 0.0).unwrap();
    assert_eq!(r.predicted, [0, 0, 1, 1]);
}

// ─── 5. Labels that are not classes ──────────────────────────────────────────

#[test]
fn metrics_do_not_count_other_labels_as_a_class() {
    type Try = fn(&[f64], &[f64]) -> Result<f64, FdarError>;
    let tries: [Try; 4] = [
        try_metric_accuracy,
        try_metric_precision,
        try_metric_recall,
        try_metric_f1,
    ];
    let y = [0.0, 1.0, 1.0];
    for ((name, f), g) in classification_metrics().into_iter().zip(tries) {
        for bad in [-1.0, 0.5, usize::MAX as f64] {
            assert!(f(&[bad, 1.0, 1.0], &y).is_nan(), "{name}: true {bad}");
            assert_parameter(g(&[bad, 1.0, 1.0], &y), "y_true", name);
        }
        for bad in [-1.0, -0.7, usize::MAX as f64] {
            assert!(f(&y, &[bad, 1.0, 1.0]).is_nan(), "{name}: predicted {bad}");
            assert_parameter(g(&y, &[bad, 1.0, 1.0]), "y_pred", name);
        }
        // Predictions are rounded.
        assert_eq!(f(&y, &[-0.4, 0.6, 1.4]), 1.0, "{name}");
        assert_eq!(g(&y, &[-0.4, 0.6, 1.4]).unwrap(), 1.0, "{name}");
    }
}

#[test]
fn cross_validation_does_not_count_other_labels_as_a_class() {
    let x = constant_curves(&LEVELS);
    let fit = |_: &FdMatrix, _: &[f64]| -> Box<dyn std::any::Any> { Box::new(()) };
    let run = |y: &[f64], pred: f64| {
        let predict = move |_: &dyn std::any::Any, d: &FdMatrix| vec![pred; d.nrows()];
        let class = CvType::Classification;
        let r = cv_fdata(&x, y, fit, predict, 5, 1, class, false, 1);
        let t = try_cv_fdata(&x, y, fit, predict, 5, 1, class, false, 1);
        let CvMetrics::Classification {
            accuracy,
            confusion,
        } = r.metrics
        else {
            panic!("not a classification")
        };
        (accuracy, confusion, t.map(drop))
    };
    let y: Vec<f64> = LABELS.iter().map(|&l| l as f64).collect();
    let signs: Vec<f64> = y.iter().map(|v| 2.0 * v - 1.0).collect();

    let (accuracy, confusion, t) = run(&signs, 0.0);
    assert!(accuracy.is_nan() && confusion.is_empty());
    assert_parameter(t, "y", "labels -1 and 1");
    let (accuracy, confusion, _) = run(&y, -1.0);
    assert!(accuracy.is_nan() && confusion.is_empty());
    // 1.6 is class 2, which had no column.
    let (accuracy, confusion, _) = run(&y, 1.6);
    assert_eq!(accuracy, 0.0);
    assert_eq!(confusion, [[0, 0, 5], [0, 0, 5], [0, 0, 0]]);
}

#[test]
fn conformal_logistic_needs_labels_0_and_1_for_every_curve() {
    let (x, y, _) = two_component_data();
    let new = constant_curves(&[1.0]);
    let lac = ClassificationScore::Lac;
    for i in 0..y.len() {
        let mut yf: Vec<f64> = y.iter().map(|&v| v as f64).collect();
        yf[i] = -1.0;
        let r = conformal_logistic(&x, &yf, &new, None, None, 2, 25, 1e-6, lac, 0.3, 0.2, 1);
        assert_parameter(r, "y", &format!("curve {i}"));
        let mut ys: Vec<i8> = y.iter().map(|&v| if v == 1 { 1 } else { -1 }).collect();
        ys[i] = 0;
        let r = conformal_elastic_logistic(&x, &ys, &new, &GRID, 0.1, lac, 0.3, 0.2, 1);
        assert_parameter(r, "y", &format!("curve {i}, elastic"));
        let r = elastic_logistic(&x, &ys, &GRID, 4, 0.1, 2, 1e-2);
        assert_parameter(r, "y", &format!("curve {i}, elastic fit"));
        let mut yc = y.clone();
        yc[i] = 2;
        let fit = fclassif_lda_fit(&x, &y, None, 2).unwrap();
        let r = conformal_generic_classification(
            &fit, &x, &yc, &new, None, None, lac, None, 0.3, 0.2, 1,
        );
        assert_parameter(r, "y", &format!("curve {i}, generic"));
    }
}

#[test]
fn conformal_classifier_accepts_any_labels() {
    // With labels 5 and 7 the calibration compared 5 and 7 with the classes 0 and 1 of the fit.
    let (x, y, _) = two_component_data();
    let other: Vec<usize> = y.iter().map(|v| 5 + 2 * v).collect();
    for method in ["lda", "qda", "knn"] {
        for score in [ClassificationScore::Lac, ClassificationScore::Aps] {
            let run = |y: &[usize]| {
                conformal_classif(&x, y, &x, None, None, 2, method, 3, score, 0.3, 0.2, 1).unwrap()
            };
            let (a, b) = (run(&y), run(&other));
            assert_eq!(a.calibration_scores, b.calibration_scores, "{method}");
            assert_eq!(a.prediction_sets, b.prediction_sets, "{method}");
        }
    }
}

#[test]
fn conformal_classifier_with_a_class_only_in_calibration() {
    // One curve has a label of its own. In 7 = round(0.3 * 24) cases it is a calibration curve, so
    // the fit does not know the class. The class is between (3) or after (9) the others.
    let (x, y, _) = two_component_data();
    let lac = ClassificationScore::Lac;
    let run = |y: &[usize]| {
        conformal_classif(&x, y, &x, None, None, 2, "lda", 3, lac, 0.3, 0.2, 1).unwrap()
    };
    let mut only_calibration = 0;
    for i in 0..y.len() {
        let with_label = |own: usize| {
            let mut l: Vec<usize> = y.iter().map(|v| 5 * v).collect();
            l[i] = own;
            run(&l)
        };
        let (between, after) = (with_label(3), with_label(9));
        if between.calibration_scores.last() != Some(&1.0) {
            continue;
        }
        only_calibration += 1;
        assert_eq!(between.calibration_scores, after.calibration_scores);
        // Class indices 0, 1 (own), 2 against 0, 1, 2 (own).
        let swap = |c: &usize| [0, 2, 1][*c];
        let expected: Vec<usize> = after.predicted_classes.iter().map(swap).collect();
        assert_eq!(between.predicted_classes, expected);
        assert!(!between.predicted_classes.contains(&1));
    }
    assert_eq!(only_calibration, 7);
}

// ─── Siblings: NaN, covariates of the wrong shape, ties by underflow ─────────

#[test]
fn classifiers_reject_nan_and_covariates_of_the_wrong_shape() {
    type Run<'a> = Box<dyn Fn(&FdMatrix, Option<&FdMatrix>) -> Result<(), FdarError> + 'a>;
    let y = &LABELS;
    let runs: Vec<(&str, Run)> = vec![
        ("lda", Box::new(|x, z| fclassif_lda(x, y, z, 1).map(drop))),
        ("qda", Box::new(|x, z| fclassif_qda(x, y, z, 1).map(drop))),
        (
            "knn",
            Box::new(|x, z| fclassif_knn(x, y, z, 1, 3).map(drop)),
        ),
        (
            "lda_fit",
            Box::new(|x, z| fclassif_lda_fit(x, y, z, 1).map(drop)),
        ),
        (
            "qda_fit",
            Box::new(|x, z| fclassif_qda_fit(x, y, z, 1).map(drop)),
        ),
        (
            "knn_fit",
            Box::new(|x, z| fclassif_knn_fit(x, y, z, 1, 3).map(drop)),
        ),
        (
            "kernel",
            Box::new(|x, z| fclassif_kernel(x, y, &GRID, z, 0.0, 0.0).map(drop)),
        ),
        ("dd", Box::new(|x, z| fclassif_dd(x, y, z).map(drop))),
    ];
    let x = constant_curves(&LEVELS);
    let mut bad = x.clone();
    bad[(3, 2)] = NAN;
    let mut z_bad = LEVELS;
    z_bad[4] = NAN;
    for (name, run) in runs {
        assert!(run(&x, Some(&column(&LEVELS))).is_ok(), "{name}");
        assert!(run(&bad, None).is_err(), "{name}");
        assert_parameter(run(&x, Some(&column(&z_bad))), "scalar_covariates", name);
        assert_dimension(run(&x, Some(&column(&LEVELS[..9]))), name);
        assert_dimension(run(&x, Some(&column(&[1.0; 11]))), name);
    }
}

#[test]
fn distance_classifiers_reject_nan() {
    let mut d = distances(&LEVELS);
    let z = column(&LEVELS[..9]);
    let r = kernel_classify_from_distances(&d, &LABELS, Some(&z), 1.0, 1.0);
    assert_dimension(r, "covariates");
    d[1] = NAN;
    let r = kernel_classify_from_distances(&d, &LABELS, None, 1.0, 0.0);
    assert_parameter(r, "func_dists", "kernel");
    let d = FdMatrix::from_column_major(d, 10, 10).unwrap();
    assert_parameter(
        knn_classify_from_distances(&d, &LABELS, 3),
        "dist_mat",
        "knn",
    );
}

#[test]
fn scores_with_nan_have_no_class() {
    let x = constant_curves(&A);
    let short = FdMatrix::zeros(1, 4);
    for y in [&Y2, &Y3] {
        for (k, fit) in fits(&x, y, None).iter().enumerate() {
            assert!(fit.predict_from_scores(&[NAN], None).is_nan(), "model {k}");
            // Curves on another grid have NaN scores.
            let scores = fit.project(&short);
            assert!(fit.predict_from_scores(&scores.row(0), None).is_nan());
        }
    }
}

#[test]
fn explanations_do_not_count_nan_as_class_0() {
    let (x, y, _) = two_component_data();
    let yf: Vec<f64> = y.iter().map(|&v| v as f64).collect();
    let fit = fclassif_lda_fit(&x, &y, None, 2).unwrap();
    let mut bad = x.clone();
    bad[(0, 1)] = NAN; // a curve of class 0
    let r = generic_permutation_importance(&fit, &bad, &yf, 5, 1);
    assert_parameter(r, "data", "permutation");
    let r = generic_conditional_permutation_importance(&fit, &bad, &yf, None, 2, 5, 1);
    assert_parameter(r, "data", "conditional");
    assert_parameter(
        generic_anchor(&fit, &bad, None, 0, 0.9, 3),
        "data",
        "anchor",
    );
    let r = generic_counterfactual(&fit, &bad, None, 0, 0.0, 20, 0.1);
    assert_parameter(r, "data", "counterfactual");
}

#[test]
fn conformal_classification_rejects_nan() {
    let (x, y, _) = two_component_data();
    let yf: Vec<f64> = y.iter().map(|&v| v as f64).collect();
    let fit = fclassif_lda_fit(&x, &y, None, 2).unwrap();
    let mut bad = x.clone();
    bad[(5, 1)] = NAN;
    let lac = ClassificationScore::Lac;
    let run = |x: &FdMatrix, new: &FdMatrix, what: &str| {
        for m in ["lda", "qda", "knn"] {
            let r = conformal_classif(x, &y, new, None, None, 2, m, 3, lac, 0.3, 0.2, 1);
            assert_parameter(r, what, m);
        }
        let r = conformal_logistic(x, &yf, new, None, None, 2, 25, 1e-6, lac, 0.3, 0.2, 1);
        assert_parameter(r, what, "logistic");
        let r =
            conformal_generic_classification(&fit, x, &y, new, None, None, lac, None, 0.3, 0.2, 1);
        assert_parameter(r, what, "generic");
    };
    run(&bad, &x, "data");
    run(&x, &bad, "test_data");

    // Cross-conformal: the closure gives no probabilities for the first new curve.
    let r = cv_conformal_classification(
        &x,
        &y,
        &constant_curves(&[-7.0, 1.0]),
        None,
        None,
        |_, _, _, new, _| {
            let row = |i| {
                if new[(i, 0)] == -7.0 {
                    vec![NAN; 2]
                } else {
                    vec![0.9, 0.1]
                }
            };
            Some(((0..new.nrows()).map(row).collect(), Vec::new()))
        },
        4,
        lac,
        0.2,
        1,
    )
    .unwrap();
    assert_eq!(r.predicted_classes, [usize::MAX, 0]);
}

#[test]
fn shapelet_classifier_rejects_nan() {
    let m = 24;
    let mut x = FdMatrix::zeros(20, m);
    let y: Vec<usize> = (0..20).map(|i| i % 2).collect();
    for i in 0..20 {
        for j in 0..m {
            let bump = if y[i] == 1 && (10..16).contains(&j) {
                3.0
            } else {
                0.0
            };
            x[(i, j)] = bump * ((j % 3) as f64) + ((i * 7 + j * 5) % 11) as f64 / 11.0;
        }
    }
    let mut config = fdars_core::ShapeletClassifierConfig::default();
    config.discovery.min_length = 3;
    config.discovery.max_length = 6;
    config.discovery.max_shapelets = 3;
    let fit = fdars_core::shapelet_classifier_fit(&x, &y, &config).unwrap();
    assert!(fit.predict(&x).is_ok());
    let mut bad = x.clone();
    for j in 0..m {
        bad[(3, j)] = NAN;
    }
    assert_parameter(fit.predict(&bad), "new_data", "predict");
    let r = fdars_core::shapelet_classifier_fit(&bad, &y, &config);
    assert_parameter(r, "data", "fit");
}

#[test]
fn elastic_multinomial_does_not_underflow() {
    let (x, _, _) = two_component_data();
    let y: Vec<usize> = (0..24).map(|i| i % 3).collect();
    let mut fit = elastic_multinomial(&x, &y, &GRID, 4, 0.1, 2, 1e-2).unwrap();
    // P(class k) = 1 / (1 + exp(-alpha_k)): below 1e-15, 0 and 1 in double precision. The class
    // with the largest alpha is the most probable.
    for alphas in [
        [-50.0, -40.0, -60.0],
        [-900.0, -800.0, -850.0],
        [50.0, 60.0, 40.0],
    ] {
        for (model, alpha) in fit.class_models.iter_mut().zip(alphas) {
            model.beta.fill(0.0);
            model.alpha = alpha;
        }
        assert_eq!(fit.predict(&x, &GRID), [1; 24], "{alphas:?}");
    }
}
