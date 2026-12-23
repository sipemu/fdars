//! New data that do not match a stored fit (GH #117): `try_*` functions and functions returning
//! `Result` give an error, the infallible ones NaN (labels: `usize::MAX`), never a prediction.

// `#[non_exhaustive]` configs can only be built with `default()` and field assignment here.
#![allow(clippy::field_reassign_with_default)]

use fdars_core::autodiff::{vjp, Dual, Var};
use fdars_core::basis::ProjectionBasisType;
use fdars_core::classification::fclassif_cv;
use fdars_core::conformal::*;
use fdars_core::explain::{conformal_prediction_residuals, prediction_intervals};
use fdars_core::explain_generic::*;
use fdars_core::matrix::FdMatrix;
use fdars_core::spm::*;
use fdars_core::*;

const N: usize = 40;
const M: usize = 25;
const N_NEW: usize = 7;
/// Shorter and longer than the training grid.
const BAD_M: [usize; 4] = [1, M / 2 + 1, M - 1, M + 10];

fn grid(m: usize) -> Vec<f64> {
    (0..m).map(|j| j as f64 / (m - 1).max(1) as f64).collect()
}

/// Smooth curves of full rank; `offset` selects other curves of the same kind.
fn curves(n: usize, m: usize, offset: f64) -> FdMatrix {
    let t = grid(m);
    let mut x = FdMatrix::zeros(n, m);
    for i in 0..n {
        let u = i as f64 + offset;
        for j in 0..m {
            x[(i, j)] = (1.7 * u).sin() * (6.0 * t[j]).sin()
                + (2.9 * u).cos() * (3.0 * t[j]).cos()
                + (0.77 * u).sin() * t[j] * t[j]
                + 0.1 * (5.1 * u + 9.0 * t[j]).sin();
        }
    }
    x
}

struct Setup {
    x: FdMatrix,
    z: FdMatrix,
    y: Vec<f64>,
    y01: Vec<f64>,
    labels: Vec<usize>,
    new: FdMatrix,
    z_new: FdMatrix,
}

fn setup() -> Setup {
    let x = curves(N, M, 0.0);
    let z = curves(N, 2, 7.3);
    let y: Vec<f64> = (0..N)
        .map(|i| x[(i, 3)] - 0.5 * x[(i, M - 2)] + 0.8 * z[(i, 0)] - 0.3 * z[(i, 1)])
        .collect();
    let y01: Vec<f64> = y
        .iter()
        .enumerate()
        .map(|(i, &v)| f64::from(v + 0.9 * (3.3 * i as f64).sin() > 0.0))
        .collect();
    Setup {
        labels: y01.iter().map(|&v| v as usize).collect(),
        new: curves(N_NEW, M, 100.5),
        z_new: curves(N_NEW, 2, 55.1),
        x,
        z,
        y,
        y01,
    }
}

fn assert_dimension<T: std::fmt::Debug>(result: Result<T, FdarError>, what: &str) {
    assert!(
        matches!(result, Err(FdarError::InvalidDimension { .. })),
        "{what}: expected InvalidDimension, got {result:?}"
    );
}

fn assert_all_nan(values: &[f64], n: usize, what: &str) {
    assert_eq!(values.len(), n, "{what}: length");
    assert!(values.iter().all(|v| v.is_nan()), "{what}: {values:?}");
}

/// Covariates that do not fit a model with two covariates and `N_NEW` curves.
fn bad_covariates() -> Vec<(&'static str, Option<FdMatrix>)> {
    vec![
        ("missing", None),
        ("one column", Some(curves(N_NEW, 1, 0.3))),
        ("three columns", Some(curves(N_NEW, 3, 0.3))),
        ("too few rows", Some(curves(N_NEW - 1, 2, 0.3))),
        ("too many rows", Some(curves(N_NEW + 1, 2, 0.3))),
        ("no rows", Some(FdMatrix::zeros(0, 2))),
    ]
}

type Predict<'a> = &'a dyn Fn(&FdMatrix, Option<&FdMatrix>) -> Vec<f64>;
type TryPredict<'a> = &'a dyn Fn(&FdMatrix, Option<&FdMatrix>) -> Result<Vec<f64>, FdarError>;

/// All checks for a predictor of curves; `p` is the number of covariates of the fit (0 or 2).
fn check_predictor(name: &str, p: usize, s: &Setup, predict: Predict, try_predict: TryPredict) {
    let z_new = (p > 0).then_some(&s.z_new);

    let ok = try_predict(&s.new, z_new).unwrap();
    assert_eq!(ok, predict(&s.new, z_new), "{name}: valid input");
    assert!(ok.iter().all(|v| v.is_finite()), "{name}: {ok:?}");

    let empty = FdMatrix::zeros(0, M);
    let z_empty = FdMatrix::zeros(0, p);
    let z_none = (p > 0).then_some(&z_empty);
    assert!(try_predict(&empty, z_none).unwrap().is_empty(), "{name}");
    assert!(predict(&empty, z_none).is_empty(), "{name}: zero rows");

    for m in BAD_M {
        let what = format!("{name}, grid of {m}");
        let x = curves(N_NEW, m, 100.5);
        assert_dimension(try_predict(&x, z_new), &what);
        assert_all_nan(&predict(&x, z_new), N_NEW, &what);
        assert_dimension(try_predict(&FdMatrix::zeros(0, m), z_none), &what);
    }

    let bad = if p > 0 {
        bad_covariates()
    } else {
        vec![("extra", Some(curves(N_NEW, 2, 0.3)))]
    };
    for (kind, z) in bad {
        let what = format!("{name}, covariates: {kind}");
        assert_dimension(try_predict(&s.new, z.as_ref()), &what);
        assert_all_nan(&predict(&s.new, z.as_ref()), N_NEW, &what);
    }
}

/// [`check_predictor`] for a function that returns `Result` and has no infallible version.
fn check_fallible(name: &str, p: usize, s: &Setup, predict: TryPredict) {
    let infallible = |x: &FdMatrix, z: Option<&FdMatrix>| {
        predict(x, z).unwrap_or_else(|_| vec![f64::NAN; x.nrows()])
    };
    check_predictor(name, p, s, &infallible, predict);
}

#[test]
fn linear_robust_and_logistic_predictions() {
    let s = setup();
    for p in [0, 2] {
        let z = (p > 0).then_some(&s.z);
        let lm = fregre_lm(&s.x, &s.y, z, 3).unwrap();
        check_predictor(
            "fregre_lm",
            p,
            &s,
            &|x, z| predict_fregre_lm(&lm, x, z),
            &|x, z| try_predict_fregre_lm(&lm, x, z),
        );
        check_predictor(
            "FregreLmResult",
            p,
            &s,
            &|x, z| lm.predict(x, z),
            &|x, z| lm.try_predict(x, z),
        );
        let refit = lm.try_predict(&s.x, z).unwrap();
        for (a, b) in refit.iter().zip(&lm.fitted_values) {
            assert!((a - b).abs() < 1e-10, "{a} vs {b}");
        }

        let robust = fregre_l1(&s.x, &s.y, z, 3).unwrap();
        check_predictor(
            "fregre_l1",
            p,
            &s,
            &|x, z| predict_fregre_robust(&robust, x, z),
            &|x, z| try_predict_fregre_robust(&robust, x, z),
        );
        check_predictor(
            "FregreRobustResult",
            p,
            &s,
            &|x, z| robust.predict(x, z),
            &|x, z| robust.try_predict(x, z),
        );

        let logit = functional_logistic(&s.x, &s.y01, z, 3, 25, 1e-6).unwrap();
        check_predictor(
            "functional_logistic",
            p,
            &s,
            &|x, z| predict_functional_logistic(&logit, x, z),
            &|x, z| try_predict_functional_logistic(&logit, x, z),
        );
        check_predictor(
            "FunctionalLogisticResult",
            p,
            &s,
            &|x, z| logit.predict(x, z),
            &|x, z| logit.try_predict(x, z),
        );
    }
}

#[test]
fn glm_pls_and_multi_predictor_predictions() {
    let s = setup();
    let t = grid(M);
    for p in [0, 2] {
        let z = (p > 0).then_some(&s.z);
        let glm = functional_glm(&s.x, &s.y, GlmFamily::Gaussian, z, 3, 25, 1e-6).unwrap();
        check_fallible("glm", p, &s, &|x, z| predict_functional_glm(&glm, x, z));
        let pls = fregre_pls(&s.x, &s.y, &t, 3, z).unwrap();
        check_fallible("pls", p, &s, &|x, z| predict_fregre_pls(&pls, x, z));
        let multi = fregre_lm_multi(&[(&s.x, &t, 3)], &s.y, z).unwrap();
        check_fallible("multi", p, &s, &|x, z| multi.predict(&[x], z));
    }

    // Second predictor on its own grid.
    let x2 = curves(N, 12, 31.0);
    let t2 = grid(12);
    let fit = fregre_lm_multi(&[(&s.x, &t, 2), (&x2, &t2, 2)], &s.y, None).unwrap();
    let new2 = curves(N_NEW, 12, 131.5);
    assert!(fit.predict(&[&s.new, &new2], None).is_ok());
    for m in [11, 13] {
        let wrong = curves(N_NEW, m, 131.5);
        assert_dimension(fit.predict(&[&s.new, &wrong], None), "second predictor");
    }
    assert_dimension(fit.predict(&[&new2, &s.new], None), "swapped predictors");
}

#[test]
fn nonparametric_predictions() {
    let s = setup();
    let t = grid(M);
    for p in [0, 2] {
        let z = (p > 0).then_some(&s.z);
        check_predictor(
            "fregre_np",
            p,
            &s,
            &|x, zn| predict_fregre_np(&s.x, &s.y, z, x, zn, &t, 0.5, 0.5),
            &|x, zn| try_predict_fregre_np(&s.x, &s.y, z, x, zn, &t, 0.5, 0.5),
        );
    }

    let no_curves = FdMatrix::zeros(0, M);
    let few_z = curves(N - 1, 2, 7.3);
    type Case<'a> = (
        &'a str,
        &'a FdMatrix,
        &'a [f64],
        Option<&'a FdMatrix>,
        &'a [f64],
    );
    let cases: [Case; 5] = [
        ("short y", &s.x, &s.y[..N - 1], Some(&s.z), &t),
        ("short argvals", &s.x, &s.y, Some(&s.z), &t[..M - 1]),
        ("long argvals", &s.x, &s.y, Some(&s.z), &grid(M + 1)),
        ("no training curves", &no_curves, &[], None, &t),
        ("training covariate rows", &s.x, &s.y, Some(&few_z), &t),
    ];
    for (what, x, y, z, t) in cases {
        let zn = z.map(|_| &s.z_new);
        assert_dimension(
            try_predict_fregre_np(x, y, z, &s.new, zn, t, 0.5, 0.5),
            what,
        );
        let pred = predict_fregre_np(x, y, z, &s.new, zn, t, 0.5, 0.5);
        assert_all_nan(&pred, N_NEW, what);
    }
}

#[test]
fn nonparametric_predictions_from_distances() {
    let y = [1.0, 2.0, 4.0];
    let d = [0.0, 1.0, 2.0, 1.0, 0.5, 0.1];
    let ok = try_predict_fregre_np_from_distances(&d, &y, Some(&d), 2, 0.5, 0.5).unwrap();
    assert_eq!(
        ok,
        predict_fregre_np_from_distances(&d, &y, Some(&d), 2, 0.5, 0.5)
    );
    assert!(
        try_predict_fregre_np_from_distances(&[], &y, None, 0, 0.5, 0.5)
            .unwrap()
            .is_empty()
    );
    type Case<'a> = (&'a str, &'a [f64], &'a [f64], Option<&'a [f64]>);
    let cases: [Case; 5] = [
        ("few distances", &d[..5], &y, None),
        ("many distances", &d, &y[..2], None),
        ("few scalar distances", &d, &y, Some(&d[..5])),
        ("many scalar distances", &d[..4], &y[..2], Some(&d)),
        ("no training data", &[], &[], None),
    ];
    for (what, dist, y, scalar) in cases {
        assert_dimension(
            try_predict_fregre_np_from_distances(dist, y, scalar, 2, 0.5, 0.5),
            what,
        );
        let pred = predict_fregre_np_from_distances(dist, y, scalar, 2, 0.5, 0.5);
        assert_all_nan(&pred, 2, what);
    }
}

#[test]
fn elastic_predictions() {
    let s = setup();
    let t = grid(M);
    let y_pm: Vec<i8> = s
        .labels
        .iter()
        .map(|&c| if c == 1 { 1 } else { -1 })
        .collect();
    let y3: Vec<usize> = (0..N).map(|i| i % 3).collect();
    let reg = elastic_regression(&s.x, &s.y, &t, 6, 0.01, 2, 1e-3).unwrap();
    let logit = elastic_logistic(&s.x, &y_pm, &t, 6, 0.01, 2, 1e-3).unwrap();
    let multi = elastic_multinomial(&s.x, &y3, &t, 6, 0.01, 2, 1e-3).unwrap();

    assert_eq!(
        try_predict_elastic_regression(&reg, &s.new, &t).unwrap(),
        predict_elastic_regression(&reg, &s.new, &t)
    );
    assert_eq!(
        try_predict_elastic_logistic(&logit, &s.new, &t).unwrap(),
        predict_elastic_logistic(&logit, &s.new, &t)
    );
    let labels = try_predict_elastic_multinomial(&multi, &s.new, &t).unwrap();
    assert_eq!(labels, predict_elastic_multinomial(&multi, &s.new, &t));
    assert!(labels.iter().all(|&c| c < 3));

    let empty = FdMatrix::zeros(0, M);
    assert!(reg.try_predict(&empty, &t).unwrap().is_empty());
    assert!(logit.try_predict(&empty, &t).unwrap().is_empty());
    assert!(multi.try_predict(&empty, &t).unwrap().is_empty());

    let mut cases = vec![
        (s.new.clone(), grid(M - 1)),
        (s.new.clone(), grid(M + 1)),
        (curves(N_NEW, M - 1, 100.5), t.clone()),
        (curves(N_NEW, M + 1, 100.5), t.clone()),
    ];
    // Curves and `argvals` agree with each other, but not with the fit.
    cases.extend(BAD_M.map(|m| (curves(N_NEW, m, 100.5), grid(m))));
    for (x, t) in &cases {
        let what = format!("{} columns, {} argvals", x.ncols(), t.len());
        assert_dimension(reg.try_predict(x, t), &what);
        assert_all_nan(&reg.predict(x, t), N_NEW, &what);
        assert_dimension(logit.try_predict(x, t), &what);
        assert_all_nan(&logit.predict(x, t), N_NEW, &what);
        assert_dimension(multi.try_predict(x, t), &what);
        assert_eq!(multi.predict(x, t), vec![usize::MAX; N_NEW], "{what}");
    }
}

#[test]
fn fosr_and_fmm_predictions() {
    let s = setup();
    let fit = fosr(&s.x, &s.z, 0.1).unwrap();
    let ok = try_predict_fosr(&fit, &s.z_new).unwrap();
    assert_eq!(ok, predict_fosr(&fit, &s.z_new));
    assert_eq!(ok.shape(), (N_NEW, M));
    assert_eq!(
        fit.try_predict(&FdMatrix::zeros(0, 2)).unwrap().shape(),
        (0, M)
    );
    for p in [0, 1, 3] {
        let z = FdMatrix::zeros(N_NEW, p);
        assert_dimension(try_predict_fosr(&fit, &z), "fosr");
        assert_dimension(fit.try_predict(&z), "fosr");
        let pred = fit.predict(&z);
        assert_eq!(pred.shape(), (N_NEW, M));
        assert_all_nan(pred.as_slice(), N_NEW * M, "fosr");
    }

    let ids: Vec<usize> = (0..N).map(|i| i / 4).collect();
    let with = fmm(&s.x, &ids, Some(&s.z), 3).unwrap();
    assert_eq!(
        try_fmm_predict(&with, Some(&s.z_new)).unwrap(),
        fmm_predict(&with, Some(&s.z_new))
    );
    for (what, z) in [
        ("missing", None),
        ("one column", Some(curves(N_NEW, 1, 0.3))),
        ("three columns", Some(curves(N_NEW, 3, 0.3))),
    ] {
        assert_dimension(try_fmm_predict(&with, z.as_ref()), what);
        let n = z.as_ref().map_or(1, FdMatrix::nrows);
        let pred = fmm_predict(&with, z.as_ref());
        assert_eq!(pred.shape(), (n, M));
        assert_all_nan(pred.as_slice(), n * M, what);
    }
    let without = fmm(&s.x, &ids, None, 3).unwrap();
    let mean = try_fmm_predict(&without, None).unwrap();
    assert_eq!(mean.as_slice(), without.mean_function.as_slice());
    assert_dimension(try_fmm_predict(&without, Some(&s.z_new)), "extra");
    let extra = fmm_predict(&without, Some(&s.z_new));
    assert_all_nan(extra.as_slice(), N_NEW * M, "extra");
}

#[test]
fn projection_of_one_curve_and_its_gradient() {
    let s = setup();
    let fit = fregre_lm(&s.x, &s.y, None, 3).unwrap();
    let curve = s.new.row(0);
    assert_eq!(
        fit.fpca.try_project_generic(&curve).unwrap(),
        fit.fpca.project_generic(&curve)
    );
    assert_eq!(
        try_predict_curve_generic(&curve, &fit).unwrap(),
        predict_curve_generic(&curve, &fit)
    );

    for m in [0, 1, M - 1, M + 1] {
        let what = format!("curve of length {m}");
        let curve: Vec<f64> = (0..m).map(|j| j as f64).collect();
        assert_dimension(fit.fpca.try_project_generic(&curve), &what);
        assert_dimension(try_predict_curve_generic(&curve, &fit), &what);
        assert_all_nan(&fit.fpca.project_generic(&curve), 3, &what);
        assert!(predict_curve_generic(&curve, &fit).is_nan(), "{what}");
        if m == 0 {
            continue;
        }

        // The gradient is NaN as well: a constant NaN would have derivative 0.
        let mut dual: Vec<Dual> = curve.iter().map(|&v| Dual::constant(v)).collect();
        dual[0] = Dual::seed(curve[0]);
        let (value, tangent) = predict_curve_generic(&dual, &fit).extract();
        assert!(value.is_nan() && tangent.is_nan(), "{what}");
        let (value, grad) = vjp(|c: &[Var]| predict_curve_generic(c, &fit), &curve);
        assert!(value.is_nan(), "{what}");
        assert_all_nan(&grad, m, &what);
    }

    let (mean, w) = ([0.0; 3], [1.0; 3]);
    let rotation = FdMatrix::zeros(3, 2);
    assert!(try_project_scores_generic(&[1.0; 3], &mean, &rotation, &w, 2).is_ok());
    let short_rotation = FdMatrix::zeros(2, 2);
    let bad = try_project_scores_generic(&[1.0; 3], &mean, &short_rotation, &w, 2);
    assert_dimension(bad, "rotation");
    let bad = try_project_scores_generic(&[1.0; 3], &mean, &rotation, &w[..2], 2);
    assert_dimension(bad, "weights");
    assert!(try_project_scores_generic(&[1.0; 3], &mean, &rotation, &w, 3).is_err());
    assert_all_nan(
        &project_scores_generic(&[1.0; 3], &mean, &rotation, &w, 3),
        3,
        "ncomp",
    );
}

#[test]
fn fpc_predictor_projection_and_scores() {
    let s = setup();
    let lm = fregre_lm(&s.x, &s.y, Some(&s.z), 3).unwrap();
    let logit = functional_logistic(&s.x, &s.y01, Some(&s.z), 3, 25, 1e-6).unwrap();
    let lda = fclassif_lda_fit(&s.x, &s.labels, None, 3).unwrap();
    let knn = fclassif_knn_fit(&s.x, &s.labels, None, 3, 3).unwrap();
    let models: [&dyn FpcPredictor; 4] = [&lm, &logit, &lda, &knn];
    for model in models {
        let scores = model.try_project(&s.new).unwrap();
        assert_eq!(scores, model.project(&s.new));
        assert_eq!(
            model.try_project(&FdMatrix::zeros(0, M)).unwrap().shape(),
            (0, 3)
        );
        for m in BAD_M {
            let x = curves(N_NEW, m, 100.5);
            assert_dimension(model.try_project(&x), "project");
            assert_all_nan(model.project(&x).as_slice(), 3 * N_NEW, "project");
        }

        let row = scores.row(0);
        let z = s.z_new.row(0);
        let ok = model.try_predict_from_scores(&row, Some(&z)).unwrap();
        assert_eq!(ok, model.predict_from_scores(&row, Some(&z)));
        for bad in [&row[..2], &[0.1; 4][..]] {
            assert_dimension(model.try_predict_from_scores(bad, Some(&z)), "scores");
            assert!(model.predict_from_scores(bad, Some(&z)).is_nan());
        }
    }

    let score = [0.1, 0.2, 0.3];
    for model in [&lm as &dyn FpcPredictor, &logit] {
        assert_eq!(model.n_scalar_covariates(), Some(2));
        for z in [&[1.0][..], &[1.0; 3]] {
            assert_dimension(model.try_predict_from_scores(&score, Some(z)), "z");
            assert!(model.predict_from_scores(&score, Some(z)).is_nan());
        }
        // Without covariates the terms are left out; only the fallible version objects.
        assert_dimension(model.try_predict_from_scores(&score, None), "no z");
        assert!(model.predict_from_scores(&score, None).is_finite());
    }
    // Classifiers do not use covariates.
    assert_eq!(lda.n_scalar_covariates(), None);
    assert!(lda.try_predict_from_scores(&score, None).is_ok());
}

#[test]
fn generic_explanations_reject_covariates_of_the_wrong_shape() {
    let s = setup();
    let lm = fregre_lm(&s.x, &s.y, Some(&s.z), 3).unwrap();
    let run = |z: Option<&FdMatrix>| {
        vec![
            generic_pdp(&lm, &s.x, z, 0, 5).map(|_| ()),
            generic_ale(&lm, &s.x, z, 0, 5).map(|_| ()),
            generic_shap_values(&lm, &s.x, z, 20, 1).map(|_| ()),
            generic_sobol_indices(&lm, &s.x, z, 20, 1).map(|_| ()),
            generic_friedman_h(&lm, &s.x, z, 0, 1, 4).map(|_| ()),
            generic_anchor(&lm, &s.x, z, 0, 0.8, 4).map(|_| ()),
            generic_saliency(&lm, &s.x, z, 20, 1).map(|_| ()),
            generic_vif(&lm, &s.x, z).map(|_| ()),
            generic_domain_selection(&lm, &s.x, z, 3, 0.1, 20, 1).map(|_| ()),
        ]
    };
    for z in [None, Some(&s.z)] {
        assert!(run(z).iter().all(Result::is_ok));
    }
    for (n, p) in [(N, 1), (N, 3), (N - 1, 2), (N + 1, 2)] {
        for (k, r) in run(Some(&curves(n, p, 0.3))).into_iter().enumerate() {
            assert_dimension(r, &format!("explanation {k}, covariates {n} x {p}"));
        }
    }
}

#[test]
fn intervals_reject_mismatched_covariates() {
    let s = setup();
    let t = grid(M);
    let lac = ClassificationScore::Lac;
    for p in [0, 2] {
        let z = (p > 0).then_some(&s.z);
        let lm = fregre_lm(&s.x, &s.y, z, 3).unwrap();
        let logit = functional_logistic(&s.x, &s.y01, z, 3, 25, 1e-6).unwrap();
        let run = |z: Option<&FdMatrix>, x: &FdMatrix, zn: Option<&FdMatrix>| {
            let (d, y, y01, c) = (&s.x, &s.y, &s.y01, &s.labels);
            vec![
                prediction_intervals(&lm, d, z, x, zn, 0.9).map(|_| ()),
                conformal_fregre_lm(d, y, x, z, zn, 3, 0.3, 0.1, 1).map(|_| ()),
                conformal_fregre_np(d, y, x, &t, z, zn, 0.5, 0.5, 0.3, 0.1, 1).map(|_| ()),
                conformal_logistic(d, y01, x, z, zn, 3, 25, 1e-6, lac, 0.3, 0.1, 1).map(|_| ()),
                conformal_generic_regression(&lm, d, y, x, z, zn, None, 0.3, 0.1, 1).map(|_| ()),
                conformal_generic_classification(&logit, d, c, x, z, zn, lac, None, 0.3, 0.1, 1)
                    .map(|_| ()),
            ]
        };
        let zn = (p > 0).then_some(&s.z_new);
        for r in run(z, &s.new, zn) {
            r.unwrap();
        }
        for m in BAD_M {
            for r in run(z, &curves(N_NEW, m, 100.5), zn) {
                assert_dimension(r, "test grid");
            }
        }
        let bad = if p > 0 {
            bad_covariates()
        } else {
            vec![("extra", Some(curves(N_NEW, 2, 0.3)))]
        };
        for (kind, zn) in bad {
            for (k, r) in run(z, &s.new, zn.as_ref()).into_iter().enumerate() {
                assert_dimension(r, &format!("{k}, test covariates: {kind}"));
            }
            let r = conformal_prediction_residuals(
                &lm,
                &s.x,
                &s.y,
                &s.new,
                z,
                zn.as_ref(),
                0.3,
                0.1,
                1,
            );
            assert_dimension(r, kind);
        }
        if p > 0 {
            for (k, r) in run(Some(&curves(N - 1, 2, 7.3)), &s.new, zn)
                .into_iter()
                .enumerate()
            {
                assert_dimension(r, &format!("{k}, training covariate rows"));
            }
        }
    }
}

type FitPredict = Option<(Vec<f64>, Vec<f64>)>;

fn fit_predict(
    x: &FdMatrix,
    y: &[f64],
    z: Option<&FdMatrix>,
    new: &FdMatrix,
    z_new: Option<&FdMatrix>,
) -> FitPredict {
    let fit = fregre_lm(x, y, z, 3).ok()?;
    Some((predict_fregre_lm(&fit, new, z_new), Vec::new()))
}

/// Predicts on the wrong grid, which the infallible function reports as NaN.
fn fit_predict_short_grid(
    x: &FdMatrix,
    y: &[f64],
    z: Option<&FdMatrix>,
    new: &FdMatrix,
    z_new: Option<&FdMatrix>,
) -> FitPredict {
    fit_predict(x, y, z, &curves(new.nrows(), M - 3, 0.0), z_new)
}

#[test]
fn cross_conformal_reports_mismatches() {
    let s = setup();
    let cv = |new: &FdMatrix, z: Option<&FdMatrix>, zn: Option<&FdMatrix>| {
        cv_conformal_regression(&s.x, &s.y, new, z, zn, fit_predict, 4, 0.1, 1)
    };
    let jack = |new: &FdMatrix, z: Option<&FdMatrix>, zn: Option<&FdMatrix>| {
        jackknife_plus_regression(&s.x, &s.y, new, z, zn, fit_predict, 0.1)
    };
    let probs =
        |x: &FdMatrix, y: &[usize], z: Option<&FdMatrix>, new: &FdMatrix, zn: Option<&FdMatrix>| {
            let y: Vec<f64> = y.iter().map(|&c| c as f64).collect();
            let fit = functional_logistic(x, &y, z, 3, 25, 1e-6).ok()?;
            let p = predict_functional_logistic(&fit, new, zn);
            Some((
                p.iter().map(|&p| vec![1.0 - p, p]).collect::<Vec<_>>(),
                Vec::new(),
            ))
        };
    let lac = ClassificationScore::Lac;
    let class = |new: &FdMatrix, z: Option<&FdMatrix>, zn: Option<&FdMatrix>| {
        cv_conformal_classification(&s.x, &s.labels, new, z, zn, probs, 4, lac, 0.1, 1)
    };
    let (z, zn) = (Some(&s.z), Some(&s.z_new));
    cv(&s.new, z, zn).unwrap();
    jack(&s.new, z, zn).unwrap();
    class(&s.new, z, zn).unwrap();
    for m in BAD_M {
        let new = curves(N_NEW, m, 100.5);
        assert_dimension(cv(&new, z, zn), "cv");
        assert_dimension(jack(&new, z, zn), "jackknife");
        assert_dimension(class(&new, z, zn), "classification");
    }
    for (kind, zn) in bad_covariates() {
        assert_dimension(cv(&s.new, z, zn.as_ref()), kind);
        assert_dimension(jack(&s.new, z, zn.as_ref()), kind);
        assert_dimension(class(&s.new, z, zn.as_ref()), kind);
    }
    assert_dimension(cv(&s.new, None, zn), "extra");
    assert_dimension(jack(&s.new, None, zn), "extra");
    assert_dimension(class(&s.new, None, zn), "extra");
}

#[test]
fn cross_conformal_does_not_hide_nan_from_the_closure() {
    let s = setup();
    let failed = |e: FdarError| matches!(e, FdarError::ComputationFailed { .. });
    let bad = fit_predict_short_grid;
    let r = cv_conformal_regression(&s.x, &s.y, &s.new, None, None, bad, 4, 0.1, 1);
    assert!(failed(r.unwrap_err()));
    let r = jackknife_plus_regression(&s.x, &s.y, &s.new, None, None, bad, 0.1);
    assert!(failed(r.unwrap_err()));
    let r = cv_conformal_classification(
        &s.x,
        &s.labels,
        &s.new,
        None,
        None,
        |_, _, _, new, _| Some((vec![vec![f64::NAN; 2]; new.nrows()], Vec::new())),
        4,
        ClassificationScore::Lac,
        0.1,
        1,
    );
    assert!(failed(r.unwrap_err()));
    // Fewer predictions than curves.
    let r = jackknife_plus_regression(
        &s.x,
        &s.y,
        &s.new,
        None,
        None,
        |_, _, _, _, _| Some((vec![1.0], Vec::new())),
        0.1,
    );
    assert!(failed(r.unwrap_err()));
}

#[test]
fn cross_validation_rejects_covariate_rows() {
    let s = setup();
    let t = grid(M);
    for n in [N - 1, N + 1] {
        let z = curves(n, 2, 7.3);
        assert_dimension(fregre_cv(&s.x, &s.y, Some(&z), 1, 3, 4), "fregre_cv");
        assert_dimension(
            fregre_lm_multi_cv(&[(&s.x, &t)], &s.y, Some(&z), 3, 4, 1),
            "fregre_lm_multi_cv",
        );
        assert_dimension(
            fclassif_cv(&s.x, &t, &s.labels, Some(&z), "lda", 3, 4, 1),
            "fclassif_cv",
        );
    }
}

#[test]
fn gmm_prediction_checks_covariates_but_not_the_grid() {
    let s = setup();
    let t = grid(M);
    let (basis, cov) = (ProjectionBasisType::Bspline, CovType::Diagonal);
    for p in [0, 2] {
        let z = (p > 0).then_some(&s.z);
        let fit = gmm_cluster(&s.x, &t, z, &[2], 5, basis, cov, 0.7, 50, 1e-5, 2, 1, false)
            .unwrap()
            .best;
        let predict = |x: &FdMatrix, zn: Option<&FdMatrix>, nbasis: usize| {
            let t = grid(x.ncols());
            predict_gmm(x, &t, zn, &fit, nbasis, basis, 0.7, cov)
        };
        let zn = (p > 0).then_some(&s.z_new);
        let (labels, _) = predict(&s.new, zn, 5).unwrap();
        // The curves are projected onto the basis, so another grid is valid.
        let (finer, _) = predict(&curves(N_NEW, 4 * M, 100.5), zn, 5).unwrap();
        assert_eq!(labels, finer);
        assert_dimension(predict(&s.new, zn, 7), "nbasis");
        let bad = if p > 0 {
            bad_covariates()
        } else {
            vec![("extra", Some(curves(N_NEW, 2, 0.3)))]
        };
        for (kind, zn) in bad {
            assert_dimension(predict(&s.new, zn.as_ref(), 5), kind);
        }
    }
}

#[test]
fn spm_monitors_check_the_grid() {
    let s = setup();
    let t = grid(M);
    let mut config = SpmConfig::default();
    config.ncomp = 3;
    let chart = spm_phase1(&s.x, &t, &config).unwrap();
    let partial = PartialDomainConfig::default();
    let long = vec![0.1; M + 10];
    assert!(spm_monitor_partial(&chart, &long, &t, M, &partial).is_ok());
    let r = spm_monitor_partial(&chart, &long, &t, M + 1, &partial);
    assert_dimension(r, "n_observed");

    let mut config = ElasticSpmConfig::default();
    config.spm.ncomp = 2;
    let chart = elastic_spm_phase1(&s.x, &t, &config).unwrap();
    assert!(elastic_spm_monitor(&chart, &s.new, &t).is_ok());
    for m in [M - 1, M + 1] {
        assert_dimension(elastic_spm_monitor(&chart, &s.new, &grid(m)), "argvals");
    }
}
