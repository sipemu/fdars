//! Bad input must not look like an answer (GH #118, part 2): seasonal, detrend, basis, smoothing,
//! cross-validation, helpers, fdata, irregular data, simulation, streaming depth and tolerance
//! functions return NaN of the usual shape, and their `try_*` counterparts an error.

use fdars_core::basis::*;
use fdars_core::cv::*;
use fdars_core::detrend::*;
use fdars_core::dim::Dim;
use fdars_core::fdata::*;
use fdars_core::helpers::*;
use fdars_core::irreg_fdata::*;
use fdars_core::matrix::FdMatrix;
use fdars_core::seasonal::*;
use fdars_core::simulation::*;
use fdars_core::smooth_basis::*;
use fdars_core::smoothing::*;
use fdars_core::streaming_depth::*;
use fdars_core::tolerance::*;
use fdars_core::FdarError;
use std::f64::consts::PI;

const NAN: f64 = f64::NAN;
const INF: f64 = f64::INFINITY;

fn grid(m: usize) -> Vec<f64> {
    (0..m).map(|j| j as f64 / (m - 1) as f64).collect()
}

fn curves(n: usize, m: usize) -> FdMatrix {
    let mut x = FdMatrix::zeros(n, m);
    for (j, t) in grid(m).into_iter().enumerate() {
        for i in 0..n {
            let u = i as f64;
            x[(i, j)] = (1.7 * u).sin() * (6.0 * t).sin() + (2.9 * u).cos() * t + 0.1 * u;
        }
    }
    x
}

/// `x` with a NaN in row `i`.
fn with_nan(x: &FdMatrix, i: usize) -> FdMatrix {
    let mut out = x.clone();
    out[(i, 3)] = NAN;
    out
}

fn with(v: &[f64], j: usize, value: f64) -> Vec<f64> {
    let mut out = v.to_vec();
    out[j] = value;
    out
}

fn all_nan(v: &[f64], len: usize, what: &str) {
    assert_eq!(v.len(), len, "{what}: length");
    assert!(v.iter().all(|x| x.is_nan()), "{what}: {v:?}");
}

fn all_nan_matrix(d: &FdMatrix, shape: (usize, usize), what: &str) {
    assert_eq!(d.shape(), shape, "{what}: shape");
    all_nan(d.as_slice(), shape.0 * shape.1, what);
}

/// NaN in all of row `i` and nowhere else.
fn only_row_nan(d: &FdMatrix, i: usize, what: &str) {
    for r in 0..d.nrows() {
        for (j, v) in d.row(r).iter().enumerate() {
            assert_eq!(v.is_nan(), r == i, "{what}: ({r}, {j}) is {v}");
        }
    }
}

/// The error names the parameter.
fn names<T: std::fmt::Debug>(r: Result<T, FdarError>, name: &str, what: &str) {
    match &r {
        Err(
            FdarError::InvalidDimension { parameter, .. }
            | FdarError::InvalidParameter { parameter, .. },
        ) if parameter.contains(name) => {}
        _ => panic!("{what}: expected an error about {name}, got {r:?}"),
    }
}

/// One sine of period 2.5 on [0, 10] at the points `t`.
fn sine(t: &[f64]) -> FdMatrix {
    let x = t.iter().map(|&t| (2.0 * PI * t / 2.5).sin()).collect();
    FdMatrix::from_column_major(x, 1, t.len()).unwrap()
}

fn even() -> Vec<f64> {
    (0..200).map(|j| 10.0 * j as f64 / 199.0).collect()
}

/// Dense at the start, coarse at the end: `t = 10 u^1.5`.
fn uneven() -> Vec<f64> {
    grid(200).iter().map(|u| 10.0 * u.powf(1.5)).collect()
}

// ─── Known answers: these failed before the fix ─────────────────────────────

/// The FFT and the autocorrelation use only the mean step. On the uneven grid they gave periods
/// between 2.0 and 2.1 for the true 2.5.
#[test]
fn period_estimators_do_not_answer_on_an_uneven_grid() {
    let near = |p: f64| (p - 2.5).abs() < 0.13;
    let t = even();
    let x = sine(&t);
    let p = estimate_period_fft(&x, &t).period;
    assert!(near(p), "fft on the even grid: {p}");
    let p = estimate_period_acf(x.as_slice(), 1, 200, &t, 100).period;
    assert!(near(p), "acf on the even grid: {p}");

    let t = uneven();
    let x = sine(&t);
    let v = x.as_slice();
    for (what, period) in [
        ("fft", estimate_period_fft(&x, &t).period),
        ("acf", estimate_period_acf(v, 1, 200, &t, 100).period),
        ("autoperiod", autoperiod(v, &t, None, None).period),
        ("cfd", cfd_autoperiod(v, &t, None, None).period),
        ("sazed", sazed(v, &t, None).period),
    ] {
        assert!(period.is_nan(), "{what} on the uneven grid: {period}");
    }

    // These use the times themselves.
    let p = lomb_scargle(&t, v, None, None, None).peak_period;
    assert!(near(p), "lomb_scargle on the uneven grid: {p}");
    let p = estimate_period_regression(v, 1, 200, &t, 1.0, 5.0, 400, 1).period;
    assert!(near(p), "regression on the uneven grid: {p}");
}

/// A curve with a NaN gave `Ok` with a NaN fit.
#[test]
fn penalized_and_fourier_fits_reject_nan_data() {
    let t = grid(20);
    let fdpar = FdPar {
        basis_type: BasisType::Bspline { order: 4 },
        nbasis: 8,
        lambda: 0.1,
        lfd_order: 2,
        penalty_matrix: bspline_penalty_matrix(&t, 8, 4, 2),
    };
    let x = curves(3, 20);
    assert!(smooth_basis(&x, &t, &fdpar).is_ok());
    assert!(pspline_fit(&x, &t, 8, 0.1, 2).is_some());
    assert!(fourier_fit(&x, &t, 5).is_ok());
    let mut infinite = x.clone();
    infinite[(1, 0)] = INF;
    for bad in [with_nan(&x, 1), infinite] {
        names(smooth_basis(&bad, &t, &fdpar), "data", "smooth_basis");
        assert!(pspline_fit(&bad, &t, 8, 0.1, 2).is_none());
        names(fourier_fit(&bad, &t, 5), "data", "fourier_fit");
    }
}

// ─── Seasonal ───────────────────────────────────────────────────────────────

#[test]
fn seasonal_functions_name_the_uneven_grid() {
    let t = uneven();
    let x = sine(&t);
    let v = x.as_slice();
    let g = "argvals";
    names(try_estimate_period_fft(&x, &t), g, "fft");
    names(try_estimate_period_acf(v, 1, 200, &t, 100), g, "acf");
    names(try_autoperiod(v, &t, None, None), g, "autoperiod");
    names(try_autoperiod_fdata(&x, &t, None, None), g, "autoperiod");
    names(try_cfd_autoperiod(v, &t, None, None), g, "cfd");
    names(try_sazed(v, &t, None), g, "sazed");
    names(try_instantaneous_period(&x, &t), g, "instantaneous");
    names(try_seasonal_strength_spectral(&x, &t, 2.5), g, "spectral");
    names(try_seasonal_strength_wavelet(&x, &t, 2.5), g, "wavelet");
    assert!(seasonal_strength_spectral(&x, &t, 2.5).is_nan());
    assert!(seasonal_strength_wavelet(&x, &t, 2.5).is_nan());
    assert!(try_lomb_scargle(&t, v, None, None, None).is_ok());
    assert!(try_seasonal_strength_variance(&x, &t, 2.5, 2).unwrap() > 0.9);
}

#[test]
fn seasonal_functions_reject_nan_data() {
    let t = even();
    let x = with_nan(&sine(&t), 0);
    let v = x.as_slice();
    assert!(estimate_period_fft(&x, &t).period.is_nan());
    assert!(autoperiod(v, &t, None, None).period.is_nan());
    assert!(sazed(v, &t, None).period.is_nan());
    assert!(lomb_scargle(&t, v, None, None, None).peak_period.is_nan());
    assert!(seasonal_strength_variance(&x, &t, 2.5, 2).is_nan());
    names(try_matrix_profile(v, None, None), "values", "profile");
    names(try_ssa(v, None, None, None, None), "values", "ssa");
    names(
        try_detect_peaks(&x, &t, None, None, false, None),
        "data",
        "peaks",
    );
    let class = classify_seasonality(&x, &t, 2.5, None, None);
    assert!(!class.is_seasonal && class.seasonal_strength.is_nan());
    for period in [0.0, -1.0, NAN, INF] {
        let x = sine(&t);
        assert!(seasonal_strength_variance(&x, &t, period, 2).is_nan());
        names(
            try_classify_seasonality(&x, &t, period, None, None),
            "period",
            "classify",
        );
    }
}

// ─── Detrend ────────────────────────────────────────────────────────────────

#[test]
fn detrending_gives_nan_for_the_bad_curve_or_grid() {
    let (t, x) = (grid(40), curves(3, 40));
    let bad = with_nan(&x, 1);
    for (what, r) in [
        ("linear", detrend_linear(&bad, &t)),
        ("polynomial", detrend_polynomial(&bad, &t, 2)),
        ("loess", detrend_loess(&bad, &t, 0.4, 1)),
    ] {
        only_row_nan(&r.trend, 1, what);
        only_row_nan(&r.detrended, 1, what);
        assert!(r.rss[1].is_nan() && r.rss[0].is_finite(), "{what}: rss");
    }
    let r = detrend_linear(&x, &t[..39]);
    all_nan_matrix(&r.trend, (3, 40), "linear, short grid");
    names(try_detrend_linear(&bad, &t), "data", "linear");
    names(try_detrend_loess(&x, &t, NAN, 1), "bandwidth", "loess");
    names(
        try_decompose_additive(&x, &t, NAN, "loess", 0.3, 2),
        "period",
        "additive",
    );
    names(try_stl_fdata(&bad, &t, 8, None, None, false), "data", "stl");
}

// ─── Basis ──────────────────────────────────────────────────────────────────

#[test]
fn basis_functions_on_a_bad_grid() {
    let t = grid(10);
    let bad = with(&t, 4, NAN);
    let check = |flat: Vec<f64>, what: &str| {
        let k = flat.len() / 10;
        only_row_nan(&FdMatrix::from_column_major(flat, 10, k).unwrap(), 4, what);
    };
    check(bspline_basis(&bad, 4, 4), "bspline");
    check(fourier_basis(&bad, 5), "fourier");
    check(fourier_basis_with_period(&bad, 5, 0.7), "fourier, period");
    let knots = construct_bspline_knots(0.0, 1.0, 4, 4);
    check(bspline_basis_from_knots(&bad, &knots, 4), "from knots");

    all_nan(&bspline_basis(&with(&t, 9, INF), 4, 4), 80, "bspline, inf");
    all_nan(&bspline_basis(&t, 1, 4), 50, "bspline, one knot");
    all_nan(&bspline_basis_from_knots(&t, &knots[..5], 4), 10, "knots");
    all_nan(&fourier_basis_with_period(&t, 5, -1.0), 50, "period");
    names(try_bspline_basis(&bad, 4, 4), "t", "bspline");
    names(try_bspline_basis(&t, 1, 4), "nknots", "bspline");
    names(
        try_bspline_basis_from_knots(&t, &knots[..5], 4),
        "knots",
        "",
    );
    names(try_fourier_basis(&[1.0, 1.0], 3), "t", "fourier");
    names(try_fourier_basis_eval(&t, 5, 0.0, 0.0), "period", "eval");
}

#[test]
fn projection_needs_matching_coefficients() {
    let (t, x) = (grid(20), curves(3, 20));
    let bs = ProjectionBasisType::Bspline;
    let fit = fdata_to_basis(&with_nan(&x, 1), &t, 8, bs).unwrap();
    only_row_nan(&fit.coefficients, 1, "fdata_to_basis");
    names(try_fdata_to_basis(&with_nan(&x, 1), &t, 8, bs), "data", "");
    names(
        try_fdata_to_basis_with_range(&x, &t, 8, bs, Some((0.2, 1.0))),
        "range",
        "range",
    );

    // Coefficients of 8 functions used with a basis of 10 gave the curve of a truncated sum.
    let c = fdata_to_basis(&x, &t, 8, bs).unwrap().coefficients;
    assert!(try_basis_to_fdata(&c, &t, 8, bs).is_ok());
    all_nan_matrix(&basis_to_fdata(&c, &t, 10, bs), (3, 20), "size");
    all_nan_matrix(&basis_to_fdata(&c, &with(&t, 2, NAN), 8, bs), (3, 20), "");
    names(try_basis_to_fdata(&c, &t, 10, bs), "coefs", "size");
}

#[test]
fn pspline_evaluation_stays_in_the_domain() {
    let (t, x) = (grid(30), curves(2, 30));
    let fit = try_pspline_fit(&x, &t, 10, 0.1, 2).unwrap();
    assert_eq!(pspline_evaluate(&fit, &[]).shape(), (2, 0));
    let v = pspline_evaluate(&fit, &[0.5, NAN, 1.5]);
    assert!(v[(0, 0)].is_finite() && v[(0, 1)].is_nan() && v[(0, 2)].is_nan());
    names(try_pspline_evaluate(&fit, &[1.5]), "new_argvals", "domain");
    names(try_pspline_fit(&x, &t, 10, -1.0, 2), "lambda", "lambda");
    names(try_pspline_fit(&x, &t, 10, 1.0, 10), "order", "order");
    names(try_pspline_fit_gcv(&with_nan(&x, 0), &t, 10, 2), "data", "");
    assert!(pspline_fit_gcv(&with_nan(&x, 0), &t, 10, 2).is_none());
}

#[test]
fn basis_selection_marks_curves_without_a_fit() {
    let (t, x) = (grid(30), curves(3, 30));
    let one = |r: &BasisAutoSelectionResult, i: usize| {
        let s = &r.selections[i];
        s.score == INF && s.edf.is_nan() && s.coefficients.is_empty()
    };
    let r = select_basis_auto(&with_nan(&x, 1), &t, 0, 0, 0, 0.1, true);
    assert!(!one(&r, 0) && one(&r, 1) && !one(&r, 2));
    for r in [
        select_basis_auto(&x, &t[..29], 0, 0, 0, 0.1, false),
        select_basis_auto(&x, &t, 7, 0, 0, 0.1, false),
        select_basis_auto(&x, &t, 0, 0, 0, NAN, false),
    ] {
        assert!((0..3).all(|i| one(&r, i)));
    }
    names(
        try_select_basis_auto(&x, &t, 7, 0, 0, 0.1, false),
        "crit",
        "",
    );
    names(
        try_select_fourier_nbasis_gcv(&with_nan(&x, 1), &t, 3, 9),
        "data",
        "nbasis",
    );
}

// ─── Penalized smoothing ────────────────────────────────────────────────────

#[test]
fn penalties_reject_bad_grids_and_sizes() {
    let t = grid(20);
    all_nan(
        &bspline_penalty_matrix(&with(&t, 5, NAN), 8, 4, 2),
        64,
        "penalty",
    );
    let down: Vec<f64> = t.iter().rev().copied().collect();
    all_nan(&bspline_penalty_matrix(&down, 8, 4, 2), 64, "decreasing");
    names(try_bspline_penalty_matrix(&t, 8, 4, 4), "lfd_order", "");
    names(try_bspline_penalty_matrix(&down, 8, 4, 2), "argvals", "");

    let r = FdMatrix::from_column_major(vec![2.0, 0.0, 0.0, 3.0], 2, 2).unwrap();
    assert_eq!(penalty_value_generic(&[1.0, 2.0], &r, 0.5), 7.0);
    // A larger matrix gave the value of its upper left corner, a smaller one panicked.
    assert!(penalty_value_generic(&[1.0], &r, 0.5).is_nan());
    assert!(penalty_value_generic(&[1.0, 1.0, 1.0], &r, 0.5).is_nan());
    names(try_penalty_value_generic(&[1.0], &r, 0.5), "penalty", "");
}

#[test]
fn smoothing_parameter_searches_reject_nan_data() {
    let (t, x) = (grid(20), curves(3, 20));
    let bad = with_nan(&x, 0);
    let bt = BasisType::Bspline { order: 4 };
    let r = (-4.0, 2.0);
    assert!(try_smooth_basis_gcv(&x, &t, &bt, 8, 2, r, 5).is_ok());
    assert!(smooth_basis_aic(&bad, &t, &bt, 8, 2, r, 5).is_none());
    names(try_smooth_basis_aic(&bad, &t, &bt, 8, 2, r, 5), "data", "");
    names(try_smooth_basis_gcv(&x, &t, &bt, 8, 2, r, 1), "n_grid", "");
    let c = BasisCriterion::Gcv;
    assert!(basis_nbasis_cv(&bad, &t, &[6, 8], &bt, c, 5, 0.1).is_none());
    names(
        try_basis_nbasis_cv(&x, &t, &[6, 8], &bt, c, 5, NAN),
        "lambda",
        "nbasis",
    );

    let mut fdpar = FdPar {
        basis_type: bt,
        nbasis: 8,
        lambda: 0.1,
        lfd_order: 2,
        penalty_matrix: bspline_penalty_matrix(&t, 8, 4, 2),
    };
    fdpar.penalty_matrix.pop();
    names(smooth_basis(&x, &t, &fdpar), "penalty_matrix", "");
    let y = vec![1.0; 20];
    names(
        smooth_monotone(&y, &with(&t, 9, NAN), 8, 4, 0.1, 5),
        "arg",
        "",
    );
    names(
        smooth_monotone(&with(&y, 9, NAN), &t, 8, 4, 0.1, 5),
        "data",
        "",
    );
}

#[test]
fn kernel_smoothers_reject_bad_points() {
    let x = grid(20);
    let y: Vec<f64> = x.iter().map(|t| (6.0 * t).sin()).collect();
    let k = "epanechnikov";
    for bad in [with(&x, 3, NAN), with(&x, 3, INF)] {
        // The weights of a NaN point are zero for this kernel: the point was ignored.
        names(nadaraya_watson(&bad, &y, &x, 0.2, k), "x", "nw");
        names(local_linear(&x, &y, &bad, 0.2, k), "x_new", "linear");
        names(local_polynomial(&bad, &y, &x, 0.2, 2, k), "x", "poly");
        names(knn_smoother(&bad, &y, &x, 3), "x", "knn");
        names(smoothing_matrix_nw(&bad, 0.2, k), "x", "matrix");
    }
    for h in [NAN, INF, 0.0] {
        names(nadaraya_watson(&x, &y, &x, h, k), "bandwidth", "nw");
        names(try_gcv_smoother(&x, &y, h, k), "bandwidth", "gcv");
        assert_eq!(aic_smoother(&x, &y, h, k), INF);
    }
    let bad = with(&y, 3, NAN);
    for f in [cv_smoother, gcv_smoother, aic_smoother] {
        assert!(f(&x, &y, 0.2, k).is_finite());
        assert_eq!(f(&x, &bad, 0.2, k), INF);
    }
    let r = optim_bandwidth(&x, &bad, None, CvCriterion::Gcv, k, 10);
    assert!(r.h_opt.is_nan() && r.value.is_nan());
    all_nan(&knn_gcv(&x, &bad, 4).cv_errors, 4, "knn_gcv");
    all_nan(&knn_gcv(&x, &y[..19], 4).cv_errors, 4, "knn_gcv, length");
    assert_eq!(knn_lcv(&x, &bad, 4), vec![0; 20]);
    names(try_knn_lcv(&x, &y[..19], 4), "y", "knn_lcv");
}

// ─── Cross-validation ───────────────────────────────────────────────────────

#[test]
fn metrics_need_equal_lengths_and_finite_values() {
    let y = [0.0, 1.0, 1.0, 0.0];
    type Try = fn(&[f64], &[f64]) -> Result<f64, FdarError>;
    let tries: [Try; 7] = [
        try_metric_rmse,
        try_metric_mae,
        try_metric_r_squared,
        try_metric_accuracy,
        try_metric_precision,
        try_metric_recall,
        try_metric_f1,
    ];
    let all = regression_metrics()
        .into_iter()
        .chain(classification_metrics());
    for ((name, f), g) in all.zip(tries) {
        assert_eq!(f(&y, &y).to_bits(), g(&y, &y).unwrap().to_bits());
        // A truncated comparison gave the metric of the first values.
        assert!(f(&y, &y[..3]).is_nan(), "{name}: length");
        assert!(f(&y, &with(&y, 0, NAN)).is_nan(), "{name}: NaN");
        assert!(f(&[], &[]).is_nan(), "{name}: empty");
        names(g(&y, &y[..3]), "y_pred", name);
        names(g(&with(&y, 2, INF), &y), "y_true", name);
    }
}

#[test]
fn stratified_folds_need_a_label_per_observation() {
    let folds = create_stratified_folds(4, &[0, 1], 2, 1);
    assert_eq!(folds, vec![usize::MAX; 4]);
    assert!(fold_indices(&folds, 0).1.is_empty());
    names(try_create_stratified_folds(4, &[0, 1], 2, 1), "y", "folds");
}

#[test]
fn cross_validation_reports_missing_predictions() {
    let x = curves(12, 5);
    let y: Vec<f64> = (0..12).map(f64::from).collect();
    let fit = |_: &FdMatrix, y: &[f64]| -> Box<dyn std::any::Any> { Box::new(y[0]) };
    let good = |_: &dyn std::any::Any, d: &FdMatrix| vec![1.0; d.nrows()];
    let short = |_: &dyn std::any::Any, d: &FdMatrix| vec![1.0; d.nrows() - 1];
    let reg = CvType::Regression;
    let metrics = regression_metrics();

    let a = cv_fdata_with_metrics(&x, &y, fit, good, 3, 1, reg, false, 1, &metrics);
    let b = try_cv_fdata_with_metrics(&x, &y, fit, good, 3, 1, reg, false, 1, &metrics);
    assert_eq!(a, b.unwrap());

    // The curves without a prediction were predicted as 0.
    let r = cv_fdata_with_metrics(&x, &y, fit, short, 3, 2, reg, false, 1, &metrics);
    all_nan(&r.oof_predictions, 12, "short predictions");
    assert!(r.custom_metrics.values().all(|v| v.is_nan()));
    names(
        try_cv_fdata(&x, &y, fit, short, 3, 1, reg, false, 1),
        "predict_fn",
        "short predictions",
    );
    for (n, bad) in [(12, with(&y, 2, NAN)), (12, y[..11].to_vec())] {
        let class = CvType::Classification;
        let r = cv_fdata(&x, &bad, fit, good, 3, 2, class, true, 1);
        all_nan(&r.oof_predictions, n, "bad y");
        assert!(
            matches!(r.metrics, CvMetrics::Classification { accuracy, .. } if accuracy.is_nan())
        );
        names(
            try_cv_fdata(&x, &bad, fit, good, 3, 1, class, true, 1),
            "y",
            "",
        );
    }
}

// ─── Helpers ────────────────────────────────────────────────────────────────

#[test]
fn helpers_check_lengths() {
    let (x, y) = ([0.0, 0.5, 1.0], [1.0, 3.0, 2.0]);
    let short = &x[..2];
    assert!(l2_distance(&x, &y[..2], &x).is_nan());
    assert!(l2_distance(&x, &y, short).is_nan());
    assert!(trapz(&y, short).is_nan());
    assert!(linear_interp(&x, &y[..2], 0.7).is_nan());
    assert!(linear_interp(&[], &[], 0.7).is_nan());
    // A NaN position compared equal to a grid point and gave its value.
    assert!(linear_interp(&x, &y, NAN).is_nan());
    all_nan(&cumulative_trapz(&y, short), 3, "cumulative_trapz");
    all_nan(&gradient(&y, short), 3, "gradient");
    all_nan(&gradient_nonuniform(&y, short), 3, "gradient_nonuniform");
    names(try_l2_distance(&x, &y, short), "weights", "l2");
    names(try_trapz(&y, short), "x", "trapz");
    names(try_linear_interp(&x, &y, NAN), "t", "interp");
    names(
        try_cumulative_trapz(&y, &[0.0, 0.5, 0.5]),
        "x",
        "cumulative",
    );
    names(try_gradient(&y, &[0.0, 1.0, 0.5]), "t", "gradient");
    names(try_gradient_nonuniform(&y, short), "t", "gradient");

    assert!(r_squared(&y, &x[..2]).is_nan());
    // The total sum of squares was NaN, which gave an R² of 0.
    assert!(r_squared(&with(&y, 0, NAN), &x).is_nan());
    assert!(r_squared_adj(&y, &x[..2], 1).is_nan());
    names(try_r_squared(&y, &x[..2]), "residuals", "r2");
    names(try_r_squared_adj(&y, &x, 2), "p", "adjusted r2");

    let d = [0.0, 1.0, 1.0, 0.0];
    assert_eq!(bandwidth_candidates_from_dists(&d, 2, 2), vec![1.0, 1.0]);
    assert!(bandwidth_candidates_from_dists(&d[..3], 2, 2).is_empty());
    names(
        try_bandwidth_candidates_from_dists(&d[..3], 2, 2),
        "dists",
        "",
    );
}

#[test]
fn interpolation_checks_the_grid() {
    let (t, x) = (grid(6), curves(2, 6));
    for m in [
        InterpolationMethod::Linear,
        InterpolationMethod::CubicHermite,
    ] {
        let new = [0.1, NAN, 0.9];
        let v = fdata_interpolate(&x, &t, &new, m);
        assert!(v[(0, 0)].is_finite() && v[(0, 1)].is_nan() && v[(0, 2)].is_finite());
        all_nan_matrix(&fdata_interpolate(&x, &t[..5], &[0.1], m), (2, 1), "");
        all_nan_matrix(
            &fdata_interpolate(&x, &with(&t, 2, 0.9), &[0.1], m),
            (2, 1),
            "",
        );
        names(try_fdata_interpolate(&x, &t, &new, m), "new_argvals", "");
        names(try_fdata_interpolate(&x, &t[..5], &[0.1], m), "argvals", "");
    }
}

// ─── fdata ──────────────────────────────────────────────────────────────────

#[test]
fn normalization_does_not_skip_nan_or_a_bad_grid() {
    let (t, x) = (grid(10), curves(3, 10));
    let bad = with_nan(&x, 1);
    for m in [
        NormalizationMethod::CurveRange,
        NormalizationMethod::CurveLp(2.0),
        NormalizationMethod::CurveLp(INF),
    ] {
        only_row_nan(&normalize_with_argvals(&bad, &t, m), 1, "normalize");
        names(try_normalize_with_argvals(&bad, &t, m), "data", "");
    }
    let l2 = NormalizationMethod::CurveLp(2.0);
    all_nan_matrix(&normalize_with_argvals(&x, &t[..9], l2), (3, 10), "grid");
    // A norm of NaN was replaced by 1: the curves came back as they were.
    let l0 = NormalizationMethod::CurveLp(0.0);
    all_nan_matrix(&normalize_with_argvals(&x, &t, l0), (3, 10), "p = 0");
    names(try_normalize_with_argvals(&x, &t, l0), "p", "p = 0");
}

#[test]
fn derivatives_and_medians_check_the_grid() {
    let (t, x) = (grid(10), curves(3, 10));
    let on = |argvals| DerivDomain::OneD { argvals, nderiv: 1 };
    let DerivResult::OneD(d) = deriv(&x, on(&t[..9])) else {
        panic!("1D result");
    };
    all_nan_matrix(&d, (3, 10), "deriv");
    names(try_deriv(&x, on(&t[..9])), "argvals", "deriv");
    // The derivative at a single point stays 0; `try_deriv` rejects it.
    names(try_deriv(&curves(3, 2), on(&t[..1])), "argvals", "deriv");
    let point = FdMatrix::from_column_major(vec![2.0], 1, 1).unwrap();
    names(try_deriv(&point, on(&[0.0])), "data", "one point");
    let (s, u) = ([0.0, 1.0], [0.0, 0.3, 0.6, 0.8, NAN]);
    let surface = DerivDomain::TwoD {
        argvals_s: &s,
        argvals_t: &u,
        m1: 2,
        m2: 5,
    };
    assert_eq!(deriv(&x, surface.clone()), DerivResult::None);
    names(try_deriv(&x, surface), "argvals", "deriv 2D");

    let median = |x: &FdMatrix, t: &[f64], it| geometric_median(x, t, None, it, 1e-8, Dim::One);
    all_nan(&median(&with_nan(&x, 0), &t, 50), 10, "NaN curve");
    all_nan(&median(&x, &with(&t, 3, NAN), 50), 10, "NaN grid");
    all_nan(&median(&x, &t, 0), 10, "no iterations");
    names(
        try_geometric_median(&x, &s, None, 50, 1e-8, Dim::Two),
        "argvals_t",
        "surface",
    );
}

// ─── Irregular data ─────────────────────────────────────────────────────────

#[test]
fn irregular_data_checks() {
    let t = vec![vec![0.0, 0.5, 1.0], vec![0.2, 0.9]];
    let v = vec![vec![1.0, NAN, 2.0], vec![0.0, 1.0]];
    let marked = IrregFdata::try_from_lists(&t, &v).expect("NaN marks a missing value");
    assert_eq!(marked.total_points(), 5);
    names(IrregFdata::try_from_lists(&t, &v[..1]), "values_list", "");
    let down = vec![vec![1.0, 0.0]];
    names(IrregFdata::try_from_lists(&down, &down), "argvals_list", "");
    names(IrregFdata::try_from_lists(&[], &[]), "argvals_list", "");

    let v = vec![vec![1.0, 3.0, 2.0], vec![0.0, 1.0]];
    let ifd = IrregFdata::from_lists(&t, &v);
    let k = KernelType::Gaussian;
    // The kernel is symmetric: a negative bandwidth gave the result of its absolute value.
    for h in [-0.3, 0.0, NAN, INF] {
        all_nan(&mean_irreg(&ifd, &[0.1, 0.5], h, k), 2, "mean_irreg");
        all_nan_matrix(&cov_irreg(&ifd, &[0.1, 0.5], &[0.5], h), (2, 1), "cov");
        names(try_mean_irreg(&ifd, &[0.1], h, k), "bandwidth", "");
        names(try_cov_irreg(&ifd, &[0.1], &[0.1], h), "bandwidth", "");
    }
    // Far from all observations there is no estimate; it was 0.
    assert!(cov_irreg(&ifd, &[500.0], &[500.0], 0.1)[(0, 0)].is_nan());
}

// ─── Simulation ─────────────────────────────────────────────────────────────

#[test]
fn simulation_checks() {
    let t = [0.0, NAN, 1.0];
    for e in [EFunType::Fourier, EFunType::Poly, EFunType::Wiener] {
        only_row_nan(&eigenfunctions(&t, 3, e), 1, "eigenfunctions");
        assert_eq!(eigenfunctions(&t, 0, e).shape(), (3, 0));
        names(try_eigenfunctions(&t, 3, e), "t", "eigenfunctions");
        names(try_eigenfunctions(&[0.5], 0, e), "m", "eigenfunctions");
    }
    let phi = fourier_eigenfunctions(&grid(5), 3);
    all_nan_matrix(&sim_kl(4, &phi, 3, &[1.0], Some(1)), (4, 5), "lambda");
    all_nan_matrix(&sim_kl(4, &phi, 5, &[1.0; 5], Some(1)), (4, 5), "phi");
    assert_eq!(sim_kl(0, &phi, 3, &[1.0; 3], Some(1)).shape(), (0, 5));
    names(try_sim_kl(4, &phi, 3, &[1.0], Some(1)), "lambda", "sim_kl");
    names(
        try_sim_kl(4, &phi, 3, &[1.0, -1.0, 1.0], None),
        "lambda",
        "",
    );
}

// ─── Streaming depth ────────────────────────────────────────────────────────

#[test]
fn streaming_depths_have_no_rank_for_nan() {
    let x = curves(6, 5);
    let query = x.row(2);
    let depths = |r: &FdMatrix| -> Vec<Box<dyn StreamingDepth>> {
        let s = SortedReferenceState::from_reference(r);
        vec![
            Box::new(StreamingMbd::new(s.clone())),
            Box::new(StreamingFraimanMuniz::new(s, true)),
            Box::new(StreamingBd::new(FullReferenceState::from_reference(r))),
        ]
    };
    for d in depths(&x) {
        assert_eq!(d.try_depth_one(&query).unwrap(), d.depth_one(&query));
        assert!(d.depth_one(&with(&query, 1, NAN)).is_nan());
        assert!(d.depth_one(&query[..4]).is_nan());
        assert!(d.depth_one(&with(&query, 1, INF)).is_finite());
        let batch = d.depth_batch(&with_nan(&x, 4));
        for (i, v) in batch.iter().enumerate() {
            assert_eq!(v.is_nan(), i == 4, "batch: {batch:?}");
        }
        all_nan(&d.depth_batch(&curves(3, 4)), 3, "batch, points");
        names(d.try_depth_one(&query[..4]), "curve", "one");
        names(d.try_depth_batch(&with_nan(&x, 4)), "data_obj", "batch");
    }
    for d in depths(&with_nan(&x, 0)) {
        assert!(d.depth_one(&query).is_nan());
        names(d.try_depth_one(&query), "reference", "reference");
    }
    names(
        SortedReferenceState::try_from_reference(&with_nan(&x, 0)),
        "data_ori",
        "",
    );
}

/// A NaN was never removed from the sorted columns, so that all later depths were wrong.
#[test]
fn a_nan_leaves_the_rolling_window_with_its_curve() {
    let mut with_gap = RollingReference::new(3, 1);
    let mut clean = RollingReference::new(3, 1);
    with_gap.push(&[NAN]);
    clean.push(&[9.0]);
    for v in [1.0, 2.0] {
        with_gap.push(&[v]);
        clean.push(&[v]);
    }
    assert!(with_gap.mbd_one(&[1.5]).is_nan());
    names(with_gap.try_mbd_one(&[1.5]), "reference", "window");
    let snapshot = StreamingMbd::new(with_gap.snapshot());
    assert!(snapshot.depth_one(&[1.5]).is_nan());
    with_gap.push(&[3.0]);
    clean.push(&[3.0]);
    assert_eq!(with_gap.snapshot(), clean.snapshot());
    assert_eq!(with_gap.mbd_one(&[1.5]), clean.mbd_one(&[1.5]));
    assert!(clean.mbd_one(&[1.0, 2.0]).is_nan());
    names(clean.try_push(&[NAN]), "curve", "push");
    assert_eq!(clean.len(), 3);
}

// ─── Tolerance ──────────────────────────────────────────────────────────────

#[test]
fn equivalence_tests_and_conformal_bands_reject_nan() {
    let x = curves(12, 6);
    let bad = with_nan(&x, 5);
    let b = EquivalenceBootstrap::Percentile;
    let sup = NonConformityScore::SupNorm;
    assert!(try_equivalence_test(&x, &x, 5.0, 0.05, 50, b, 1).is_ok());
    assert!(equivalence_test(&x, &bad, 5.0, 0.05, 50, b, 1).is_none());
    assert!(equivalence_test_one_sample(&bad, &[0.0; 6], 5.0, 0.05, 50, b, 1).is_none());
    assert!(conformal_prediction_band(&bad, 0.3, 0.9, sup, 1).is_none());
    assert!(conformal_prediction_band(&x, 0.3, NAN, sup, 1).is_none());
    names(
        try_equivalence_test(&x, &bad, 5.0, 0.05, 50, b, 1),
        "data2",
        "",
    );
    names(
        try_equivalence_test(&x, &x, 5.0, 0.6, 50, b, 1),
        "alpha",
        "",
    );
    names(
        try_equivalence_test_one_sample(&x, &[NAN; 6], 5.0, 0.05, 50, b, 1),
        "mu0",
        "one sample",
    );
    names(
        try_conformal_prediction_band(&bad, 0.3, 0.9, sup, 1),
        "data",
        "",
    );
    names(
        try_conformal_prediction_band(&x, 1.0, 0.9, sup, 1),
        "cal_fraction",
        "",
    );
}
