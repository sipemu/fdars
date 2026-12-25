//! New curves on another grid than the fit (GH #126): the same grid gives the same bits, another grid
//! that covers it nearly the predictions for the same curves on the grid of the fit, everything else an
//! error.

// `#[non_exhaustive]` configs can only be built with `default()` and field assignment here.
#![allow(clippy::field_reassign_with_default)]

use fdars_core::elastic_regression::*;
use fdars_core::explain::functional_pdp;
use fdars_core::fof_regression::*;
use fdars_core::fts::{ftsm, ftsm_update};
use fdars_core::peer::{lpeer, peer, PeerConfig};
use fdars_core::spm::*;
use fdars_core::tolerance::{elastic_pca_tolerance_region, ElasticPcaToleranceConfig};
use fdars_core::*;
use std::fmt::Debug;

const N: usize = 40;
const N_NEW: usize = 7;
const M: usize = 41;
const LENGTH: f64 = 10.0;

/// `m` points from 0 to [`LENGTH`]; denser at the start for `power > 1`.
fn grid(m: usize, power: f64) -> Vec<f64> {
    let last = (m - 1) as f64;
    (0..m)
        .map(|j| LENGTH * (j as f64 / last).powf(power))
        .collect()
}

fn sample(n: usize, t: &[f64], x: impl Fn(f64, f64) -> f64, first: f64) -> FdMatrix {
    let mut out = FdMatrix::zeros(n, t.len());
    for i in 0..n {
        for (j, &t) in t.iter().enumerate() {
            out[(i, j)] = x(i as f64 + first, t);
        }
    }
    out
}

/// Curves in the span of three functions with `|x''| < 1.1`.
fn wave(u: f64, t: f64) -> f64 {
    (1.7 * u).sin() * (0.8 * t).sin()
        + (2.9 * u).cos() * (0.5 * t).cos()
        + 0.1 * (0.7 * u).sin() * t
}
const WAVE_BEND: f64 = 0.8 * 0.8 + 0.5 * 0.5;

fn waves(n: usize, t: &[f64], first: f64) -> FdMatrix {
    sample(n, t, wave, first)
}

/// Straight lines, for which linear interpolation has no error.
fn lines(n: usize, t: &[f64], first: f64) -> FdMatrix {
    sample(n, t, |u, t| (1.7 * u).sin() + (2.9 * u).cos() * t, first)
}

/// One peak with random height and position.
fn peaks(n: usize, t: &[f64], first: f64) -> FdMatrix {
    let peak = |u: f64, t: f64| {
        let centre = 5.0 + 0.8 * (2.3 * u).sin();
        (2.0 + (1.7 * u).cos()) * (-0.3 * (t - centre).powi(2)).exp()
    };
    sample(n, t, peak, first)
}

fn covariates(n: usize, first: usize) -> FdMatrix {
    let z = (0..n).map(|i| ((i + first) as f64 * 0.83).sin()).collect();
    FdMatrix::from_column_major(z, n, 1).unwrap()
}

fn largest_difference(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    assert!(!a.is_empty());
    let d = a.iter().zip(b).map(|(a, b)| (a - b).abs());
    d.fold(0.0, |max, d| if d >= max || d.is_nan() { d } else { max })
}

#[track_caller]
fn assert_close(a: &[f64], b: &[f64], tol: f64, what: &str) {
    let d = largest_difference(a, b);
    assert!(d < tol, "{what}: {d:e} >= {tol:e}");
}

#[track_caller]
fn message<T: Debug>(result: Result<T, FdarError>) -> String {
    match result {
        Err(FdarError::InvalidParameter { parameter, message }) => format!("{parameter} {message}"),
        other => panic!("expected InvalidParameter, got {other:?}"),
    }
}

// ---------------------------------------------------------------------------
// Methods *_with_argvals
// ---------------------------------------------------------------------------

type OnFitGrid = Box<dyn Fn(&FdMatrix) -> Result<Vec<f64>, FdarError>>;
type OnAnyGrid = Box<dyn Fn(&FdMatrix, &[f64]) -> Result<Vec<f64>, FdarError>>;

/// An existing function and its version with the grid of the new curves.
struct Pair {
    name: &'static str,
    plain: OnFitGrid,
    with_argvals: OnAnyGrid,
}

fn pair(
    name: &'static str,
    plain: impl Fn(&FdMatrix) -> Result<Vec<f64>, FdarError> + 'static,
    with_argvals: impl Fn(&FdMatrix, &[f64]) -> Result<Vec<f64>, FdarError> + 'static,
) -> Pair {
    Pair {
        name,
        plain: Box::new(plain),
        with_argvals: Box::new(with_argvals),
    }
}

fn values(m: FdMatrix) -> Vec<f64> {
    m.as_slice().to_vec()
}

fn responses(n: usize) -> Vec<f64> {
    (0..n)
        .map(|i| (1.7 * i as f64).sin() + 0.4 * (2.1 * i as f64).cos())
        .collect()
}

/// Every `*_with_argvals` method for `ncomp` components, fitted to `x` on `t`.
fn pairs(x: &FdMatrix, t: &[f64], ncomp: usize) -> Vec<Pair> {
    let mut all = regression_pairs(x, t, ncomp);
    all.extend(other_pairs(x, t, ncomp));
    all
}

fn regression_pairs(x: &FdMatrix, t: &[f64], ncomp: usize) -> Vec<Pair> {
    let y = responses(N);
    let y01: Vec<f64> = y.iter().map(|&v| f64::from(v > 0.0)).collect();
    let z = covariates(N, 0);
    let z = Some(&z);
    let new_z = |x: &FdMatrix| covariates(x.nrows(), 90);

    let lm = fregre_lm_with_argvals(x, &y, t, z, ncomp).unwrap();
    let huber = fregre_huber_with_argvals(x, &y, t, z, ncomp, 1.345).unwrap();
    let logit = functional_logistic_with_argvals(x, &y01, t, z, ncomp, 25, 1e-6).unwrap();
    let family = GlmFamily::Gaussian;
    let glm = functional_glm_with_argvals(x, &y, t, family, z, ncomp, 25, 1e-6).unwrap();
    let pls = fregre_pls(x, &y, t, ncomp, z).unwrap();
    let multi = fregre_lm_multi(&[(x, t, ncomp)], &y, z).unwrap();
    macro_rules! predict {
        ($name:expr, $fit:ident, $plain:expr) => {{
            let fit = $fit.clone();
            pair(
                $name,
                move |x| $plain(&$fit, x, Some(&new_z(x))),
                move |x, t| fit.predict_with_argvals(x, t, Some(&new_z(x))),
            )
        }};
    }
    let multi_plain = multi.clone();
    vec![
        predict!("FregreLmResult", lm, try_predict_fregre_lm),
        predict!("FregreRobustResult", huber, try_predict_fregre_robust),
        predict!(
            "FunctionalLogisticResult",
            logit,
            try_predict_functional_logistic
        ),
        predict!("FunctionalGlmResult", glm, predict_functional_glm),
        predict!("PlsRegressionResult", pls, predict_fregre_pls),
        pair(
            "MultiFregreLmResult",
            move |x| multi_plain.predict(&[x], Some(&new_z(x))),
            move |x, t| multi.predict_with_argvals(&[x], &[t], Some(&new_z(x))),
        ),
    ]
}

fn other_pairs(x: &FdMatrix, t: &[f64], ncomp: usize) -> Vec<Pair> {
    let labels: Vec<usize> = (0..N).map(|i| i % 3).collect();
    let ids: Vec<usize> = (0..N).map(|i| i / 4).collect();
    let s = grid(12, 1.0);
    let response = waves(N, &s, 3.0);
    let mut config = FofReConfig::default();
    (config.ncomp_x, config.ncomp_y) = (ncomp, 2);

    let pc = fdata_to_pc(x, ncomp, t).unwrap();
    let smooth = ssvd(x, ncomp, t, 0.5).unwrap();
    let pls = fdata_to_pls(x, &responses(N), ncomp, t).unwrap();
    let lda = fclassif_lda_fit_with_argvals(x, &labels, t, None, ncomp).unwrap();
    let fof = fof_regression(x, &response, t, &s, ncomp, 2).unwrap();
    let fof_re = fof_re_regression(x, &response, &ids, t, &s, &config).unwrap();
    macro_rules! project {
        ($name:expr, $fit:ident, $plain:expr, $method:ident) => {{
            let fit = $fit.clone();
            pair(
                $name,
                move |x| $plain(&$fit, x).map(values),
                move |x, t| fit.$method(x, t).map(values),
            )
        }};
    }
    vec![
        project!("FpcaResult", pc, FpcaResult::project, project_with_argvals),
        project!("ssvd", smooth, FpcaResult::project, project_with_argvals),
        project!("PlsResult", pls, PlsResult::project, project_with_argvals),
        project!(
            "ClassifFit",
            lda,
            FpcPredictor::try_project,
            project_with_argvals
        ),
        project!("FofResult", fof, predict_fof, predict_with_argvals),
        project!("FofReResult", fof_re, predict_fof_re, predict_with_argvals),
    ]
}

#[test]
fn grid_of_the_fit_gives_the_same_bits() {
    for power in [1.0, 1.7] {
        let t = grid(M, power);
        let mut rounded = t.clone();
        for (j, v) in rounded.iter_mut().enumerate() {
            *v += 5e-10 * LENGTH * (j as f64).sin();
        }
        let new = waves(N_NEW, &t, 100.5);
        for p in pairs(&waves(N, &t, 0.0), &t, 3) {
            let expected = (p.plain)(&new).unwrap();
            assert!(expected.iter().all(|v| v.is_finite()), "{}", p.name);
            for same in [&t, &rounded] {
                let got = (p.with_argvals)(&new, same).unwrap();
                assert_eq!(got, expected, "{} on t^{power}", p.name);
            }
        }
    }
}

#[test]
fn fits_without_argvals_take_curves_on_the_unit_grid() {
    let unit: Vec<f64> = (0..M).map(|j| j as f64 / (M - 1) as f64).collect();
    let (x, new) = (waves(N, &unit, 0.0), waves(N_NEW, &unit, 100.5));
    let fit = fregre_lm(&x, &responses(N), None, 2).unwrap();
    assert_eq!(fit.fit_argvals(), Some(&unit[..]));
    let expected = fit.try_predict(&new, None).unwrap();
    assert_eq!(
        fit.predict_with_argvals(&new, &unit, None).unwrap(),
        expected
    );

    // Another grid on [0, 1].
    let fine: Vec<f64> = (0..200).map(|j| (j as f64 / 199.0).powf(1.2)).collect();
    let p = fit.predict_with_argvals(&waves(N_NEW, &fine, 100.5), &fine, None);
    assert_close(&p.unwrap(), &expected, 1e-4, "finer grid");
}

/// Linear interpolation is exact for lines, so the predictions are those on the grid of the fit.
#[test]
fn lines_on_any_covering_grid_have_exact_predictions() {
    for power in [1.0, 1.7] {
        let t = grid(M, power);
        let mut wider = grid(23, 1.3);
        (wider[0], wider[22]) = (-3.0, 14.0);
        let others = [grid(M, 2.2), grid(2, 1.0), grid(300, 0.8), wider];
        for p in pairs(&lines(N, &t, 0.0), &t, 2) {
            let expected = (p.plain)(&lines(N_NEW, &t, 100.5)).unwrap();
            for other in &others {
                let got = (p.with_argvals)(&lines(N_NEW, other, 100.5), other).unwrap();
                assert_close(&got, &expected, 1e-9, p.name);
            }
        }
    }
}

/// A new grid that contains the points of the fit needs no interpolation.
#[test]
fn finer_grid_with_the_points_of_the_fit_gives_the_same_bits() {
    let t = grid(M, 1.7);
    let mut finer = t.clone();
    finer.extend(t.windows(2).map(|w| w[0] + 0.4 * (w[1] - w[0])));
    finer.sort_by(f64::total_cmp);
    for p in pairs(&waves(N, &t, 0.0), &t, 3) {
        let expected = (p.plain)(&waves(N_NEW, &t, 100.5)).unwrap();
        let got = (p.with_argvals)(&waves(N_NEW, &finer, 100.5), &finer).unwrap();
        assert_eq!(got, expected, "{}", p.name);
    }
}

/// Response `∫ β x` with a known β, on a fine grid.
fn true_response(first: f64, n: usize) -> Vec<f64> {
    let m = 20001;
    let h = LENGTH / (m - 1) as f64;
    let f = |i: usize, t: f64| (0.4 * t).cos() * wave(i as f64 + first, t);
    (0..n)
        .map(|i| {
            let inner: f64 = (1..m - 1).map(|j| f(i, j as f64 * h)).sum();
            h * (inner + 0.5 * (f(i, 0.0) + f(i, LENGTH)))
        })
        .collect()
}

/// The error against the true responses stays below the bound of the documentation. The function
/// without the grid of the new curves is off by the size of the responses.
#[test]
fn predictions_on_another_grid_are_the_true_responses() {
    let t = grid(201, 1.0);
    let y = true_response(0.0, N);
    let truth = true_response(100.5, N_NEW);
    let fit = fregre_lm_with_argvals(&waves(N, &t, 0.0), &y, &t, None, 3).unwrap();
    let on_grid = fit.try_predict(&waves(N_NEW, &t, 100.5), None).unwrap();
    assert_close(&on_grid, &truth, 1e-6, "grid of the fit");

    // Same number of points, but uneven.
    let other = grid(201, 1.5);
    let new = waves(N_NEW, &other, 100.5);
    let unaware = fit.try_predict(&new, None).unwrap();
    assert!(largest_difference(&unaware, &truth) > 1.0);

    let beta_size: f64 = fit.beta_t.iter().map(|b| b.abs() * LENGTH / 200.0).sum();
    for m in [21, 51, 201, 801] {
        let other = grid(m, 1.5);
        let h = other[m - 1] - other[m - 2];
        let new = waves(N_NEW, &other, 100.5);
        let p = fit.predict_with_argvals(&new, &other, None).unwrap();
        let bound = h * h / 8.0 * WAVE_BEND * beta_size;
        assert_close(&p, &truth, bound + 1e-6, "uneven grid");
    }
}

#[test]
fn time_stamps_far_from_zero() {
    let t: Vec<f64> = (0..M).map(|j| 1.7e9 + 0.1 * j as f64).collect();
    let back: Vec<f64> = t.iter().map(|v| v - 1.7e9).collect();
    let shifted: Vec<f64> = t.iter().map(|v| v + 2.0e-7).collect();
    assert_ne!(t, shifted);
    let fit = fdata_to_pc(&waves(N, &back, 0.0), 2, &t).unwrap();
    let new = waves(N_NEW, &back, 100.5);
    let scores = fit.project_with_argvals(&new, &shifted).unwrap();
    assert_eq!(scores, fit.project(&new).unwrap());
    // One second later is another range.
    let later: Vec<f64> = t.iter().map(|v| v + 1.0).collect();
    assert!(message(fit.project_with_argvals(&new, &later)).contains("must cover"));
}

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

fn with_value(t: &[f64], j: usize, v: f64) -> Vec<f64> {
    let mut t = t.to_vec();
    t[j] = v;
    t
}

type Run<'a, T> = &'a dyn Fn(&FdMatrix, &[f64]) -> Result<T, FdarError>;

/// `run` gets new curves and their grid.
fn check_errors<T: Debug>(name: &str, t: &[f64], run: Run<T>) {
    let other = grid(M, 1.3);
    let new = waves(N_NEW, &other, 100.5);
    assert!(run(&new, &other).is_ok(), "{name}");

    for wrong in [&other[..M - 1], &grid(M + 1, 1.0)[..], &[]] {
        let r = run(&new, wrong);
        let is_dimension = matches!(r, Err(FdarError::InvalidDimension { .. }));
        assert!(is_dimension, "{name}, {} points: {r:?}", wrong.len());
    }

    let decreasing: Vec<f64> = other.iter().rev().copied().collect();
    let bad = [
        ("NaN", with_value(&other, 3, f64::NAN), "new_argvals"),
        (
            "infinite",
            with_value(&other, M - 1, f64::INFINITY),
            "new_argvals",
        ),
        ("decreasing", decreasing, "strictly increasing"),
        (
            "repeated",
            with_value(&other, 4, other[3]),
            "strictly increasing",
        ),
        ("late start", with_value(&other, 0, 1e-4), "must cover"),
        (
            "early end",
            with_value(&other, M - 1, LENGTH - 1e-4),
            "must cover",
        ),
        (
            "other unit",
            other.iter().map(|t| t / 60.0).collect(),
            "must cover",
        ),
    ];
    for (what, argvals, expected) in &bad {
        let text = message(run(&new, argvals));
        assert!(text.contains(expected), "{name}, {what}: {text}");
    }

    for (argvals, value) in [
        (t, f64::NAN),
        (&other[..], f64::NAN),
        (&other[..], f64::INFINITY),
    ] {
        let mut new = waves(N_NEW, argvals, 100.5);
        new[(2, 5)] = value;
        let text = message(run(&new, argvals));
        assert!(text.contains("curve 2 at point 5"), "{name}: {text}");
    }
}

#[test]
fn invalid_new_curves_and_grids_are_errors() {
    let t = grid(M, 1.0);
    for p in pairs(&waves(N, &t, 0.0), &t, 2) {
        check_errors(p.name, &t, &p.with_argvals);
    }
    let on_grid = |x: &FdMatrix, s: &[f64]| curves_on_fit_grid(x, s, &t);
    check_errors("curves_on_fit_grid", &t, &on_grid);
    let x = waves(2, &t, 0.0);
    assert!(curves_on_fit_grid(&x, &t, &[]).is_err());
    for fit in [[0.0, f64::NAN, 1.0], [1.0, 0.5, 0.0]] {
        assert!(message(curves_on_fit_grid(&x, &t, &fit)).contains("fit_argvals"));
    }
    // One point covers no interval.
    let one = FdMatrix::zeros(2, 1);
    assert!(message(curves_on_fit_grid(&one, &[1.0], &t)).contains("must cover"));
    assert_eq!(curves_on_fit_grid(&one, &[1.0], &[1.0]).unwrap(), one);
}

#[test]
fn no_curves_give_an_empty_result() {
    let t = grid(M, 1.0);
    let other = grid(30, 1.3);
    let none = FdMatrix::zeros(0, 30);
    let x = curves_on_fit_grid(&none, &other, &t).unwrap();
    assert_eq!(x.shape(), (0, M));
    for p in pairs(&waves(N, &t, 0.0), &t, 2) {
        assert!((p.with_argvals)(&none, &other).unwrap().is_empty());
    }
}

/// The fit was made without `argvals`, so it holds the unit grid instead of the true one.
#[test]
fn true_grid_for_a_fit_on_the_unit_grid_is_an_error() {
    let t = grid(M, 1.0);
    let (x, new) = (waves(N, &t, 0.0), waves(N_NEW, &t, 100.5));
    let fit = fregre_lm(&x, &responses(N), None, 2).unwrap();
    // Covers [0, 1], does not cover it, and covers it with other points at the end.
    let minutes: Vec<f64> = t.iter().map(|t| 2.0 + t).collect();
    let symmetric: Vec<f64> = t.iter().map(|t| t - 5.0).collect();
    for argvals in [&t, &minutes, &symmetric] {
        let text = message(fit.predict_with_argvals(&new, argvals, None));
        assert!(text.contains("uniform grid on [0, 1]"), "{text}");
        assert!(text.contains("_with_argvals"), "{text}");
    }
    // The other way round: a true grid in the fit and the unit grid for the new curves.
    let fit = fregre_lm_with_argvals(&x, &responses(N), &t, None, 2).unwrap();
    let unit: Vec<f64> = t.iter().map(|t| t / LENGTH).collect();
    let text = message(fit.predict_with_argvals(&new, &unit, None));
    assert!(text.contains("from 0 to 10, got 0 to 1"), "{text}");
    assert!(!text.contains("uniform grid"), "{text}");
}

#[test]
fn one_grid_per_functional_predictor() {
    let (t1, t2) = (grid(M, 1.0), grid(12, 1.4));
    let (x1, x2) = (lines(N, &t1, 0.0), lines(N, &t2, 31.0));
    let fit = fregre_lm_multi(&[(&x1, &t1, 2), (&x2, &t2, 2)], &responses(N), None).unwrap();
    let on_grid = [lines(N_NEW, &t1, 100.0), lines(N_NEW, &t2, 131.0)];
    let expected = fit.predict(&[&on_grid[0], &on_grid[1]], None).unwrap();
    // As many points as the other predictor has.
    let (s1, s2) = (grid(12, 1.2), grid(M, 0.9));
    let new = [lines(N_NEW, &s1, 100.0), lines(N_NEW, &s2, 131.0)];
    let new = [&new[0], &new[1]];
    let got = fit.predict_with_argvals(&new, &[&s1, &s2], None).unwrap();
    assert_close(&got, &expected, 1e-9, "two predictors");
    assert!(fit.predict_with_argvals(&new, &[&s1], None).is_err());
    assert!(fit.predict_with_argvals(&new[..1], &[&s1], None).is_err());
}

// ---------------------------------------------------------------------------
// Functions that take the argvals of the fit: FitGrid
// ---------------------------------------------------------------------------

/// `run` for new curves on a fine uneven grid, moved to the grid of the fit, against the same curves
/// observed on the grid of the fit.
#[track_caller]
fn check_fit<F: FitGrid>(
    fit: &F,
    t: &[f64],
    make: fn(usize, &[f64], f64) -> FdMatrix,
    tol: f64,
    run: impl Fn(&FdMatrix, &[f64]) -> Vec<f64>,
) {
    let name = std::any::type_name::<F>();
    assert_eq!(fit.fit_argvals(), Some(t), "{name}");
    let on_grid = make(N_NEW, t, 100.5);
    assert_eq!(fit.curves_on_fit_grid(&on_grid, t).unwrap(), on_grid);
    let other = grid(400, 1.3);
    let moved = fit.curves_on_fit_grid(&make(N_NEW, &other, 100.5), &other);
    let got = run(&moved.unwrap(), t);
    assert_close(&got, &run(&on_grid, t), tol, name);
    let short = t.iter().map(|t| 0.9 * t).collect::<Vec<_>>();
    assert!(message(fit.curves_on_fit_grid(&on_grid, &short)).contains("must cover"));
}

fn as_f64(labels: Vec<usize>) -> Vec<f64> {
    labels.iter().map(|&c| c as f64).collect()
}

#[test]
fn clustering_peer_and_time_series() {
    let t = grid(M, 1.2);
    let x = waves(N, &t, 0.0);
    let y = responses(N);
    let ids: Vec<usize> = (0..N).map(|i| i / 4).collect();

    let fit = kmeans_fd(&x, &t, 3, 50, 1e-6, 1).unwrap();
    check_fit(&fit, &t, waves, 1e-9, |x, t| {
        as_f64(fit.predict(x, t).unwrap())
    });
    let fit = fuzzy_cmeans_fd(&x, &t, 3, 2.0, 50, 1e-6, 1).unwrap();
    check_fit(&fit, &t, waves, 1e-3, |x, t| {
        values(fit.predict(x, t).unwrap())
    });
    let fit = peer(&x, &y, &t, &PeerConfig::default()).unwrap();
    check_fit(&fit, &t, waves, 1e-2, |x, t| fit.predict(x, t).unwrap());
    let fit = lpeer(&x, &y, &t, &ids, &PeerConfig::default()).unwrap();
    check_fit(&fit, &t, waves, 1e-2, |x, t| fit.predict(x, t).unwrap());
    let fit = ftsm(&x, 3, &t).unwrap();
    check_fit(&fit, &t, waves, 1e-2, |x, t| {
        values(ftsm_update(&fit, x, t).unwrap().scores)
    });
    let updated = ftsm_update(&fit, &x, &t).unwrap();
    assert_eq!(updated.fit_argvals(), Some(&t[..]));
}

#[test]
fn control_charts() {
    let t = grid(M, 1.2);
    let x = waves(N, &t, 0.0);
    let mut config = SpmConfig::default();
    config.ncomp = 2;
    let t2 = |r: SpmMonitorResult| r.t2;

    let chart = spm_phase1(&x, &t, &config).unwrap();
    check_fit(&chart, &t, waves, 1e-2, |x, t| {
        t2(spm_monitor(&chart, x, t).unwrap())
    });
    let local = LocalResidualConfig::default();
    let chart = spm_local_phase1(&x, &t, &config, &local).unwrap();
    check_fit(&chart, &t, waves, 1e-2, |x, t| {
        t2(spm_local_monitor(&chart, x, t).unwrap().spm)
    });

    // Response curves with an effect of the predictor.
    fn response(n: usize, t: &[f64], first: f64) -> FdMatrix {
        sample(
            n,
            t,
            |u, t| 0.3 * wave(u, t) + (0.83 * u).sin() * (1.0 + 0.2 * t),
            first,
        )
    }
    fn predictor(n: usize, first: f64) -> FdMatrix {
        sample(n, &[0.0], |u, _| (0.83 * u).sin(), first)
    }
    let (y, z, z_new) = (
        response(N, &t, 0.0),
        predictor(N, 0.0),
        predictor(N_NEW, 100.5),
    );
    let mut config = FrccConfig::default();
    config.ncomp = 2;
    let chart = frcc_phase1(&y, &z, &t, &config).unwrap();
    check_fit(&chart, &t, response, 1e-2, |x, t| {
        frcc_monitor(&chart, x, &z_new, t).unwrap().t2
    });
    let mut config = ProfileMonitorConfig::default();
    (config.window_size, config.ncomp) = (5, 2);
    let chart = profile_phase1(&y, &z, &t, &config).unwrap();
    check_fit(&chart, &t, response, 1e-2, |x, t| {
        profile_monitor(&chart, x, &z_new, t, &config).unwrap().t2
    });
}

#[test]
fn chart_of_several_variables() {
    let (t1, t2) = (grid(M, 1.0), grid(15, 1.3));
    let mut config = SpmConfig::default();
    config.ncomp = 2;
    let (x1, x2) = (lines(N, &t1, 0.0), lines(N, &t2, 9.0));
    let chart = mf_spm_phase1(&[&x1, &x2], &[&t1, &t2], &config).unwrap();
    let monitor = |a: &FdMatrix, b: &FdMatrix| {
        let r = mf_spm_monitor(&chart, &[a, b], &[&t1, &t2]).unwrap();
        r.t2
    };
    let expected = monitor(&lines(N_NEW, &t1, 100.0), &lines(N_NEW, &t2, 109.0));
    let (s1, s2) = (grid(15, 0.9), grid(M, 1.6));
    let (n1, n2) = (lines(N_NEW, &s1, 100.0), lines(N_NEW, &s2, 109.0));
    let x = chart.curves_on_fit_grids(&[&n1, &n2], &[&s1, &s2]).unwrap();
    assert_close(&monitor(&x[0], &x[1]), &expected, 1e-8, "T²");
    for (new, grids) in [
        (vec![&n1], vec![&s1[..], &s2]),
        (vec![&n1, &n2], vec![&s1[..]]),
        (vec![&n1, &n2], vec![&s2[..], &s1]),
        (vec![&n1, &n2, &n2], vec![&s1[..], &s2, &s2]),
    ] {
        assert!(chart.curves_on_fit_grids(&new, &grids).is_err());
    }
}

#[test]
fn elastic_models() {
    let n = 16;
    let t = grid(M, 1.0);
    let x = peaks(n, &t, 0.0);
    let y: Vec<f64> = (0..n).map(|i| 2.0 + (1.7 * i as f64).cos()).collect();
    let signs: Vec<i8> = y.iter().map(|&v| if v > 2.0 { 1 } else { -1 }).collect();
    let classes: Vec<usize> = y.iter().map(|&v| usize::from(v > 2.0)).collect();

    let fit = elastic_regression::elastic_regression(&x, &y, &t, 8, 0.01, 3, 1e-3).unwrap();
    check_fit(&fit, &t, peaks, 0.1, |x, t| fit.try_predict(x, t).unwrap());
    let fit = elastic_logistic(&x, &signs, &t, 8, 0.01, 3, 1e-3).unwrap();
    check_fit(&fit, &t, peaks, 0.1, |x, t| fit.try_predict(x, t).unwrap());
    let fit = elastic_multinomial(&x, &classes, &t, 8, 0.01, 3, 1e-3).unwrap();
    check_fit(&fit, &t, peaks, 0.1, |x, t| {
        as_f64(fit.try_predict(x, t).unwrap())
    });
    let fit = elastic_pcr(&x, &y, &t, 2, PcaMethod::Vertical, 0.0, 3, 1e-3).unwrap();
    check_fit(&fit, &t, peaks, 0.1, |x, t| fit.try_predict(x, t).unwrap());
    let mut config = ScalarOnShapeConfig::default();
    (config.nbasis, config.max_iter_outer, config.max_iter_inner) = (5, 1, 2);
    let fit = scalar_on_shape(&x, &y, &t, &config).unwrap();
    check_fit(&fit, &t, peaks, 0.1, |x, t| fit.predict(x, t).unwrap());

    let mut config = ElasticSpmConfig::default();
    (config.max_karcher_iterations, config.spm.ncomp) = (3, 2);
    let chart = elastic_spm_phase1(&x, &t, &config).unwrap();
    check_fit(&chart, &t, peaks, 0.1, |x, t| {
        values(elastic_spm_monitor(&chart, x, t).unwrap().aligned_data)
    });
    let region = elastic_pca_tolerance_region(&x, &t, &ElasticPcaToleranceConfig::default());
    let region = region.unwrap();
    check_fit(&region, &t, peaks, 0.1, |x, _| {
        let inside = region.contains_curves(x).unwrap();
        inside.iter().map(|&b| f64::from(b)).collect()
    });

    let model = jfpca_fit(&x, &t, 2, None, 0.0, 3).unwrap();
    check_fit(&model, &t, peaks, 0.1, |x, _| {
        values(model.transform(x).unwrap().aligned)
    });
    let run = |x: &FdMatrix, t: &[f64]| model.transform_with_argvals(x, t);
    check_errors("transform_with_argvals", &t, &run);
    let new = peaks(N_NEW, &t, 100.5);
    assert_eq!(run(&new, &t).unwrap(), model.transform(&new).unwrap());
    let other = grid(400, 1.3);
    let a = run(&peaks(N_NEW, &other, 100.5), &other).unwrap().aligned;
    let b = model.transform(&new).unwrap().aligned;
    assert_close(a.as_slice(), b.as_slice(), 0.1, "transform_with_argvals");
}

#[test]
fn explanations_of_curves_on_another_grid() {
    let t = grid(M, 1.2);
    let fit = fregre_lm_with_argvals(&waves(N, &t, 0.0), &responses(N), &t, None, 3).unwrap();
    check_fit(&fit, &t, waves, 1e-2, |x, _| {
        values(functional_pdp(&fit, x, None, 0, 5).unwrap().ice_curves)
    });
}

/// Results that an older version saved have no grid.
#[cfg(feature = "serde")]
mod saved_by_an_older_version {
    use super::*;
    use serde::{de::DeserializeOwned, Serialize};

    fn remove_grids(v: &mut serde_json::Value) {
        match v {
            serde_json::Value::Object(map) => {
                map.remove("argvals");
                map.remove("argvals_list");
                map.values_mut().for_each(remove_grids);
            }
            serde_json::Value::Array(list) => list.iter_mut().for_each(remove_grids),
            _ => {}
        }
    }

    fn old<T: Serialize + DeserializeOwned>(fit: &T) -> T {
        let mut json = serde_json::to_value(fit).unwrap();
        remove_grids(&mut json);
        serde_json::from_value(json).unwrap()
    }

    #[track_caller]
    fn check<T: Serialize + DeserializeOwned + FitGrid>(fit: &T, run: impl Fn(&T) -> Vec<f64>) {
        let t = grid(M, 1.0);
        let restored = old(fit);
        assert_close(&run(&restored), &run(fit), 1e-9, "old save");
        assert_eq!(restored.fit_argvals(), None);
        let new = waves(N_NEW, &t, 100.5);
        assert!(message(restored.curves_on_fit_grid(&new, &t)).contains("does not know its grid"));

        let json = serde_json::to_string(fit).unwrap();
        let restored: T = serde_json::from_str(&json).unwrap();
        let grid = restored.fit_argvals().unwrap();
        assert_close(grid, fit.fit_argvals().unwrap(), 1e-12, "new save");
        assert_eq!(restored.curves_on_fit_grid(&new, &t).unwrap(), new);
    }

    #[test]
    fn work_as_before_and_ask_for_the_grid() {
        let t = grid(M, 1.0);
        let (x, new) = (waves(N, &t, 0.0), waves(N_NEW, &t, 100.5));
        let y = responses(N);
        let ids: Vec<usize> = (0..N).map(|i| i / 4).collect();
        let labels: Vec<usize> = (0..N).map(|i| i % 3).collect();
        let signs: Vec<i8> = y.iter().map(|&v| if v > 0.0 { 1 } else { -1 }).collect();
        let family = GlmFamily::Gaussian;
        let mut config = SpmConfig::default();
        config.ncomp = 2;

        let fit = fdata_to_pc(&x, 3, &t).unwrap();
        check(&fit, |f| values(f.project(&new).unwrap()));
        assert!(old(&fit).project_with_argvals(&new, &t).is_err());
        let fit = fdata_to_pls(&x, &y, 3, &t).unwrap();
        check(&fit, |f| values(f.project(&new).unwrap()));
        let fit = functional_glm_with_argvals(&x, &y, &t, family, None, 2, 25, 1e-6).unwrap();
        check(&fit, |f| f.predict(&new, None).unwrap());
        let fit = fclassif_lda_fit_with_argvals(&x, &labels, &t, None, 2).unwrap();
        check(&fit, |f| values(f.try_project(&new).unwrap()));
        assert!(old(&fit).project_with_argvals(&new, &t).is_err());
        let fit = peer(&x, &y, &t, &PeerConfig::default()).unwrap();
        check(&fit, |f| f.predict(&new, &t).unwrap());
        let fit = lpeer(&x, &y, &t, &ids, &PeerConfig::default()).unwrap();
        check(&fit, |f| f.predict(&new, &t).unwrap());
        let fit = ftsm(&x, 2, &t).unwrap();
        check(&fit, |f| values(ftsm_update(f, &new, &t).unwrap().scores));
        let fit = elastic_logistic(&x, &signs, &t, 6, 0.01, 3, 1e-3).unwrap();
        check(&fit, |f| f.try_predict(&new, &t).unwrap());
        let fit = spm_phase1(&x, &t, &config).unwrap();
        check(&fit, |f| spm_monitor(f, &new, &t).unwrap().t2);

        let chart = mf_spm_phase1(&[&x], &[&t], &config).unwrap();
        let a = mf_spm_monitor(&chart, &[&new], &[&t]).unwrap().t2;
        let chart = old(&chart);
        let b = mf_spm_monitor(&chart, &[&new], &[&t]).unwrap().t2;
        assert_close(&a, &b, 1e-9, "several variables");
        let text = message(chart.curves_on_fit_grids(&[&new], &[&t]));
        assert!(text.contains("does not know its grid"), "{text}");
    }
}
