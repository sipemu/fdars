//! Bad input must not look like an answer (GH #127): functional median and trimmed mean, elastic
//! regression and its conformal intervals, Lp distances, gradients, simulated noise, rolling
//! windows, scalar-on-function models and the PCA semimetric.

use fdars_core::conformal::*;
use fdars_core::depth::{
    functional_spatial, kernel_functional_spatial, try_functional_spatial,
    try_kernel_functional_spatial,
};
use fdars_core::dim::Dim;
use fdars_core::elastic_regression::*;
use fdars_core::fdata::*;
use fdars_core::helpers::*;
use fdars_core::matrix::FdMatrix;
use fdars_core::metric::*;
use fdars_core::pda::{principal_differential_analysis, Lfd};
use fdars_core::scalar_on_function::*;
use fdars_core::simulation::*;
use fdars_core::smooth_basis::BasisType;
use fdars_core::streaming_depth::*;
use fdars_core::FdarError;
use std::fmt::Debug;

const NAN: f64 = f64::NAN;
const INF: f64 = f64::INFINITY;
const N: usize = 24;
const M: usize = 21;

fn grid(m: usize) -> Vec<f64> {
    (0..m).map(|j| j as f64 / (m - 1) as f64).collect()
}

fn curves(n: usize, m: usize) -> FdMatrix {
    let mut x = FdMatrix::zeros(n, m);
    for (j, t) in grid(m).into_iter().enumerate() {
        for i in 0..n {
            let u = i as f64;
            x[(i, j)] = (1.7 * u).sin() * (6.0 * t).sin()
                + (2.9 * u).cos() * t
                + (0.7 * u).sin() * (11.0 * t).cos()
                + 0.1 * u;
        }
    }
    x
}

fn with(v: &[f64], j: usize, value: f64) -> Vec<f64> {
    let mut out = v.to_vec();
    out[j] = value;
    out
}

/// `x` with `value` at (`i`, 4).
fn with_value(x: &FdMatrix, i: usize, value: f64) -> FdMatrix {
    let mut out = x.clone();
    out[(i, 4)] = value;
    out
}

fn reversed(v: &[f64]) -> Vec<f64> {
    v.iter().rev().copied().collect()
}

fn all_nan(v: &[f64], len: usize, what: &str) {
    assert_eq!(v.len(), len, "{what}: length");
    assert!(v.iter().all(|x| x.is_nan()), "{what}: {v:?}");
}

fn all_nan_matrix(d: &FdMatrix, shape: (usize, usize), what: &str) {
    assert_eq!(d.shape(), shape, "{what}: shape");
    all_nan(d.as_slice(), shape.0 * shape.1, what);
}

/// The error names the parameter.
fn names<T: Debug>(r: Result<T, FdarError>, name: &str, what: &str) {
    match &r {
        Err(
            FdarError::InvalidDimension { parameter, .. }
            | FdarError::InvalidParameter { parameter, .. },
        ) if parameter.contains(name) => {}
        _ => panic!("{what}: expected an error about {name}, got {r:?}"),
    }
}

// ─── fdata ──────────────────────────────────────────────────────────────────

/// A NaN depth compared as equal to every other: the median was the last curve and curves were
/// trimmed at random.
#[test]
fn depth_median_and_trimmed_mean_reject_nan() {
    let x = curves(N, M);
    assert_eq!(depth_based_median(&x).unwrap(), 9);
    for i in [0, 5, N - 1] {
        let bad = with_value(&x, i, NAN);
        names(depth_based_median(&bad), "data", "median");
        for alpha in [0.0, 0.1, 0.5] {
            names(trim_mean(&bad, alpha), "data", "trim_mean");
        }
    }
    for empty in [FdMatrix::zeros(0, 0), FdMatrix::zeros(3, 0)] {
        names(depth_based_median(&empty), "data", "median, empty");
        names(trim_mean(&empty, 0.1), "data", "trim_mean, empty");
    }
    names(trim_mean(&x, NAN), "alpha", "trim_mean");
}

/// Only the ranks of the values count, and an infinite value has one.
#[test]
fn trimmed_mean_still_drops_a_curve_with_an_infinite_value() {
    // The last curve is the highest and lies furthest out.
    let mut x = FdMatrix::zeros(5, 3);
    for j in 0..3 {
        for i in 0..5 {
            x[(i, j)] = i as f64;
        }
        x[(4, j)] = INF;
    }
    assert_eq!(depth_based_median(&x).unwrap(), 2);
    let mean = trim_mean(&x, 0.4).unwrap();
    assert!(mean.iter().all(|v| v.is_finite()), "{mean:?}");
}

// ─── Elastic regression ─────────────────────────────────────────────────────

/// Invalid grids for curves with `M` points.
fn bad_grids() -> Vec<(&'static str, Vec<f64>)> {
    let t = grid(M);
    vec![
        ("empty", vec![]),
        ("short", t[..M - 1].to_vec()),
        ("long", grid(M + 1)),
        ("NaN", with(&t, 4, NAN)),
        ("infinite", with(&t, M - 1, INF)),
        ("decreasing", reversed(&t)),
        ("repeated", with(&t, 7, t[6])),
        ("constant", vec![1.0; M]),
    ]
}

fn response() -> Vec<f64> {
    (0..N)
        .map(|i| 1.0 + (1.7 * i as f64).sin() + 0.3 * (0.9 * i as f64).cos())
        .collect()
}

fn signs(y: &[f64]) -> Vec<i8> {
    y.iter().map(|&v| if v > 1.0 { 1 } else { -1 }).collect()
}

const PCA: [PcaMethod; 3] = [PcaMethod::Vertical, PcaMethod::Horizontal, PcaMethod::Joint];

#[test]
fn elastic_pcr_checks_the_grid() {
    let (x, y, new) = (curves(N, M), response(), curves(3, M));
    for (what, t) in bad_grids() {
        for method in PCA {
            let fit = elastic_pcr(&x, &y, &t, 2, method, 0.0, 2, 1e-2);
            names(fit, "argvals", what);
            let bands = conformal_elastic_pcr(&x, &y, &new, &t, 2, method, 0.0, 0.4, 0.2, 1);
            names(bands, "argvals", what);
        }
        let mut config = ElasticPcrConfig::default();
        config.ncomp = 2;
        names(
            elastic_pcr_with_config(&x, &y, &t, &config),
            "argvals",
            what,
        );
    }
}

/// A decreasing or repeated grid ended in "try increasing lambda".
#[test]
fn elastic_regressions_name_the_bad_grid() {
    let (x, y) = (curves(N, M), response());
    let classes: Vec<usize> = (0..N).map(|i| i % 2).collect();
    let (new, sign) = (curves(3, M), signs(&y));
    let lac = ClassificationScore::Lac;
    let shape = ScalarOnShapeConfig::default();
    for (what, t) in bad_grids() {
        names(
            elastic_regression(&x, &y, &t, 5, 0.1, 2, 1e-2),
            "argvals",
            what,
        );
        names(
            elastic_logistic(&x, &sign, &t, 5, 0.1, 2, 1e-2),
            "argvals",
            what,
        );
        names(
            elastic_multinomial(&x, &classes, &t, 5, 0.1, 2, 1e-2),
            "argvals",
            what,
        );
        names(scalar_on_shape(&x, &y, &t, &shape), "argvals", what);
        let r = conformal_elastic_regression(&x, &y, &new, &t, 5, 0.1, 0.4, 0.2, 1);
        names(r, "argvals", what);
        let r = conformal_elastic_logistic(&x, &sign, &new, &t, 0.1, lac, 0.4, 0.2, 1);
        names(r, "argvals", what);
    }
}

/// The alignment skips NaN, so a test curve with NaN had an ordinary prediction interval, and a
/// calibration curve with NaN changed the width of all intervals.
#[test]
fn elastic_conformal_methods_reject_nan_in_every_curve() {
    let (x, y, t, new) = (curves(N, M), response(), grid(M), curves(3, M));
    let sign = signs(&y);
    let lac = ClassificationScore::Lac;
    let all = |x: &FdMatrix, y: &[f64], new: &FdMatrix, name: &str, what: &str| {
        for method in PCA {
            let r = conformal_elastic_pcr(x, y, new, &t, 2, method, 0.0, 0.4, 0.2, 1);
            names(r, name, what);
        }
        let r = conformal_elastic_regression(x, y, new, &t, 5, 0.1, 0.4, 0.2, 1);
        names(r, name, what);
    };
    for bad in [NAN, INF] {
        // Whichever curves the split puts into the calibration set.
        for i in 0..N {
            let x_bad = with_value(&x, i, bad);
            all(&x_bad, &y, &new, "data", "training curve");
            let r = conformal_elastic_logistic(&x_bad, &sign, &new, &t, 0.1, lac, 0.4, 0.2, 1);
            names(r, "data", "training curve, logistic");
            all(&x, &with(&y, i, bad), &new, "y", "response");
        }
        let new_bad = with_value(&new, 1, bad);
        all(&x, &y, &new_bad, "test_data", "test curve");
        let r = conformal_elastic_logistic(&x, &sign, &new_bad, &t, 0.1, lac, 0.4, 0.2, 1);
        names(r, "test_data", "test curve, logistic");
    }
}

/// The `try_*` versions returned `Ok` with NaN, and class 0 for every curve.
#[test]
fn elastic_predictions_check_the_grid() {
    let (x, y, t) = (curves(N, M), response(), grid(M));
    let classes: Vec<usize> = (0..N).map(|i| i % 2).collect();
    let new = curves(3, M);
    let regression = elastic_regression(&x, &y, &t, 5, 0.1, 2, 1e-2).unwrap();
    let logistic = elastic_logistic(&x, &signs(&y), &t, 5, 0.1, 2, 1e-2).unwrap();
    let multi = elastic_multinomial(&x, &classes, &t, 5, 0.1, 2, 1e-2).unwrap();
    let mut config = ScalarOnShapeConfig::default();
    config.max_iter_outer = 1;
    config.max_iter_inner = 1;
    let shape = scalar_on_shape(&x, &y, &t, &config).unwrap();
    for (what, bad) in bad_grids() {
        all_nan(
            &predict_elastic_regression(&regression, &new, &bad),
            3,
            what,
        );
        names(regression.try_predict(&new, &bad), "argvals", what);
        all_nan(&predict_elastic_logistic(&logistic, &new, &bad), 3, what);
        names(logistic.try_predict(&new, &bad), "argvals", what);
        assert_eq!(multi.predict(&new, &bad), vec![usize::MAX; 3], "{what}");
        names(multi.try_predict(&new, &bad), "argvals", what);
        names(predict_scalar_on_shape(&shape, &new, &bad), "argvals", what);
    }
    // A curve with NaN has no class; the others keep theirs.
    let expected = multi.predict(&new, &t);
    let labels = multi.predict(&with_value(&new, 1, NAN), &t);
    assert_eq!(labels, vec![expected[0], usize::MAX, expected[2]]);
}

// ─── Lp distances and spatial depth ─────────────────────────────────────────

/// With `p = 1` the distances on a decreasing grid were negative, with `p = 2` NaN with `Ok`.
#[test]
fn lp_distances_and_norms_reject_bad_grids() {
    let (x, y) = (curves(N, M), curves(3, M));
    for (what, t) in bad_grids() {
        let one = || LpDomain::OneD { argvals: &t };
        for p in [0.5, 1.0, 2.0, 3.0] {
            all_nan_matrix(&lp_self(&x, one(), p, &[]), (N, N), what);
            all_nan_matrix(&lp_cross(&x, &y, one(), p, &[]), (N, 3), what);
            names(try_lp_self(&x, one(), p, &[]), "argvals", what);
            names(try_lp_cross(&x, &y, one(), p, &[]), "argvals", what);
            names(try_norm_lp(&x, &t, p, Dim::One), "argvals", what);
            if t.len() == M {
                all_nan(&norm_lp(&x, &t, p, Dim::One), N, what);
            }
        }
    }
}

#[test]
fn lp_distances_of_surfaces_name_the_bad_grid() {
    let x = curves(N, M);
    let (s, t) = (grid(7), grid(3));
    let check = |s: &[f64], t: &[f64], name: &str| {
        let two = || LpDomain::TwoD {
            argvals_s: s,
            argvals_t: t,
        };
        for p in [1.0, 2.0] {
            all_nan_matrix(&lp_self(&x, two(), p, &[]), (N, N), name);
            all_nan_matrix(&lp_cross(&x, &x, two(), p, &[]), (N, N), name);
            names(try_lp_self(&x, two(), p, &[]), name, "surface");
            names(try_lp_cross(&x, &x, two(), p, &[]), name, "surface");
        }
    };
    check(&reversed(&s), &t, "argvals_s");
    check(&s, &reversed(&t), "argvals_t");
    // The product of two negative weights is positive.
    check(&reversed(&s), &reversed(&t), "argvals_s");
    check(&with(&s, 2, NAN), &t, "argvals_s");
    check(&s, &with(&t, 1, t[0]), "argvals_t");
}

/// The sup distance does not use the points of the grid.
#[test]
fn sup_distances_depend_only_on_the_grid_length() {
    let (x, t) = (curves(N, M), grid(M));
    let expected = lp_self(&x, LpDomain::OneD { argvals: &t }, INF, &[]);
    for (what, bad) in bad_grids() {
        let one = || LpDomain::OneD { argvals: &bad };
        if bad.len() == M {
            assert_eq!(
                try_lp_self(&x, one(), INF, &[]).unwrap(),
                expected,
                "{what}"
            );
            assert_eq!(lp_self(&x, one(), INF, &[]), expected, "{what}");
            assert!(try_norm_lp(&x, &bad, INF, Dim::One).is_ok(), "{what}");
        } else {
            names(try_lp_self(&x, one(), INF, &[]), "argvals", what);
        }
    }
}

/// Repeated points can have infinite Simpson weights. The kernel depth was then 0 for every curve.
#[test]
fn spatial_depths_reject_repeated_points_without_weights() {
    let x = curves(N, M);
    for (what, t) in bad_grids() {
        all_nan(&functional_spatial(&x, &x, Some(&t), Dim::One), N, what);
        names(
            try_functional_spatial(&x, &x, Some(&t), Dim::One),
            "argvals",
            what,
        );
        let depths = kernel_functional_spatial(&x, &x, Some(&t), 0.5, Dim::One);
        all_nan(&depths, N, what);
        let depths = try_kernel_functional_spatial(&x, &x, Some(&t), 0.5, Dim::One);
        names(depths, "argvals", what);
    }
}

/// Reference curves whose squared distance is negative with Simpson weights were skipped (settled
/// by GH #142).
#[test]
fn spatial_depth_counts_all_curves_on_a_strongly_uneven_grid() {
    // The first Simpson weight is negative.
    let t = [0.0, 0.01, 0.5, 0.6, 0.61, 1.0, 1.5];
    assert!(simpsons_weights(&t)[0] < 0.0);
    // The curves differ only at the first point, symmetric around the second one.
    let mut x = FdMatrix::zeros(3, 7);
    x[(0, 0)] = -1.0;
    x[(2, 0)] = 1.0;
    let depths = functional_spatial(&x, &x, Some(&t), Dim::One);
    assert!((depths[1] - 1.0).abs() < 1e-12, "{depths:?}");
    // Two of three unit vectors point the same way: 1 - 2/3.
    assert!((depths[0] - 1.0 / 3.0).abs() < 1e-12, "{depths:?}");
}

// ─── PCA semimetric ─────────────────────────────────────────────────────────

/// `pca_cross` returned `Ok` with NaN distances for the second data set.
#[test]
fn pca_semimetrics_check_both_data_sets() {
    let (x, new) = (curves(N, M), curves(3, M));
    for bad in [NAN, INF] {
        names(
            pca_self(&with_value(&x, 2, bad), 2, Dim::One),
            "data",
            "self",
        );
        let r = pca_cross(&with_value(&x, 2, bad), &new, 2, Dim::One);
        names(r, "data1", "cross, first");
        let r = pca_cross(&x, &with_value(&new, 1, bad), 2, Dim::One);
        names(r, "data2", "cross, second");
    }
    names(
        pca_cross(&x, &curves(3, M - 1), 2, Dim::One),
        "data2",
        "columns",
    );
    names(
        pca_cross(&x, &curves(3, M + 1), 2, Dim::One),
        "data2",
        "columns",
    );
    assert_eq!(
        pca_cross(&x, &FdMatrix::zeros(0, M), 2, Dim::One)
            .unwrap()
            .shape(),
        (N, 0)
    );
}

// ─── Gradient ───────────────────────────────────────────────────────────────

/// The derivative at a repeated point was 0, or 1e15 at the ends of the grid.
#[test]
fn gradient_is_nan_at_repeated_points() {
    let nan_at = |y: &[f64], t: &[f64], bad: &[usize]| {
        for g in [gradient(y, t), gradient_nonuniform(y, t)] {
            for (j, v) in g.iter().enumerate() {
                assert_eq!(v.is_nan(), bad.contains(&j), "{t:?}: {g:?}");
                // y = 2 t: the points that have a derivative have the right one.
                assert!(v.is_nan() || (v - 2.0).abs() < 1e-12, "{t:?}: {g:?}");
            }
        }
        names(try_gradient(y, t), "t", "try_gradient");
        names(
            try_gradient_nonuniform(y, t),
            "t",
            "try_gradient_nonuniform",
        );
    };
    let line = |t: &[f64]| t.iter().map(|t| 2.0 * t).collect::<Vec<_>>();
    for (t, bad) in [
        (vec![0.0, 1.0, 2.0, 2.0, 3.0, 4.0], vec![2, 3]),
        (vec![0.0, 0.0, 1.0, 2.0], vec![0, 1]),
        (vec![0.0, 1.0, 2.0, 2.0], vec![2, 3]),
        (vec![0.0, 1.0, 1.0, 2.0], vec![1, 2]),
        (vec![1.0, 1.0], vec![0, 1]),
        (vec![1.0; 5], vec![0, 1, 2, 3, 4]),
    ] {
        nan_at(&line(&t), &t, &bad);
        // Different values at the same time have no derivative either.
        let mut y = line(&t);
        y[bad[0]] += 1.0;
        assert!(gradient(&y, &t)[bad[0]].is_nan(), "{t:?}");
    }
}

/// Steps below 1e-15 counted as repeated points.
#[test]
fn gradient_uses_very_small_steps() {
    let t = [0.0, 1e-16, 3e-16, 4e-16];
    let y: Vec<f64> = t.iter().map(|t| 2e16 * t).collect();
    let g = try_gradient_nonuniform(&y, &t).unwrap();
    assert!(g.iter().all(|v| (v / 2e16 - 1.0).abs() < 1e-12), "{g:?}");
}

/// Both take derivatives with `gradient`, and took a repeated point for a flat one.
#[test]
fn differential_operators_check_the_grid() {
    let x = curves(N, M);
    let operator = Lfd {
        coefs: vec![vec![0.5]],
    };
    assert!(operator.apply(&x, &grid(M)).is_ok());
    for (what, t) in bad_grids() {
        names(operator.apply(&x, &t), "argvals", what);
        for order in [1, 2] {
            let fit = principal_differential_analysis(&x, &t, order);
            names(fit, "argvals", what);
        }
    }
}

// ─── Noise and rolling windows ──────────────────────────────────────────────

#[test]
fn noise_with_an_invalid_standard_deviation_is_nan() {
    let x = curves(4, 5);
    for sd in [NAN, INF, -INF, -1.0] {
        all_nan_matrix(&add_error_pointwise(&x, sd, Some(1)), (4, 5), "pointwise");
        all_nan_matrix(&add_error_curve(&x, sd, Some(1)), (4, 5), "curve");
    }
    assert_eq!(add_error_pointwise(&x, 0.0, Some(1)), x);
    assert_eq!(add_error_curve(&x, 0.0, Some(1)), x);
    let empty = FdMatrix::zeros(0, 5);
    assert_eq!(add_error_pointwise(&empty, NAN, None).shape(), (0, 5));
    assert_eq!(add_error_curve(&empty, 1.0, None).shape(), (0, 5));
}

/// It panicked, and so did a capacity too large to allocate at once.
#[test]
fn rolling_window_without_capacity_keeps_nothing() {
    let mut window = RollingReference::new(0, 2);
    for v in [1.0, 2.0, 3.0] {
        assert_eq!(window.push(&[v, v]), Some(vec![v, v]));
    }
    assert!(window.is_empty());
    assert_eq!(window.capacity(), 0);
    assert!(window.mbd_one(&[1.0, 1.0]).is_nan());
    assert!(window.try_mbd_one(&[1.0, 1.0]).is_err());
    names(
        StreamingMbd::new(window.snapshot()).try_depth_one(&[1.0, 1.0]),
        "reference",
        "",
    );

    let mut unbounded = RollingReference::new(usize::MAX, 1);
    let mut bounded = RollingReference::new(10, 1);
    for v in [3.0, 1.0, 2.0] {
        unbounded.push(&[v]);
        bounded.push(&[v]);
    }
    assert_eq!(unbounded.len(), 3);
    assert_eq!(unbounded.snapshot(), bounded.snapshot());
}

// ─── Scalar-on-function models ──────────────────────────────────────────────

struct Input {
    x: FdMatrix,
    y: Vec<f64>,
    t: Vec<f64>,
    z: FdMatrix,
}

fn input() -> Input {
    Input {
        x: curves(N, M),
        y: response(),
        t: grid(M),
        z: covariates(N),
    }
}

fn covariates(n: usize) -> FdMatrix {
    FdMatrix::from_column_major((0..n).map(|i| (1.3 * i as f64).sin()).collect(), n, 1).unwrap()
}

fn z_with(i: usize, value: f64) -> FdMatrix {
    FdMatrix::from_column_major(with(covariates(N).as_slice(), i, value), N, 1).unwrap()
}

/// 1 if y > 1, else 0; values that are not finite stay.
fn binary(y: &[f64]) -> Vec<f64> {
    let class = |v: f64| f64::from(u8::from(v > 1.0));
    y.iter()
        .map(|&v| if v.is_finite() { class(v) } else { v })
        .collect()
}

type Fit = fn(&Input) -> Result<(), FdarError>;

/// Require `fit` to accept valid input and to name the bad part of any other. `curves` and `points`
/// are its names for the curves and the grid.
fn check_fit(what: &str, curves: &str, points: &str, uses_z: bool, fit: Fit) {
    if let Err(e) = fit(&input()) {
        panic!("{what}: valid input gives {e}");
    }
    let case = |name: &str, change: &dyn Fn(&mut Input)| {
        let mut bad = input();
        change(&mut bad);
        names(fit(&bad), name, what);
    };
    for v in [NAN, INF, -INF] {
        case("y", &|b| b.y[5] = v);
        case(curves, &|b| b.x[(5, 4)] = v);
        if uses_z {
            case("scalar_covariates", &|b| b.z = z_with(5, v));
        }
    }
    if uses_z {
        case("scalar_covariates", &|b| b.z = covariates(N - 1));
        case("scalar_covariates", &|b| b.z = covariates(N + 1));
    }
    case("", &|b| b.y.truncate(N - 1));
    case("", &|b| b.y.clear());
    case("", &|b| {
        b.x = FdMatrix::zeros(N, 0);
        b.t.clear();
    });
    for (_, t) in bad_grids() {
        case(points, &|b| b.t.clone_from(&t));
    }
}

/// `y` or covariates with NaN gave `Ok` with NaN coefficients, for the gamma family a fit
/// with all coefficients 0. The logistic fit panicked for covariates with too few rows.
#[test]
fn robust_logistic_and_glm_fits_check_response_and_covariates() {
    let check = |what: &str, fit: Fit| check_fit(what, "data", "argvals", true, fit);
    check("fregre_l1", |b| {
        fregre_l1_with_argvals(&b.x, &b.y, &b.t, Some(&b.z), 2).map(drop)
    });
    check("fregre_huber", |b| {
        fregre_huber_with_argvals(&b.x, &b.y, &b.t, Some(&b.z), 2, 1.345).map(drop)
    });
    check("functional_logistic", |b| {
        let y = binary(&b.y);
        functional_logistic_with_argvals(&b.x, &y, &b.t, Some(&b.z), 2, 25, 1e-6).map(drop)
    });
    check("glm gaussian", |b| {
        let family = GlmFamily::Gaussian;
        functional_glm_with_argvals(&b.x, &b.y, &b.t, family, Some(&b.z), 2, 25, 1e-6).map(drop)
    });
    check("glm gamma", |b| {
        let y: Vec<f64> = b.y.iter().map(|v| v + 1.0).collect();
        let family = GlmFamily::Gamma;
        functional_glm_with_argvals(&b.x, &y, &b.t, family, Some(&b.z), 2, 25, 1e-6).map(drop)
    });
    check("glm binomial", |b| {
        let (y, family) = (binary(&b.y), GlmFamily::Binomial);
        functional_glm_with_argvals(&b.x, &y, &b.t, family, Some(&b.z), 2, 25, 1e-6).map(drop)
    });
    check("glm poisson", |b| {
        let (y, family) = (binary(&b.y), GlmFamily::Poisson);
        functional_glm_with_argvals(&b.x, &y, &b.t, family, Some(&b.z), 2, 25, 1e-6).map(drop)
    });
    check("bootstrap logistic", |b| {
        let (y, z) = (binary(&b.y), Some(&b.z));
        bootstrap_ci_functional_logistic_with_argvals(&b.x, &y, &b.t, z, 2, 10, 0.1, 1, 25, 1e-6)
            .map(drop)
    });
}

/// The versions without `argvals`.
#[test]
fn fits_on_the_unit_grid_check_response_and_covariates() {
    let (x, y, b) = (curves(N, M), response(), binary(&response()));
    let gauss = GlmFamily::Gaussian;
    let (z, y_bad) = (z_with(5, NAN), with(&y, 5, NAN));
    names(fregre_l1(&x, &y_bad, None, 2), "y", "l1");
    names(fregre_l1(&x, &y, Some(&z), 2), "scalar_covariates", "l1");
    names(fregre_huber(&x, &y_bad, None, 2, 1.0), "y", "huber");
    names(fregre_huber(&x, &y, None, 2, NAN), "k", "huber");
    let r = functional_logistic(&x, &b, Some(&z), 2, 25, 1e-6);
    names(r, "scalar_covariates", "logistic");
    let r = functional_glm(&x, &y, gauss, Some(&z), 2, 25, 1e-6);
    names(r, "scalar_covariates", "glm");
}

/// `fregre_gkam` gave R² = 1 for curves or covariates with NaN and for every invalid grid;
/// the nonparametric fits answered on invalid grids and panicked for covariates with too few rows.
#[test]
fn other_scalar_on_function_fits_check_their_input() {
    let check = |what: &str, fit: Fit| check_fit(what, "data", "argvals", true, fit);
    check("fregre_lm", |b| {
        fregre_lm_with_argvals(&b.x, &b.y, &b.t, Some(&b.z), 2).map(drop)
    });
    check("model_selection_ncomp", |b| {
        let gcv = SelectionCriterion::Gcv;
        model_selection_ncomp_with_argvals(&b.x, &b.y, &b.t, Some(&b.z), 3, gcv).map(drop)
    });
    check("fregre_pls", |b| {
        fregre_pls(&b.x, &b.y, &b.t, 2, Some(&b.z)).map(drop)
    });
    check("fregre_np_mixed", |b| {
        fregre_np_mixed(&b.x, &b.y, &b.t, Some(&b.z), 0.0, 0.0).map(drop)
    });
    check("fregre_np_cv", |b| {
        fregre_np_cv(&b.x, &b.y, &b.t, 4, None, Some(&b.z)).map(drop)
    });
    check("fam", |b| {
        fam(&b.x, &b.y, &b.t, Some(&b.z), &FamConfig::default()).map(drop)
    });
    check("fregre_gsam", |b| {
        fregre_gsam(&b.x, &b.y, &b.t, Some(&b.z), &GsamConfig::default()).map(drop)
    });
    check_fit("fregre_lm_multi_cv", "data", "argvals", true, |b| {
        fregre_lm_multi_cv(&[(&b.x, &b.t)], &b.y, Some(&b.z), 2, 4, 1).map(drop)
    });
    check_fit("fregre_lm_multi", "predictors", "argvals", true, |b| {
        fregre_lm_multi(&[(&b.x, &b.t, 2)], &b.y, Some(&b.z)).map(drop)
    });
    let check = |what: &str, fit: Fit| check_fit(what, "predictors", "argvals", true, fit);
    check("fregre_gkam", |b| {
        fregre_gkam(&[&b.x], &b.y, &[&b.t], Some(&b.z), &GkamConfig::default()).map(drop)
    });
    check("variable_selection", |b| {
        let config = VarSelectConfig::default();
        variable_selection(&[&b.x], &b.y, &[&b.t], Some(&b.z), &config).map(drop)
    });
    check("variable_selection, least squares", |b| {
        let mut config = VarSelectConfig::default();
        config.penalty = VarSelectPenalty::Ls;
        variable_selection(&[&b.x], &b.y, &[&b.t], Some(&b.z), &config).map(drop)
    });
}

/// These two do not integrate over the grid, so a repeated point does no harm.
#[test]
fn basis_cv_and_history_index_check_their_input() {
    let bspline = BasisType::Bspline { order: 4 };
    let both = |x: &FdMatrix, y: &[f64], t: &[f64]| {
        [
            fregre_basis_cv(x, y, t, 4, Some(&[0.1, 1.0]), 6, &bspline).map(drop),
            history_index(x, y, t, &HistoryIndexConfig::default()).map(drop),
        ]
    };
    let (x, y, t) = (curves(N, M), response(), grid(M));
    for r in both(&x, &y, &t) {
        r.unwrap();
    }
    for r in both(&x, &y, &with(&t, 7, t[6])) {
        r.unwrap();
    }
    for bad in [NAN, INF] {
        for r in both(&with_value(&x, 5, bad), &y, &t) {
            names(r, "data", "curves");
        }
        for r in both(&x, &with(&y, 5, bad), &t) {
            names(r, "y", "response");
        }
    }
    for (what, bad) in bad_grids() {
        if what != "repeated" {
            for r in both(&x, &y, &bad) {
                names(r, "argvals", what);
            }
        }
    }
}

#[test]
fn np_fit_from_distances_checks_its_input() {
    let (y, z) = (response(), covariates(N));
    let mut d = vec![0.0; N * N];
    for i in 0..N {
        for j in 0..N {
            d[i * N + j] = (i as f64 - j as f64).abs();
        }
    }
    let fit = |d: &[f64], y: &[f64], z: &FdMatrix| {
        fregre_np_from_distances(d, y, Some(z), 0.0, 0.0).map(|f| f.fitted_values)
    };
    assert!(fit(&d, &y, &z).is_ok());
    names(fit(&with(&d, 5, NAN), &y, &z), "func_dists", "distances");
    names(fit(&d[1..], &y, &z), "func_dists", "distances");
    names(fit(&[], &[], &z), "y", "empty");
    for bad in [NAN, INF] {
        names(fit(&d, &with(&y, 5, bad), &z), "y", "response");
        names(
            fit(&d, &y, &z_with(5, bad)),
            "scalar_covariates",
            "covariates",
        );
    }
    for n in [0, N - 1, N + 1] {
        names(fit(&d, &y, &covariates(n)), "scalar_covariates", "rows");
    }
    // An infinite distance is a kernel weight of 0.
    let mut far = d;
    for i in 1..N {
        far[i] = INF;
        far[i * N] = INF;
    }
    far[1] = 1.0;
    far[N] = 1.0;
    let fitted = fregre_np_from_distances(&far, &y, None, 1.0, 0.0).unwrap();
    assert_eq!(fitted.fitted_values[0], y[1]);
}

// ─── New `try_*` functions ──────────────────────────────────────────────────

#[test]
fn try_versions_of_the_noise_functions_name_the_parameter() {
    let x = curves(4, 5);
    let clean = |sd| {
        (
            try_add_error_pointwise(&x, sd, Some(1)),
            try_add_error_curve(&x, sd, Some(1)),
        )
    };
    let (pointwise, curve) = clean(0.5);
    assert_eq!(pointwise.unwrap(), add_error_pointwise(&x, 0.5, Some(1)));
    assert_eq!(curve.unwrap(), add_error_curve(&x, 0.5, Some(1)));
    for sd in [NAN, INF, -1.0] {
        let (pointwise, curve) = clean(sd);
        names(pointwise, "sd", "pointwise");
        names(curve, "sd", "curve");
    }
    for bad in [
        FdMatrix::zeros(0, 5),
        FdMatrix::zeros(4, 0),
        with_value(&x, 1, NAN),
        with_value(&x, 1, INF),
    ] {
        names(
            try_add_error_pointwise(&bad, 1.0, None),
            "data",
            "pointwise",
        );
        names(try_add_error_curve(&bad, 1.0, None), "data", "curve");
    }
}

#[test]
fn rolling_window_try_new_names_the_parameter() {
    names(RollingReference::try_new(0, 2), "capacity", "try_new");
    names(RollingReference::try_new(3, 0), "n_points", "try_new");
    let window = RollingReference::try_new(3, 2).unwrap();
    assert_eq!(window, RollingReference::new(3, 2));
}
