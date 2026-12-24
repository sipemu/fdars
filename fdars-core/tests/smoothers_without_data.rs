//! Smoothers and the models that use them where no observation has kernel weight, and in any units
//! of `x` (GH #122).

use fdars_core::concurrent_regression;
use fdars_core::detrend::detrend_loess;
use fdars_core::elastic_regression::{scalar_on_shape, IndexMethod, ScalarOnShapeConfig};
use fdars_core::error::FdarError;
use fdars_core::irreg_fdata::{face_covariance, mface_covariance, IrregFdata};
use fdars_core::matrix::FdMatrix;
use fdars_core::scalar_on_function::{fam, fregre_gkam, fregre_gsam};
use fdars_core::scalar_on_function::{FamConfig, GkamConfig, GsamConfig};
use fdars_core::smoothing::*;

const KERNELS: [&str; 3] = ["gaussian", "epanechnikov", "tricube"];
const COMPACT: [&str; 2] = ["epanechnikov", "tricube"];
/// Powers of two, so that the scaled points are exact.
const SCALES: [f64; 4] = [
    9.313225746154785e-10,
    9.5367431640625e-7,
    1048576.0,
    1073741824.0,
];

#[track_caller]
fn close(actual: f64, expected: f64, tol: f64) {
    let error = (actual - expected).abs() / expected.abs().max(1.0);
    assert!(error <= tol, "{actual} instead of {expected}");
}

#[track_caller]
fn all_close(actual: &[f64], expected: &[f64], tol: f64) {
    assert_eq!(actual.len(), expected.len());
    for (&a, &e) in actual.iter().zip(expected) {
        close(a, e, tol);
    }
}

#[track_caller]
fn failed_at<T: std::fmt::Debug>(result: Result<T, FdarError>, place: &str) {
    match result {
        Err(FdarError::ComputationFailed { detail, .. }) => {
            assert!(detail.contains(place), "{detail}");
        }
        other => panic!("expected an error at {place}, got {other:?}"),
    }
}

fn scaled(x: &[f64], s: f64) -> Vec<f64> {
    x.iter().map(|v| v * s).collect()
}

/// Eight uneven points.
fn small_sample() -> (Vec<f64>, Vec<f64>) {
    (
        vec![0.0, 0.1, 0.25, 0.3, 0.55, 0.6, 0.8, 1.0],
        vec![1.0, 1.4, 0.7, 2.0, 2.5, 1.9, 3.1, 2.2],
    )
}

// ---- no value exists ---------------------------------------------------------------------------

#[test]
fn compact_kernel_without_data_is_an_error_that_names_the_point() {
    let x = [0.0, 0.1, 0.2, 0.8, 0.9, 1.0];
    let y = [5.0, 5.1, 5.2, 5.8, 5.9, 6.0];
    for k in COMPACT {
        let at = [0.1, 0.53, 0.9];
        failed_at(nadaraya_watson(&x, &y, &at, 0.15, k), "x_new[1] = 0.53");
        failed_at(local_linear(&x, &y, &at, 0.15, k), "x_new[1] = 0.53");
        failed_at(local_polynomial(&x, &y, &at, 0.15, 2, k), "x_new[1] = 0.53");
        assert!(nadaraya_watson(&x, &y, &[0.1, 0.9], 0.15, k).is_ok());
    }
}

#[test]
fn a_tiny_compact_weight_still_gives_the_value() {
    // The only point in the window has u = 1 - 1e-12, so K(u) = 1.5e-12.
    let at = [1.0 - 1e-12];
    let r = nadaraya_watson(&[0.0], &[4.0], &at, 1.0, "epanechnikov").unwrap();
    close(r[0], 4.0, 1e-12);
    let r = local_linear(&[0.0], &[4.0], &at, 1.0, "epanechnikov").unwrap();
    close(r[0], 4.0, 1e-12);
}

// ---- Gaussian weights that underflow -----------------------------------------------------------

/// `(x_new, bandwidth, [degree 0, 1, 2])` for the first five points of an uneven sample, from
/// exact weights: the normal equations solved with 3000 digits (Python `decimal`).
const FAR: [(f64, f64, [f64; 3]); 6] = [
    (2.0, 0.1, [2.5, 5.401499299166885, -191.79999999108236]),
    (-1.0, 0.05, [1.0, -3.0, -41.13333333259009]),
    (0.8, 0.01, [2.5, 3.0, -7.0]),
    (2.0, 0.04, [2.5, 5.4, -191.8]),
    (-0.2, 0.02, [1.0, 0.2, -1.88]),
    (0.42, 0.004, [2.0, 2.24, 3.488]),
];

#[test]
fn gaussian_smoothers_far_from_the_data_match_exact_arithmetic() {
    let x = [0.0, 0.1, 0.25, 0.3, 0.55];
    let y = [1.0, 1.4, 0.7, 2.0, 2.5];
    for (x0, h, expected) in FAR {
        for (degree, e) in expected.into_iter().enumerate() {
            let r = local_polynomial(&x, &y, &[x0], h, degree, "gaussian").unwrap();
            close(r[0], e, 1e-7);
        }
    }
}

#[test]
fn far_nadaraya_watson_by_hand() {
    // u = 20 and 20.2: the weights are 1e-87, their ratio exp(-(20.2^2 - 20^2) / 2).
    let ratio = (-4.02f64).exp();
    let r = nadaraya_watson(&[0.0, 1.0], &[3.0, 7.0], &[-100.0], 5.0, "gaussian").unwrap();
    close(r[0], (3.0 + 7.0 * ratio) / (1.0 + ratio), 1e-12);
    // Weights of 0: the nearest point, and the mean of two at the same distance.
    let r = nadaraya_watson(&[0.0, 1.0], &[3.0, 7.0], &[90.0, 0.5], 1e-3, "gaussian").unwrap();
    all_close(&r, &[7.0, 5.0], 1e-15);
}

#[test]
fn local_linear_gives_a_line_back_far_from_the_data() {
    let x = [0.0, 0.1, 0.2, 0.8, 0.9, 1.0];
    let y: Vec<f64> = x.iter().map(|t| 3.0 - 2.0 * t).collect();
    let at = [-3.0, -0.2, 0.45, 0.5, 0.55, 1.7, 40.0];
    let line: Vec<f64> = at.iter().map(|t| 3.0 - 2.0 * t).collect();
    for h in [1e-9, 1e-4, 1e-3, 4e-3, 0.01, 0.02, 0.05, 0.1, 0.4] {
        let r = local_linear(&x, &y, &at, h, "gaussian").unwrap();
        all_close(&r, &line, 1e-9);
    }
}

#[test]
fn a_parabola_through_three_points_is_given_back_for_any_higher_degree() {
    let f = |t: f64| 1.0 - 2.0 * t + 3.0 * t * t;
    let x = [1.0, 1.15, 1.9];
    let y = x.map(f);
    let at = [-2.0, 0.02, 1.05, 1.5, 4.0];
    for h in [1e-3, 0.02, 0.17, 0.6] {
        for degree in 2..5 {
            let r = local_polynomial(&x, &y, &at, h, degree, "gaussian").unwrap();
            all_close(&r, &at.map(f), 1e-6);
        }
    }
}

#[test]
fn far_points_with_equal_x_give_their_mean() {
    let (x, y) = ([0.3, 0.3, 0.3], [1.0, 2.0, 6.0]);
    for degree in 0..4 {
        let r = local_polynomial(&x, &y, &[9.0, 0.3], 0.01, degree, "gaussian").unwrap();
        all_close(&r, &[3.0, 3.0], 1e-14);
    }
}

#[test]
fn nan_in_y_is_not_hidden_far_from_the_data() {
    let y = [1.0, f64::NAN, 2.0];
    for degree in 0..3 {
        let r = local_polynomial(&[0.0, 0.5, 1.0], &y, &[50.0], 0.1, degree, "gaussian");
        assert!(r.unwrap()[0].is_nan());
    }
}

// ---- units of x --------------------------------------------------------------------------------

#[test]
fn local_polynomials_match_weighted_lm_of_r_in_all_units() {
    // R 4.x: coef(lm(y ~ z [+ I(z^2)], weights = K(z / 0.35)))[1] with z = x - x0,
    // x0 = 0.42 and 0.05; rows are gaussian, epanechnikov, tricube.
    let expected = [
        [
            [1.8373912074717726, 1.0717138683875458],
            [1.818166281980609, 1.12652705061082],
            [1.8238256098678225, 1.1357683483356737],
        ],
        [
            [1.9064320383617395, 1.0974588260770428],
            [1.9607712089988203, 1.1059165346011621],
            [2.7183216767257705, 1.1508974449963847],
        ],
    ];
    let (x, y) = small_sample();
    for s in SCALES.into_iter().chain([1.0]) {
        let (xs, at) = (scaled(&x, s), scaled(&[0.42, 0.05], s));
        for (d, by_kernel) in expected.iter().enumerate() {
            for (k, e) in KERNELS.iter().zip(by_kernel) {
                let r = local_polynomial(&xs, &y, &at, 0.35 * s, d + 1, k).unwrap();
                all_close(&r, e, 1e-10);
            }
        }
    }
}

#[test]
fn smoothers_do_not_depend_on_the_units_of_x() {
    let x: Vec<f64> = (0..40).map(|i| (i as f64 / 39.0).powf(1.4)).collect();
    let y: Vec<f64> = x.iter().map(|t| 1.0 + (7.0 * t).sin()).collect();
    let at: Vec<f64> = (0..23).map(|i| i as f64 / 22.0).collect();
    for k in KERNELS {
        for degree in 0..5 {
            let reference = local_polynomial(&x, &y, &at, 0.13, degree, k).unwrap();
            for s in SCALES {
                let (xs, ats) = (scaled(&x, s), scaled(&at, s));
                let r = local_polynomial(&xs, &y, &ats, 0.13 * s, degree, k).unwrap();
                all_close(&r, &reference, 1e-8);
            }
        }
    }
}

#[test]
fn local_linear_gives_a_line_back_on_a_small_range() {
    let x: Vec<f64> = (0..30).map(|i| i as f64 * 1e-7).collect();
    let y: Vec<f64> = x.iter().map(|t| 1.0 + 1e6 * t).collect();
    for k in KERNELS {
        for degree in 1..4 {
            let r = local_polynomial(&x, &y, &x, 6e-7, degree, k).unwrap();
            all_close(&r, &y, 1e-9);
        }
    }
}

#[test]
fn one_point_in_a_wide_window_gives_its_value() {
    // In large units the determinant of one point is rounding noise far above 1e-10.
    let x = [0.0, 1.1e6, 5.0e6];
    let y = [2.0, 3.0, 4.0];
    for k in COMPACT {
        for degree in 1..4 {
            let r = local_polynomial(&x, &y, &[1.4e6, 0.3e6], 4.1e5, degree, k).unwrap();
            all_close(&r, &[3.0, 2.0], 1e-12);
        }
    }
}

#[test]
fn knn_gcv_does_not_depend_on_the_units_of_x() {
    let x: Vec<f64> = (0..25).map(|i| (i as f64 / 24.0).powf(1.7)).collect();
    let y: Vec<f64> = x.iter().map(|t| (9.0 * t).cos()).collect();
    let reference = knn_gcv(&x, &y, 6);
    for s in SCALES.into_iter().chain([9.094947017729282e-13]) {
        let r = knn_gcv(&scaled(&x, s), &y, 6);
        all_close(&r.cv_errors, &reference.cv_errors, 1e-10);
    }
}

fn wavy_curves(n: usize, m: usize) -> FdMatrix {
    let mut data = FdMatrix::zeros(n, m);
    for i in 0..n {
        let (a, b) = ((i as f64 * 1.3).sin(), (i as f64 * 2.1).cos());
        for j in 0..m {
            let t = j as f64 / (m - 1) as f64;
            data[(i, j)] = 1.0 + a * (5.0 * t).sin() + b * t + 0.1 * ((i * 7 + j * 5) as f64).sin();
        }
    }
    data
}

#[test]
fn models_on_a_small_time_range_match_the_unit_range() {
    let m = 30;
    let (x, y) = (wavy_curves(12, m), wavy_curves(13, m));
    let y = y.select_rows(&(1..13).collect::<Vec<_>>());
    let t: Vec<f64> = (0..m)
        .map(|j| (j as f64 / (m - 1) as f64).powf(1.2))
        .collect();
    for s in SCALES {
        let ts = scaled(&t, s);
        for k in KERNELS {
            let a = concurrent_regression(&y, std::slice::from_ref(&x), Some(&t), 0.15, k).unwrap();
            let b = concurrent_regression(&y, std::slice::from_ref(&x), Some(&ts), 0.15 * s, k)
                .unwrap();
            all_close(b.beta_curve.as_slice(), a.beta_curve.as_slice(), 1e-8);
        }
        for degree in 1..4 {
            let a = detrend_loess(&x, &t, 0.3, degree);
            let b = detrend_loess(&x, &ts, 0.3, degree);
            all_close(b.trend.as_slice(), a.trend.as_slice(), 1e-8);
        }
    }
}

// ---- bandwidth selection -----------------------------------------------------------------------

#[test]
fn cv_uses_the_nearest_point_if_gaussian_weights_underflow() {
    // Leave-one-out predictions 2, 1, 2 for y = 1, 2, 4.
    let (x, y) = ([0.0, 1.0, 3.0], [1.0, 2.0, 4.0]);
    for h in [0.1, 0.01, 1e-6] {
        close(cv_smoother(&x, &y, h, "gaussian"), 2.0, 1e-12);
        close(try_cv_smoother(&x, &y, h, "gaussian").unwrap(), 2.0, 1e-12);
    }
}

#[test]
fn cv_has_no_value_if_a_point_has_no_neighbour_in_the_window() {
    let (x, y) = ([0.0, 1.0, 3.0], [1.0, 2.0, 4.0]);
    for k in COMPACT {
        assert_eq!(cv_smoother(&x, &y, 1.5, k), f64::INFINITY);
        failed_at(try_cv_smoother(&x, &y, 1.5, k), "x[2] = 3");
        close(
            cv_smoother(&x, &y, 2.5, k),
            {
                // Predictions by hand: 2, the weighted mean of 1 and 4, 2.
                let f = |u: f64| match k {
                    "tricube" => (1.0 - u.powi(3)).powi(3),
                    _ => 1.0 - u * u,
                };
                let (a, b) = (f(0.4), f(0.8));
                (1.0 + (2.0 - (a + 4.0 * b) / (a + b)).powi(2) + 4.0) / 3.0
            },
            1e-12,
        );
    }
}

#[test]
fn cv_does_not_select_a_bandwidth_that_leaves_points_without_a_value() {
    // Alternating signs: every neighbour predicts badly, so a prediction of 0 looked best.
    let x: Vec<f64> = (0..20).map(|i| i as f64 / 19.0).collect();
    let y: Vec<f64> = (0..20)
        .map(|i| if i % 2 == 0 { 1.0 } else { -1.0 })
        .collect();
    for k in KERNELS {
        let r = optim_bandwidth(&x, &y, Some((1e-3, 0.5)), CvCriterion::Cv, k, 30);
        assert!(r.h_opt > 1.0 / 19.0, "{k}: {}", r.h_opt);
        assert!(r.value.is_finite());
    }
}

#[test]
fn no_usable_bandwidth_in_the_range() {
    let x: Vec<f64> = (0..20).map(|i| i as f64).collect();
    for k in COMPACT {
        let r = optim_bandwidth(&x, &x, Some((0.1, 0.9)), CvCriterion::Cv, k, 10);
        assert!(r.h_opt.is_nan());
        assert_eq!(r.value, f64::INFINITY);
        assert!(try_optim_bandwidth(&x, &x, Some((0.1, 0.9)), CvCriterion::Cv, k, 10).is_err());
    }
}

// ---- models ------------------------------------------------------------------------------------

fn shape_sample(n: usize, m: usize) -> (FdMatrix, Vec<f64>, Vec<f64>) {
    let t: Vec<f64> = (0..m).map(|j| j as f64 / (m - 1) as f64).collect();
    let mut data = FdMatrix::zeros(n, m);
    let mut y = vec![0.0; n];
    for i in 0..n {
        let a = 0.5 + 1.5 * i as f64 / n as f64;
        for j in 0..m {
            data[(i, j)] = a * (6.0 * t[j]).sin() + 0.3 * (i as f64).cos() * t[j];
        }
        y[i] = 5.0 + 3.0 * a * a;
    }
    (data, y, t)
}

fn kernel_index(bandwidth: f64) -> ScalarOnShapeConfig {
    let mut config = ScalarOnShapeConfig::default();
    config.nbasis = 7;
    config.lambda = 1e-2;
    config.max_iter_inner = 3;
    config.max_iter_outer = 3;
    config.index_method = IndexMethod::NadarayaWatson(bandwidth);
    config
}

#[test]
fn scalar_on_shape_does_not_interpolate_for_a_bad_bandwidth() {
    let (data, y, t) = shape_sample(16, 41);
    for h in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        let r = scalar_on_shape(&data, &y, &t, &kernel_index(h));
        assert!(
            matches!(
                r,
                Err(FdarError::InvalidParameter {
                    parameter: "bandwidth",
                    ..
                })
            ),
            "{h}: {:?}",
            r.map(|f| f.r_squared)
        );
    }
}

#[test]
fn kernel_scalar_on_shape_predicts_new_curves_from_the_training_curves() {
    let (data, y, t) = shape_sample(16, 41);
    let fit = scalar_on_shape(&data, &y, &t, &kernel_index(0.1)).unwrap();
    // A training curve has the same prediction in any set of new curves ...
    let all = fit.predict(&data, &t).unwrap();
    let rows = [3, 9, 14];
    let some = fit.predict(&data.select_rows(&rows), &t).unwrap();
    for (&i, &p) in rows.iter().zip(&some) {
        close(p, all[i], 1e-12);
    }
    // ... also in another order.
    let reversed: Vec<usize> = (0..16).rev().collect();
    let r = fit.predict(&data.select_rows(&reversed), &t).unwrap();
    for (&i, &p) in reversed.iter().zip(&r) {
        close(p, all[i], 1e-12);
    }
    // With a very large bandwidth the link is the mean at every score, so that predictions for
    // training curves are the fitted values.
    let flat = scalar_on_shape(&data, &y, &t, &kernel_index(1e6)).unwrap();
    let r = flat.predict(&data.select_rows(&rows), &t).unwrap();
    for (&i, &p) in rows.iter().zip(&r) {
        close(p, flat.fitted_values[i], 1e-9);
    }
}

#[test]
fn gkam_smooth_of_an_isolated_curve_is_the_kernel_mean() {
    // The weight of a curve for itself is 1, so the weights never all underflow. The isolated
    // curve gets the kernel mean (itself), the others are smoothed.
    let (n, m) = (9, 21);
    let t: Vec<f64> = (0..m).map(|j| j as f64 / (m - 1) as f64).collect();
    let mut data = FdMatrix::zeros(n, m);
    for i in 0..n {
        let level = if i == 8 { 1e6 } else { i as f64 };
        for j in 0..m {
            data[(i, j)] = level;
        }
    }
    let y: Vec<f64> = (0..n).map(|i| (i as f64 * 1.7).sin()).collect();
    let mut config = GkamConfig::default();
    config.bandwidth = 0.8;
    let fit = fregre_gkam(&[&data], &y, &[&t], None, &config).unwrap();
    for i in 0..n {
        let w = |j: usize| (-0.5 * ((data[(i, 0)] - data[(j, 0)]) / 0.8).powi(2)).exp();
        let mean = (0..n).map(|j| w(j) * y[j]).sum::<f64>() / (0..n).map(w).sum::<f64>();
        close(fit.fitted_values[i], mean, 1e-10);
    }
}

#[test]
fn additive_models_do_not_replace_a_failed_smooth_by_zero() {
    let t: Vec<f64> = (0..11).map(|j| j as f64 / 10.0).collect();
    let data = FdMatrix::from_column_major(t.clone(), 1, 11).unwrap();
    let mut f = FamConfig::default();
    f.bandwidth = 0.5;
    let mut g = GsamConfig::default();
    g.bandwidth = 0.5;
    assert!(fam(&data, &[3.0], &t, None, &f).is_err());
    assert!(fregre_gsam(&data, &[3.0], &t, None, &g).is_err());
}

// ---- covariances -------------------------------------------------------------------------------

/// Curves observed on `[0, 0.2]` or on `[0.8, 1]`, none on both.
fn fragments() -> (IrregFdata, Vec<f64>) {
    let mut points = Vec::new();
    let mut values = Vec::new();
    for i in 0..12 {
        let start = if i % 2 == 0 { 0.0 } else { 0.8 };
        let p: Vec<f64> = (0..5).map(|j| start + 0.05 * j as f64).collect();
        let a = (i as f64 * 1.9).sin();
        values.push(p.iter().map(|s| 1.0 + a * (1.0 + s)).collect::<Vec<f64>>());
        points.push(p);
    }
    let grid = (0..11).map(|j| j as f64 / 10.0).collect();
    (IrregFdata::from_lists(&points, &values), grid)
}

#[test]
fn face_covariance_reports_pairs_of_points_without_observations() {
    let (ifd, grid) = fragments();
    failed_at(face_covariance(&ifd, &grid, 0.01), "(0, 0.6)");
    assert!(face_covariance(&ifd, &grid, 0.3).is_ok());
    // Each variable covers its own grid, but no curve has both parts.
    let (left, right) = (vec![0.0, 0.1, 0.2], vec![0.8, 0.9, 1.0]);
    let r = mface_covariance(&[ifd.clone(), ifd.clone()], &[left.clone(), right], 0.01);
    failed_at(r, "(0, 0.8)");
    assert!(mface_covariance(&[ifd.clone(), ifd], &[left.clone(), left], 0.01).is_ok());
}
