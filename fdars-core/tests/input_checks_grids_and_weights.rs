//! Grids with tiny steps or repeated points, weights and distances that are not valid, and test
//! curves with NaN (GH #149).

use fdars_core::alignment::{
    iterative_shift_registration, sobolev_least_squares_score, IterativeShiftConfig, ShiftTemplate,
};
use fdars_core::clustering::{
    calinski_harabasz, fuzzy_cmeans_fd, kmeans_fd, silhouette_score, try_calinski_harabasz,
    try_silhouette_score,
};
use fdars_core::clustering_advanced::{kcfc_cluster, KcfcConfig};
use fdars_core::dim::Dim;
use fdars_core::distance::{l2_distance_matrix, try_l2_distance_matrix};
use fdars_core::error::FdarError;
use fdars_core::fdata::{
    geometric_median, normalize_with_argvals, try_geometric_median, try_normalize_with_argvals,
    NormalizationMethod,
};
use fdars_core::helpers::{gradient, try_gradient};
use fdars_core::matrix::FdMatrix;
use fdars_core::metric::{
    deriv_self, hshift_cross, hshift_self, lp_cross, lp_self, try_deriv_self, try_hshift_cross,
    try_hshift_self, try_lp_cross, try_lp_self, LpDomain,
};
use fdars_core::scalar_on_function::fregre_np_from_distances;
use fdars_core::tolerance::{elastic_conformal_anomaly, ConformalAnomalyConfig};

fn grid(m: usize) -> Vec<f64> {
    (0..m).map(|j| j as f64 / (m - 1) as f64).collect()
}

/// Curves in two clear groups, even and odd rows.
fn curves(n: usize, t: &[f64]) -> FdMatrix {
    let mut x = FdMatrix::zeros(n, t.len());
    for i in 0..n {
        for (j, &t) in t.iter().enumerate() {
            x[(i, j)] = (i % 2) as f64 * 1.5 + (3.0 * t + 0.1 * i as f64).sin();
        }
    }
    x
}

fn parameter<T: std::fmt::Debug>(result: Result<T, FdarError>) -> &'static str {
    match result.unwrap_err() {
        FdarError::InvalidParameter { parameter, .. }
        | FdarError::InvalidDimension { parameter, .. } => parameter,
        other => panic!("{other}"),
    }
}

fn all_nan(values: &[f64]) -> bool {
    !values.is_empty() && values.iter().all(|v| v.is_nan())
}

/// Grids whose repeated point has no valid weight, at the start, inside and three times.
fn repeated() -> Vec<Vec<f64>> {
    let t = grid(21);
    let with = |at: &[usize]| {
        let mut points: Vec<f64> = t.iter().copied().chain(at.iter().map(|&j| t[j])).collect();
        points.sort_by(f64::total_cmp);
        points
    };
    vec![with(&[0]), with(&[10]), with(&[11]), with(&[10, 10])]
}

// ── tiny steps ────────────────────────────────────────────────────────────────

#[test]
fn gradient_of_a_line_on_uneven_grids_of_any_size() {
    for exponent in [-150, -100, -20, -13, -12, -9, -6, 0, 20, 100] {
        let scale = 10f64.powi(exponent);
        let t = [0.0, 1.0, 3.0, 4.0].map(|t| t * scale);
        let y = [0.0, 2.0, 6.0, 8.0];
        for g in [gradient(&y, &t), try_gradient(&y, &t).unwrap()] {
            for g in g {
                assert!((g * scale - 2.0).abs() < 1e-12, "scale {scale:e}: {g}");
            }
        }
    }
}

/// An even grid with tiny steps keeps the more accurate formulas for even grids, which are exact for
/// polynomials of degree 4 inside.
#[test]
fn gradient_on_even_grids_with_tiny_steps() {
    for scale in [1e-200, 1e-13, 1e-9, 1.0] {
        let u = grid(11);
        let t: Vec<f64> = u.iter().map(|u| u * scale).collect();
        let y: Vec<f64> = u.iter().map(|u| u.powi(4)).collect();
        let g = gradient(&y, &t);
        for j in 2..9 {
            assert!((g[j] * scale - 4.0 * u[j].powi(3)).abs() < 1e-12);
        }
    }
}

/// Shifts have the units of time.
#[test]
fn shift_registration_on_an_uneven_grid_with_tiny_steps() {
    let u: Vec<f64> = grid(61).iter().map(|t| 0.4 * t + 0.6 * t * t).collect();
    let mut x = FdMatrix::zeros(4, 61);
    for (i, shift) in [0.04, -0.03, 0.0, 0.02].iter().enumerate() {
        for (j, u) in u.iter().enumerate() {
            x[(i, j)] = (-0.5 * ((u - 0.5 - shift) / 0.12).powi(2)).exp();
        }
    }
    let shifts = |scale: f64| {
        let t: Vec<f64> = u.iter().map(|u| u * scale).collect();
        let mut config = IterativeShiftConfig::default();
        config.tol *= scale;
        iterative_shift_registration(&x, &t, ShiftTemplate::Mean, &config)
            .unwrap()
            .shifts
    };
    let reference = shifts(1.0);
    // 2^-45, so that rounding is the same.
    let scale = 2f64.powi(-45);
    for (a, b) in shifts(scale).iter().zip(&reference) {
        assert!((a / scale - b).abs() < 1e-9, "{} vs {b}", a / scale);
    }
}

#[test]
fn sobolev_score_rejects_an_uneven_grid_with_tiny_steps() {
    let u = [0.0, 1.0, 3.0, 4.0, 5.0];
    let x = curves(3, &u);
    for scale in [1.0, 1e-25] {
        let t = u.map(|u| u * scale);
        let score = sobolev_least_squares_score(&x, &t, 0.1);
        assert_eq!(parameter(score), "argvals", "{scale:e}");
        let even: Vec<f64> = grid(5).iter().map(|t| t * scale).collect();
        assert!(sobolev_least_squares_score(&x, &even, 0.1).is_ok());
    }
}

// ── weights and distances ─────────────────────────────────────────────────────

#[test]
fn user_weights_must_be_finite_and_not_negative() {
    let t = grid(21);
    let x = curves(4, &t);
    let domain = || LpDomain::OneD { argvals: &t };
    for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -1.0] {
        let mut w = vec![1.0; 21];
        w[7] = value;
        for p in [0.5, 1.0, 2.0] {
            assert!(all_nan(lp_self(&x, domain(), p, &w).as_slice()), "{value}");
            assert!(all_nan(lp_cross(&x, &x, domain(), p, &w).as_slice()));
            assert_eq!(parameter(try_lp_self(&x, domain(), p, &w)), "user_weights");
            assert_eq!(
                parameter(try_lp_cross(&x, &x, domain(), p, &w)),
                "user_weights"
            );
        }
        // The sup distance has no weights.
        assert_eq!(
            try_lp_self(&x, domain(), f64::INFINITY, &w).unwrap(),
            lp_self(&x, domain(), f64::INFINITY, &[])
        );
        assert!(all_nan(deriv_self(&x, &t, 0, &w, Dim::One).as_slice()));
        assert_eq!(
            parameter(try_deriv_self(&x, &t, 0, &w, Dim::One)),
            "user_weights"
        );
    }
    // Zero is valid: only the first point counts, with the Simpson weight h / 3.
    let mut w = vec![0.0; 21];
    w[0] = 1.0;
    let d = try_lp_self(&x, domain(), 1.0, &w).unwrap()[(0, 1)];
    let expected = (x[(0, 0)] - x[(1, 0)]).abs() * 0.05 / 3.0;
    assert!((d - expected).abs() < 1e-15);
}

#[test]
fn negative_distances_are_an_error() {
    let n = 6;
    let y: Vec<f64> = (0..n).map(|i| i as f64).collect();
    let mut d: Vec<f64> = (0..n * n)
        .map(|k| ((k / n) as f64 - (k % n) as f64).abs())
        .collect();
    let valid = fregre_np_from_distances(&d, &y, None, 1.0, 0.0).unwrap();
    // The diagonal is not used, and infinity is valid.
    d[0] = -1.0;
    assert_eq!(
        fregre_np_from_distances(&d, &y, None, 1.0, 0.0).unwrap(),
        valid
    );
    d[1] = f64::INFINITY;
    assert!(fregre_np_from_distances(&d, &y, None, 1.0, 0.0).is_ok());
    for value in [-1e-3, f64::NEG_INFINITY] {
        d[1] = value;
        let error = fregre_np_from_distances(&d, &y, None, 1.0, 0.0);
        assert_eq!(parameter(error), "func_dists");
    }
}

// ── repeated points ───────────────────────────────────────────────────────────

#[test]
fn distances_on_grids_without_valid_weights() {
    for t in repeated() {
        let x = curves(4, &t);
        assert!(all_nan(l2_distance_matrix(&x, &t).as_slice()));
        assert_eq!(parameter(try_l2_distance_matrix(&x, &t)), "argvals");
        assert!(all_nan(hshift_self(&x, &t, 3, Dim::One).as_slice()));
        assert!(all_nan(hshift_cross(&x, &x, &t, 3, Dim::One).as_slice()));
        assert_eq!(parameter(try_hshift_self(&x, &t, 3, Dim::One)), "argvals");
        assert_eq!(
            parameter(try_hshift_cross(&x, &x, &t, 3, Dim::One)),
            "argvals"
        );
        for order in [0, 2, 3] {
            assert!(all_nan(deriv_self(&x, &t, order, &[], Dim::One).as_slice()));
            let error = try_deriv_self(&x, &t, order, &[], Dim::One);
            assert_eq!(parameter(error), "argvals");
        }
    }
}

#[test]
fn clustering_on_grids_without_valid_weights() {
    for t in repeated() {
        let x = curves(12, &t);
        let labels: Vec<usize> = (0..12).map(|i| i % 2).collect();
        assert_eq!(parameter(kmeans_fd(&x, &t, 2, 50, 1e-8, 1)), "argvals");
        assert_eq!(
            parameter(fuzzy_cmeans_fd(&x, &t, 2, 2.0, 50, 1e-8, 1)),
            "argvals"
        );
        assert!(all_nan(&silhouette_score(&x, &t, &labels)));
        assert_eq!(parameter(try_silhouette_score(&x, &t, &labels)), "argvals");
        assert!(calinski_harabasz(&x, &t, &labels).is_nan());
        assert_eq!(parameter(try_calinski_harabasz(&x, &t, &labels)), "argvals");
        let mut config = KcfcConfig::default();
        config.k = 2;
        config.ncomp = 1;
        assert_eq!(parameter(kcfc_cluster(&x, &t, &config)), "argvals");
    }
}

#[test]
fn norms_and_medians_on_grids_without_valid_weights() {
    for t in repeated() {
        let x = curves(5, &t);
        let method = NormalizationMethod::CurveLp(2.0);
        assert!(all_nan(normalize_with_argvals(&x, &t, method).as_slice()));
        assert_eq!(
            parameter(try_normalize_with_argvals(&x, &t, method)),
            "argvals"
        );
        // The sup norm does not use the grid.
        let sup = NormalizationMethod::CurveLp(f64::INFINITY);
        assert!(try_normalize_with_argvals(&x, &t, sup).is_ok());
        assert!(all_nan(&geometric_median(&x, &t, None, 50, 1e-8, Dim::One)));
        let error = try_geometric_median(&x, &t, None, 50, 1e-8, Dim::One);
        assert_eq!(parameter(error), "argvals");
    }
}

/// All curves were in one cluster, because the weights were negative.
#[test]
fn kcfc_on_a_decreasing_grid() {
    let t: Vec<f64> = grid(21).into_iter().rev().collect();
    let mut config = KcfcConfig::default();
    config.k = 2;
    config.ncomp = 1;
    assert_eq!(
        parameter(kcfc_cluster(&curves(12, &t), &t, &config)),
        "argvals"
    );
}

/// With an even number of points the trapezoidal rule closes the grid, and a repeated last point has the
/// weight 0: every result is that of the grid without it.
#[test]
fn a_repeated_last_point_with_valid_weights_still_works() {
    let t = grid(21);
    let mut longer = t.clone();
    longer.push(1.0);
    let (x, y) = (curves(12, &t), curves(12, &longer));
    let close = |a: &[f64], b: &[f64]| {
        assert_eq!(a.len(), b.len());
        assert!(a.iter().zip(b).all(|(a, b)| (a - b).abs() < 1e-12));
    };
    close(
        l2_distance_matrix(&x, &t).as_slice(),
        try_l2_distance_matrix(&y, &longer).unwrap().as_slice(),
    );
    close(
        deriv_self(&x, &t, 0, &[], Dim::One).as_slice(),
        try_deriv_self(&y, &longer, 0, &[], Dim::One)
            .unwrap()
            .as_slice(),
    );
    let labels = |x: &FdMatrix, t: &[f64]| kmeans_fd(x, t, 2, 50, 1e-8, 1).unwrap().cluster;
    assert_eq!(labels(&x, &t), labels(&y, &longer));
    close(
        &geometric_median(&x, &t, None, 50, 1e-8, Dim::One),
        &try_geometric_median(&y, &longer, None, 50, 1e-8, Dim::One).unwrap()[..21],
    );
}

/// The distance of the first derivatives converges on grids with a repeated point.
#[test]
fn first_derivatives_with_a_repeated_point_still_work() {
    // f' - g' for f = sin(3 t) and g = t^2
    let n = 100_000;
    let square = |t: f64| (3.0 * (3.0 * t).cos() - 2.0 * t).powi(2);
    let mean = (0..n)
        .map(|i| square((f64::from(i) + 0.5) / f64::from(n)))
        .sum::<f64>()
        / f64::from(n);
    for at in [0, 400, 401, 800] {
        let mut t = grid(801);
        t.insert(at, t[at]);
        let mut x = FdMatrix::zeros(2, t.len());
        for (j, t) in t.iter().enumerate() {
            x[(0, j)] = (3.0 * t).sin();
            x[(1, j)] = t * t;
        }
        let d = try_deriv_self(&x, &t, 1, &[], Dim::One).unwrap()[(0, 1)];
        assert!((d - mean.sqrt()).abs() < 5e-3, "{at}: {d}");
        assert!(try_deriv_self(&x, &t, 2, &[], Dim::One).is_err());
    }
}

// ── anomaly ───────────────────────────────────────────────────────────────────

/// With 5 calibration curves the curve was not flagged, with 30 it was.
#[test]
fn a_test_curve_with_nan_is_an_error() {
    let t = grid(31);
    for n in [5, 30] {
        let calibration = curves(n, &t);
        let mut test = curves(3, &t);
        let mut config = ConformalAnomalyConfig::default();
        config.max_iter = 3;
        assert!(elastic_conformal_anomaly(&calibration, &test, &t, &config).is_ok());
        test[(1, 10)] = f64::NAN;
        let error = elastic_conformal_anomaly(&calibration, &test, &t, &config).unwrap_err();
        assert!(error.to_string().contains("curve 1"), "{error}");
        assert_eq!(parameter::<()>(Err(error)), "test");
    }
}
