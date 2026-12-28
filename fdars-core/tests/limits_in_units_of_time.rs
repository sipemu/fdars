//! Results that do not depend on the unit of time, and input that was accepted or rejected without a clear
//! reason (GH #149).

use fdars_core::classification::kernel_classify_from_distances;
use fdars_core::clustering_advanced::{funfem_cluster, FunFemConfig};
use fdars_core::conformal::{
    partial_conformal_fit_with_template, partial_conformal_predict, PartialConformalConfig,
};
use fdars_core::covariance::{covariance_matrix, CovKernel};
use fdars_core::error::FdarError;
use fdars_core::helpers::{gradient, linear_interp};
use fdars_core::landmark::landmark_register;
use fdars_core::matrix::FdMatrix;
use fdars_core::seasonal::{
    autoperiod, detect_amplitude_modulation, detect_amplitude_modulation_wavelet,
    estimate_period_acf, estimate_period_fft, estimate_period_regression, lomb_scargle, sazed,
};
use std::f64::consts::PI;

/// Powers of 2, so that the results only differ by the factor, without rounding. The first is the reference.
const EXPONENTS: [i32; 7] = [0, -20, -40, -55, -80, 52, 100];

const M: usize = 201;

fn same_at_all_scales(name: &str, f: impl Fn(f64) -> Vec<f64>) -> Vec<f64> {
    let reference = f(1.0);
    assert!(
        reference.iter().all(|v| v.is_finite()),
        "{name}: {reference:?}"
    );
    for k in EXPONENTS {
        let result = f(2f64.powi(k));
        assert_eq!(result, reference, "{name}, unit 2^{k}");
    }
    reference
}

fn times(scale: f64) -> Vec<f64> {
    (0..M).map(|j| j as f64 / 20.0 * scale).collect()
}

/// A sine wave with period 1.25, a growing amplitude and a trend.
fn series() -> Vec<f64> {
    (0..M)
        .map(|j| {
            let t = j as f64 / 20.0;
            (1.0 + 0.15 * t) * (2.0 * PI * t / 1.25).sin() + 0.8 * t + 0.1 * (7.3 * t).cos()
        })
        .collect()
}

#[test]
fn lomb_scargle_in_any_unit() {
    let y: Vec<f64> = (0..M).map(|j| (2.0 * PI * j as f64 / 25.0).sin()).collect();
    let peak = same_at_all_scales("lomb_scargle", |s| {
        let r = lomb_scargle(&times(s), &y, None, None, None);
        vec![r.peak_period / s, r.peak_power]
    });
    assert!((peak[0] - 1.25).abs() < 1e-6);
}

#[test]
fn periods_in_any_unit() {
    let y = series();
    let x = FdMatrix::from_column_major(y.clone(), 1, M).unwrap();
    same_at_all_scales("fft", |s| {
        let r = estimate_period_fft(&x, &times(s));
        vec![r.period / s, r.frequency * s]
    });
    same_at_all_scales("acf", |s| {
        let r = estimate_period_acf(&y, 1, M, &times(s), 100);
        vec![r.period / s, r.frequency * s]
    });
    same_at_all_scales("regression", |s| {
        let r = estimate_period_regression(&y, 1, M, &times(s), 0.5 * s, 3.0 * s, 100, 3);
        vec![r.period / s, r.frequency * s]
    });
    same_at_all_scales("sazed", |s| {
        let r = sazed(&y, &times(s), None);
        vec![r.period / s, r.confidence, r.component_periods.spectral / s]
    });
    let period = same_at_all_scales("autoperiod", |s| {
        let r = autoperiod(&y, &times(s), None, None);
        vec![r.period / s, r.confidence]
    });
    assert!((period[0] - 1.25).abs() < 0.01);
}

#[test]
fn amplitude_trends_in_any_unit() {
    let x = FdMatrix::from_column_major(series(), 1, M).unwrap();
    let trend = same_at_all_scales("amplitude trend", |s| {
        vec![detect_amplitude_modulation(&x, &times(s), 1.25 * s, 0.1, 0.1).amplitude_trend]
    });
    assert!(trend[0] > 0.1);
    // The size of the wavelet coefficients depends on the unit and has a limit of its own.
    let wavelet = |s: f64| {
        detect_amplitude_modulation_wavelet(&x, &times(s), 1.25 * s, 0.1, 0.1).amplitude_trend
    };
    assert!(wavelet(1.0) > 0.1);
    // The coefficients are divided by the square root of the scale. That is no power of 2 for an odd exponent, so
    // the results differ by rounding.
    for k in [-20, -40, -55, 52] {
        let ratio = wavelet(2f64.powi(k)) / wavelet(1.0);
        assert!((ratio - 1.0).abs() < 1e-12, "unit 2^{k}: {ratio}");
    }
}

#[test]
fn landmarks_in_any_unit() {
    let mut x = FdMatrix::zeros(2, 101);
    for j in 0..101 {
        for (i, center) in [40.0, 60.0].into_iter().enumerate() {
            x[(i, j)] = (-0.5 * ((j as f64 - center) / 10.0).powi(2)).exp();
        }
    }
    let values = same_at_all_scales("landmarks", |s| {
        let t: Vec<f64> = (0..101).map(|j| j as f64 / 64.0 * s).collect();
        let marks = [vec![0.625 * s], vec![0.9375 * s]];
        let r = landmark_register(&x, &t, &marks, Some(&[0.78125 * s]));
        let mut values = r.registered.as_slice().to_vec();
        values.extend(r.gammas.as_slice().iter().map(|g| g / s));
        values
    });
    // Both maxima are at the target, point 50.
    assert!((values[100] - 1.0).abs() < 1e-9 && (values[101] - 1.0).abs() < 1e-9);
}

#[test]
fn covariances_in_any_unit() {
    let kernels = |s: f64| {
        let matern = |nu| CovKernel::Matern {
            length_scale: 0.5 * s,
            variance: 2.0,
            nu,
        };
        [matern(0.5), matern(1.5), matern(0.8)]
    };
    for k in 0..3 {
        let cov = same_at_all_scales("covariance", |s| {
            let t = [0.0, 0.25, 0.5, 1.0].map(|t| t * s);
            covariance_matrix(&kernels(s)[k], &t).unwrap().into_vec()
        });
        assert_eq!(cov[0], 2.0);
        assert!(cov[1] < 1.6);
    }
}

/// The same grid point can round to 2e-16 on one grid and to 0 on another.
#[test]
fn covariances_of_points_that_differ_by_rounding() {
    let zero = 0.3 - (0.1 + 0.2) + f64::EPSILON;
    assert!(zero > 1e-16 && zero < 3e-16);
    let white = CovKernel::WhiteNoise { variance: 2.0 };
    for (s, t) in [(0.0, zero), (0.0, -zero), (0.1 + 0.2, 0.3), (0.5, 0.5)] {
        assert_eq!(white.eval(s, t), 2.0);
        assert_eq!(white.eval(t, s), 2.0);
    }
    assert_eq!(white.eval(0.0, 1e-14), 0.0);
    // Matern has a unit, the length scale, and is continuous: the value is that of the same point up to
    // rounding.
    for nu in [0.5, 0.8, 1.5, 2.5] {
        let matern = CovKernel::Matern {
            length_scale: 0.5,
            variance: 2.0,
            nu,
        };
        assert_eq!(matern.eval(0.0, zero), 2.0, "{nu}");
    }
}

/// Products of steps are 0 below 1e-154 and infinite above 1e154.
#[test]
fn gradient_of_a_line_with_extreme_steps() {
    for exponent in [-307, -300, -200, -160, 160, 200, 300] {
        let scale = 10f64.powi(exponent);
        let t = [0.0, 1.0, 3.0, 4.0, 4.5].map(|t| t * scale);
        let y = [0.0, 1.0, 3.0, 4.0, 4.5].map(|y| y * 1e-3);
        for g in gradient(&y, &t) {
            assert!((g * scale / 1e-3 - 1.0).abs() < 1e-12, "1e{exponent}: {g}");
        }
    }
}

/// Rapid falls of the squared root slope gave warps that go back by up to 0.01.
#[test]
fn accepted_warps_of_the_phase_set_never_decrease() {
    let m = 31;
    let t: Vec<f64> = (0..m).map(|j| j as f64 / 30.0).collect();
    let bump = |t: f64, c: f64| (-0.5 * ((t - c) / 0.07).powi(2)).exp();
    let template: Vec<f64> = t
        .iter()
        .map(|&t| bump(t, 0.3) + 0.8 * bump(t, 0.7))
        .collect();
    for steepness in [3.0, 8.0] {
        let mut x = FdMatrix::zeros(14, m);
        for i in 0..14 {
            let a = steepness * (2.0 * i as f64 / 13.0 - 1.0);
            for j in 0..m {
                let warped = ((a * t[j]).exp() - 1.0) / (a.exp() - 1.0);
                x[(i, j)] = linear_interp(&t, &template, warped);
            }
        }
        let mut config = PartialConformalConfig::default();
        config.alpha = 0.2;
        let model = partial_conformal_fit_with_template(&x, &t, &template, &config).unwrap();
        let prediction = partial_conformal_predict(&model, &x.row(3)[..15], &config).unwrap();
        let warps = &prediction.phase_accepted;
        assert!(warps.nrows() > 100);
        for i in 0..warps.nrows() {
            let warp = warps.row(i);
            assert!(warp.windows(2).all(|w| w[1] >= w[0]), "warp {i}: {warp:?}");
            assert_eq!(warp[0], 0.0);
            assert!((warp[m - 1] - 1.0).abs() < 1e-12, "{}", warp[m - 1]);
        }
    }
}

fn invalid_parameter<T: std::fmt::Debug>(result: Result<T, FdarError>) -> &'static str {
    match result.unwrap_err() {
        FdarError::InvalidParameter { parameter, .. } => parameter,
        other => panic!("{other}"),
    }
}

#[test]
fn kernel_classification_rejects_negative_distances() {
    let n = 8;
    let y: Vec<usize> = (0..n).map(|i| i / 4).collect();
    let mut d: Vec<f64> = (0..n * n)
        .map(|k| ((k / n) as f64 - (k % n) as f64).abs())
        .collect();
    let valid = kernel_classify_from_distances(&d, &y, None, 1.0, 0.0).unwrap();
    // The diagonal is not used.
    d[0] = -1.0;
    assert_eq!(
        kernel_classify_from_distances(&d, &y, None, 1.0, 0.0).unwrap(),
        valid
    );
    d[1] = -1.0;
    let error = kernel_classify_from_distances(&d, &y, None, 1.0, 0.0);
    assert_eq!(invalid_parameter(error), "func_dists");
}

#[test]
fn funfem_names_the_grid_if_a_point_is_repeated() {
    let mut t: Vec<f64> = (0..21).map(|j| j as f64 / 20.0).collect();
    t.insert(10, t[10]);
    let mut x = FdMatrix::zeros(12, 22);
    for i in 0..12 {
        for j in 0..22 {
            x[(i, j)] = (i % 2) as f64 * 1.5 + (3.0 * t[j] + 0.1 * i as f64).sin();
        }
    }
    let mut config = FunFemConfig::default();
    config.k = 2;
    config.ncomp = 1;
    assert_eq!(
        invalid_parameter(funfem_cluster(&x, &t, &config)),
        "argvals"
    );
}
