//! Limits must not depend on the units of the data: rescaled input gives rescaled results (GH #152).

use fdars_core::boosting_regression::boost_fofr;
use fdars_core::concurrent_regression::concurrent_regression;
use fdars_core::explain::lime_explanation;
use fdars_core::famm::fmm;
use fdars_core::fof_regression::fof_regression;
use fdars_core::fpca_variants::ssvd;
use fdars_core::frechet::{frechet_global_reg, frechet_local_reg};
use fdars_core::function_on_scalar::fosr;
use fdars_core::helpers::gaussian_kernel;
use fdars_core::irreg_fdata::{
    cov_irreg, face_covariance, mean_irreg, mface_covariance, IrregFdata, KernelType,
};
use fdars_core::matrix::FdMatrix;
use fdars_core::scalar_on_function::*;
use fdars_core::smooth_basis::BasisType;

const SCALES: [f64; 2] = [1e-6, 1e6];

/// Deterministic values in (-1, 1) without structure.
fn noise(i: usize, k: usize) -> f64 {
    let v = ((i * 97 + k * 389 + 1) as f64 * 12.9898).sin() * 43758.5453;
    2.0 * (v - v.floor()) - 1.0
}

struct Sample {
    t: Vec<f64>,
    x: FdMatrix,
    y: Vec<f64>,
    z: FdMatrix,
    curves: FdMatrix,
}

/// `n` curves on `m` points spanning six functions, two covariates and responses that depend on them.
fn sample(n: usize, m: usize) -> Sample {
    let t: Vec<f64> = (0..m).map(|j| j as f64 / (m - 1) as f64).collect();
    let mut x = FdMatrix::zeros(n, m);
    let mut z = FdMatrix::zeros(n, 2);
    let mut curves = FdMatrix::zeros(n, m);
    let mut y = vec![0.0; n];
    for i in 0..n {
        z[(i, 0)] = 2.0 + noise(i, 10);
        z[(i, 1)] = noise(i, 11);
        for (j, &s) in t.iter().enumerate() {
            x[(i, j)] = (0..6)
                .map(|k| noise(i, k) * ((k + 1) as f64 * 1.7 * s + k as f64).sin())
                .sum();
            curves[(i, j)] = x[(i, j)] * (1.0 + s) + z[(i, 0)] * s + 0.1 * noise(i, 20 + j);
        }
        y[i] = 3.0 + noise(i, 0) - 2.0 * noise(i, 1) + 0.5 * z[(i, 1)] + 0.2 * noise(i, 12);
    }
    Sample { t, x, y, z, curves }
}

fn scaled(x: &FdMatrix, c: f64) -> FdMatrix {
    let values = x.as_slice().iter().map(|v| v * c).collect();
    FdMatrix::from_column_major(values, x.nrows(), x.ncols()).unwrap()
}

fn scaled_vec(x: &[f64], c: f64) -> Vec<f64> {
    x.iter().map(|v| v * c).collect()
}

/// `b = factor * a` up to `tolerance` times the largest value.
#[track_caller]
fn assert_scaled(a: &[f64], b: &[f64], factor: f64, tolerance: f64) {
    assert_eq!(a.len(), b.len());
    let size = a.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    for (p, q) in a.iter().zip(b) {
        let same_nan = p.is_nan() && q.is_nan();
        assert!(
            same_nan || (p - q / factor).abs() <= tolerance * size,
            "{p} and {q} / {factor}"
        );
    }
}

#[test]
fn fpc_regression_does_not_depend_on_units() {
    let s = sample(12, 25);
    let base = fregre_lm(&s.x, &s.y, None, 5).unwrap();
    let s2 = sample(30, 25);
    let with_z = fregre_lm(&s2.x, &s2.y, Some(&s2.z), 4).unwrap();
    for c in SCALES {
        let fit = fregre_lm(&scaled(&s.x, c), &s.y, None, 5).unwrap();
        assert_scaled(&base.fitted_values, &fit.fitted_values, 1.0, 1e-9);
        assert_scaled(&base.beta_t, &fit.beta_t, 1.0 / c, 1e-9);
        assert_scaled(&base.beta_se, &fit.beta_se, 1.0 / c, 1e-9);
        let fit = fregre_lm(&s.x, &scaled_vec(&s.y, c), None, 5).unwrap();
        assert_scaled(&base.fitted_values, &fit.fitted_values, c, 1e-9);
        let fit = fregre_lm(&s2.x, &s2.y, Some(&scaled(&s2.z, c)), 4).unwrap();
        assert_scaled(&with_z.fitted_values, &fit.fitted_values, 1.0, 1e-9);
        assert_scaled(&with_z.gamma, &fit.gamma, 1.0 / c, 1e-9);
    }
}

#[test]
fn robust_and_multi_predictor_regression_do_not_depend_on_units() {
    let s = sample(30, 25);
    let huber = fregre_huber(&s.x, &s.y, Some(&s.z), 4, 1.345).unwrap();
    let l1 = fregre_l1(&s.x, &s.y, Some(&s.z), 4).unwrap();
    let multi = |x: &FdMatrix, z: &FdMatrix| {
        fregre_lm_multi(&[(x, &s.t, 3), (&s.curves, &s.t, 2)], &s.y, Some(z)).unwrap()
    };
    let both = multi(&s.x, &s.z);
    for c in SCALES {
        let (x, z) = (scaled(&s.x, c), scaled(&s.z, c));
        let fit = fregre_huber(&x, &s.y, Some(&z), 4, 1.345).unwrap();
        assert_scaled(&huber.fitted_values, &fit.fitted_values, 1.0, 1e-4);
        assert!(fregre_l1(&x, &s.y, Some(&z), 4).is_ok());
        let fit = multi(&x, &z);
        assert_scaled(&both.fitted_values, &fit.fitted_values, 1.0, 1e-9);
        // Least absolute deviations in other units of y: IRLS starts and stops at the same places.
        let fit = fregre_l1(&s.x, &scaled_vec(&s.y, c), Some(&s.z), 4).unwrap();
        assert_scaled(&l1.fitted_values, &fit.fitted_values, c, 1e-4);
    }
}

#[test]
fn a_singular_design_is_an_error_in_all_units() {
    let s = sample(20, 25);
    // Two functions and the mean: a third component does not exist.
    let mut flat = FdMatrix::zeros(20, 25);
    let mut twice = FdMatrix::zeros(20, 2);
    for i in 0..20 {
        for (j, &t) in s.t.iter().enumerate() {
            flat[(i, j)] = 5.0 + noise(i, 0) * (3.0 * t).sin() + noise(i, 1) * (3.0 * t).cos();
        }
        twice[(i, 0)] = s.z[(i, 0)];
        twice[(i, 1)] = 3.0 * s.z[(i, 0)] - 1.0;
    }
    for c in [1e-6, 1.0, 1e6] {
        let x = scaled(&flat, c);
        assert!(fregre_lm(&x, &s.y, None, 2).is_ok(), "{c}");
        assert!(fregre_lm(&x, &s.y, None, 3).is_err(), "{c}");
        assert!(fregre_huber(&x, &s.y, None, 3, 1.345).is_err(), "{c}");
        assert!(
            fregre_lm_multi(&[(&x, &s.t, 3)], &s.y, None).is_err(),
            "{c}"
        );
        let z = scaled(&twice, c);
        assert!(fregre_lm(&s.x, &s.y, Some(&z), 2).is_err(), "{c}");
        assert!(fosr(&s.curves, &z, 0.0).is_err(), "{c}");
        assert!(fosr(&s.curves, &scaled(&s.z, c), 0.0).is_ok(), "{c}");
    }
}

#[test]
fn concurrent_regression_does_not_depend_on_units() {
    let s = sample(30, 21);
    let other = FdMatrix::from_column_major(
        (0..30 * 21)
            .map(|k| noise(k % 30, 40) + (k / 30) as f64 * 0.1 * noise(k % 30, 41))
            .collect(),
        30,
        21,
    )
    .unwrap();
    let run = |y: &FdMatrix, x: FdMatrix| {
        concurrent_regression(y, &[x, other.clone()], Some(&s.t), 0.1, "gaussian").unwrap()
    };
    let base = run(&s.curves, s.x.clone());
    for c in SCALES {
        let fit = run(&s.curves, scaled(&s.x, c));
        assert_scaled(base.fitted.as_slice(), fit.fitted.as_slice(), 1.0, 1e-8);
        let fit = run(&scaled(&s.curves, c), s.x.clone());
        assert_scaled(base.fitted.as_slice(), fit.fitted.as_slice(), c, 1e-8);
    }
}

#[test]
fn basis_regression_does_not_depend_on_units() {
    let s = sample(40, 31);
    let run = |x: &FdMatrix, y: &[f64]| {
        let basis = BasisType::Bspline { order: 4 };
        fregre_basis_cv(x, y, &s.t, 4, Some(&[0.0]), 6, &basis).unwrap()
    };
    let base = run(&s.x, &s.y).cv_errors;
    for c in SCALES {
        assert_scaled(&base, &run(&scaled(&s.x, c), &s.y).cv_errors, 1.0, 1e-6);
        let errors = run(&s.x, &scaled_vec(&s.y, c)).cv_errors;
        assert_scaled(&base, &errors, c * c, 1e-6);
    }
}

#[test]
fn gaussian_kernel_depends_on_the_ratio_only() {
    for c in [1e-20, 1e-200, 1e-6, 1e6] {
        let k = gaussian_kernel(1.5 * c, c);
        assert!((k - (-1.125_f64).exp()).abs() < 1e-15, "{c}: {k}");
    }
    assert_eq!(gaussian_kernel(1.0, 0.0), 0.0);
    assert_eq!(gaussian_kernel(1.0, -1.0), 0.0);
}

#[test]
fn kernel_regression_does_not_depend_on_units() {
    let s = sample(30, 25);
    let base = fregre_np_mixed(&s.x, &s.y, &s.t, Some(&s.z), 0.0, 0.0).unwrap();
    for c in [1e-6, 1e6, 1e-17] {
        let (x, z) = (scaled(&s.x, c), scaled(&s.z, c));
        let fit = fregre_np_mixed(&x, &s.y, &s.t, Some(&z), 0.0, 0.0).unwrap();
        assert_scaled(&base.fitted_values, &fit.fitted_values, 1.0, 1e-9);
    }
}

#[test]
fn covariance_smoothing_does_not_depend_on_the_units_of_the_grid() {
    let s = sample(20, 21);
    let base = ssvd(&s.x, 3, &s.t, 0.05).unwrap();
    for c in [1e-6, 1e6, 1e-10] {
        let fit = ssvd(&s.x, 3, &scaled_vec(&s.t, c), 0.05 * c).unwrap();
        let (a, b) = (&base.singular_values, &fit.singular_values);
        assert_scaled(a, b, c.sqrt(), 1e-9);
    }
}

#[test]
fn history_index_does_not_depend_on_units() {
    let s = sample(30, 25);
    let mut config = HistoryIndexConfig::default();
    config.window = 0.5;
    config.n_lags = 8;
    let base = history_index(&s.x, &s.y, &s.t, &config).unwrap();
    for c in [1e-6, 1e6, 1e-9] {
        let fit = history_index(&scaled(&s.x, c), &s.y, &s.t, &config).unwrap();
        assert_scaled(&base.fitted_values, &fit.fitted_values, 1.0, 1e-8);
        assert_scaled(&base.gamma, &fit.gamma, 1.0, 1e-8);
        let fit = history_index(&s.x, &scaled_vec(&s.y, c), &s.t, &config).unwrap();
        assert_scaled(&base.fitted_values, &fit.fitted_values, c, 1e-8);
    }
    let constant = history_index(&s.x, &[4.2; 30], &s.t, &config).unwrap();
    assert_scaled(&[4.2; 30], &constant.fitted_values, 1.0, 1e-12);
}

fn irregular() -> IrregFdata {
    let points = vec![
        vec![0.0, 0.1, 0.25],
        vec![0.05, 0.2, 0.2995],
        vec![0.0, 0.3],
    ];
    let values = vec![vec![1.0, 2.0, 4.0], vec![2.0, 1.0, -1.0], vec![0.5, 3.0]];
    IrregFdata::from_lists(&points, &values)
}

/// Weights relative to the largest one, computed directly.
fn reference_mean(ifd: &IrregFdata, t: f64, h: f64) -> f64 {
    let half: Vec<f64> = ifd
        .argvals
        .iter()
        .map(|x| 0.5 * ((x - t) / h).powi(2))
        .collect();
    let nearest = half.iter().copied().fold(f64::INFINITY, f64::min);
    let weights: Vec<f64> = half.iter().map(|d| (nearest - d).exp()).collect();
    let sum: f64 = weights.iter().zip(&ifd.values).map(|(w, v)| w * v).sum();
    sum / weights.iter().sum::<f64>()
}

#[test]
fn small_weights_of_irregular_data_keep_their_digits() {
    let ifd = irregular();
    // The nearest point is 37 to 38.5 bandwidths away, where the weights are subnormal.
    let h = 0.05;
    for distance in [30.0, 37.8, 38.2, 38.4] {
        let t = 0.3 + distance * h;
        let mean = mean_irreg(&ifd, &[t], h, KernelType::Gaussian)[0];
        assert!(
            (mean - reference_mean(&ifd, t, h)).abs() < 1e-9,
            "{distance}: {mean}"
        );
    }
    // Pairs at such a distance: the covariance is that of the nearest pairs.
    let far = 0.3 + 27.0 * h;
    let mean = mean_irreg(&ifd, &ifd.argvals, h, KernelType::Gaussian);
    let (mut weights, mut products) = (0.0, 0.0);
    for i in 0..3 {
        let curve = ifd.offsets[i]..ifd.offsets[i + 1];
        for a in curve.clone() {
            for b in curve.clone() {
                let half = |k: usize| 0.5 * ((ifd.argvals[k] - far) / h).powi(2);
                let w = (27.0_f64.powi(2) - half(a) - half(b)).exp();
                weights += w;
                products += w * (ifd.values[a] - mean[a]) * (ifd.values[b] - mean[b]);
            }
        }
    }
    let cov = cov_irreg(&ifd, &[far], &[far], h)[(0, 0)];
    assert!((cov - products / weights).abs() < 1e-9, "{cov}");
    let grid = [0.0, far];
    let direct = cov_irreg(&ifd, &grid, &grid, h);
    assert!((direct[(1, 1)] - products / weights).abs() < 1e-9);
    // No data within reach: still NaN, as PACE and FACE need it.
    let none = 0.3 + 60.0 * h;
    assert!(mean_irreg(&ifd, &[none], h, KernelType::Gaussian)[0].is_nan());
    assert!(cov_irreg(&ifd, &[none], &[none], h)[(0, 0)].is_nan());
    assert!(face_covariance(&ifd, &[0.0, 0.1, none], h).is_err());
    let grids = [vec![0.0, 0.1, none], vec![0.0, 0.1, none]];
    assert!(mface_covariance(&[ifd.clone(), ifd], &grids, h).is_err());
}

#[test]
fn irregular_smoothers_do_not_depend_on_the_units_of_time() {
    let ifd = irregular();
    let grid = [0.0, 0.1, 0.2, 0.3];
    let mean = mean_irreg(&ifd, &grid, 0.05, KernelType::Gaussian);
    let cov = cov_irreg(&ifd, &grid, &grid, 0.05);
    for c in SCALES {
        let mut other = ifd.clone();
        other.argvals.iter_mut().for_each(|t| *t *= c);
        let g = scaled_vec(&grid, c);
        let m = mean_irreg(&other, &g, 0.05 * c, KernelType::Gaussian);
        assert_scaled(&mean, &m, 1.0, 1e-9);
        let v = cov_irreg(&other, &g, &g, 0.05 * c);
        assert_scaled(cov.as_slice(), v.as_slice(), 1.0, 1e-9);
    }
}

#[test]
fn frechet_regression_does_not_depend_on_units() {
    let s = sample(40, 41);
    let mut densities = FdMatrix::zeros(40, 41);
    for i in 0..40 {
        for (j, t) in s.t.iter().enumerate() {
            densities[(i, j)] = 1.0 + 0.4 * s.z[(i, 1)] * (6.0 * t).sin();
        }
    }
    let global = frechet_global_reg(&s.z, &densities, &s.t, &s.z).unwrap();
    let local = frechet_local_reg(&s.z, &densities, &s.t, &s.z, 0.8).unwrap();
    for c in SCALES {
        let z = scaled(&s.z, c);
        let fit = frechet_global_reg(&z, &densities, &s.t, &z).unwrap();
        let (a, b) = (&global.predicted, &fit.predicted);
        assert_scaled(a.as_slice(), b.as_slice(), 1.0, 1e-4);
        let fit = frechet_local_reg(&z, &densities, &s.t, &z, 0.8 * c).unwrap();
        let (a, b) = (&local.predicted, &fit.predicted);
        assert_scaled(a.as_slice(), b.as_slice(), 1.0, 1e-4);
    }
}

#[test]
fn function_on_function_regression_does_not_depend_on_units() {
    let s = sample(30, 25);
    let fof = fof_regression(&s.x, &s.curves, &s.t, &s.t, 3, 3).unwrap();
    let boost =
        |x: &FdMatrix| boost_fofr(&[x], &[&s.t], &s.curves, &s.t, &Default::default()).unwrap();
    let boosted = boost(&s.x);
    for c in SCALES {
        let x = scaled(&s.x, c);
        let fit = fof_regression(&x, &s.curves, &s.t, &s.t, 3, 3).unwrap();
        assert_scaled(fof.fitted.as_slice(), fit.fitted.as_slice(), 1.0, 1e-8);
        let fit = boost(&x);
        assert_scaled(boosted.fitted.as_slice(), fit.fitted.as_slice(), 1.0, 1e-6);
    }
}

#[test]
fn mixed_model_and_lime_do_not_depend_on_units() {
    let s = sample(30, 25);
    let subjects: Vec<usize> = (0..30).map(|i| i / 3).collect();
    let base = fmm(&s.curves, &subjects, Some(&s.z), 2).unwrap();
    let lm = fregre_lm(&s.x, &s.y, None, 3).unwrap();
    let lime = lime_explanation(&lm, &s.x, None, 1, 200, 1.0, 1).unwrap();
    for c in SCALES {
        let fit = fmm(&s.curves, &subjects, Some(&scaled(&s.z, c)), 2).unwrap();
        assert_scaled(base.fitted.as_slice(), fit.fitted.as_slice(), 1.0, 1e-6);
        let fit = fmm(&scaled(&s.curves, c), &subjects, Some(&s.z), 2).unwrap();
        assert_scaled(base.fitted.as_slice(), fit.fitted.as_slice(), c, 1e-6);
        assert_scaled(&base.sigma2_u, &fit.sigma2_u, c * c, 1e-6);
        let x = scaled(&s.x, c);
        let lm = fregre_lm(&x, &s.y, None, 3).unwrap();
        // The kernel width is in the units of the scores.
        let other = lime_explanation(&lm, &x, None, 1, 200, c, 1).unwrap();
        assert_scaled(&lime.attributions, &other.attributions, 1.0 / c, 1e-6);
    }
}
