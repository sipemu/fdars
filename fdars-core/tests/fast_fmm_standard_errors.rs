//! Standard errors of `fast_fmm` with the smoothing and the variance between subjects (GH #173).

use fdars_core::famm::{fast_fmm, fast_fmm_with_argvals, FastFmmConfig, FastFmmResult};
use fdars_core::matrix::FdMatrix;
use nalgebra::{DMatrix, DVector};
use rand::prelude::*;

const M: usize = 21;

fn normal(rng: &mut StdRng) -> f64 {
    // Sum of 12 uniform numbers.
    (0..12).map(|_| rng.gen::<f64>()).sum::<f64>() - 6.0
}

/// 4 curves of each subject, covariates 1, one value per subject and one per curve.
fn design(subjects: usize) -> (Vec<usize>, FdMatrix) {
    let mut rng = StdRng::seed_from_u64(1);
    let n = 4 * subjects;
    let mut x = FdMatrix::zeros(n, 3);
    let mut of_subject = 0.0;
    for i in 0..n {
        if i % 4 == 0 {
            of_subject = normal(&mut rng);
        }
        x[(i, 0)] = 1.0;
        x[(i, 1)] = of_subject;
        x[(i, 2)] = normal(&mut rng);
    }
    ((0..n).map(|i| i / 4).collect(), x)
}

/// Curves without an effect: a random level of each subject with variance 1 and independent errors with variance 1.
fn noise(subjects: usize, rng: &mut StdRng) -> FdMatrix {
    let levels: Vec<f64> = (0..subjects).map(|_| normal(rng)).collect();
    let mut y = FdMatrix::zeros(4 * subjects, M);
    for i in 0..4 * subjects {
        for j in 0..M {
            y[(i, j)] = levels[i / 4] + normal(rng);
        }
    }
    y
}

fn config(window: usize) -> FastFmmConfig {
    FastFmmConfig {
        smooth_window: window,
        ..FastFmmConfig::default()
    }
}

/// Generalised least squares with the dense covariance matrix of the curves in `keep`.
fn gls(y: &[f64], x: &FdMatrix, ids: &[usize], keep: &[usize], su: f64, se: f64) -> DVector<f64> {
    let k = keep.len();
    let v = DMatrix::from_fn(k, k, |a, b| {
        let same_subject = if ids[keep[a]] == ids[keep[b]] {
            su
        } else {
            0.0
        };
        same_subject + if a == b { se } else { 0.0 }
    });
    let x = DMatrix::from_fn(k, 3, |a, c| x[(keep[a], c)]);
    let y = DVector::from_fn(k, |a, _| y[keep[a]]);
    let vx = v.lu().solve(&x).unwrap();
    (vx.transpose() * &x)
        .lu()
        .solve(&(vx.transpose() * y))
        .unwrap()
}

/// Every subject left out by hand, with dense matrices and the running mean written out.
#[test]
fn standard_errors_are_those_of_the_jackknife_over_subjects() {
    let subjects = 9;
    let (ids, x) = design(subjects);
    let y = noise(subjects, &mut StdRng::seed_from_u64(2));
    let fit = fast_fmm(&y, &ids, Some(&x), &config(5)).unwrap();
    let raw = |left_out: usize| -> Vec<DVector<f64>> {
        let keep: Vec<usize> = (0..36).filter(|&i| ids[i] != left_out).collect();
        (0..M)
            .map(|t| {
                gls(
                    y.column(t),
                    &x,
                    &ids,
                    &keep,
                    fit.sigma2_u[t],
                    fit.sigma2_eps[t],
                )
            })
            .collect()
    };
    let coefficients: Vec<_> = (0..subjects).map(raw).collect();
    let robust = fit.robust.as_ref().unwrap();
    assert_eq!(robust.df, 8);
    for t in 0..M {
        let window = t.saturating_sub(2)..(t + 3).min(M);
        for j in 0..3 {
            let smoothed: Vec<f64> = coefficients
                .iter()
                .map(|c| window.clone().map(|s| c[s][j]).sum::<f64>() / window.len() as f64)
                .collect();
            let mean = smoothed.iter().sum::<f64>() / 9.0;
            let squares: f64 = smoothed.iter().map(|v| (v - mean).powi(2)).sum();
            let expected = (squares * 8.0 / 9.0).sqrt();
            let se = robust.standard_errors[(j, t)];
            assert!(
                (se / expected - 1.0).abs() < 1e-7,
                "{t} {j}: {se} {expected}"
            );
            let statistic = fit.beta_matrix[(j, t)] / se;
            assert!((robust.t_stats[(j, t)] - statistic).abs() < 1e-12);
        }
    }
}

/// `2 * pt(-2.306004135, 8)` in R is 0.05.
#[test]
fn p_values_use_the_t_distribution() {
    let (ids, x) = design(9);
    let y = noise(9, &mut StdRng::seed_from_u64(3));
    let fit = fast_fmm(&y, &ids, Some(&x), &config(3)).unwrap();
    let robust = fit.robust.unwrap();
    for (t, p) in robust
        .t_stats
        .as_slice()
        .iter()
        .zip(robust.p_values.as_slice())
    {
        assert_eq!(t.abs() > 2.306_004_135, *p < 0.05, "{t} {p}");
        assert!((0.0..=1.0).contains(p));
    }
}

/// Mean standard error over the true standard deviation of the coefficients at the middle, and the share of p-values
/// below 0.05, for each covariate.
fn simulate(fit: impl Fn(&FdMatrix) -> FastFmmResult, robust: bool) -> Vec<(f64, f64)> {
    let mut rng = StdRng::seed_from_u64(4);
    let (runs, middle) = (300, M / 2);
    let mut seen = [(0.0, 0.0, 0.0); 3];
    for _ in 0..runs {
        let r = fit(&noise(25, &mut rng));
        for (j, s) in seen.iter_mut().enumerate() {
            let beta = r.beta_matrix[(j, middle)];
            let of_robust = r.robust.as_ref().unwrap();
            let (se, p) = if robust {
                (
                    of_robust.standard_errors[(j, middle)],
                    of_robust.p_values[(j, middle)],
                )
            } else {
                (beta / r.t_stats[(j, middle)], r.p_values[(j, middle)])
            };
            *s = (
                s.0 + beta * beta,
                s.1 + se,
                s.2 + f64::from(u8::from(p < 0.05)),
            );
        }
    }
    let runs = f64::from(runs);
    let ratio = |s: &(f64, f64, f64)| (s.1 / runs / (s.0 / runs).sqrt(), s.2 / runs);
    seen.iter().map(ratio).collect()
}

#[test]
fn standard_errors_match_the_spread_of_the_coefficients() {
    let (ids, x) = design(25);
    let t: Vec<f64> = (0..M).map(|j| j as f64 / 20.0).collect();
    let points = |y: &FdMatrix| fast_fmm(y, &ids, Some(&x), &config(5)).unwrap();
    let width = |y: &FdMatrix| {
        fast_fmm_with_argvals(y, &ids, &t, Some(&x), 0.25, &FastFmmConfig::default()).unwrap()
    };
    for result in [simulate(points, true), simulate(width, true)] {
        for (ratio, below) in result {
            assert!((0.85..1.2).contains(&ratio), "{ratio}");
            assert!((0.01..0.1).contains(&below), "{below}");
        }
    }
    // What the documentation says about `t_stats` and `p_values`.
    let old = simulate(points, false);
    assert!(
        old[0].0 < 0.65 && old[1].0 < 0.65 && old[0].1 > 0.2,
        "{old:?}"
    );
    assert!(old[2].0 > 1.6 && old[2].1 < 0.01, "{old:?}");
}

#[test]
fn no_robust_inference_without_covariates_subjects_or_request() {
    let (ids, x) = design(6);
    let y = noise(6, &mut StdRng::seed_from_u64(5));
    let off = FastFmmConfig {
        compute_inference: false,
        ..config(3)
    };
    assert_eq!(fast_fmm(&y, &ids, Some(&x), &off).unwrap().robust, None);
    assert_eq!(fast_fmm(&y, &ids, None, &config(3)).unwrap().robust, None);
    assert_eq!(
        fast_fmm(&y, &[7; 24], Some(&x), &config(3)).unwrap().robust,
        None
    );
}

/// A covariate that is not 0 for one subject only: without this subject its effect is unknown.
#[test]
fn an_effect_seen_in_one_subject_only_has_no_standard_error() {
    let (ids, mut x) = design(6);
    for i in 0..24 {
        x[(i, 2)] = if i < 4 { 1.0 + i as f64 } else { 0.0 };
    }
    let y = noise(6, &mut StdRng::seed_from_u64(6));
    let robust = fast_fmm(&y, &ids, Some(&x), &config(3))
        .unwrap()
        .robust
        .unwrap();
    assert!(robust.standard_errors.as_slice().iter().all(|v| v.is_nan()));
    assert!(robust.p_values.as_slice().iter().all(|v| v.is_nan()));
}

/// Coefficients and standard errors have the unit of the curves, the p-values have none.
#[test]
fn robust_inference_follows_the_units() {
    let (ids, x) = design(8);
    let y = noise(8, &mut StdRng::seed_from_u64(7));
    let reference = fast_fmm(&y, &ids, Some(&x), &config(3))
        .unwrap()
        .robust
        .unwrap();
    for unit in [1e-9, 1e-3, 1e6] {
        let mut scaled = y.clone();
        scaled.as_mut_slice().iter_mut().for_each(|v| *v *= unit);
        let robust = fast_fmm(&scaled, &ids, Some(&x), &config(3))
            .unwrap()
            .robust
            .unwrap();
        let pairs = reference
            .standard_errors
            .as_slice()
            .iter()
            .zip(robust.standard_errors.as_slice());
        for (a, b) in pairs {
            assert!((b / unit / a - 1.0).abs() < 1e-6, "{unit}: {a} {b}");
        }
    }
}
