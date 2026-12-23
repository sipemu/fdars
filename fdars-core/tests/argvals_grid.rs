//! The FPC-based models use the evaluation grid they are given (GH #116).
//!
//! Known answers on `[0, 10]` and on the non-uniform grid `t_j = (j / (m - 1))^2`, bit equality
//! with the functions without `argvals` on the unit grid, and rejection of invalid grids.

// `#[non_exhaustive]` configs can only be built with `default()` and field assignment here.
#![allow(clippy::field_reassign_with_default)]

use fdars_core::classification::ClassifResult;
use fdars_core::conformal::ClassificationScore;
use fdars_core::explain::DepthType;
use fdars_core::explain_generic::TaskType;
use fdars_core::matrix::FdMatrix;
use fdars_core::tolerance::ExponentialFamily;
use fdars_core::*;
use std::f64::consts::PI;
use std::fmt::Debug;

const M: usize = 201;

fn unit_grid(m: usize) -> Vec<f64> {
    (0..m).map(|j| j as f64 / (m - 1) as f64).collect()
}

fn long_grid(m: usize) -> Vec<f64> {
    unit_grid(m).iter().map(|u| 10.0 * u).collect()
}

fn quadratic_grid(m: usize) -> Vec<f64> {
    unit_grid(m).iter().map(|u| u * u).collect()
}

fn max_diff(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f64::max)
}

#[track_caller]
fn assert_close(a: &[f64], b: &[f64], tol: f64, what: &str) {
    let d = max_diff(a, b);
    assert!(d < tol, "{what}: max difference {d:e} >= {tol:e}");
}

fn row(mat: &FdMatrix, i: usize) -> Vec<f64> {
    (0..mat.ncols()).map(|j| mat[(i, j)]).collect()
}

/// Curves `sum_k coef(i, k) * basis(k, t)`.
fn curves(
    n: usize,
    grid: &[f64],
    k: usize,
    coef: impl Fn(usize, usize) -> f64,
    basis: impl Fn(usize, f64) -> f64,
) -> FdMatrix {
    let mut data = FdMatrix::zeros(n, grid.len());
    for (j, &t) in grid.iter().enumerate() {
        for i in 0..n {
            data[(i, j)] = (0..k).map(|c| coef(i, c) * basis(c, t)).sum();
        }
    }
    data
}

/// Pseudo-random coefficients in (-1, 1).
fn coef(i: usize, k: usize) -> f64 {
    2.0 * ((i + 1) as f64 * [2.0f64, 3.0, 5.0][k].sqrt()).fract() - 1.0
}

// ---------------------------------------------------------------------------
// Problem 1: y = 2 + ∫ x(t) β(t) dt, with x and β in span{cos(k π t / L)}.
// ∫ cos(jπt/L) cos(kπt/L) dt = (L / 2) δ_jk gives y without quadrature.
// ---------------------------------------------------------------------------

const BETA: [f64; 3] = [1.0, -0.5, 0.8];

struct Cosines {
    grid: Vec<f64>,
    length: f64,
    data: FdMatrix,
    y: Vec<f64>,
    beta: Vec<f64>,
    tol: f64,
}

/// `tol` is above the quadrature error of the grid (Simpson; trapezoidal for the quadratic grid).
fn cosines(grid: Vec<f64>, tol: f64) -> Cosines {
    let n = 40;
    let length = grid[grid.len() - 1];
    let basis = |k: usize, t: f64| ((k + 1) as f64 * PI * t / length).cos();
    let data = curves(n, &grid, 3, coef, basis);
    let y = (0..n)
        .map(|i| 2.0 + (0..3).map(|k| coef(i, k) * BETA[k]).sum::<f64>() * length / 2.0)
        .collect();
    let beta = grid
        .iter()
        .map(|&t| (0..3).map(|k| BETA[k] * basis(k, t)).sum())
        .collect();
    Cosines {
        grid,
        length,
        data,
        y,
        beta,
        tol,
    }
}

fn cosine_problems() -> [Cosines; 2] {
    [
        cosines(long_grid(M), 1e-6),
        cosines(quadratic_grid(M), 2e-3),
    ]
}

#[test]
fn linear_models_recover_beta() {
    for p in cosine_problems() {
        let (x, y, t) = (&p.data, &p.y, &p.grid);
        for ncomp in [0, 3] {
            let fit = fregre_lm_with_argvals(x, y, t, None, ncomp).unwrap();
            assert_close(&fit.beta_t, &p.beta, p.tol, "fregre_lm");
            assert_eq!(fit.argvals, *t);
        }
        let l1 = fregre_l1_with_argvals(x, y, t, None, 0).unwrap();
        assert_close(&l1.beta_t, &p.beta, p.tol, "fregre_l1");
        let huber = fregre_huber_with_argvals(x, y, t, None, 3, 1.345).unwrap();
        assert_close(&huber.beta_t, &p.beta, p.tol, "fregre_huber");
        let glm =
            functional_glm_with_argvals(x, y, t, GlmFamily::Gaussian, None, 3, 25, 1e-10).unwrap();
        assert_close(&glm.beta_t, &p.beta, p.tol, "functional_glm");
        let boot = bootstrap_ci_fregre_lm_with_argvals(x, y, t, None, 3, 20, 0.1, 1).unwrap();
        assert_close(&boot.lower, &p.beta, p.tol, "bootstrap lower");
        assert_close(&boot.upper, &p.beta, p.tol, "bootstrap upper");

        // The hidden unit grid is wrong on both grids although it fits y exactly.
        let hidden = fregre_lm(x, y, None, 3).unwrap();
        assert!(max_diff(&hidden.beta_t, &p.beta) > 0.2);
        assert!(hidden.r_squared > 1.0 - 1e-8);
    }
}

#[test]
fn prediction_and_component_choice_use_the_grid() {
    for p in cosine_problems() {
        let fit = fregre_lm_with_argvals(&p.data, &p.y, &p.grid, None, 3).unwrap();
        // New curves cos(k π t / L), k = 1, 2, 3: y = 2 + β_k L / 2.
        let basis = |k: usize, t: f64| ((k + 1) as f64 * PI * t / p.length).cos();
        let new = curves(3, &p.grid, 3, |i, k| f64::from(i == k), basis);
        let truth: Vec<f64> = BETA.iter().map(|b| 2.0 + b * p.length / 2.0).collect();
        assert_close(&fit.predict(&new, None), &truth, 1e-8, "prediction");

        // Three components are needed and enough.
        let cv = fregre_cv_with_argvals(&p.data, &p.y, &p.grid, None, 1, 3, 5).unwrap();
        assert_eq!(cv.optimal_k, 3);
        assert!(cv.min_cv_error < 1e-12);
        assert_close(&cv.oof_predictions, &p.y, 1e-6, "out-of-fold predictions");
        let sel = model_selection_ncomp_with_argvals(
            &p.data,
            &p.y,
            &p.grid,
            None,
            3,
            SelectionCriterion::Gcv,
        )
        .unwrap();
        assert_eq!(sel.best_ncomp, 3);
    }
}

/// Four distinct curves and four parameters saturate the logistic model, so the MLE matches the
/// observed proportions: `logit(p_i) = α + ∫ x_i(t) β(t) dt`.
#[test]
fn logistic_models_recover_saturated_beta() {
    let ones = [3usize, 6, 2, 7]; // out of 10
    let logit = |k: usize| (ones[k] as f64 / (10 - ones[k]) as f64).ln();
    let y: Vec<f64> = (0..40).map(|i| f64::from(i % 10 < ones[i / 10])).collect();
    for (grid, tol) in [(long_grid(M), 1e-6), (quadratic_grid(M), 5e-3)] {
        let length = grid[M - 1];
        let basis = |k: usize, t: f64| ((k + 1) as f64 * PI * t / length).cos();
        // Group 0: x = 0; group g: x = cos(g π t / L).
        let data = curves(40, &grid, 3, |i, k| f64::from(i / 10 == k + 1), basis);
        let truth: Vec<f64> = grid
            .iter()
            .map(|&t| {
                (0..3)
                    .map(|k| (logit(k + 1) - logit(0)) * 2.0 / length * basis(k, t))
                    .sum()
            })
            .collect();
        let fit = functional_logistic_with_argvals(&data, &y, &grid, None, 3, 100, 1e-12).unwrap();
        assert_close(&fit.beta_t, &truth, tol, "functional_logistic");
        assert!((fit.probabilities[15] - 0.6).abs() < 1e-8);
        let glm =
            functional_glm_with_argvals(&data, &y, &grid, GlmFamily::Binomial, None, 3, 100, 1e-14)
                .unwrap();
        assert_close(&glm.beta_t, &truth, tol, "binomial GLM");
        let hidden = functional_logistic(&data, &y, None, 3, 100, 1e-12).unwrap();
        assert!(max_diff(&hidden.beta_t, &truth) > 0.2);
    }
}

/// Replacing t by 10 t leaves `∫ x β dt` unchanged if β is divided by 10; so are its standard
/// errors, bootstrap bands and stability measures.
#[test]
fn standard_errors_scale_with_the_domain() {
    let (u, t) = (unit_grid(41), long_grid(41));
    let basis = |k: usize, s: f64| ((k + 1) as f64 * PI * s).cos();
    let x = curves(40, &u, 3, coef, basis);
    let y: Vec<f64> = (0..40)
        .map(|i| coef(i, 0) - coef(i, 1) + 0.5 * coef(i + 100, 2))
        .collect();
    let yb: Vec<f64> = y.iter().map(|&v| f64::from(v > 0.0)).collect();
    let tenth = |v: &[f64]| -> Vec<f64> { v.iter().map(|b| b / 10.0).collect() };

    let a = fregre_lm(&x, &y, None, 2).unwrap();
    let b = fregre_lm_with_argvals(&x, &y, &t, None, 2).unwrap();
    assert_close(&b.beta_se, &tenth(&a.beta_se), 1e-10, "beta_se");
    assert_close(&b.fitted_values, &a.fitted_values, 1e-10, "fitted");
    assert!((a.aic - b.aic).abs() < 1e-8 && (a.gcv - b.gcv).abs() < 1e-10);

    let a = functional_logistic(&x, &yb, None, 2, 50, 1e-10).unwrap();
    let b = functional_logistic_with_argvals(&x, &yb, &t, None, 2, 50, 1e-10).unwrap();
    assert_close(&b.beta_se, &tenth(&a.beta_se), 1e-6, "logistic beta_se");

    let a = bootstrap_ci_functional_logistic(&x, &yb, None, 1, 20, 0.1, 3, 50, 1e-10).unwrap();
    let b =
        bootstrap_ci_functional_logistic_with_argvals(&x, &yb, &t, None, 1, 20, 0.1, 3, 50, 1e-10)
            .unwrap();
    assert_close(&b.sim_upper, &tenth(&a.sim_upper), 1e-6, "logistic bands");

    let a = explanation_stability(&x, &y, None, 2, 15, 5).unwrap();
    let b = explanation_stability_with_argvals(&x, &y, &t, None, 2, 15, 5).unwrap();
    assert_close(&b.beta_t_std, &tenth(&a.beta_t_std), 1e-10, "stability");
    let g =
        generic_stability_with_argvals(&x, &y, &t, None, 2, 15, 5, TaskType::Regression).unwrap();
    assert_eq!(g.beta_t_std, b.beta_t_std);
    let a = explanation_stability_logistic(&x, &yb, None, 1, 15, 5).unwrap();
    let b = explanation_stability_logistic_with_argvals(&x, &yb, &t, None, 1, 15, 5).unwrap();
    assert_close(
        &b.beta_t_std,
        &tenth(&a.beta_t_std),
        1e-5,
        "logistic stability",
    );
}

// ---------------------------------------------------------------------------
// Problem 2: x_i(t) = s_i N(t) + z_i W(t) with orthogonal signs s, z and bumps N (narrow, near
// t = 0) and W (wide) that do not overlap. ∫W² = 0.120 > ∫N² = 0.037, so W is the first
// eigenfunction. The quadratic grid is dense near 0; treated as uniform it puts N first.
// ---------------------------------------------------------------------------

const N2: usize = 48;

fn narrow(t: f64) -> f64 {
    (-((t - 0.05) / 0.03).powi(2)).exp()
}

fn wide(t: f64) -> f64 {
    0.8 * (-((t - 0.7) / 0.15).powi(2)).exp()
}

/// Sign of the wide bump, constant within pairs of consecutive curves.
fn z(i: usize) -> f64 {
    if (i / 2) % 2 == 0 {
        1.0
    } else {
        -1.0
    }
}

/// Sign of the narrow bump, balanced against `z`.
fn s(i: usize) -> f64 {
    if i % 2 == 0 {
        1.0
    } else {
        -1.0
    }
}

fn bumps(grid: &[f64]) -> FdMatrix {
    curves(
        N2,
        grid,
        2,
        |i, k| if k == 0 { s(i) } else { z(i) },
        |k, t| if k == 0 { narrow(t) } else { wide(t) },
    )
}

fn z_column() -> FdMatrix {
    FdMatrix::from_column_major((0..N2).map(z).collect(), N2, 1).unwrap()
}

#[test]
fn first_component_on_nonuniform_grid() {
    let t = quadratic_grid(M);
    let x = bumps(&t);
    let y: Vec<f64> = (0..N2).map(z).collect();
    // Minimum-norm β with ∫ z W β = z: W / ∫W².
    let w2 = 0.64 * 0.15 * (PI / 2.0).sqrt();
    let truth: Vec<f64> = t.iter().map(|&t| wide(t) / w2).collect();

    let fit = fregre_lm_with_argvals(&x, &y, &t, None, 1).unwrap();
    assert_close(&fit.beta_t, &truth, 2e-2, "beta");
    assert_close(&fit.fitted_values, &y, 1e-3, "fitted");
    let hidden = fregre_lm(&x, &y, None, 1).unwrap();
    assert!(hidden.r_squared < 0.01, "R² {}", hidden.r_squared);

    // Refits inside these functions follow the grid of the fit or the argument.
    let conf = conformal_prediction_residuals(&fit, &x, &y, &x, None, None, 0.25, 0.1, 1).unwrap();
    assert!(conf.residual_quantile < 0.05, "{}", conf.residual_quantile);
    let conf = conformal_fregre_lm_with_argvals(&x, &y, &t, &x, None, None, 1, 0.25, 0.1, 1);
    assert_close(&conf.unwrap().predictions, &y, 0.05, "conformal");
}

#[test]
fn mixed_models_and_fosr_on_nonuniform_grid() {
    let t = quadratic_grid(M);
    let x = bumps(&t);
    let zc = z_column();
    let truth: Vec<f64> = t.iter().map(|&t| wide(t)).collect();
    let ids: Vec<usize> = (0..N2).map(|i| i / 4).collect();
    let w2 = 0.64 * 0.15 * (PI / 2.0).sqrt();

    let fit = fmm_with_argvals(&x, &ids, &t, Some(&zc), 1).unwrap();
    assert_close(&row(&fit.beta_functions, 0), &truth, 1e-3, "fmm");
    // Var(z) = 1, so the first eigenvalue is ∫W².
    assert!((fit.eigenvalues[0] - w2).abs() < 1e-3);
    assert!(
        max_diff(
            &row(&fmm(&x, &ids, Some(&zc), 1).unwrap().beta_functions, 0),
            &truth
        ) > 0.5
    );

    let mut cfg = DenseFlmmConfig::default();
    cfg.ncomp = 1;
    let dense = dense_flmm_with_argvals(&x, &ids, &t, Some(&zc), &cfg).unwrap();
    assert_close(&row(&dense.beta_functions, 0), &truth, 1e-3, "dense_flmm");
    let mut cfg = MultiFammConfig::default();
    cfg.ncomp = 1;
    let multi =
        multi_famm_with_argvals(&[x.clone(), x.clone()], &ids, &t, Some(&zc), &cfg).unwrap();
    assert_eq!(multi.components[1], dense);

    let test = fmm_test_fixed_with_argvals(&x, &ids, &t, &zc, 1, 19, 1).unwrap();
    assert!((test.f_statistics[0] - w2).abs() < 1e-3);
    assert!(test.p_values[0] <= 0.05 + 1e-12);

    let fosr = fosr_fpc_with_argvals(&x, &zc, &t, 1).unwrap();
    assert_close(&row(&fosr.beta, 0), &truth, 1e-3, "fosr_fpc");
    assert!(max_diff(&row(&fosr_fpc(&x, &zc, 1).unwrap().beta, 0), &truth) > 0.5);
    // beta_scores = <W, W / |W|> / sqrt(m - 1) = |W| / sqrt(m - 1).
    let score = fosr.beta_scores[0][0].abs() * ((M - 1) as f64).sqrt();
    assert!((score - w2.sqrt()).abs() < 1e-3);
}

/// `x_i(t) = z_i cos(π t / 10)` on [0, 10]: `∫ cos² = 5`.
#[test]
fn mixed_model_and_fosr_scale_on_long_domain() {
    let t = long_grid(M);
    let ids: Vec<usize> = (0..N2).map(|i| i / 4).collect();
    let zc = z_column();
    let x = curves(N2, &t, 1, |i, _| z(i), |_, t| (PI * t / 10.0).cos());
    let fit = fmm_with_argvals(&x, &ids, &t, Some(&zc), 1).unwrap();
    assert!((fit.eigenvalues[0] - 5.0).abs() < 1e-6);
    // Rectangle rule: both end cells count fully, which adds one spacing.
    let test = fmm_test_fixed_with_argvals(&x, &ids, &t, &zc, 1, 9, 1).unwrap();
    assert!((test.f_statistics[0] - 5.05).abs() < 1e-6);
    let fosr = fosr_fpc_with_argvals(&x, &zc, &t, 1).unwrap();
    let score = fosr.beta_scores[0][0].abs() * ((M - 1) as f64).sqrt();
    assert!((score - 5f64.sqrt()).abs() < 1e-6);

    // Subject effects u_g cos(π t / 10): sigma2_u (m - 1) is the variance of the L² scores,
    // 5 times that of u (random-intercept REML with balanced groups and small noise).
    let u = |g: usize| if g % 2 == 0 { 1.0 } else { -1.0 };
    let noisy = curves(
        N2,
        &t,
        1,
        |i, _| u(i / 4) + 0.01 * s(i),
        |_, t| (PI * t / 10.0).cos(),
    );
    let fit = fmm_with_argvals(&noisy, &ids, &t, None, 1).unwrap();
    let var = fit.sigma2_u[0] * (M - 1) as f64;
    assert!((var - 5.0).abs() < 0.5, "random-intercept variance {var}");
}

#[test]
fn classifiers_on_nonuniform_grid() {
    let t = quadratic_grid(M);
    let x = bumps(&t);
    let y: Vec<usize> = (0..N2).map(|i| usize::from(z(i) > 0.0)).collect();
    let exact = |r: Result<ClassifResult, FdarError>, what: &str| {
        let acc = r.unwrap().accuracy;
        assert!((acc - 1.0).abs() < 1e-12, "{what}: accuracy {acc}");
    };
    exact(fclassif_lda_with_argvals(&x, &y, &t, None, 1), "lda");
    exact(fclassif_qda_with_argvals(&x, &y, &t, None, 1), "qda");
    exact(fclassif_knn_with_argvals(&x, &y, &t, None, 1, 3), "knn");
    let lda = fclassif_lda_fit_with_argvals(&x, &y, &t, None, 1).unwrap();
    let qda = fclassif_qda_fit_with_argvals(&x, &y, &t, None, 1).unwrap();
    let knn = fclassif_knn_fit_with_argvals(&x, &y, &t, None, 1, 3).unwrap();
    for (fit, what) in [(lda, "lda fit"), (qda, "qda fit"), (knn, "knn fit")] {
        assert_eq!(fit.argvals, t);
        exact(Ok(fit.result), what);
    }
    // The hidden grid keeps the narrow bump, which carries no class information.
    assert!(fclassif_lda(&x, &y, None, 1).unwrap().accuracy < 0.8);

    for method in ["lda", "qda", "knn"] {
        let cv = fclassif_cv(&x, &t, &y, None, method, 1, 4, 7).unwrap();
        assert!(cv.error_rate < 1e-12, "{method}: {}", cv.error_rate);
        let conf = conformal_classif_with_argvals(
            &x,
            &y,
            &t,
            &x,
            None,
            None,
            1,
            method,
            3,
            ClassificationScore::Lac,
            0.25,
            0.1,
            1,
        )
        .unwrap();
        assert_eq!(conf.predicted_classes, y, "{method}");
    }
}

#[test]
fn tolerance_bands_on_nonuniform_grid() {
    let t = quadratic_grid(M);
    let x = bumps(&t);
    let shape = |hw: &[f64]| -> Vec<f64> {
        let max = hw.iter().copied().fold(0.0, f64::max);
        hw.iter().map(|h| h / max).collect()
    };
    let peak = t.iter().map(|&t| wide(t)).fold(0.0, f64::max);
    // With one component the pointwise band is proportional to |W|.
    let truth: Vec<f64> = t.iter().map(|&t| wide(t) / peak).collect();
    let pw = BandType::Pointwise;
    let band = fpca_tolerance_band_with_argvals(&x, &t, 1, 50, 0.9, pw, 1).unwrap();
    assert_close(&shape(&band.half_width), &truth, 1e-3, "band shape");
    let hidden = fpca_tolerance_band(&x, 1, 50, 0.9, pw, 1).unwrap();
    assert!(max_diff(&shape(&hidden.half_width), &truth) > 0.9);

    let sim = BandType::Simultaneous;
    let a = fpca_tolerance_band_with_argvals(&x, &t, 1, 50, 0.9, sim, 1).unwrap();
    let g = ExponentialFamily::Gaussian;
    let b = exponential_family_tolerance_band_with_argvals(&x, &t, g, 1, 50, 0.9, 1).unwrap();
    assert_eq!(a, b);

    // The amplitude band is the FPCA band of the aligned curves on the caller's grid. The
    // comparison is exact on any grid; a coarse one keeps the alignment cheap.
    let t = quadratic_grid(51);
    let x = bumps(&t);
    let aligned = fdars_core::alignment::karcher_mean(&x, &t, 2, 1e-4, 0.0).aligned_data;
    let a = fpca_tolerance_band_with_argvals(&aligned, &t, 1, 50, 0.9, pw, 1).unwrap();
    let b = elastic_tolerance_band(&x, &t, 1, 50, 0.9, pw, 2, 1).unwrap();
    assert_eq!(a, b);

    // The length of the domain cancels.
    let x = bumps(&unit_grid(M));
    let a = fpca_tolerance_band(&x, 1, 50, 0.9, pw, 1).unwrap();
    let b = fpca_tolerance_band_with_argvals(&x, &long_grid(M), 1, 50, 0.9, pw, 1).unwrap();
    assert_close(&a.half_width, &b.half_width, 1e-10, "band on [0, 10]");
}

/// For one predictor the FPCA of the window coefficients is the FPCA on `argvals`.
#[test]
fn profile_chart_uses_the_grid() {
    use fdars_core::spm::profile::{profile_monitor, profile_phase1, ProfileMonitorConfig};
    let t = quadratic_grid(31);
    let pred = FdMatrix::from_column_major((0..60).map(|i| coef(i, 0)).collect(), 60, 1).unwrap();
    let y = curves(
        60,
        &t,
        2,
        |i, k| coef(i, 0) * (1.0 + coef(i / 10, k + 1)),
        |k, t| if k == 0 { narrow(t) } else { wide(t) },
    );
    let mut cfg = ProfileMonitorConfig::default();
    cfg.window_size = 10;
    cfg.step_size = 5;
    cfg.ncomp = 2;
    let chart = profile_phase1(&y, &pred, &t, &cfg).unwrap();
    let betas = profile_monitor(&chart, &y, &pred, &t, &cfg).unwrap().betas;
    let fpca = fdata_to_pc(&betas, 2, &t).unwrap();
    assert_close(
        chart.beta_fpca.rotation.as_slice(),
        fpca.rotation.as_slice(),
        1e-8,
        "eigenfunctions",
    );
}

// ---------------------------------------------------------------------------
// Explain functions read the grid from the fit
// ---------------------------------------------------------------------------

/// β(t) = 1 on [0, 1]: a window's share of ∫β² is its length.
#[test]
fn domain_selection_measures_length() {
    let t = quadratic_grid(51);
    let line = |i: usize, k: usize| coef(i, k);
    let x = curves(30, &t, 2, line, |k, t| if k == 0 { 1.0 } else { t });
    let y: Vec<f64> = (0..30).map(|i| line(i, 0) + 0.5 * line(i, 1)).collect();
    let mut fit = fregre_lm_with_argvals(&x, &y, &t, None, 2).unwrap();
    assert_close(&fit.beta_t, &vec![1.0; 51], 1e-2, "constant beta");
    fit.beta_t = vec![1.0; 51];
    // Cells of points s..s+9 (1 <= s <= 40) add up to (20 s + 90) / 2500. Both end cells count
    // with their full spacing, so all cells add up to 2550 / 2500. Shares: 0.302 for s = 34,
    // 0.310 for s = 35.
    let sel = domain_selection(&fit, 10, 0.306).unwrap();
    assert_eq!(sel.intervals.len(), 1);
    assert_eq!(sel.intervals[0].end_idx, 50);
    assert_eq!(sel.intervals[0].start_idx, 35);
    // The generic version reads the grid through `FpcPredictor::argvals`.
    let generic = generic_domain_selection(&fit, &x, None, 10, 0.306, 50, 1).unwrap();
    assert!(!generic.intervals.is_empty());
}

/// Bootstrap refits must be on the scale of the fit, or its coefficients look extreme.
#[test]
fn regression_depth_refits_on_the_grid_of_the_fit() {
    let (u, t) = (unit_grid(41), long_grid(41));
    let x = curves(40, &u, 3, coef, |k, s| ((k + 1) as f64 * PI * s).cos());
    let y: Vec<f64> = (0..40).map(|i| coef(i, 0) + coef(i + 50, 1)).collect();
    let yb: Vec<f64> = y.iter().map(|&v| f64::from(v > 0.0)).collect();
    let dt = DepthType::FraimanMuniz;

    let a = fregre_lm(&x, &y, None, 2).unwrap();
    let b = fregre_lm_with_argvals(&x, &y, &t, None, 2).unwrap();
    let a = regression_depth(&a, &x, &y, None, 30, dt, 1).unwrap();
    let b = regression_depth(&b, &x, &y, None, 30, dt, 1).unwrap();
    assert!(a.beta_depth > 0.1);
    assert!((a.beta_depth - b.beta_depth).abs() < 1e-10);

    let a = functional_logistic(&x, &yb, None, 1, 50, 1e-10).unwrap();
    let b = functional_logistic_with_argvals(&x, &yb, &t, None, 1, 50, 1e-10).unwrap();
    let a = regression_depth_logistic(&a, &x, &yb, None, 30, dt, 1).unwrap();
    let b = regression_depth_logistic(&b, &x, &yb, None, 30, dt, 1).unwrap();
    assert!(a.beta_depth > 0.1);
    assert!((a.beta_depth - b.beta_depth).abs() < 1e-10);
}

// ---------------------------------------------------------------------------
// Every *_with_argvals function: unit grid and invalid grids
// ---------------------------------------------------------------------------

struct Inputs {
    x: FdMatrix,
    y: Vec<f64>,
    yb: Vec<f64>,
    labels: Vec<usize>,
    cov: FdMatrix,
    ids: Vec<usize>,
}

fn inputs() -> Inputs {
    let n = 40;
    let x = curves(n, &unit_grid(25), 3, coef, |k, s| {
        ((k + 2) as f64 * s + k as f64).sin()
    });
    let y: Vec<f64> = (0..n).map(|i| coef(i, 0) + coef(i + 60, 1)).collect();
    let yb: Vec<f64> = y.iter().map(|&v| f64::from(v > 0.0)).collect();
    Inputs {
        labels: yb.iter().map(|&v| v as usize).collect(),
        cov: FdMatrix::from_column_major((0..n).map(|i| coef(i + 30, 2)).collect(), n, 1).unwrap(),
        ids: (0..n).map(|i| i / 4).collect(),
        x,
        y,
        yb,
    }
}

type Outcome = Result<String, FdarError>;

fn show<T: Debug>(r: Result<T, FdarError>) -> Outcome {
    r.map(|v| format!("{v:?}"))
}

/// (name, result without argvals, result with argvals)
fn regression_cases(d: &Inputs, t: &[f64]) -> Vec<(&'static str, Outcome, Outcome)> {
    let (x, y, yb, c) = (&d.x, &d.y[..], &d.yb[..], Some(&d.cov));
    let (fam, crit) = (GlmFamily::Binomial, SelectionCriterion::Bic);
    let (reg, lac) = (TaskType::Regression, ClassificationScore::Lac);
    macro_rules! case {
        ($old:expr, $new:expr) => {
            (stringify!($new), show($old), show($new))
        };
    }
    vec![
        case!(fregre_lm(x, y, c, 0), fregre_lm_with_argvals(x, y, t, c, 0)),
        case!(
            fregre_cv(x, y, c, 1, 3, 4),
            fregre_cv_with_argvals(x, y, t, c, 1, 3, 4)
        ),
        case!(
            model_selection_ncomp(x, y, c, 3, crit),
            model_selection_ncomp_with_argvals(x, y, t, c, 3, crit)
        ),
        case!(fregre_l1(x, y, c, 2), fregre_l1_with_argvals(x, y, t, c, 2)),
        case!(
            fregre_huber(x, y, c, 2, 1.3),
            fregre_huber_with_argvals(x, y, t, c, 2, 1.3)
        ),
        case!(
            functional_logistic(x, yb, c, 2, 25, 1e-6),
            functional_logistic_with_argvals(x, yb, t, c, 2, 25, 1e-6)
        ),
        case!(
            functional_glm(x, yb, fam, c, 2, 25, 1e-6),
            functional_glm_with_argvals(x, yb, t, fam, c, 2, 25, 1e-6)
        ),
        case!(
            bootstrap_ci_fregre_lm(x, y, c, 2, 10, 0.1, 1),
            bootstrap_ci_fregre_lm_with_argvals(x, y, t, c, 2, 10, 0.1, 1)
        ),
        case!(
            bootstrap_ci_functional_logistic(x, yb, c, 1, 10, 0.1, 1, 25, 1e-6),
            bootstrap_ci_functional_logistic_with_argvals(x, yb, t, c, 1, 10, 0.1, 1, 25, 1e-6)
        ),
        case!(
            explanation_stability(x, y, c, 2, 5, 1),
            explanation_stability_with_argvals(x, y, t, c, 2, 5, 1)
        ),
        case!(
            explanation_stability_logistic(x, yb, c, 1, 5, 1),
            explanation_stability_logistic_with_argvals(x, yb, t, c, 1, 5, 1)
        ),
        case!(
            generic_stability(x, y, c, 2, 5, 1, reg),
            generic_stability_with_argvals(x, y, t, c, 2, 5, 1, reg)
        ),
        case!(
            conformal_fregre_lm(x, y, x, c, c, 2, 0.3, 0.1, 1),
            conformal_fregre_lm_with_argvals(x, y, t, x, c, c, 2, 0.3, 0.1, 1)
        ),
        case!(
            conformal_logistic(x, yb, x, c, c, 1, 25, 1e-6, lac, 0.3, 0.1, 1),
            conformal_logistic_with_argvals(x, yb, t, x, c, c, 1, 25, 1e-6, lac, 0.3, 0.1, 1)
        ),
    ]
}

fn other_cases(d: &Inputs, t: &[f64]) -> Vec<(&'static str, Outcome, Outcome)> {
    let (x, g, ids, c) = (&d.x, &d.labels[..], &d.ids[..], Some(&d.cov));
    let xx = [d.x.clone(), d.x.clone()];
    let (dense, multi) = (DenseFlmmConfig::default(), MultiFammConfig::default());
    let (aps, pw) = (ClassificationScore::Aps, BandType::Pointwise);
    let fam = ExponentialFamily::Gaussian;
    macro_rules! case {
        ($old:expr, $new:expr) => {
            (stringify!($new), show($old), show($new))
        };
    }
    vec![
        case!(fmm(x, ids, c, 2), fmm_with_argvals(x, ids, t, c, 2)),
        case!(
            fmm_test_fixed(x, ids, &d.cov, 2, 9, 1),
            fmm_test_fixed_with_argvals(x, ids, t, &d.cov, 2, 9, 1)
        ),
        case!(
            dense_flmm(x, ids, c, &dense),
            dense_flmm_with_argvals(x, ids, t, c, &dense)
        ),
        case!(
            multi_famm(&xx, ids, c, &multi),
            multi_famm_with_argvals(&xx, ids, t, c, &multi)
        ),
        case!(
            fosr_fpc(x, &d.cov, 2),
            fosr_fpc_with_argvals(x, &d.cov, t, 2)
        ),
        case!(
            fclassif_lda(x, g, c, 2),
            fclassif_lda_with_argvals(x, g, t, c, 2)
        ),
        case!(
            fclassif_qda(x, g, c, 2),
            fclassif_qda_with_argvals(x, g, t, c, 2)
        ),
        case!(
            fclassif_knn(x, g, c, 2, 3),
            fclassif_knn_with_argvals(x, g, t, c, 2, 3)
        ),
        case!(
            fclassif_lda_fit(x, g, c, 2),
            fclassif_lda_fit_with_argvals(x, g, t, c, 2)
        ),
        case!(
            fclassif_qda_fit(x, g, c, 2),
            fclassif_qda_fit_with_argvals(x, g, t, c, 2)
        ),
        case!(
            fclassif_knn_fit(x, g, c, 2, 3),
            fclassif_knn_fit_with_argvals(x, g, t, c, 2, 3)
        ),
        case!(
            conformal_classif(x, g, x, c, c, 2, "lda", 3, aps, 0.3, 0.1, 1),
            conformal_classif_with_argvals(x, g, t, x, c, c, 2, "lda", 3, aps, 0.3, 0.1, 1)
        ),
        case!(
            fpca_tolerance_band(x, 2, 10, 0.9, pw, 1),
            fpca_tolerance_band_with_argvals(x, t, 2, 10, 0.9, pw, 1)
        ),
        case!(
            exponential_family_tolerance_band(x, fam, 2, 10, 0.9, 1),
            exponential_family_tolerance_band_with_argvals(x, t, fam, 2, 10, 0.9, 1)
        ),
    ]
}

fn all_cases(d: &Inputs, t: &[f64]) -> Vec<(&'static str, Outcome, Outcome)> {
    let mut cases = regression_cases(d, t);
    cases.extend(other_cases(d, t));
    cases
}

/// `Debug` prints the shortest digits that identify an `f64`, so equal text means equal values.
#[test]
fn unit_grid_reproduces_functions_without_argvals() {
    for (name, old, new) in all_cases(&inputs(), &unit_grid(25)) {
        let old = old.unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(old, new.unwrap(), "{name}");
    }
}

#[test]
fn invalid_grids_are_rejected() {
    let d = inputs();
    let with = |j: usize, v: f64| {
        let mut t = unit_grid(25);
        t[j] = v;
        t
    };
    let decreasing: Vec<f64> = unit_grid(25).into_iter().rev().collect();
    let bad = [
        ("length", unit_grid(24)),
        ("empty", Vec::new()),
        ("NaN", with(3, f64::NAN)),
        ("infinite", with(24, f64::INFINITY)),
        ("duplicate", with(3, unit_grid(25)[2])),
        ("decreasing", decreasing),
    ];
    for (what, t) in &bad {
        for (name, _, new) in all_cases(&d, t) {
            assert!(
                matches!(
                    new,
                    Err(FdarError::InvalidDimension { .. } | FdarError::InvalidParameter { .. })
                ),
                "{name} accepted a grid with {what}"
            );
        }
        assert!(
            fclassif_cv(&d.x, t, &d.labels, None, "lda", 2, 4, 1).is_err(),
            "fclassif_cv accepted a grid with {what}"
        );
    }
}
