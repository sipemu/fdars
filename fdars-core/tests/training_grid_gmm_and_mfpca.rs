//! GMM prediction places its basis on the training range, profile monitoring checks the length of its
//! grid, and multivariate FPCA can use the grids of the variables (GH #165).

use fdars_core::basis::projection::{fdata_to_basis, ProjectionBasisType};
use fdars_core::gmm::{gmm_cluster, gmm_em, predict_gmm, CovType, GmmFitResult};
use fdars_core::matrix::FdMatrix;
use fdars_core::spm::contrib::t2_contributions_mfpca;
use fdars_core::spm::{
    hotelling_t2, mf_spm_monitor, mf_spm_phase1, mfpca, mfpca_with_argvals, profile_monitor,
    profile_phase1, MfpcaConfig, MfpcaResult, ProfileMonitorConfig, SpmConfig,
};
use fdars_core::FdarError;
use std::f64::consts::PI;

/// Deterministic values in (-1, 1) without structure.
fn noise(i: usize, k: usize) -> f64 {
    let v = ((i * 97 + k * 389 + 1) as f64 * 12.9898).sin() * 43758.5453;
    2.0 * (v - v.floor()) - 1.0
}

/// `m` points from `a` to `b`; dense at the start for `power > 1`.
fn grid(a: f64, b: f64, m: usize, power: f64) -> Vec<f64> {
    let u = |j: usize| (j as f64 / (m - 1) as f64).powf(power);
    (0..m).map(|j| a + (b - a) * u(j)).collect()
}

fn curves(n: usize, t: &[f64], f: impl Fn(usize, f64) -> f64) -> FdMatrix {
    let mut x = FdMatrix::zeros(n, t.len());
    for i in 0..n {
        for j in 0..t.len() {
            x[(i, j)] = f(i, t[j]);
        }
    }
    x
}

fn max_difference(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max)
}

#[track_caller]
fn assert_close(a: &[f64], b: &[f64], tolerance: f64, what: &str) {
    let d = max_difference(a, b);
    assert!(d <= tolerance, "{what}: differs by {d}");
}

// ---------------------------------------------------------------------------
// predict_gmm
// ---------------------------------------------------------------------------

const BSPLINE: ProjectionBasisType = ProjectionBasisType::Bspline;

/// Random cubic polynomials in three groups. A cubic B-spline basis contains them, so their
/// coefficients are the same from every grid.
fn cubic(i: usize, t: f64) -> f64 {
    let level = (i % 3) as f64;
    let c = |k: usize| 0.4 * noise(i, k);
    level * (1.0 - 1.5 * t) + c(1) + c(2) * t + c(3) * t * t + c(4) * t * t * t
}

fn cubic_fit(t: &[f64]) -> GmmFitResult {
    let x = curves(150, t, cubic);
    let cov = CovType::Diagonal;
    gmm_cluster(
        &x,
        t,
        None,
        &[3],
        7,
        BSPLINE,
        cov,
        1.0,
        200,
        1e-8,
        3,
        1,
        false,
    )
    .unwrap()
    .best
}

fn predict_cubic(fit: &GmmFitResult, t: &[f64]) -> Result<(Vec<usize>, FdMatrix), FdarError> {
    let x = curves(120, t, |i, t| cubic(i + 1000, t));
    predict_gmm(&x, t, None, fit, 7, BSPLINE, 1.0, CovType::Diagonal)
}

#[test]
fn gmm_prediction_uses_the_training_range() {
    let t = grid(2.0, 3.0, 41, 1.0);
    let fit = cubic_fit(&t);
    assert_eq!(fit.argvals_range, Some((2.0, 3.0)));
    let (labels, membership) = predict_cubic(&fit, &t).unwrap();
    assert!((0..3).all(|k| labels.contains(&k)));

    // Longer grids with points at 2 and 3.
    for longer in [
        grid(1.5, 3.5, 81, 1.0),
        grid(2.0, 4.0, 61, 1.0),
        [&[-7.0, 1.0][..], &t, &[3.5]].concat(),
    ] {
        let has_ends = [2.0, 3.0].map(|e| longer.iter().any(|&t| (t - e).abs() < 1e-12));
        assert_eq!(has_ends, [true, true]);
        let (new_labels, new_membership) = predict_cubic(&fit, &longer).unwrap();
        assert_eq!(new_labels, labels);
        assert_close(
            new_membership.as_slice(),
            membership.as_slice(),
            1e-6,
            "longer",
        );
    }

    // The ends lie between two points: only the error of the interpolation there remains.
    let (new_labels, new_membership) = predict_cubic(&fit, &grid(1.503, 3.506, 200, 1.0)).unwrap();
    assert_eq!(new_labels, labels);
    assert_close(
        new_membership.as_slice(),
        membership.as_slice(),
        1e-3,
        "between",
    );
}

#[test]
fn gmm_prediction_needs_the_whole_training_range() {
    let t = grid(0.0, 1.0, 41, 1.0);
    let fit = cubic_fit(&t);
    for (a, b) in [
        (0.0, 0.5),
        (0.5, 1.0),
        (0.05, 1.0),
        (-1.0, 0.95),
        (2.0, 3.0),
    ] {
        let error = predict_cubic(&fit, &grid(a, b, 41, 1.0)).unwrap_err();
        assert!(
            matches!(
                error,
                FdarError::InvalidParameter {
                    parameter: "argvals",
                    ..
                }
            ),
            "{error}"
        );
    }
    // Rounding is not a gap.
    let (labels, membership) = predict_cubic(&fit, &t).unwrap();
    for (a, b) in [
        (1e-13, 1.0 - 1e-13),
        (-1e-13, 1.0 + 1e-13),
        (1e-13, 1.0 + 1e-13),
    ] {
        let (l, m) = predict_cubic(&fit, &grid(a, b, 41, 1.0)).unwrap();
        assert_eq!(l, labels);
        assert_close(m.as_slice(), membership.as_slice(), 1e-8, "rounding");
    }
    // Interpolation at the ends needs the order of the points.
    let mut unsorted = grid(-0.5, 1.5, 41, 1.0);
    unsorted.swap(3, 30);
    assert!(predict_cubic(&fit, &unsorted).is_err());
    // Bad grids stay errors.
    let x = curves(5, &t, cubic);
    let mut with_nan = t.clone();
    with_nan[4] = f64::NAN;
    for bad in [&t[..40], &[], &with_nan] {
        assert!(predict_gmm(&x, bad, None, &fit, 7, BSPLINE, 1.0, CovType::Diagonal).is_err());
    }
}

/// Values outside the training range are not used; others count as on the training grid.
#[test]
fn gmm_prediction_ignores_values_outside_the_training_range() {
    let t = grid(0.0, 1.0, 41, 1.0);
    let fit = cubic_fit(&t);
    let predict = |x: &FdMatrix, t: &[f64]| {
        predict_gmm(x, t, None, &fit, 7, BSPLINE, 1.0, CovType::Diagonal).unwrap()
    };
    let (mut x, mut longer) = (curves(6, &t, cubic), vec![-2.0, -1.0]);
    longer.extend(&t);
    let mut y = curves(6, &longer, cubic);
    for outside in [f64::NAN, f64::INFINITY, 1e9] {
        y[(2, 0)] = outside;
        y[(3, 1)] = outside;
        assert_eq!(predict(&y, &longer), predict(&x, &t));
    }
    x[(1, 20)] = f64::NAN;
    y[(1, 22)] = f64::NAN;
    let (a, b) = (predict(&y, &longer), predict(&x, &t));
    assert_eq!(a.0, b.0);
    let bits = |m: &FdMatrix| m.as_slice().iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&a.1), bits(&b.1));
}

#[test]
fn gmm_fit_of_features_takes_the_range_from_the_user() {
    let t = grid(0.0, 1.0, 41, 1.0);
    let coef = fdata_to_basis(&curves(150, &t, cubic), &t, 7, BSPLINE)
        .unwrap()
        .coefficients;
    let features: Vec<Vec<f64>> = (0..150)
        .map(|i| (0..coef.ncols()).map(|k| coef[(i, k)]).collect())
        .collect();
    let mut fit = gmm_em(&features, 3, CovType::Diagonal, 200, 1e-8, 1).unwrap();
    assert_eq!(fit.argvals_range, None);
    let expected = predict_cubic(&fit, &t).unwrap();
    let longer = grid(-0.5, 1.5, 81, 1.0);
    // Without the range: the basis is stretched to the new grid.
    assert_ne!(predict_cubic(&fit, &longer).unwrap().0, expected.0);
    fit.argvals_range = Some((0.0, 1.0));
    assert_eq!(predict_cubic(&fit, &longer).unwrap().0, expected.0);
}

// ---------------------------------------------------------------------------
// profile_monitor
// ---------------------------------------------------------------------------

#[test]
fn profile_monitor_checks_the_length_of_the_grid() {
    let t = grid(0.0, 1.0, 21, 1.5);
    let z = curves(60, &[0.0], |i, _| noise(i, 1));
    let y = curves(60, &t, |i, t| {
        noise(i, 1) * (1.0 + noise(i / 10, 2) * t) + 0.1 * noise(i, 3) * (3.0 * t).cos()
    });
    let mut config = ProfileMonitorConfig::default();
    (config.window_size, config.step_size, config.ncomp) = (10, 5, 2);
    let chart = profile_phase1(&y, &z, &t, &config).unwrap();
    assert!(profile_monitor(&chart, &y, &z, &t, &config).is_ok());
    for bad in [&t[..20], &[], &[0.0, 1.0]] {
        for error in [
            profile_monitor(&chart, &y, &z, bad, &config).unwrap_err(),
            profile_phase1(&y, &z, bad, &config).unwrap_err(),
        ] {
            assert!(
                matches!(
                    error,
                    FdarError::InvalidDimension {
                        parameter: "argvals",
                        ..
                    }
                ),
                "{error}"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// mfpca_with_argvals
// ---------------------------------------------------------------------------

/// Two orthogonal contrasts of 8 curves with sum 0 and squared length 8.
const A: [f64; 8] = [1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0];
const B: [f64; 8] = [1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, -1.0];
/// Their sample variance.
const V: f64 = 8.0 / 7.0;
/// Lengths of the domains [0, 1] and [5, 8].
const LENGTH: [f64; 2] = [1.0, 3.0];
/// Coefficient of component k in variable p: `C[p][k]`.
const C: [[f64; 2]; 2] = [[2.0, 1.0], [1.0, 1.5]];

/// Orthonormal functions in L² of the domain of variable p.
fn phi(p: usize, k: usize, t: f64) -> f64 {
    if p == 0 {
        2f64.sqrt() * ((k + 1) as f64 * PI * t).sin()
    } else {
        (2.0 / 3.0f64).sqrt() * ((k + 1) as f64 * PI * (t - 5.0) / 3.0).cos()
    }
}

/// `X_p = a C[p][0] φ_p0 + b C[p][1] φ_p1 + mean`.
fn variable(p: usize, t: &[f64], a: &[f64], b: &[f64]) -> FdMatrix {
    curves(a.len(), t, |i, t| {
        a[i] * C[p][0] * phi(p, 0, t) + b[i] * C[p][1] * phi(p, 1, t) + 3.0 + t
    })
}

/// Pairs of grids: even, dense at one end, different numbers of points.
fn grids() -> Vec<[Vec<f64>; 2]> {
    let g = |m1, p1, m2, p2| [grid(0.0, 1.0, m1, p1), grid(5.0, 8.0, m2, p2)];
    vec![
        g(301, 1.0, 301, 1.0),
        g(301, 2.0, 301, 1.0),
        g(301, 1.0, 301, 2.5),
        g(901, 1.0, 101, 1.0),
        g(150, 1.4, 700, 2.0),
    ]
}

fn config(ncomp: usize, weighted: bool) -> MfpcaConfig {
    let mut config = MfpcaConfig::default();
    (config.ncomp, config.weighted) = (ncomp, weighted);
    config
}

/// Eigenvalues, scales and eigenfunctions from the covariance of the model above:
/// the coefficients in units of `sd_p = sqrt(∫ Var X_p / |T_p|)`, with the mean over the domain.
fn check_components(fit: &MfpcaResult, t: &[Vec<f64>; 2], weighted: bool) {
    let total = |p: usize| V * (C[p][0].powi(2) + C[p][1].powi(2));
    let sd = |p: usize| {
        if weighted {
            (total(p) / LENGTH[p]).sqrt()
        } else {
            1.0
        }
    };
    // Factor of the integral in the inner product.
    let factor = |p: usize| if weighted { 1.0 / LENGTH[p] } else { 1.0 };
    let norm2 = |p: usize, k: usize| factor(p) * (C[p][k] / sd(p)).powi(2);
    for (p, scale) in fit.scales.iter().enumerate() {
        assert!((scale / sd(p) - 1.0).abs() < 2e-3);
    }
    for k in 0..2 {
        let sum = norm2(0, k) + norm2(1, k);
        let eigenvalue = V * sum;
        assert!((fit.eigenvalues[k] / eigenvalue - 1.0).abs() < 2e-3);
        let truth = |p: usize, t: f64| C[p][k] * phi(p, k, t) / (sd(p) * sum.sqrt());
        let sign = (fit.eigenfunctions[1][(0, k)] * truth(1, t[1][0])).signum();
        for (p, t) in t.iter().enumerate() {
            let truth: Vec<f64> = t.iter().map(|&t| sign * truth(p, t)).collect();
            assert_close(
                fit.eigenfunctions[p].column(k),
                &truth,
                1e-2,
                "eigenfunction",
            );
        }
    }
}

#[test]
fn mfpca_with_argvals_finds_the_true_components_on_every_grid() {
    for t in grids() {
        let x = [0, 1].map(|p| variable(p, &t[p], &A, &B));
        for weighted in [true, false] {
            let fit =
                mfpca_with_argvals(&[&x[0], &x[1]], &[&t[0], &t[1]], &config(2, weighted)).unwrap();
            check_components(&fit, &t, weighted);
        }
    }
}

#[test]
fn mfpca_with_argvals_projects_and_reconstructs() {
    let (a, b) = ([0.3, -2.0, 0.0], [1.2, 0.7, 0.0]);
    for t in grids() {
        let x = [0, 1].map(|p| variable(p, &t[p], &A, &B));
        let new = [0, 1].map(|p| variable(p, &t[p], &a, &b));
        for weighted in [true, false] {
            let grids = [&t[0][..], &t[1]];
            let vars = [&x[0], &x[1]];
            let fit = mfpca_with_argvals(&vars, &grids, &config(2, weighted)).unwrap();
            let training = fit.project(&vars).unwrap();
            assert_close(training.as_slice(), fit.scores.as_slice(), 1e-10, "scores");
            // Two components are all there is, so the reconstruction is exact.
            let scores = fit.project(&[&new[0], &new[1]]).unwrap();
            let back = fit.reconstruct(&scores, 2).unwrap();
            for p in 0..2 {
                assert_close(back[p].as_slice(), new[p].as_slice(), 1e-10, "curves");
            }
            // One component: T² = a² / Var(a).
            let fit = mfpca_with_argvals(&vars, &grids, &config(1, weighted)).unwrap();
            let scores = fit.project(&[&new[0], &new[1]]).unwrap();
            let t2 = hotelling_t2(&scores, &fit.eigenvalues).unwrap();
            assert_close(&t2, &a.map(|a| a * a / V), 2e-2, "T²");
            // Share of the variables in the norm of the component.
            if !weighted {
                let shares = t2_contributions_mfpca(&scores, &fit).unwrap();
                let truth = [0, 1].map(|p| C[p][0].powi(2) / 5.0 * a[1] * a[1] / V);
                assert_close(&[shares[(1, 0)], shares[(1, 1)]], &truth, 2e-2, "shares");
            }
        }
    }
}

#[test]
fn mfpca_with_argvals_does_not_depend_on_the_units_of_the_grids() {
    let t = &grids()[4];
    let x = [0, 1].map(|p| variable(p, &t[p], &A, &B));
    let fit = |c: f64| {
        let hours: Vec<f64> = t[1].iter().map(|t| c * t - 7.0).collect();
        mfpca_with_argvals(&[&x[0], &x[1]], &[&t[0], &hours], &config(2, true)).unwrap()
    };
    let (a, b) = (fit(1.0), fit(3600.0));
    assert_close(&a.eigenvalues, &b.eigenvalues, 1e-10, "eigenvalues");
    let abs = |x: &FdMatrix| x.as_slice().iter().map(|v| v.abs()).collect::<Vec<_>>();
    assert_close(&abs(&a.scores), &abs(&b.scores), 1e-10, "scores");
}

#[test]
fn mfpca_with_argvals_rejects_bad_grids() {
    let t = grid(0.0, 1.0, 11, 1.0);
    let x = curves(8, &t, |i, t| noise(i, 1) + noise(i, 2) * t);
    let config = config(2, true);
    let fit = |grids: &[&[f64]]| mfpca_with_argvals(&[&x, &x], grids, &config);
    assert!(fit(&[&t, &t]).is_ok());
    let changed = |j: usize, v: f64| {
        let mut t = t.clone();
        t[j] = v;
        t
    };
    assert!(fit(&[]).is_err());
    assert!(fit(&[&t]).is_err());
    assert!(fit(&[&t, &t, &t]).is_err());
    assert!(fit(&[&t, &t[..10]]).is_err());
    for bad in [
        changed(3, f64::NAN),
        changed(10, f64::INFINITY),
        changed(3, 0.2),
        changed(3, 0.9),
    ] {
        assert!(fit(&[&t, &bad]).is_err());
        assert!(fit(&[&bad, &t]).is_err());
    }
    assert!(mfpca_with_argvals(&[], &[], &config).is_err());
}

#[test]
fn changed_eigenfunctions_are_an_error_not_a_panic() {
    let t = grid(0.0, 1.0, 11, 1.0);
    let x = curves(8, &t, |i, t| noise(i, 1) + noise(i, 2) * t);
    let mut fit = mfpca(&[&x], &config(2, true)).unwrap();
    let scores = fit.scores.clone();
    fit.eigenfunctions = Vec::new();
    assert!(fit.reconstruct(&scores, 2).is_err());
}

// ---------------------------------------------------------------------------
// mf_spm_phase1
// ---------------------------------------------------------------------------

/// The statistics of a chart are those of the same curves on a dense even grid.
#[test]
fn chart_of_several_variables_does_not_depend_on_the_grids() {
    let peak = |t: f64| (-(t - 0.1).powi(2) / 0.01).exp();
    let first = |i: usize, t: f64| 3.0 * noise(i, 1) * peak(t) + noise(i, 2) * (PI * t).sin();
    let second =
        |i: usize, t: f64| 0.5 * noise(i, 1) * t + 1.2 * noise(i, 3) * (2.0 * PI * t / 3.0).sin();
    let mut config = SpmConfig::default();
    config.ncomp = 2;
    let statistics = |t1: &[f64], t2: &[f64]| {
        let (x1, x2) = (curves(200, t1, first), curves(200, t2, second));
        let chart = mf_spm_phase1(&[&x1, &x2], &[t1, t2], &config).unwrap();
        let n1 = curves(50, t1, |i, t| first(i + 900, t));
        let n2 = curves(50, t2, |i, t| second(i + 900, t));
        let new = mf_spm_monitor(&chart, &[&n1, &n2], &[t1, t2]).unwrap();
        (new.t2, new.spe)
    };
    let dense = statistics(&grid(0.0, 1.0, 1001, 1.0), &grid(0.0, 3.0, 1001, 1.0));
    for (m1, p1, m2, p2) in [
        (101, 1.0, 101, 1.0),
        (101, 2.0, 101, 1.0),
        (101, 1.0, 101, 2.0),
        (401, 1.0, 81, 1.0),
        (81, 1.5, 301, 2.0),
    ] {
        let (t2, spe) = statistics(&grid(0.0, 1.0, m1, p1), &grid(0.0, 3.0, m2, p2));
        assert_close(&t2, &dense.0, 0.1, "T²");
        assert_close(&spe, &dense.1, 0.1, "SPE");
    }
}
