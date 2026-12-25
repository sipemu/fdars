//! Models give the same results in all units of the curves, the response, the covariates and the grid
//! (GH #160). The references are closed forms, an enumeration, or the fit of the data in ordinary units.

use fdars_core::basis::bspline_basis;
use fdars_core::boosting_regression::{boost_fofr, boost_fosr, gamlss_fosr, BoostingConfig};
use fdars_core::classification::{
    fclassif_lda, fclassif_lda_fit, fclassif_qda, fclassif_qda_fit, ClassifFit,
};
use fdars_core::cv::metric_r_squared;
use fdars_core::explain_generic::FpcPredictor;
use fdars_core::fem_smoothing::{fem_basis_eval, fem_smooth};
use fdars_core::function_on_scalar::{fanova_seeded, fosr};
use fdars_core::helpers::r_squared;
use fdars_core::irreg_fdata::IrregFdata;
use fdars_core::matrix::FdMatrix;
use fdars_core::optimal_design::{optimal_design, DesignCriterion, OptDesConfig, OptimalityKind};
use fdars_core::pace_fpca::{pace_fpca, PaceFpcaConfig, PaceFpcaResult};
use fdars_core::scalar_on_function::fregre_l1;
use fdars_core::scoring::functional_explained_variance;
use fdars_core::smooth_basis::smooth_monotone;

const SCALES: [f64; 6] = [1e-9, 1e-6, 1e-3, 1e3, 1e6, 1e9];

/// Deterministic values in (-1, 1) without structure.
fn noise(i: usize, k: usize) -> f64 {
    let v = ((i * 97 + k * 389 + 1) as f64 * 12.9898).sin() * 43758.5453;
    2.0 * (v - v.floor()) - 1.0
}

struct Sample {
    t: Vec<f64>,
    x: FdMatrix,
    z: FdMatrix,
    curves: FdMatrix,
    classes: Vec<usize>,
}

/// `n` curves in three classes that overlap, two covariates and functional responses.
fn sample(n: usize, m: usize) -> Sample {
    let t: Vec<f64> = (0..m).map(|j| j as f64 / (m - 1) as f64).collect();
    let mut x = FdMatrix::zeros(n, m);
    let mut z = FdMatrix::zeros(n, 2);
    let mut curves = FdMatrix::zeros(n, m);
    let classes: Vec<usize> = (0..n).map(|i| i % 3).collect();
    for i in 0..n {
        let shift = 0.5 * classes[i] as f64;
        z[(i, 0)] = 2.0 + noise(i, 10) + shift;
        z[(i, 1)] = noise(i, 11);
        for (j, &s) in t.iter().enumerate() {
            x[(i, j)] = shift
                + (0..6)
                    .map(|k| noise(i, k) * ((k + 1) as f64 * 1.7 * s + k as f64).sin())
                    .sum::<f64>();
            curves[(i, j)] = x[(i, j)] * (1.0 + s) + z[(i, 0)] * s + 0.4 * noise(i, 20 + j);
        }
    }
    Sample {
        t,
        x,
        z,
        curves,
        classes,
    }
}

fn scaled_vec(x: &[f64], c: f64) -> Vec<f64> {
    x.iter().map(|v| v * c).collect()
}

fn scaled(x: &FdMatrix, c: f64) -> FdMatrix {
    FdMatrix::from_column_major(scaled_vec(x.as_slice(), c), x.nrows(), x.ncols()).unwrap()
}

/// `b = factor * a` up to `tolerance` times the largest value.
#[track_caller]
fn assert_scaled(a: &[f64], b: &[f64], factor: f64, tolerance: f64) {
    assert_eq!(a.len(), b.len());
    let size = a.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    for (p, q) in a.iter().zip(b) {
        let error = (p - q / factor).abs();
        assert!(error <= tolerance * size, "{p} and {q} / {factor}");
    }
}

fn probabilities(fit: &ClassifFit, x: &FdMatrix, z: &FdMatrix) -> Vec<f64> {
    let scores = fit.project(x);
    (0..x.nrows())
        .map(|i| fit.predict_from_scores(&scores.row(i), Some(&z.row(i))))
        .collect()
}

#[test]
fn discriminant_analysis_does_not_depend_on_units() {
    let s = sample(36, 25);
    let two: Vec<usize> = s.classes.iter().map(|&c| usize::from(c > 0)).collect();
    let run = |x: &FdMatrix, z: &FdMatrix| {
        let labels = [
            fclassif_lda(x, &s.classes, Some(z), 4).unwrap().predicted,
            fclassif_qda(x, &s.classes, Some(z), 4).unwrap().predicted,
        ];
        let lda = fclassif_lda_fit(x, &two, Some(z), 4).unwrap();
        let qda = fclassif_qda_fit(x, &two, Some(z), 4).unwrap();
        let mut p = probabilities(&lda, x, z);
        p.extend(probabilities(&qda, x, z));
        (labels, p)
    };
    let (labels, p) = run(&s.x, &s.z);
    for c in SCALES {
        // The ridge of covariates with a variance above 1 stays at 1e-6.
        let tolerance = if c > 1.0 { 1e-5 } else { 1e-7 };
        for (x, z, tolerance) in [
            (scaled(&s.x, c), s.z.clone(), 1e-7),
            (s.x.clone(), scaled(&s.z, c), tolerance),
        ] {
            let other = run(&x, &z);
            assert_eq!(labels, other.0, "{c}");
            assert_scaled(&p, &other.1, 1.0, tolerance);
        }
    }
}

#[test]
fn a_class_with_few_curves_does_not_make_qda_depend_on_units() {
    // Four curves and six components: the ridge decides, so it must have the units of the scores.
    let s = sample(36, 25);
    let classes: Vec<usize> = (0..36).map(|i| usize::from(i % 9 != 0)).collect();
    let base = fclassif_qda(&s.x, &classes, None, 6).unwrap().predicted;
    for c in SCALES {
        let fit = fclassif_qda(&scaled(&s.x, c), &classes, None, 6).unwrap();
        assert_eq!(base, fit.predicted, "{c}");
    }
}

#[test]
fn large_collinear_covariates_are_an_error_whatever_the_rounding() {
    let s = sample(36, 25);
    for k in 0..20 {
        let z: Vec<f64> = (0..36).map(|i| 1e6 * noise(i, 60 + k)).collect();
        let z = FdMatrix::from_column_major([z.clone(), z].concat(), 36, 2).unwrap();
        assert!(fclassif_lda(&s.x, &s.classes, Some(&z), 2).is_err(), "{k}");
        assert!(fclassif_qda(&s.x, &s.classes, Some(&z), 2).is_err(), "{k}");
    }
}

/// Least-squares lines of the columns of `y` on `x`.
fn lines(x: &[f64], y: &FdMatrix) -> FdMatrix {
    let (n, m) = y.shape();
    let center = |v: &[f64]| v.iter().sum::<f64>() / n as f64;
    let mean_x = center(x);
    let sxx: f64 = x.iter().map(|v| (v - mean_x).powi(2)).sum();
    let mut fitted = FdMatrix::zeros(n, m);
    for j in 0..m {
        let mean_y = center(y.column(j));
        let sxy: f64 = (0..n).map(|i| (x[i] - mean_x) * y[(i, j)]).sum();
        for i in 0..n {
            fitted[(i, j)] = mean_y + sxy / sxx * (x[i] - mean_x);
        }
    }
    fitted
}

#[test]
fn boosting_with_a_dominant_penalty_gives_the_least_squares_line() {
    let s = sample(36, 9);
    let z = FdMatrix::from_column_major(s.z.column(0).to_vec(), 36, 1).unwrap();
    let mut config = BoostingConfig::default();
    config.mstop = 1;
    config.nu = 1.0;
    let line = lines(z.column(0), &s.curves);
    // The default penalty is that of a predictor in ordinary units.
    for c in [1e-9, 1e-6, 1e-5] {
        let z = scaled(&z, c);
        let fit = boost_fosr(&s.curves, &z, &s.t, &config).unwrap();
        assert_scaled(line.as_slice(), fit.fitted.as_slice(), 1.0, 1e-5);
        // One full step for the mean, with a constant variance.
        let fit = gamlss_fosr(&s.curves, &z, &s.t, &config).unwrap();
        assert_scaled(line.as_slice(), fit.mu_fitted.as_slice(), 1.0, 1e-5);
    }
}

#[test]
fn boosting_does_not_depend_on_units() {
    let s = sample(36, 9);
    let mut config = BoostingConfig::default();
    config.mstop = 40;
    config.nbasis = 8;
    config.lambda = 0.01;
    let base = gamlss_fosr(&s.curves, &s.z, &s.t, &config).unwrap();
    let boost = boost_fosr(&s.curves, &s.z, &s.t, &config).unwrap();
    // The mean is fitted about as well as by least squares.
    let mean_r2 = |fitted: &FdMatrix| {
        let r2 = |j| metric_r_squared(s.curves.column(j), fitted.column(j));
        (0..9).map(r2).sum::<f64>() / 9.0
    };
    assert!(mean_r2(&base.mu_fitted) > mean_r2(&boost.fitted) - 0.05);
    for c in SCALES {
        let y = scaled(&s.curves, c);
        let fit = gamlss_fosr(&y, &s.z, &s.t, &config).unwrap();
        let (mu, sigma) = (&fit.mu_fitted, &fit.sigma_fitted);
        assert_scaled(base.mu_fitted.as_slice(), mu.as_slice(), c, 1e-9);
        assert_scaled(base.sigma_fitted.as_slice(), sigma.as_slice(), c, 1e-9);
        // The log density of c * y is that of y minus ln(c).
        let shift = 36.0 * 9.0 * c.ln();
        assert!((fit.log_likelihood + shift - base.log_likelihood).abs() < 1e-6);
        // The penalty has the units of the predictor to the power 3.
        let mut other = config.clone();
        other.lambda = 0.01 * c * c * c;
        let fit = gamlss_fosr(&s.curves, &scaled(&s.z, c), &s.t, &other).unwrap();
        assert_scaled(
            base.mu_fitted.as_slice(),
            fit.mu_fitted.as_slice(),
            1.0,
            1e-7,
        );
    }
}

/// Smallest sum of absolute residuals of `y` on the rows `design`: a solution goes through three points.
fn least_absolute_deviations(design: &[[f64; 3]], y: &[f64]) -> f64 {
    let det = |a: &[f64; 3], b: &[f64; 3], c: &[f64; 3]| {
        a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0])
            + a[2] * (b[0] * c[1] - b[1] * c[0])
    };
    let n = y.len();
    let mut best = f64::INFINITY;
    for (i, j, k) in (0..n)
        .flat_map(|i| (0..n).flat_map(move |j| (0..n).map(move |k| (i, j, k))))
        .filter(|&(i, j, k)| i < j && j < k)
    {
        // The value of the plane through the points at a row, by Cramer's rule.
        let (a, b, c) = (&design[i], &design[j], &design[k]);
        let whole = det(a, b, c);
        let loss = design
            .iter()
            .zip(y)
            .map(|(r, v)| {
                let plane = y[i] * det(r, b, c) + y[j] * det(a, r, c) + y[k] * det(a, b, r);
                (v - plane / whole).abs()
            })
            .sum::<f64>();
        best = best.min(loss);
    }
    best
}

#[test]
fn least_absolute_deviations_do_not_depend_on_units() {
    let n = 15;
    let s = sample(n, 25);
    let y: Vec<f64> = (0..n)
        .map(|i| 3.0 + noise(i, 0) + 0.5 * s.z[(i, 0)] + 0.4 * noise(i, 12))
        .collect();
    let z = FdMatrix::from_column_major(s.z.column(0).to_vec(), n, 1).unwrap();
    let base = fregre_l1(&s.x, &y, Some(&z), 1).unwrap();
    let design: Vec<[f64; 3]> = (0..n)
        .map(|i| [1.0, base.fpca.scores[(i, 0)], z[(i, 0)]])
        .collect();
    let best = least_absolute_deviations(&design, &y);
    let check = |x: &FdMatrix, z: &FdMatrix, c: f64| {
        let fit = fregre_l1(x, &scaled_vec(&y, c), Some(z), 1).unwrap();
        assert_scaled(&base.fitted_values, &fit.fitted_values, c, 1e-9);
        assert_eq!(base.iterations, fit.iterations);
        let loss: f64 = fit.residuals.iter().map(|r| r.abs() / c).sum();
        assert!(loss < best * (1.0 + 1e-3), "{loss} instead of {best}");
    };
    for c in SCALES {
        check(&s.x, &z, c);
        check(&scaled(&s.x, c), &z, 1.0);
        check(&s.x, &scaled(&z, c), 1.0);
    }
}

#[test]
fn monotone_smoothing_does_not_depend_on_units() {
    let m = 41;
    let t: Vec<f64> = (0..m).map(|j| j as f64 / 40.0).collect();
    // Within the model: the log derivative is linear in t.
    let y: Vec<f64> = t.iter().map(|t| 2.0 - (1.5 * t).exp()).collect();
    for c in SCALES {
        for (y_unit, t_unit) in [(c, 1.0), (1.0, c)] {
            let (y2, t2) = (scaled_vec(&y, y_unit), scaled_vec(&t, t_unit));
            let fit = smooth_monotone(&y2, &t2, 6, 4, 0.0, 200).unwrap();
            assert!(fit.converged, "{y_unit} {t_unit}");
            assert_scaled(&y, &fit.fitted, y_unit, 1e-4);
        }
    }
    // Constant data, with and without a level.
    for level in [0.0, 1e-9, 5.0, 1e9] {
        let fit = smooth_monotone(&vec![level; m], &t, 6, 4, 0.0, 200).unwrap();
        for v in fit.fitted {
            assert!((v - level).abs() <= 1e-6 * level.max(1e-6), "{level}: {v}");
        }
    }
}

#[test]
fn finite_elements_work_on_small_meshes() {
    let nodes = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
    let triangles = [[0, 1, 2], [0, 2, 3]];
    let at: Vec<[f64; 2]> = (0..12)
        .map(|i| [0.5 + 0.4 * noise(i, 1), 0.5 + 0.4 * noise(i, 2)])
        .collect();
    let y: Vec<f64> = at.iter().map(|p| 1.0 + 2.0 * p[0] - p[1]).collect();
    let unit = |p: &[[f64; 2]], c: f64| -> Vec<[f64; 2]> {
        p.iter().map(|v| [v[0] * c, v[1] * c]).collect()
    };
    for c in SCALES {
        let (nodes, at) = (unit(&nodes, c), unit(&at, c));
        // A linear function without a penalty: the values at the nodes are those of the function.
        let fit = fem_smooth(&nodes, &triangles, &at, &y, 0.0).unwrap();
        assert_scaled(&[1.0, 3.0, 2.0, 0.0], &fit.node_values, 1.0, 1e-7);
        // No triangle: three nodes on a line, parallel to an axis or not.
        for line in [[1.0, 0.0], [1.0, 1.0], [0.3, 0.7]] {
            let point = |k: f64| [k * line[0] * c, k * line[1] * c];
            let nodes = [point(0.0), point(1.0), point(3.0)];
            assert!(fem_basis_eval(&nodes, &[[0, 1, 2]], &[point(0.5)]).is_err());
        }
    }
}

fn sparse_fit(s: &Sample, y_unit: f64, t_unit: f64, sigma2: f64) -> PaceFpcaResult {
    let seen = |i: usize| (0..25).filter(move |j| (i + j) % 4 == 0);
    let points: Vec<Vec<f64>> = (0..36)
        .map(|i| seen(i).map(|j| s.t[j] * t_unit).collect())
        .collect();
    let values: Vec<Vec<f64>> = (0..36)
        .map(|i| seen(i).map(|j| s.curves[(i, j)] * y_unit).collect())
        .collect();
    let config = PaceFpcaConfig {
        bandwidth: 0.15 * t_unit,
        sigma2: sigma2 * y_unit * y_unit,
        work_grid: (0..21).map(|j| f64::from(j) / 20.0 * t_unit).collect(),
        ..Default::default()
    };
    pace_fpca(&IrregFdata::from_lists(&points, &values), &config).unwrap()
}

#[test]
fn sparse_curves_and_designs_do_not_depend_on_units() {
    let s = sample(36, 25);
    // With the smaller error variance, the covariances of the observations need a ridge. What is left of
    // the prior variance is then a few rounding errors, so its determinant is known only roughly.
    for (sigma2, tolerance) in [(0.05, 1e-6), (1e-14, 1.0)] {
        let run = |y_unit: f64, t_unit: f64, kind: OptimalityKind| {
            let fit = sparse_fit(&s, y_unit, t_unit, sigma2);
            let config = OptDesConfig {
                candidate_grid: fit.argvals.clone(),
                budget: 4,
                criterion: DesignCriterion::Score(kind),
            };
            let design = optimal_design(&fit, &config).unwrap();
            (fit, design)
        };
        let (base, a) = run(1.0, 1.0, OptimalityKind::A);
        let (_, d) = run(1.0, 1.0, OptimalityKind::D);
        for c in SCALES {
            for (y_unit, t_unit) in [(c, 1.0), (1.0, c)] {
                let (fit, other) = run(y_unit, t_unit, OptimalityKind::A);
                assert_scaled(base.fitted.as_slice(), fit.fitted.as_slice(), y_unit, 1e-5);
                if sigma2 > 1e-3 {
                    assert_eq!(a.selected_indices, other.selected_indices);
                }
                let size = y_unit * y_unit * t_unit;
                let prior: f64 = base.eigenvalues.iter().sum();
                for (p, q) in a.criterion_trace.iter().zip(&other.criterion_trace) {
                    assert!((p - q / size).abs() < 1e-6 * prior, "{p}, {q} / {size}");
                }
                let (_, other) = run(y_unit, t_unit, OptimalityKind::D);
                // log det of a covariance in units of y² t.
                let shift = base.ncomp as f64 * size.ln();
                for (p, q) in d.criterion_trace.iter().zip(&other.criterion_trace) {
                    assert!((p + shift - q).abs() < tolerance, "{p} + {shift}, {q}");
                }
            }
        }
    }
}

#[test]
fn design_points_are_found_on_small_and_large_grids() {
    let s = sample(36, 25);
    for c in [1e-10, 1e-8, 1.0, 1e9] {
        let fit = sparse_fit(&s, 1.0, c, 0.05);
        // The same point, computed in another way.
        let wanted = [3, 11, 17];
        let config = OptDesConfig {
            candidate_grid: wanted.iter().map(|&j| c * (j as f64 * 0.05)).collect(),
            budget: 3,
            criterion: DesignCriterion::Trajectory,
        };
        let mut found = optimal_design(&fit, &config).unwrap().selected_indices;
        found.sort_unstable();
        assert_eq!(found, wanted, "{c}");
        let mut off_grid = config.clone();
        off_grid.candidate_grid[0] = 0.17 * c;
        assert!(optimal_design(&fit, &off_grid).is_err(), "{c}");
    }
}

#[test]
fn explained_variance_does_not_depend_on_units() {
    let s = sample(36, 25);
    let n = 36;
    let y = s.curves.column(4);
    let residuals: Vec<f64> = (0..n).map(|i| 0.3 * noise(i, 50)).collect();
    let mean = y.iter().sum::<f64>() / n as f64;
    let total: f64 = y.iter().map(|v| (v - mean).powi(2)).sum();
    let expected = 1.0 - residuals.iter().map(|r| r * r).sum::<f64>() / total;
    let base = fosr(&s.curves, &s.z, 0.0).unwrap();
    let explained = functional_explained_variance(&s.curves, &base.fitted, &s.t).unwrap();
    let f = fanova_seeded(&s.curves, &s.classes, 9, 1).unwrap();
    let mut config = BoostingConfig::default();
    config.mstop = 10;
    config.nbasis = 8;
    let boost = |y: &FdMatrix| {
        let scalar = boost_fosr(y, &s.z, &s.t, &config).unwrap();
        let functional = boost_fofr(&[&s.x], &[&s.t], y, &s.t, &config).unwrap();
        [scalar.r_squared_t, functional.r_squared_t].concat()
    };
    let boosted = boost(&s.curves);
    for c in SCALES {
        let (y, residuals) = (scaled_vec(y, c), scaled_vec(&residuals, c));
        let predicted: Vec<f64> = y.iter().zip(&residuals).map(|(y, r)| y - r).collect();
        assert!((r_squared(&y, &residuals) - expected).abs() < 1e-12);
        assert!((metric_r_squared(&y, &predicted) - expected).abs() < 1e-12);
        let curves = scaled(&s.curves, c);
        let fit = fosr(&curves, &s.z, 0.0).unwrap();
        assert_scaled(&base.r_squared_t, &fit.r_squared_t, 1.0, 1e-9);
        assert_scaled(&boosted, &boost(&curves), 1.0, 1e-9);
        for t_unit in [1.0, c] {
            let t = scaled_vec(&s.t, t_unit);
            let other = functional_explained_variance(&curves, &fit.fitted, &t).unwrap();
            assert!((other - explained).abs() < 1e-9, "{c}: {other}");
        }
        let other = fanova_seeded(&curves, &s.classes, 9, 1).unwrap();
        assert_scaled(&f.f_statistic_t, &other.f_statistic_t, 1.0, 1e-9);
        // A constant response has no variance to explain, also with rounding errors in the mean.
        assert_eq!(r_squared(&vec![0.1 * c; n], &residuals), 0.0);
        assert_eq!(metric_r_squared(&vec![0.1 * c; n], &predicted), 0.0);
    }
}

#[test]
fn spline_bases_work_on_short_grids() {
    let t: Vec<f64> = (0..21).map(|j| f64::from(j) / 20.0).collect();
    let base = bspline_basis(&t, 5, 4);
    for c in [1e-12, 1e-9, 1e6] {
        assert_scaled(&base, &bspline_basis(&scaled_vec(&t, c), 5, 4), 1.0, 1e-9);
    }
}
