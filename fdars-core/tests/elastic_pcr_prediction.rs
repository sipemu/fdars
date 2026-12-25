//! GH #161: scores of new curves on elastic FPCA components are computed as those of the fit.
//!
//! The Karcher iteration aligns the curves to a mean, updates the mean once more and then centres
//! all warps. `elastic_pcr`, `jfpca_fit` and `elastic_pca_tolerance_region` keep what the curves were
//! aligned to, so a training curve gets its training scores. fdasrvf 2.6.0 and fdasrsf 2.7.5 align new
//! curves to the centred mean: on the 30 curves of `sample` with 41 points, their predictions for
//! the training curves differ from the fitted values by an RMSE of 0.31 and 0.33 (vertical), 0.28 and
//! 0.28 (horizontal), 0.05 and 0.05 (joint).

use fdars_core::alignment::srsf_transform;
use fdars_core::elastic_regression::{
    elastic_pcr, predict_elastic_pcr, try_predict_elastic_pcr, ElasticPcrResult, PcaMethod,
};
use fdars_core::matrix::FdMatrix;
use fdars_core::tolerance::{
    elastic_pca_tolerance_region, elastic_pca_tolerance_region_from_karcher,
    ElasticPcaToleranceConfig,
};
use fdars_core::{jfpca_fit, FdarError};

const METHODS: [PcaMethod; 3] = [PcaMethod::Vertical, PcaMethod::Horizontal, PcaMethod::Joint];

/// Two peaks; the responses depend on their heights and on the phase.
fn sample(n: usize, t: &[f64], first: usize) -> (FdMatrix, Vec<f64>) {
    let (t0, t1) = (t[0], t[t.len() - 1]);
    let mut data = FdMatrix::zeros(n, t.len());
    let mut y = vec![0.0; n];
    for i in 0..n {
        let u = (i + first) as f64;
        let (a, b) = (2.0 + 0.8 * (1.7 * u).sin(), 1.0 + 0.7 * (2.3 * u).cos());
        let c = (2.9 * u + 0.4).sin();
        for (j, &tj) in t.iter().enumerate() {
            let s = ((tj - t0) / (t1 - t0)).powf(1.0 + 0.45 * c);
            let peak = |p: f64| (-((s - p) / 0.1).powi(2) / 2.0).exp();
            data[(i, j)] = a * peak(0.3) + b * peak(0.7);
        }
        y[i] = 2.0 * (a - 2.0) - 1.5 * (b - 1.0) + c;
    }
    (data, y)
}

fn even_grid(m: usize) -> Vec<f64> {
    (0..m).map(|j| j as f64 / (m - 1) as f64).collect()
}

fn uneven_grid(m: usize) -> Vec<f64> {
    even_grid(m).iter().map(|s| s * s + 0.4 * s).collect()
}

fn largest_difference(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    let differences = a.iter().zip(b).map(|(x, y)| (x - y).abs());
    differences.fold(0.0, |s, d| if d.is_nan() { d } else { f64::max(s, d) })
}

fn rmse(a: &[f64], b: &[f64]) -> f64 {
    let sse: f64 = a.iter().zip(b).map(|(x, y)| (x - y).powi(2)).sum();
    (sse / a.len() as f64).sqrt()
}

fn scores(fit: &ElasticPcrResult) -> &FdMatrix {
    match fit.pca_method {
        PcaMethod::Vertical => &fit.vert_fpca.as_ref().unwrap().scores,
        PcaMethod::Horizontal => &fit.horiz_fpca.as_ref().unwrap().scores,
        _ => &fit.joint_fpca.as_ref().unwrap().scores,
    }
}

#[test]
fn predictions_for_the_training_curves_are_the_fitted_values() {
    // 61 even points start on a coarse grid; 10 * t is another unit of time.
    let scaled = even_grid(31).iter().map(|s| 5.0 + 10.0 * s).collect();
    for t in [even_grid(41), even_grid(61), uneven_grid(31), scaled] {
        let (data, y) = sample(12, &t, 0);
        for method in METHODS {
            for (lambda, max_iter) in [(0.0, 1), (0.0, 12), (1.0, 12)] {
                let fit = elastic_pcr(&data, &y, &t, 3, method, lambda, max_iter, 1e-4).unwrap();
                let d = largest_difference(&fit.predict(&data, &t), &fit.fitted_values);
                assert!(
                    d < 1e-9,
                    "{method:?}, {} points, lambda {lambda}, {max_iter} iterations: {d}",
                    t.len()
                );
            }
        }
    }
}

/// Scores, coefficients, alpha and fitted values of the fit belong together: the residuals of the
/// least squares fit are orthogonal to the scores, and the scores are those of `aligned_data`.
#[test]
fn parts_of_the_fit_belong_together() {
    let t = even_grid(41);
    let (n, m) = (20, 41);
    let (data, y) = sample(n, &t, 0);
    for method in METHODS {
        for lambda in [0.0, 0.01] {
            let fit = elastic_pcr(&data, &y, &t, 3, method, lambda, 12, 1e-4).unwrap();
            let s = scores(&fit);
            let linear: Vec<f64> = (0..n)
                .map(|i| fit.alpha + (0..3).map(|k| fit.coefficients[k] * s[(i, k)]).sum::<f64>())
                .collect();
            assert!(largest_difference(&linear, &fit.fitted_values) < 1e-12);
            let residuals: Vec<f64> = y.iter().zip(&linear).map(|(a, b)| a - b).collect();
            assert!(residuals.iter().sum::<f64>().abs() < 1e-9);
            for k in 0..3 {
                let product: f64 = (0..n).map(|i| residuals[i] * s[(i, k)]).sum();
                assert!(product.abs() < 1e-9, "{method:?} {k}: {product}");
            }
            if let Some(fpca) = &fit.vert_fpca {
                let aligned = &fit.karcher.aligned_data;
                let q = srsf_transform(aligned, &t);
                for (i, k) in (0..n).flat_map(|i| (0..3).map(move |k| (i, k))) {
                    let level = aligned[(i, m / 2)].abs().sqrt() * aligned[(i, m / 2)].signum();
                    let parts = (0..=m).map(|j| {
                        let v = if j < m { q[(i, j)] } else { level };
                        (v - fpca.mean_q[j]) * fpca.eigenfunctions_q[(k, j)]
                    });
                    assert!((parts.sum::<f64>() - s[(i, k)]).abs() < 1e-10);
                }
            }
        }
    }
}

#[test]
fn new_curves_are_predicted_about_as_well_as_the_training_curves() {
    for t in [even_grid(41), uneven_grid(41)] {
        let (data, y) = sample(30, &t, 0);
        let (new, y_new) = sample(100, &t, 1000);
        for method in METHODS {
            for lambda in [0.0, 1.0] {
                let fit = elastic_pcr(&data, &y, &t, 3, method, lambda, 12, 1e-4).unwrap();
                let (train, test) = (
                    rmse(&fit.fitted_values, &y),
                    rmse(&fit.predict(&new, &t), &y_new),
                );
                // sd(y) is 1.5.
                assert!(
                    test < 1.5 * train,
                    "{method:?}, lambda {lambda}: {test} for new curves, {train} in the fit"
                );
            }
        }
    }
}

/// Predictions on an uneven grid are as close to those on a fine even grid as the fitted values are.
#[test]
fn predictions_on_an_uneven_grid_agree_with_a_fine_even_grid() {
    let run = |t: &[f64], method: PcaMethod| {
        let (data, y) = sample(20, t, 0);
        let (new, _) = sample(30, t, 1000);
        let fit = elastic_pcr(&data, &y, t, 2, method, 0.0, 10, 1e-4).unwrap();
        (fit.predict(&new, t), fit.fitted_values)
    };
    // Both grids go from 0 to 1.4.
    let fine: Vec<f64> = even_grid(121).iter().map(|s| 1.4 * s).collect();
    let uneven = uneven_grid(61);
    for method in METHODS {
        let ((p, fitted), (p_fine, fitted_fine)) = (run(&uneven, method), run(&fine, method));
        let (new, training) = (rmse(&p, &p_fine), rmse(&fitted, &fitted_fine));
        // sd(y) is 1.5.
        assert!(
            new < 2.0 * training && new < 0.3,
            "{method:?}: {new} for new curves, {training} in the fit"
        );
    }
}

#[test]
fn a_curve_with_nan_has_no_prediction_and_does_not_change_the_others() {
    let t = even_grid(31);
    let (data, y) = sample(16, &t, 0);
    let mut new = data.clone();
    new[(3, 7)] = f64::NAN;
    new[(5, 0)] = f64::INFINITY;
    for method in METHODS {
        let fit = elastic_pcr(&data, &y, &t, 2, method, 0.0, 5, 1e-4).unwrap();
        let p = fit.try_predict(&new, &t).unwrap();
        let (p0, clean) = (predict_elastic_pcr(&fit, &new, &t), fit.predict(&data, &t));
        for i in 0..16 {
            if i == 3 || i == 5 {
                assert!(p[i].is_nan() && p0[i].is_nan());
            } else {
                assert_eq!((p[i], p0[i]), (clean[i], clean[i]));
            }
        }
    }
}

#[test]
fn input_that_does_not_match_the_fit_gives_an_error_or_nan() {
    let t = even_grid(31);
    let (data, y) = sample(16, &t, 0);
    let fit = elastic_pcr(&data, &y, &t, 2, PcaMethod::Joint, 0.0, 5, 1e-4).unwrap();
    let (short, _) = sample(4, &even_grid(30), 0);
    let r = try_predict_elastic_pcr(&fit, &short, &even_grid(30));
    assert!(matches!(r, Err(FdarError::InvalidDimension { .. })));
    let r = fit.try_predict(&data, &t[..30]);
    assert!(matches!(r, Err(FdarError::InvalidDimension { .. })));
    // The right length, but not the grid of the fit.
    let falling: Vec<f64> = t.iter().map(|s| 1.0 - s).collect();
    let wider: Vec<f64> = t.iter().map(|s| 2.0 * s).collect();
    for grid in [falling, wider, uneven_grid(31)] {
        let r = fit.try_predict(&data, &grid);
        assert!(matches!(r, Err(FdarError::InvalidParameter { .. })));
        assert!(fit.predict(&data, &grid).iter().all(|p| p.is_nan()));
    }
    let none = fit.predict(&FdMatrix::zeros(0, 31), &t);
    assert!(none.is_empty());

    // A fit whose public fields were changed.
    let mut broken = fit.clone();
    broken.joint_fpca = None;
    assert!(broken.try_predict(&data, &t).is_err());
    let mut broken = fit.clone();
    broken.template.srsf.pop();
    assert!(broken.try_predict(&data, &t).is_err());
    let mut broken = fit;
    broken.coefficients.pop();
    let p = broken.predict(&data, &t);
    assert!(p.len() == 16 && p.iter().all(|p| p.is_nan()));
}

#[test]
fn jfpca_transform_gives_the_training_scores() {
    for t in [even_grid(41), uneven_grid(31)] {
        let (data, _) = sample(12, &t, 0);
        for lambda in [0.0, 1.0] {
            let model = jfpca_fit(&data, &t, 3, None, lambda, 12).unwrap();
            let new = model.transform(&data).unwrap();
            let training = &model.joint_result.scores;
            let d = largest_difference(new.scores.as_slice(), training.as_slice());
            assert!(d < 1e-9, "lambda {lambda}: {d}");
            assert_eq!(new.warping, model.training_gammas);
            assert_eq!(new.aligned, model.training_aligned);
        }
    }
}

#[test]
fn tolerance_region_projects_the_training_curves_to_their_scores() {
    for t in [even_grid(41), uneven_grid(31)] {
        let (data, _) = sample(12, &t, 0);
        for lambda in [0.0, 1.0] {
            let mut cfg = ElasticPcaToleranceConfig::default();
            cfg.ncomp = 3;
            cfg.n_mc = 200;
            cfg.warp.lambda = lambda;
            let region = elastic_pca_tolerance_region(&data, &t, &cfg).unwrap();
            let p = region.project(&data).unwrap();
            let d = largest_difference(p.as_slice(), region.joint.scores.as_slice());
            assert!(d < 1e-9, "lambda {lambda}: {d}");
        }
    }
}

/// Without the template of the Karcher iteration, new curves are aligned to the mean as before.
#[test]
fn region_from_an_alignment_uses_its_mean_as_the_template() {
    let t = even_grid(31);
    let (data, _) = sample(12, &t, 0);
    let mut cfg = ElasticPcaToleranceConfig::default();
    cfg.ncomp = 2;
    cfg.n_mc = 200;
    let km = fdars_core::alignment::karcher_mean_with_config(&data, &t, 20, 1e-4, &cfg.warp);
    let region = elastic_pca_tolerance_region_from_karcher(&km.unwrap(), &t, &cfg).unwrap();
    assert!(region.karcher_template.is_none());
    let aligned = fdars_core::alignment::align_to_target_with_config(
        &data,
        &region.template,
        &t,
        &region.warp,
    )
    .unwrap();
    assert_eq!(
        region.project(&data).unwrap(),
        region
            .project_aligned(&aligned.aligned_data, &aligned.gammas)
            .unwrap()
    );
}

/// Models saved by version 0.50.0 have no template. They load and align to the mean, as before.
#[cfg(feature = "serde")]
#[test]
fn saved_models_load_with_and_without_the_template() {
    use fdars_core::{ElasticPcaToleranceRegion, JfpcaModel};
    let t = even_grid(31);
    let (data, _) = sample(12, &t, 0);
    let model = jfpca_fit(&data, &t, 2, Some(1.0), 0.0, 5).unwrap();
    let mut json = serde_json::to_value(&model).unwrap();
    let load =
        |v: &serde_json::Value| -> JfpcaModel { serde_json::from_str(&v.to_string()).unwrap() };
    let same = load(&json).transform(&data).unwrap();
    let training = model.joint_result.scores.as_slice();
    assert!(largest_difference(same.scores.as_slice(), training) < 1e-8);
    json.as_object_mut().unwrap().remove("template");
    let old = load(&json);
    assert!(old.template.is_none());
    let aligned = fdars_core::alignment::align_to_target(&data, &old.karcher_mean, &t, 0.0);
    let warps = old.transform(&data).unwrap().warping;
    // JSON may change the last digit of the mean.
    assert!(largest_difference(warps.as_slice(), aligned.gammas.as_slice()) < 1e-12);

    let mut cfg = ElasticPcaToleranceConfig::default();
    cfg.ncomp = 2;
    cfg.n_mc = 200;
    let region = elastic_pca_tolerance_region(&data, &t, &cfg).unwrap();
    let mut json = serde_json::to_value(&region).unwrap();
    json.as_object_mut().unwrap().remove("karcher_template");
    let old: ElasticPcaToleranceRegion = serde_json::from_str(&json.to_string()).unwrap();
    assert!(old.karcher_template.is_none() && old.project(&data).is_ok());
}
