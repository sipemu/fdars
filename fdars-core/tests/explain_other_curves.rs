//! GH #155: explanations of curves other than the training curves.
//!
//! Reference values come from the public predict functions and from refits without a curve.

use fdars_core::explain::*;
use fdars_core::explain_generic::generic_friedman_h;
use fdars_core::matrix::FdMatrix;
use fdars_core::scalar_on_function::{
    fregre_lm, functional_logistic, predict_fregre_lm, predict_functional_logistic, FregreLmResult,
    FunctionalLogisticResult,
};
use fdars_core::FdarError;

const N: usize = 40;
const M: usize = 15;
const K: usize = 3;

struct Curves {
    x: FdMatrix,
    z: FdMatrix,
    y: Vec<f64>,
    y01: Vec<f64>,
}

fn wave(i: usize, freq: f64) -> f64 {
    (freq * i as f64 + 0.3).sin()
}

/// Curves with three free scores and two covariates. The mean depends on `shift`.
fn curves(n: usize, shift: usize) -> Curves {
    let mut c = Curves {
        x: FdMatrix::zeros(n, M),
        z: FdMatrix::zeros(n, 2),
        y: vec![0.0; n],
        y01: vec![0.0; n],
    };
    let level = 0.004 * shift as f64;
    for i in 0..n {
        let u = i + shift;
        let (a, b, d) = (wave(u, 1.7) + level, wave(u, 2.9), wave(u, 4.3));
        for j in 0..M {
            let t = j as f64 / (M - 1) as f64;
            c.x[(i, j)] =
                a * (3.0 * t).sin() + 0.8 * b * (5.0 * t).cos() + 0.5 * d * (9.0 * t).sin();
        }
        c.z[(i, 0)] = 0.7 * a + wave(u, 0.9) + 1.0;
        c.z[(i, 1)] = wave(u, 0.5);
        let eta = a - b + 1.5 * (c.z[(i, 0)] - 1.0) - c.z[(i, 1)];
        c.y[i] = eta + 0.3 * wave(u, 12.3);
        c.y01[i] = f64::from(eta + 1.5 * wave(u, 12.3) > 0.0);
    }
    c
}

fn select(c: &Curves, rows: &[usize]) -> Curves {
    let pick = |a: &FdMatrix| {
        let mut out = FdMatrix::zeros(rows.len(), a.ncols());
        for (r, &i) in rows.iter().enumerate() {
            for j in 0..a.ncols() {
                out[(r, j)] = a[(i, j)];
            }
        }
        out
    };
    Curves {
        x: pick(&c.x),
        z: pick(&c.z),
        y: rows.iter().map(|&i| c.y[i]).collect(),
        y01: rows.iter().map(|&i| c.y01[i]).collect(),
    }
}

/// A part of the training curves, a permutation of them, and new ones (as many, fewer, more).
fn other_curves(train: &Curves) -> Vec<(&'static str, Curves)> {
    let part: Vec<usize> = (0..N).filter(|i| i % 3 != 0).collect();
    let permutation: Vec<usize> = (0..N).map(|i| (7 * i + 3) % N).collect();
    vec![
        ("part", select(train, &part)),
        ("permutation", select(train, &permutation)),
        ("as many", curves(N, 200)),
        ("fewer", curves(22, 200)),
        ("more", curves(63, 200)),
    ]
}

/// Linear and logistic fits without and with covariates.
struct Model {
    z: bool,
    lm: FregreLmResult,
    logit: FunctionalLogisticResult,
}

fn models(t: &Curves) -> Vec<Model> {
    [false, true]
        .into_iter()
        .map(|z| Model {
            z,
            lm: fregre_lm(&t.x, &t.y, z.then_some(&t.z), K).unwrap(),
            logit: functional_logistic(&t.x, &t.y01, z.then_some(&t.z), K, 50, 1e-8).unwrap(),
        })
        .collect()
}

/// Run `check` for both models and all curves other than the training curves.
fn for_other_curves(check: impl Fn(&Model, &Curves, Option<&FdMatrix>, &str)) {
    let train = curves(N, 0);
    let others = other_curves(&train);
    for model in models(&train) {
        for (name, c) in &others {
            let what = format!("{name}, covariates: {}", model.z);
            check(&model, c, model.z.then_some(&c.z), &what);
        }
    }
}

fn assert_close(a: f64, b: f64, tol: f64, what: &str) {
    assert!((a - b).abs() <= tol, "{what}: {a} != {b}");
}

fn mean(v: &[f64]) -> f64 {
    v.iter().sum::<f64>() / v.len() as f64
}

fn variance(v: &[f64]) -> f64 {
    let m = mean(v);
    v.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (v.len() - 1) as f64
}

fn parameter<T: std::fmt::Debug>(r: Result<T, FdarError>) -> &'static str {
    match r {
        Err(
            FdarError::InvalidDimension { parameter, .. }
            | FdarError::InvalidParameter { parameter, .. },
        ) => parameter,
        r => panic!("{r:?}"),
    }
}

/// `x` with `amount * phi_k` added to every curve.
fn shifted(fit: &FregreLmResult, x: &FdMatrix, k: usize, amount: &[f64]) -> FdMatrix {
    let mut out = x.clone();
    for i in 0..x.nrows() {
        for j in 0..M {
            out[(i, j)] += amount[i] * fit.fpca.rotation[(j, k)];
        }
    }
    out
}

// ─── Functions for any curves ────────────────────────────────────────────────

#[test]
fn friedman_h_of_a_linear_model_is_zero() {
    for_other_curves(|m, c, _, what| {
        let h = friedman_h_statistic(&m.lm, &c.x, 0, 1, 6).unwrap();
        assert_close(h.h_squared, 0.0, 1e-20, what);
    });
}

#[test]
fn friedman_h_of_a_logistic_model_agrees_with_the_generic_one() {
    for_other_curves(|m, c, z, what| {
        let h = friedman_h_statistic_logistic(&m.logit, &c.x, z, 0, 1, 6).unwrap();
        let g = generic_friedman_h(&m.logit, &c.x, z, 0, 1, 6).unwrap();
        assert_close(h.h_squared, g.h_squared, 1e-12, what);
    });
}

#[test]
fn pdp_agrees_with_predictions() {
    for_other_curves(|m, c, z, what| {
        let n = c.x.nrows();
        let r = functional_pdp(&m.lm, &c.x, z, 1, 5).unwrap();
        let scores = m.lm.fpca.project(&c.x).unwrap();
        for (g, &value) in r.grid_values.iter().enumerate() {
            let amount: Vec<f64> = (0..n).map(|i| value - scores[(i, 1)]).collect();
            let want = predict_fregre_lm(&m.lm, &shifted(&m.lm, &c.x, 1, &amount), z);
            for i in 0..n {
                assert_close(r.ice_curves[(i, g)], want[i], 1e-10, what);
            }
            assert_close(r.pdp_curve[g], mean(&want), 1e-10, what);
        }
    });
}

#[test]
fn conditional_importance_has_the_r_squared_of_the_given_curves() {
    for_other_curves(|m, c, z, what| {
        let p = predict_fregre_lm(&m.lm, &c.x, z);
        let ss: f64 = c.y.iter().zip(&p).map(|(y, p)| (y - p).powi(2)).sum();
        let r2 = 1.0 - ss / (variance(&c.y) * (c.y.len() - 1) as f64);
        let r = conditional_permutation_importance(&m.lm, &c.x, &c.y, z, 4, 5, 1).unwrap();
        assert_close(r.baseline_metric, r2, 1e-10, what);
        for k in 0..K {
            assert_close(r.importance[k], r2 - r.permuted_metric[k], 1e-10, what);
        }
    });
}

#[test]
fn counterfactuals_start_at_the_prediction_of_the_curve() {
    for_other_curves(|m, c, z, what| {
        let p = predict_fregre_lm(&m.lm, &c.x, z);
        let q = predict_functional_logistic(&m.logit, &c.x, z);
        for i in [0, 5, c.x.nrows() - 1] {
            let r = counterfactual_regression(&m.lm, &c.x, z, i, 1.3).unwrap();
            assert_close(r.original_prediction, p[i], 1e-10, what);
            let mut moved = c.x.clone();
            for j in 0..M {
                moved[(i, j)] += r.delta_function[j];
            }
            assert_close(predict_fregre_lm(&m.lm, &moved, z)[i], 1.3, 1e-10, what);

            let r = counterfactual_logistic(&m.logit, &c.x, z, i, 20_000, 0.5).unwrap();
            assert_close(r.original_prediction, q[i], 1e-10, what);
            assert!(r.found, "{what}");
            assert_ne!(r.counterfactual_prediction >= 0.5, q[i] >= 0.5, "{what}");
        }
    });
}

/// Precision of a rule, from the scores and which curves count as the same prediction.
fn precision(rule: &AnchorRule, scores: &FdMatrix, same: impl Fn(usize) -> bool) -> f64 {
    let inside = |i: usize| {
        rule.conditions.iter().all(|c| {
            let s = scores[(i, c.component)];
            s >= c.lower_bound && (s < c.upper_bound || c.upper_bound == f64::INFINITY)
        })
    };
    let matching: Vec<usize> = (0..scores.nrows()).filter(|&i| inside(i)).collect();
    assert_eq!(matching.len(), rule.n_matching);
    matching.iter().filter(|&&i| same(i)).count() as f64 / matching.len() as f64
}

#[test]
fn anchors_explain_the_prediction_of_the_curve() {
    for_other_curves(|m, c, z, what| {
        let p = predict_fregre_lm(&m.lm, &c.x, z);
        let q = predict_functional_logistic(&m.logit, &c.x, z);
        for o in [0, 5, 11, c.x.nrows() - 1] {
            let r = anchor_explanation(&m.lm, &c.x, z, o, 0.9, 4).unwrap();
            assert_close(r.predicted_value, p[o], 1e-10, what);
            let scores = m.lm.fpca.project(&c.x).unwrap();
            let same = |i: usize| (p[i] - p[o]).abs() <= m.lm.residual_se;
            assert_close(
                r.rule.precision,
                precision(&r.rule, &scores, same),
                0.0,
                what,
            );

            let r = anchor_explanation_logistic(&m.logit, &c.x, z, o, 0.9, 4).unwrap();
            assert_close(r.predicted_value, q[o], 1e-10, what);
            let scores = m.logit.fpca.project(&c.x).unwrap();
            let same = |i: usize| (q[i] >= 0.5) == (q[o] >= 0.5);
            assert_close(
                r.rule.precision,
                precision(&r.rule, &scores, same),
                0.0,
                what,
            );
        }
    });
}

#[test]
fn sobol_indices_use_the_variance_of_the_given_curves() {
    for_other_curves(|m, c, z, what| {
        let r = sobol_indices(&m.lm, &c.x, &c.y, z).unwrap();
        let scores = m.lm.fpca.project(&c.x).unwrap();
        for k in 0..K {
            // Predictions that differ in component k only.
            let mut x = FdMatrix::zeros(c.x.nrows(), M);
            for i in 0..x.nrows() {
                for j in 0..M {
                    x[(i, j)] = m.lm.fpca.mean[j];
                }
            }
            let x = shifted(&m.lm, &x, k, scores.column(k));
            let z = z.map(|_| FdMatrix::zeros(x.nrows(), 2));
            let want = variance(&predict_fregre_lm(&m.lm, &x, z.as_ref()));
            assert_close(r.component_variance[k], want, 1e-10, what);
            assert_close(r.first_order[k], want / variance(&c.y), 1e-10, what);
        }
    });
}

#[test]
fn other_covariates_for_the_training_curves() {
    let t = curves(N, 0);
    let m = &models(&t)[1];
    let mut z = t.z.clone();
    z[(4, 1)] += 0.5;
    let p = predict_fregre_lm(&m.lm, &t.x, Some(&z));
    let q = predict_functional_logistic(&m.logit, &t.x, Some(&z));
    let r = counterfactual_regression(&m.lm, &t.x, Some(&z), 4, 0.0).unwrap();
    assert_close(r.original_prediction, p[4], 1e-10, "linear");
    let r = counterfactual_logistic(&m.logit, &t.x, Some(&z), 4, 5, 0.1).unwrap();
    assert_close(r.original_prediction, q[4], 1e-10, "logistic");
    // Row 5 is unchanged.
    let r = counterfactual_regression(&m.lm, &t.x, Some(&z), 5, 0.0).unwrap();
    assert_eq!(r.original_prediction, m.lm.fitted_values[5]);
}

#[test]
fn other_curves_need_the_covariates_of_the_model() {
    let t = curves(N, 0);
    let m = &models(&t)[1];
    for (_, c) in other_curves(&t) {
        let r = functional_pdp(&m.lm, &c.x, None, 0, 5);
        assert_eq!(parameter(r), "scalar_covariates");
        let r = counterfactual_regression(&m.lm, &c.x, None, 2, 1.0);
        assert_eq!(parameter(r), "scalar_covariates");
    }
    // The fitted values contain the covariates of the training curves.
    let z = Some(&t.z);
    assert_eq!(
        functional_pdp(&m.lm, &t.x, None, 0, 5),
        functional_pdp(&m.lm, &t.x, z, 0, 5)
    );
    let first = select(&t, &[0, 1, 2]);
    assert_eq!(
        counterfactual_regression(&m.lm, &first.x, None, 2, 1.0),
        counterfactual_regression(&m.lm, &t.x, z, 2, 1.0)
    );
}

// ─── Diagnostics of the training curves ──────────────────────────────────────

#[test]
fn diagnostics_refuse_other_curves() {
    for_other_curves(|m, c, z, what| {
        assert_eq!(
            parameter(influence_diagnostics(&m.lm, &c.x, z)),
            "data",
            "{what}"
        );
        assert_eq!(parameter(dfbetas_dffits(&m.lm, &c.x, z)), "data", "{what}");
        assert_eq!(
            parameter(loo_cv_press(&m.lm, &c.x, &c.y, z)),
            "data",
            "{what}"
        );
    });
}

#[test]
fn diagnostics_refuse_other_covariates_and_responses() {
    let t = curves(N, 0);
    let m = &models(&t)[1];
    let permuted: Vec<usize> = (0..N).map(|i| (7 * i + 3) % N).collect();
    let p = select(&t, &permuted);
    let z = Some(&p.z);
    let (lm, x) = (&m.lm, &t.x);
    assert_eq!(
        parameter(influence_diagnostics(lm, x, z)),
        "scalar_covariates"
    );
    assert_eq!(parameter(dfbetas_dffits(lm, x, z)), "scalar_covariates");
    assert_eq!(parameter(loo_cv_press(lm, x, &t.y, z)), "scalar_covariates");
    assert_eq!(parameter(loo_cv_press(lm, x, &p.y, Some(&t.z))), "y");
}

#[test]
fn diagnostics_accept_training_curves_in_single_precision() {
    let t = curves(N, 0);
    let single = |a: &FdMatrix| {
        let v = a.as_slice().iter().map(|&v| f64::from(v as f32)).collect();
        FdMatrix::from_column_major(v, a.nrows(), a.ncols()).unwrap()
    };
    let (x, z) = (single(&t.x), single(&t.z));
    let y: Vec<f64> = t.y.iter().map(|&v| f64::from(v as f32)).collect();
    for m in models(&t) {
        let (z, z0) = (m.z.then_some(&z), m.z.then_some(&t.z));
        let a = loo_cv_press(&m.lm, &x, &y, z).unwrap();
        let b = loo_cv_press(&m.lm, &t.x, &t.y, z0).unwrap();
        assert_close(a.press, b.press, 1e-5 * b.press, "press");
        let a = influence_diagnostics(&m.lm, &x, z).unwrap();
        let b = influence_diagnostics(&m.lm, &t.x, z0).unwrap();
        for i in 0..N {
            assert_close(a.cooks_distance[i], b.cooks_distance[i], 1e-5, "Cook");
        }
        assert!(dfbetas_dffits(&m.lm, &x, z).is_ok());
    }
}

/// Least squares by Gauss-Jordan elimination of the normal equations.
fn least_squares(rows: &[Vec<f64>], y: &[f64]) -> Vec<f64> {
    let p = rows[0].len();
    let mut a = vec![vec![0.0; p + 1]; p];
    for (r, yi) in rows.iter().zip(y) {
        for i in 0..p {
            for j in 0..p {
                a[i][j] += r[i] * r[j];
            }
            a[i][p] += r[i] * yi;
        }
    }
    for i in 0..p {
        let pivot = a[i].clone();
        for (r, row) in a.iter_mut().enumerate() {
            let f = if r == i {
                1.0 - 1.0 / pivot[i]
            } else {
                row[i] / pivot[i]
            };
            for (v, q) in row.iter_mut().zip(&pivot) {
                *v -= f * q;
            }
        }
    }
    a.iter().map(|r| r[p]).collect()
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

#[test]
fn diagnostics_of_the_training_curves_agree_with_refits() {
    // Refits on the same scores without one curve.
    let t = curves(N, 0);
    for m in models(&t) {
        let z = m.z.then_some(&t.z);
        let rows: Vec<Vec<f64>> = (0..N)
            .map(|i| {
                let mut r = vec![1.0];
                r.extend(m.lm.fpca.scores.row(i));
                r.extend(z.map_or(vec![], |z| z.row(i)));
                r
            })
            .collect();
        let p = rows[0].len();
        let press = loo_cv_press(&m.lm, &t.x, &t.y, z).unwrap();
        let influence = influence_diagnostics(&m.lm, &t.x, z).unwrap();
        let df = dfbetas_dffits(&m.lm, &t.x, z).unwrap();
        for i in 0..N {
            let (mut r, mut y) = (rows.clone(), t.y.clone());
            let own = r.remove(i);
            y.remove(i);
            let b = least_squares(&r, &y);
            assert_close(
                press.loo_residuals[i],
                t.y[i] - dot(&own, &b),
                1e-9,
                "press",
            );
            let change: f64 = rows
                .iter()
                .zip(&m.lm.fitted_values)
                .map(|(r, f)| (f - dot(r, &b)).powi(2))
                .sum();
            let cook = change / (p as f64 * influence.mse);
            assert_close(influence.cooks_distance[i], cook, 1e-9, "Cook");
            for j in 0..p {
                let want = (m.lm.coefficients[j] - b[j]) / m.lm.std_errors[j];
                assert_close(df.dfbetas[(i, j)], want, 1e-8, "DFBETAS");
            }
        }
    }
}
