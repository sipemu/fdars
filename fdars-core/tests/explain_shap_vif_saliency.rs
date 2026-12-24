//! GH #156: sampled SHAP values, VIF, generic saliency and domain selection, NaN labels, and data that
//! are not those of the fit.
//!
//! Reference values come from all orders of the components, regressions, refits, R (package car) and the
//! functions for linear models.

use fdars_core::depth::{fraiman_muniz, modified_band};
use fdars_core::dim::Dim;
use fdars_core::explain::*;
use fdars_core::explain_generic::*;
use fdars_core::matrix::FdMatrix;
use fdars_core::scalar_on_function::{
    fregre_lm, functional_logistic, predict_functional_logistic, FregreLmResult,
    FunctionalLogisticResult,
};
use fdars_core::FdarError;
use rand::prelude::*;

const N: usize = 60;
const M: usize = 21;
const K: usize = 5;

struct Curves {
    x: FdMatrix,
    z: FdMatrix,
    y: Vec<f64>,
    y01: Vec<f64>,
}

fn wave(i: usize, freq: f64) -> f64 {
    (freq * i as f64 + 0.3).sin()
}

/// Curves with five free scores and two covariates with means near 10.
fn curves(n: usize, shift: usize) -> Curves {
    let mut c = Curves {
        x: FdMatrix::zeros(n, M),
        z: FdMatrix::zeros(n, 2),
        y: vec![0.0; n],
        y01: vec![0.0; n],
    };
    for i in 0..n {
        let u = i + shift;
        let a: Vec<f64> = [1.7, 2.9, 4.3, 0.77, 5.9]
            .iter()
            .map(|&f| wave(u, f))
            .collect();
        for j in 0..M {
            let t = j as f64 / (M - 1) as f64;
            c.x[(i, j)] = a[0] * (3.0 * t).sin()
                + 0.9 * a[1] * (5.0 * t).cos()
                + 0.8 * a[2] * (9.0 * t).sin()
                + 0.7 * a[3] * (14.0 * t).cos()
                + 0.6 * a[4] * (17.0 * t).sin();
        }
        c.z[(i, 0)] = 10.0 + wave(u, 0.9);
        c.z[(i, 1)] = 10.0 + wave(u, 0.5) + 0.3 * a[0];
        let eta = 2.0 * a[0] - 2.0 * a[1] + 1.5 * a[2] - a[3] + a[4];
        let cov = c.z[(i, 0)] - c.z[(i, 1)];
        c.y[i] = eta + cov + 0.3 * wave(u, 12.3);
        c.y01[i] = f64::from(eta + cov + 2.0 * wave(u, 12.3) > 0.0);
    }
    c
}

fn select(a: &FdMatrix, rows: &[usize]) -> FdMatrix {
    let mut out = FdMatrix::zeros(rows.len(), a.ncols());
    for (r, &i) in rows.iter().enumerate() {
        for j in 0..a.ncols() {
            out[(r, j)] = a[(i, j)];
        }
    }
    out
}

fn logistic(c: &Curves, z: Option<&FdMatrix>) -> FunctionalLogisticResult {
    functional_logistic(&c.x, &c.y01, z, K, 50, 1e-8).unwrap()
}

fn linear(c: &Curves, z: Option<&FdMatrix>) -> FregreLmResult {
    fregre_lm(&c.x, &c.y, z, K).unwrap()
}

fn assert_close(a: f64, b: f64, tol: f64, what: &str) {
    assert!((a - b).abs() <= tol, "{what}: {a} != {b}");
}

fn assert_all_close(a: &[f64], b: &[f64], tol: f64, what: &str) {
    assert_eq!(a.len(), b.len(), "{what}");
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert_close(*x, *y, tol, &format!("{what} [{i}]"));
    }
}

/// Parameter that an error names.
fn parameter<T: std::fmt::Debug>(r: Result<T, FdarError>) -> &'static str {
    match r {
        Err(
            FdarError::InvalidParameter { parameter, .. }
            | FdarError::InvalidDimension { parameter, .. },
        ) => parameter,
        other => panic!("no error about a parameter: {other:?}"),
    }
}

// ─── Sampled SHAP values ─────────────────────────────────────────────────────

/// All orders of `0..k`.
fn orders(k: usize) -> Vec<Vec<usize>> {
    if k == 0 {
        return vec![vec![]];
    }
    let mut out = vec![];
    for shorter in orders(k - 1) {
        for at in 0..k {
            let mut order = shorter.clone();
            order.insert(at, k - 1);
            out.push(order);
        }
    }
    out
}

/// Shapley values by their definition: the mean change of the prediction when the scores of the
/// curve replace the mean scores one after the other, over all orders of the components.
fn shapley_by_orders(f: &dyn Fn(&[f64]) -> f64, curve: &[f64], mean: &[f64]) -> Vec<f64> {
    let orders = orders(curve.len());
    let mut phi = vec![0.0; curve.len()];
    for order in &orders {
        let mut s = mean.to_vec();
        for &k in order {
            let before = f(&s);
            s[k] = curve[k];
            phi[k] += (f(&s) - before) / orders.len() as f64;
        }
    }
    phi
}

/// Both sampled versions for a logistic model.
fn sampled(
    fit: &FunctionalLogisticResult,
    x: &FdMatrix,
    z: Option<&FdMatrix>,
    n_samples: usize,
) -> Vec<FpcShapValues> {
    vec![
        generic_shap_values(fit, x, z, n_samples, 7).unwrap(),
        fpc_shap_values_logistic(fit, x, z, n_samples, 7).unwrap(),
    ]
}

#[test]
fn sampled_shap_values_add_up_to_the_prediction() {
    let c = curves(N, 0);
    let fit = logistic(&c, None);
    for x in [&c.x, &curves(23, 300).x] {
        let p = predict_functional_logistic(&fit, x, None);
        for n_samples in [1, 20, 31, 1000] {
            for shap in sampled(&fit, x, None, n_samples) {
                for (i, p) in p.iter().enumerate() {
                    let sum = shap.base_value + shap.values.row(i).iter().sum::<f64>();
                    assert_close(sum, *p, 1e-12, &format!("{n_samples} samples, curve {i}"));
                }
            }
        }
    }
}

#[test]
fn shap_values_of_all_coalitions_are_the_shapley_values() {
    let c = curves(N, 0);
    for z in [None, Some(&c.z)] {
        let fit = logistic(&c, z);
        let scores = fit.project(&c.x);
        // 2^5 = 32 coalitions
        for shap in sampled(&fit, &c.x, z, 32) {
            for i in (0..N).step_by(7) {
                let zi = z.map(|z| z.row(i));
                let f = |s: &[f64]| fit.predict_from_scores(s, zi.as_deref());
                let want = shapley_by_orders(&f, &scores.row(i), &shap.mean_scores);
                assert_all_close(&shap.values.row(i), &want, 1e-12, "values");
            }
        }
    }
}

#[test]
fn sampled_shap_values_explain_the_prediction_with_the_covariates_of_the_curve() {
    let c = curves(N, 0);
    let fit = logistic(&c, Some(&c.z));
    let exact = generic_exact_shap_values(&fit, &c.x, Some(&c.z)).unwrap();
    for shap in sampled(&fit, &c.x, Some(&c.z), 20) {
        for i in 0..N {
            let sum = exact.base_values[i] + shap.values.row(i).iter().sum::<f64>();
            assert_close(sum, fit.probabilities[i], 1e-12, "sum");
        }
        let mean_z: Vec<f64> = (0..2)
            .map(|j| c.z.column(j).iter().sum::<f64>() / N as f64)
            .collect();
        let base = fit.predict_from_scores(&shap.mean_scores, Some(&mean_z));
        assert_close(shap.base_value, base, 1e-14, "base value");
    }
}

/// Model of `p` components whose scores are the values of the curves.
struct Mock {
    mean: Vec<f64>,
    weights: Vec<f64>,
    rotation: FdMatrix,
    scores: FdMatrix,
    rule: fn(&[f64]) -> f64,
}

impl Mock {
    fn new(p: usize, rule: fn(&[f64]) -> f64) -> Self {
        let mut rotation = FdMatrix::zeros(p, p);
        for k in 0..p {
            rotation[(k, k)] = 1.0;
        }
        Self {
            mean: vec![0.0; p],
            weights: vec![1.0; p],
            rotation,
            scores: FdMatrix::zeros(1, p),
            rule,
        }
    }
}

impl FpcPredictor for Mock {
    fn fpca_mean(&self) -> &[f64] {
        &self.mean
    }
    fn fpca_rotation(&self) -> &FdMatrix {
        &self.rotation
    }
    fn ncomp(&self) -> usize {
        self.mean.len()
    }
    fn training_scores(&self) -> &FdMatrix {
        &self.scores
    }
    fn task_type(&self) -> TaskType {
        TaskType::Regression
    }
    fn fpca_weights(&self) -> &[f64] {
        &self.weights
    }
    fn predict_from_scores(&self, scores: &[f64], _: Option<&[f64]>) -> f64 {
        (self.rule)(scores)
    }
}

/// Interactions of two and three components, and a component without effect.
fn interactions(s: &[f64]) -> f64 {
    3.0 * s[0] * s[1] - 2.0 * s[2] * s[3] * s[4] + s[5] - s[6].powi(2) * s[0]
}

/// Two curves `v` and `-v`, so that the mean scores are 0.
fn mirrored(v: &[f64]) -> FdMatrix {
    let values = v.iter().flat_map(|a| [*a, -a]).collect();
    FdMatrix::from_column_major(values, 2, v.len()).unwrap()
}

#[test]
fn sampled_shap_values_have_no_bias_and_converge() {
    let v = [1.0, 2.0, 1.5, 1.0, 2.0, 0.5, 1.0, 3.0];
    let model = Mock::new(8, interactions);
    let x = mirrored(&v);
    // Each interaction is shared by its components; that of 6 and 0 is -1.
    let want = [2.5, 3.0, -2.0, -2.0, -2.0, 0.5, -0.5, 0.0];

    // Mean over many seeds, for few samples.
    let runs = 2000;
    let mut sum = [0.0; 8];
    let mut squares = [0.0; 8];
    for seed in 0..runs {
        let r = generic_shap_values(&model, &x, None, 40, 1000 * seed).unwrap();
        for k in 0..8 {
            sum[k] += r.values[(0, k)];
            squares[k] += r.values[(0, k)].powi(2);
        }
    }
    let runs = runs as f64;
    for k in 0..8 {
        let mean = sum[k] / runs;
        let se = ((squares[k] / runs - mean * mean).max(0.0) / runs).sqrt();
        assert_close(mean, want[k], 4.0 * se + 1e-12, &format!("component {k}"));
    }

    // Twelve components, so that 4000 samples are not all coalitions.
    let model = Mock::new(12, interactions);
    let x = mirrored(&[&v[..], &[1.0, -1.0, 2.0, 0.3]].concat());
    let r = generic_shap_values(&model, &x, None, 4000, 3).unwrap();
    let want = [&want[..], &[0.0; 4]].concat();
    assert_all_close(&r.values.row(0), &want, 0.15, "4000 samples");
}

#[test]
fn sampled_shap_values_of_a_linear_model_are_exact_for_any_number_of_samples() {
    let c = curves(N, 0);
    for z in [None, Some(&c.z)] {
        let fit = linear(&c, z);
        let want = fpc_shap_values(&fit, &c.x, z).unwrap();
        for n_samples in [1, 3, 20, 500] {
            let got = generic_shap_values(&fit, &c.x, z, n_samples, 5).unwrap();
            let what = format!("{n_samples} samples");
            assert_all_close(got.values.as_slice(), want.values.as_slice(), 1e-11, &what);
            assert_close(got.base_value, want.base_value, 1e-11, &what);
        }
    }
}

#[test]
fn shap_values_of_models_with_one_or_two_components() {
    let one = Mock::new(1, |s| s[0].exp());
    let two = Mock::new(2, |s| s[0] * s[1] + s[0]);
    for n_samples in [1, 2, 3, 100] {
        let r = generic_shap_values(&one, &mirrored(&[1.0]), None, n_samples, 1).unwrap();
        assert_close(r.values[(0, 0)], 1.0_f64.exp() - 1.0, 1e-15, "one");
        let r = generic_shap_values(&two, &mirrored(&[2.0, 3.0]), None, n_samples, 1).unwrap();
        assert_close(r.values[(0, 0)] + r.values[(0, 1)], 8.0, 1e-14, "two");
        if n_samples > 3 {
            assert_all_close(&r.values.row(0), &[5.0, 3.0], 1e-14, "two");
        }
    }
}

// ─── VIF ─────────────────────────────────────────────────────────────────────

/// Least squares by Gaussian elimination.
fn least_squares(rows: &[Vec<f64>], y: &[f64]) -> Vec<f64> {
    let p = rows[0].len();
    let mut a: Vec<Vec<f64>> = (0..p)
        .map(|r| {
            let mut row: Vec<f64> = (0..p)
                .map(|c| rows.iter().map(|x| x[r] * x[c]).sum())
                .collect();
            row.push(rows.iter().zip(y).map(|(x, y)| x[r] * y).sum());
            row
        })
        .collect();
    for i in 0..p {
        let pivot = a[i].clone();
        for (_, row) in a.iter_mut().enumerate().filter(|(r, _)| *r != i) {
            let f = row[i] / pivot[i];
            for (v, q) in row.iter_mut().zip(&pivot) {
                *v -= f * q;
            }
        }
    }
    (0..p).map(|i| a[i][p] / a[i][i]).collect()
}

/// 1 / (1 - R²) of the regression of each column on the others and an intercept.
fn vif_by_regressions(columns: &[Vec<f64>]) -> Vec<f64> {
    let n = columns[0].len();
    (0..columns.len())
        .map(|k| {
            let rows: Vec<Vec<f64>> = (0..n)
                .map(|i| {
                    let others = columns.iter().enumerate().filter(|(j, _)| *j != k);
                    std::iter::once(1.0)
                        .chain(others.map(|(_, c)| c[i]))
                        .collect()
                })
                .collect();
            let y = &columns[k];
            let b = least_squares(&rows, y);
            let mean = y.iter().sum::<f64>() / n as f64;
            let total: f64 = y.iter().map(|v| (v - mean).powi(2)).sum();
            let rest: f64 = rows
                .iter()
                .zip(y)
                .map(|(x, y)| (y - x.iter().zip(&b).map(|(a, b)| a * b).sum::<f64>()).powi(2))
                .sum();
            total / rest
        })
        .collect()
}

#[test]
fn vif_agrees_with_regressions_with_an_intercept() {
    let c = curves(N, 0);
    let lm = linear(&c, Some(&c.z));
    let logit = logistic(&c, Some(&c.z));
    for (d, name) in [(&c, "training"), (&curves(33, 500), "other")] {
        let scores = lm.project(&d.x);
        for z in [None, Some(&d.z)] {
            let mut columns: Vec<Vec<f64>> = (0..K).map(|k| scores.column(k).to_vec()).collect();
            if let Some(z) = z {
                columns.extend((0..2).map(|j| z.column(j).to_vec()));
            }
            let want = vif_by_regressions(&columns);
            for r in [
                fpc_vif(&lm, &d.x, z),
                fpc_vif_logistic(&logit, &d.x, z),
                generic_vif(&lm, &d.x, z),
            ] {
                assert_all_close(&r.unwrap().vif, &want, 1e-8, name);
            }
        }
    }
}

/// Values of `car::vif(lm(y ~ ., d))`, car 3.1.5, R 4.6.2, with the five scores and two covariates as
/// predictors.
#[test]
fn vif_agrees_with_r() {
    let c = curves(N, 0);
    let fit = linear(&c, Some(&c.z));
    let training = [
        1.05496370925,
        1.02958828317,
        1.01825287123,
        1.01607487858,
        1.00332326033,
        1.02222940847,
        1.10390268647,
    ];
    let other = [
        1.06392661486,
        1.04147873809,
        1.01719049267,
        1.04937413744,
        1.04689049968,
        1.04119460195,
        1.09249103107,
    ];
    for (d, want) in [(&c, training), (&curves(33, 500), other)] {
        let r = fpc_vif(&fit, &d.x, Some(&d.z)).unwrap();
        assert_all_close(&r.vif, &want, 1e-10, "car");
    }
}

#[test]
fn vif_does_not_depend_on_the_origin_of_the_covariates() {
    let c = curves(N, 0);
    let fit = linear(&c, Some(&c.z));
    let want = fpc_vif(&fit, &c.x, Some(&c.z)).unwrap();
    assert_eq!((want.n_moderate, want.n_severe), (0, 0));
    for shift in [-10.0, 100.0, 1.7e6] {
        let mut z = c.z.clone();
        for i in 0..N {
            z[(i, 0)] += shift;
        }
        let r = fpc_vif(&fit, &c.x, Some(&z)).unwrap();
        assert_all_close(&r.vif, &want.vif, 1e-7, "shifted");
    }
    // A constant covariate has no VIF.
    let mut z = c.z.clone();
    for i in 0..N {
        z[(i, 1)] = 1.1e12 + 0.1;
    }
    let r = fpc_vif(&fit, &c.x, Some(&z));
    assert!(
        matches!(&r, Err(FdarError::ComputationFailed { detail, .. }) if detail.contains("scalar_1"))
    );
}

// ─── Saliency and domain selection ───────────────────────────────────────────

#[test]
fn generic_saliency_and_domain_selection_agree_with_the_linear_ones() {
    let c = curves(N, 0);
    for z in [None, Some(&c.z)] {
        let fit = linear(&c, z);
        assert!(fit.coefficients[1..=K].iter().any(|c| *c < -0.1));
        for x in [&c.x, &curves(23, 300).x] {
            let zx = z.map(|z| select(z, &(0..x.nrows()).collect::<Vec<_>>()));
            let want = functional_saliency(&fit, x, zx.as_ref()).unwrap();
            let got = generic_saliency(&fit, x, zx.as_ref(), 50, 1).unwrap();
            assert_all_close(
                got.saliency_map.as_slice(),
                want.saliency_map.as_slice(),
                1e-10,
                "map",
            );
            assert_all_close(
                &got.mean_absolute_saliency,
                &want.mean_absolute_saliency,
                1e-10,
                "mean",
            );

            let want = domain_selection(&fit, 4, 0.3).unwrap();
            let got = generic_domain_selection(&fit, x, zx.as_ref(), 4, 0.3, 50, 1).unwrap();
            assert_all_close(
                &got.pointwise_importance,
                &want.pointwise_importance,
                1e-8,
                "importance",
            );
            assert!(!want.intervals.is_empty());
            assert_eq!(got.intervals.len(), want.intervals.len());
            for (g, w) in got.intervals.iter().zip(&want.intervals) {
                assert_eq!((g.start_idx, g.end_idx), (w.start_idx, w.end_idx));
                assert_close(g.importance, w.importance, 1e-7, "interval");
            }
        }
    }
}

#[test]
fn generic_saliency_and_domain_selection_of_a_nonlinear_model() {
    let c = curves(N, 0);
    let fit = logistic(&c, None);
    let shap = generic_exact_shap_values(&fit, &c.x, None).unwrap();
    let rotation = &fit.fpca.rotation;
    let map = generic_saliency(&fit, &c.x, None, 100, 1).unwrap();
    for i in 0..N {
        for j in 0..M {
            let want: f64 = (0..K).map(|k| shap.values[(i, k)] * rotation[(j, k)]).sum();
            assert_close(map.saliency_map[(i, j)], want, 1e-12, "map");
        }
    }

    // The probability increases with a score if its coefficient is positive.
    let scores = fit.project(&c.x);
    let weights: Vec<f64> = (0..K)
        .map(|k| {
            let phi: f64 = shap.values.column(k).iter().map(|v| v.abs()).sum();
            let mean = scores.column(k).iter().sum::<f64>() / N as f64;
            let dev: f64 = scores.column(k).iter().map(|s| (s - mean).abs()).sum();
            fit.coefficients[1 + k].signum() * phi / dev
        })
        .collect();
    let r = generic_domain_selection(&fit, &c.x, None, 4, 0.3, 100, 1).unwrap();
    for j in 0..M {
        let beta: f64 = (0..K).map(|k| weights[k] * rotation[(j, k)]).sum();
        assert_close(r.pointwise_importance[j], beta * beta, 1e-10, "importance");
    }
}

// ─── NaN labels ──────────────────────────────────────────────────────────────

#[test]
fn a_nan_label_is_not_a_wrong_prediction() {
    let c = curves(N, 0);
    let fit = logistic(&c, None);
    for bad in [f64::NAN, f64::INFINITY] {
        let mut y = c.y01.clone();
        y[3] = bad;
        let x = &c.x;
        assert_eq!(
            parameter(fpc_permutation_importance_logistic(&fit, x, &y, 3, 1)),
            "y"
        );
        assert_eq!(
            parameter(conditional_permutation_importance_logistic(
                &fit, x, &y, None, 3, 3, 1
            )),
            "y"
        );
        assert_eq!(
            parameter(generic_permutation_importance(&fit, x, &y, 3, 1)),
            "y"
        );
        assert_eq!(
            parameter(generic_conditional_permutation_importance(
                &fit, x, &y, None, 3, 3, 1
            )),
            "y"
        );
    }
    // R² is NaN, as before.
    let lm = linear(&c, None);
    let mut y = c.y.clone();
    y[3] = f64::NAN;
    let r = generic_permutation_importance(&lm, &c.x, &y, 3, 1).unwrap();
    assert!(r.baseline_metric.is_nan());
}

// ─── Data that are not those of the fit ──────────────────────────────────────

#[test]
fn prediction_intervals_need_the_training_data() {
    let c = curves(N, 0);
    let new = curves(4, 900);
    let order: Vec<usize> = (0..N).rev().collect();
    for given in [false, true] {
        let pick = |c: &Curves| given.then(|| c.z.clone());
        let (z, new_z) = (pick(&c), pick(&new));
        let fit = linear(&c, z.as_ref());
        let intervals = |x: &FdMatrix, z: Option<&FdMatrix>| {
            prediction_intervals(&fit, x, z, &new.x, new_z.as_ref(), 0.9)
        };
        assert!(intervals(&c.x, z.as_ref()).is_ok());
        for other in [curves(N, 200), curves(N + 5, 0)] {
            assert_eq!(
                parameter(intervals(&other.x, pick(&other).as_ref())),
                "train_data"
            );
        }
        let reversed = select(&c.x, &order);
        assert_eq!(parameter(intervals(&reversed, z.as_ref())), "train_data");
        if given {
            let reversed = select(&c.z, &order);
            assert_eq!(parameter(intervals(&c.x, Some(&reversed))), "train_scalar");
        }
    }
}

#[test]
fn calibration_needs_the_training_responses() {
    let c = curves(N, 0);
    let fit = logistic(&c, None);
    assert!(calibration_diagnostics(&fit, &c.y01, 5).is_ok());
    assert!(expected_calibration_error(&fit, &c.y01, 5).is_ok());

    let reversed: Vec<f64> = c.y01.iter().rev().copied().collect();
    let mut swapped = c.y01.clone();
    let other = c.y01.iter().position(|v| *v != c.y01[0]).unwrap();
    swapped.swap(0, other);
    let mut nan = c.y01.clone();
    nan[2] = f64::NAN;
    for y in [reversed, swapped, nan] {
        assert_eq!(parameter(calibration_diagnostics(&fit, &y, 5)), "y");
        assert_eq!(parameter(expected_calibration_error(&fit, &y, 5)), "y");
    }
}

// ─── Regression depth ────────────────────────────────────────────────────────

/// Coefficients of β(t) for the components of a fit: `∫ β(t) φ_k(t) dt`.
fn coefficients_of(beta_t: &[f64], rotation: &FdMatrix, weights: &[f64]) -> Vec<f64> {
    (0..K)
        .map(|k| {
            (0..M)
                .map(|j| beta_t[j] * rotation[(j, k)] * weights[j])
                .sum()
        })
        .collect()
}

#[test]
fn regression_depth_compares_coefficients_of_the_same_components() {
    let c = curves(N, 0);
    let (lm, logit) = (linear(&c, None), logistic(&c, None));
    let (n_boot, seed) = (40, 11);
    let mut flipped = 0;
    let mut refits = |logit_fit: bool| -> Vec<Vec<f64>> {
        let mut rng = StdRng::seed_from_u64(seed);
        let mut out = vec![];
        for _ in 0..n_boot {
            let idx: Vec<usize> = (0..N).map(|_| rng.gen_range(0..N)).collect();
            let x = select(&c.x, &idx);
            let pick = |y: &[f64]| -> Vec<f64> { idx.iter().map(|&i| y[i]).collect() };
            let (beta_t, own, fpca, fitted) = if logit_fit {
                let r = functional_logistic(&x, &pick(&c.y01), None, K, 25, 1e-6).unwrap();
                (r.beta_t, r.coefficients, &logit.fpca, &logit.coefficients)
            } else {
                let r = fregre_lm(&x, &pick(&c.y), None, K).unwrap();
                (r.beta_t, r.coefficients, &lm.fpca, &lm.coefficients)
            };
            flipped += usize::from((1..=K).any(|k| own[k] * fitted[k] < 0.0));
            out.push(coefficients_of(&beta_t, &fpca.rotation, &fpca.weights));
        }
        out
    };
    let as_matrix = |rows: &[Vec<f64>]| {
        let mut a = FdMatrix::zeros(rows.len(), K);
        for (i, r) in rows.iter().enumerate() {
            for k in 0..K {
                a[(i, k)] = r[k];
            }
        }
        a
    };
    let own = |c: &[f64]| as_matrix(&[c[1..=K].to_vec()]);
    let same = coefficients_of(&lm.beta_t, &lm.fpca.rotation, &lm.fpca.weights);
    assert_all_close(&same, &lm.coefficients[1..=K], 1e-11, "coefficients");

    let boot = as_matrix(&refits(false));
    let want = fraiman_muniz(&own(&lm.coefficients), &boot, false, Dim::One)[0];
    let r = regression_depth(&lm, &c.x, &c.y, None, n_boot, DepthType::FraimanMuniz, seed);
    assert_close(r.unwrap().beta_depth, want, 1e-12, "linear");

    let boot = as_matrix(&refits(true));
    let want = modified_band(&own(&logit.coefficients), &boot, Dim::One)[0];
    let dt = DepthType::ModifiedBand;
    let r = regression_depth_logistic(&logit, &c.x, &c.y01, None, n_boot, dt, seed);
    assert_close(r.unwrap().beta_depth, want, 1e-12, "logistic");
    assert!(flipped > 10, "components change their sign or order");
}
