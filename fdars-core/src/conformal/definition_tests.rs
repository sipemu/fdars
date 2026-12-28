//! Conformal scores, bounds and sets against their definitions (GH #134).

use super::*;
use crate::explain::subsample_rows;
use crate::scalar_on_function::{functional_logistic, try_predict_functional_logistic};

/// Curves with two random features and noise; the features are returned, too.
fn curves(n: usize, m: usize, seed: u64) -> (FdMatrix, Vec<[f64; 2]>) {
    use rand::prelude::*;
    let mut rng = StdRng::seed_from_u64(seed);
    let mut x = FdMatrix::zeros(n, m);
    let mut features = Vec::new();
    for i in 0..n {
        let (a, b) = (rng.gen_range(-1.0..1.0), rng.gen_range(-1.0..1.0));
        for j in 0..m {
            let t = j as f64 / (m - 1) as f64;
            x[(i, j)] = a * (6.0 * t).sin() + b * (4.0 * t).cos() + 0.01 * rng.gen_range(-1.0..1.0);
        }
        features.push([a, b]);
    }
    (x, features)
}

fn assert_close(a: &[f64], b: &[f64], tol: f64) {
    assert_eq!(a.len(), b.len());
    for (x, y) in a.iter().zip(b) {
        assert!((x - y).abs() <= tol, "{x} {y}");
    }
}

fn parameter(e: &FdarError) -> &'static str {
    match e {
        FdarError::InvalidParameter { parameter, .. }
        | FdarError::InvalidDimension { parameter, .. } => parameter,
        other => panic!("{other}"),
    }
}

/// k-th smallest of n scores with `k = ceil((n + 1) (1 - percent / 100))`, computed with integers.
fn kth(scores: &[f64], percent: usize) -> f64 {
    let mut sorted = scores.to_vec();
    sorted.sort_by(f64::total_cmp);
    sorted[((scores.len() + 1) * (100 - percent)).div_ceil(100) - 1]
}

#[test]
fn split_sizes_leave_two_curves_on_both_sides() {
    for (n, fraction, n_cal) in [
        (10, 0.3, 3),
        (10, 0.99, 8),
        (10, 0.01, 2),
        (4, 0.5, 2),
        (9, 0.5, 5),
    ] {
        let (proper, cal) = conformal_split(n, fraction, 1);
        assert_eq!((proper.len(), cal.len()), (n - n_cal, n_cal));
        let mut all = [proper, cal].concat();
        all.sort_unstable();
        assert!(all.into_iter().eq(0..n));
    }
}

/// Adding a constant to the responses adds it to the predictions and leaves the scores as they are.
/// So the scores are residuals. A response that the model describes has scores near 0.
#[test]
fn regression_scores_are_residuals() {
    let (x, f) = curves(40, 21, 3);
    let new = subsample_rows(&x, &[0, 5, 7]);
    let t = crate::grid::unit_grid(21);
    let y: Vec<f64> = f.iter().map(|[a, b]| 5.0 + 2.0 * a - b).collect();
    let noisy: Vec<f64> = y
        .iter()
        .enumerate()
        .map(|(i, v)| v + ((i * 7) % 5) as f64)
        .collect();
    let shifted: Vec<f64> = noisy.iter().map(|v| v + 100.0).collect();
    let linear = |y: &[f64]| conformal_fregre_lm(&x, y, &new, None, None, 2, 0.3, 0.2, 1).unwrap();
    let kernel = |y: &[f64]| {
        conformal_fregre_np(&x, y, &new, &t, None, None, 0.3, 0.0, 0.3, 0.2, 1).unwrap()
    };
    let generic = |y: &[f64]| {
        let fit = crate::scalar_on_function::fregre_lm(&x, y, None, 2).unwrap();
        conformal_generic_regression(&fit, &x, y, &new, None, None, None, 0.3, 0.2, 1).unwrap()
    };
    for run in [
        &linear as &dyn Fn(&[f64]) -> ConformalRegressionResult,
        &kernel,
        &generic,
    ] {
        let (r, s) = (run(&noisy), run(&shifted));
        assert_eq!(r.calibration_scores.len(), 12);
        assert_close(&r.calibration_scores, &s.calibration_scores, 1e-9);
        assert!(r.calibration_scores[11] > 0.5);
        let q = kth(&r.calibration_scores, 20);
        assert_eq!(r.residual_quantile, q);
        for i in 0..3 {
            assert!((s.predictions[i] - r.predictions[i] - 100.0).abs() < 1e-9);
            assert_eq!(r.lower[i], r.predictions[i] - q);
            assert_eq!(r.upper[i], r.predictions[i] + q);
        }
    }
    for r in [linear(&y), generic(&y)] {
        assert!(r.residual_quantile < 0.05, "{}", r.residual_quantile);
        assert_close(&r.predictions, &[y[0], y[5], y[7]], 0.05);
    }
}

#[test]
fn smallest_numbers_for_the_proper_training_set() {
    // 8 of 16 curves are the proper training set: enough for 6 components, not for 7.
    let (x, f) = curves(16, 21, 4);
    let y: Vec<f64> = f.iter().map(|f| f[0]).collect();
    let run = |ncomp| conformal_fregre_lm(&x, &y, &x, None, None, ncomp, 0.5, 0.3, 1);
    assert!(run(6).is_ok());
    assert_eq!(parameter(&run(7).unwrap_err()), "ncomp");
    let labels: Vec<f64> = (0..16).map(|i| (i % 2) as f64).collect();
    let lac = ClassificationScore::Lac;
    let run = |ncomp| {
        conformal_logistic(
            &x, &labels, &x, None, None, ncomp, 5, 1e-6, lac, 0.5, 0.3, 1,
        )
    };
    assert!(run(6).is_ok());
    assert_eq!(parameter(&run(7).unwrap_err()), "ncomp");
    // Two calibration curves can be given for a fitted model.
    let fit = crate::scalar_on_function::fregre_lm(&x, &y, None, 2).unwrap();
    let run = |cal: &[usize]| {
        conformal_generic_regression(&fit, &x, &y, &x, None, None, Some(cal), 0.5, 0.5, 1)
    };
    assert_eq!(run(&[3, 9]).unwrap().calibration_scores.len(), 2);
    assert_eq!(parameter(&run(&[3]).unwrap_err()), "calibration_indices");
}

/// The probabilities are those of the prediction of the refit, also with scalar covariates.
#[test]
fn logistic_scores_and_sets_use_the_probabilities_of_the_model() {
    let (x, f) = curves(60, 21, 5);
    let z = FdMatrix::from_column_major(
        (0..60).map(|i| ((i * 13) % 7) as f64 / 7.0).collect(),
        60,
        1,
    );
    let z = z.unwrap();
    let y: Vec<f64> = f
        .iter()
        .enumerate()
        .map(|(i, [a, _])| f64::from(a + 1.5 * z[(i, 0)] + ((i * 5) % 11) as f64 / 11.0 > 1.2))
        .collect();
    let (proper, cal) = conformal_split(60, 0.4, 9);
    let rows = |x: &FdMatrix, idx: &[usize]| subsample_rows(x, idx);
    let y_fit: Vec<f64> = proper.iter().map(|&i| y[i]).collect();
    for covariates in [None, Some(&z)] {
        let part = |idx: &[usize]| covariates.map(|z| rows(z, idx));
        let new = rows(&x, &[1, 2, 3, 4, 5, 6]);
        let z_new = part(&[1, 2, 3, 4, 5, 6]);
        let lac = ClassificationScore::Lac;
        let r = conformal_logistic(
            &x,
            &y,
            &new,
            covariates,
            z_new.as_ref(),
            2,
            50,
            1e-9,
            lac,
            0.4,
            0.2,
            9,
        )
        .unwrap();
        let fit = functional_logistic(
            &rows(&x, &proper),
            &y_fit,
            part(&proper).as_ref(),
            2,
            50,
            1e-9,
        );
        let fit = fit.unwrap();
        let p = |x: &FdMatrix, z: Option<FdMatrix>| {
            try_predict_functional_logistic(&fit, x, z.as_ref()).unwrap()
        };
        let mut scores: Vec<f64> = p(&rows(&x, &cal), part(&cal))
            .iter()
            .zip(&cal)
            .map(|(p, &i)| if y[i] == 1.0 { 1.0 - p } else { *p })
            .collect();
        scores.sort_by(f64::total_cmp);
        assert_close(&r.calibration_scores, &scores, 1e-10);
        let q = kth(&scores, 20);
        for (i, p) in p(&new, z_new.clone()).into_iter().enumerate() {
            assert_eq!(r.predicted_classes[i], usize::from(p > 0.5));
            for (class, probability) in [(0, 1.0 - p), (1, p)] {
                let gap = q - (1.0 - probability);
                assert!(gap.abs() > 1e-9, "the case must not be a tie");
                assert_eq!(r.prediction_sets[i].contains(&class), gap > 0.0);
            }
        }
        let sizes: usize = r.prediction_sets.iter().map(Vec::len).sum();
        assert_eq!(r.average_set_size, sizes as f64 / 6.0);
    }
}

type Regression = Option<(Vec<f64>, Vec<f64>)>;
type Probabilities = Option<(Vec<Vec<f64>>, Vec<Vec<f64>>)>;

/// Predicts the mean response of the training curves plus the first value of the new curve.
fn mean_model(
    _: &FdMatrix,
    y: &[f64],
    _: Option<&FdMatrix>,
    new: &FdMatrix,
    _: Option<&FdMatrix>,
) -> Regression {
    let mean = y.iter().sum::<f64>() / y.len() as f64;
    Some((
        (0..new.nrows()).map(|i| mean + new[(i, 0)]).collect(),
        Vec::new(),
    ))
}

/// With one fold per curve, every model leaves out one curve and all predictions have a closed form.
#[test]
fn leave_one_out_regression_by_definition() {
    let n = 19;
    let y: Vec<f64> = (0..n)
        .map(|i| ((i * 8) % 19) as f64 + 0.1 * (i * i % 7) as f64)
        .collect();
    let x0: Vec<f64> = (0..n).map(|i| 0.3 * (i % 4) as f64).collect();
    let x = FdMatrix::from_column_major([x0.clone(), vec![0.0; 2 * n]].concat(), n, 3).unwrap();
    let new = FdMatrix::from_column_major(vec![1.0, -2.0, 0.0, 0.0, 0.0, 0.0], 2, 3).unwrap();
    let total: f64 = y.iter().sum();
    let without: Vec<f64> = y.iter().map(|v| (total - v) / (n - 1) as f64).collect();
    let residuals: Vec<f64> = (0..n).map(|i| (y[i] - without[i] - x0[i]).abs()).collect();

    let r = cv_conformal_regression(&x, &y, &new, None, None, mean_model, n, 0.1, 3).unwrap();
    let mut sorted = residuals.clone();
    sorted.sort_by(f64::total_cmp);
    assert_close(&r.calibration_scores, &sorted, 1e-12);
    assert_close(
        &r.predictions,
        &[total / n as f64 + 1.0, total / n as f64 - 2.0],
        1e-12,
    );
    let q = kth(&residuals, 10);
    assert_close(
        &r.upper,
        &[r.predictions[0] + q, r.predictions[1] + q],
        1e-12,
    );

    for percent in [10, 20, 60] {
        let alpha = percent as f64 / 100.0;
        let r = jackknife_plus_regression(&x, &y, &new, None, None, mean_model, alpha).unwrap();
        assert_close(&r.calibration_scores, &residuals, 1e-12);
        assert_close(
            &r.predictions,
            &[total / n as f64 + 1.0, total / n as f64 - 2.0],
            1e-12,
        );
        assert!((r.residual_quantile - kth(&residuals, percent)).abs() < 1e-12);
        // Barber et al. (2021): the bounds are order statistics of the predictions plus or minus the residuals.
        let rank = (n + 1) * percent / 200;
        for (j, shift) in [1.0, -2.0].iter().enumerate() {
            let edge = |sign: f64| {
                let mut v: Vec<f64> = (0..n)
                    .map(|i| without[i] + shift + sign * residuals[i])
                    .collect();
                v.sort_by(f64::total_cmp);
                v
            };
            assert!((r.lower[j] - edge(-1.0)[rank - 1]).abs() < 1e-12);
            assert!((r.upper[j] - edge(1.0)[n - rank]).abs() < 1e-12);
        }
    }
}

/// Predicts the shares of the classes in the training curves.
fn share_model(
    _: &FdMatrix,
    y: &[usize],
    _: Option<&FdMatrix>,
    new: &FdMatrix,
    _: Option<&FdMatrix>,
) -> Probabilities {
    let share = |c| y.iter().filter(|&&v| v == c).count() as f64 / y.len() as f64;
    Some((
        vec![vec![share(0), share(1), share(2)]; new.nrows()],
        Vec::new(),
    ))
}

#[test]
fn leave_one_out_classification_by_definition() {
    // 12, 6 and 2 of 20 curves
    let y: Vec<usize> = (0..20)
        .map(|i| usize::from(i >= 12) + usize::from(i >= 18))
        .collect();
    let (x, new) = (FdMatrix::zeros(20, 3), FdMatrix::zeros(2, 3));
    let run = |score, alpha| {
        cv_conformal_classification(&x, &y, &new, None, None, share_model, 20, score, alpha, 1)
            .unwrap()
    };
    // A curve of class c is predicted with probability (n_c - 1) / 19: LAC scores 8/19, 14/19, 18/19.
    // The mean probabilities of a new curve are n_c / 20.
    let mut scores = vec![8.0 / 19.0; 12];
    scores.extend([14.0 / 19.0; 6]);
    scores.extend([18.0 / 19.0; 2]);
    let r = run(ClassificationScore::Lac, 0.2);
    assert_close(&r.calibration_scores, &scores, 1e-14);
    assert!((r.score_quantile - 14.0 / 19.0).abs() < 1e-14 && (r.coverage - 0.9).abs() < 1e-14);
    assert_eq!(r.prediction_sets, [[0, 1], [0, 1]]);
    assert_eq!((r.predicted_classes, r.average_set_size), (vec![0, 0], 2.0));
    let r = run(ClassificationScore::Lac, 0.5);
    assert_eq!(r.prediction_sets, [[0], [0]]);
    // APS: the probability of the class and of all with a larger one: 11/19, 12/19 + 5/19 and 1
    for (s, value) in scores
        .iter_mut()
        .zip([11.0; 12].iter().chain(&[17.0; 6]).chain(&[19.0; 2]))
    {
        *s = value / 19.0;
    }
    let r = run(ClassificationScore::Aps, 0.2);
    assert_close(&r.calibration_scores, &scores, 1e-14);
    assert_eq!(r.prediction_sets, [[0, 1], [0, 1]]);
}

#[test]
fn limits_of_the_number_of_curves_and_of_alpha() {
    let new = FdMatrix::zeros(1, 3);
    let lac = ClassificationScore::Lac;
    // The number of curves is checked before the length of y and before alpha.
    let run = |n: usize, alpha: f64| -> Vec<Result<(), FdarError>> {
        let (x, y) = (FdMatrix::zeros(n, 3), vec![1.0; n]);
        let labels = vec![0; n];
        vec![
            validate_split_inputs(n, 1, 0.5, alpha),
            cv_conformal_regression(&x, &y, &new, None, None, mean_model, 2, alpha, 1).map(|_| ()),
            cv_conformal_classification(
                &x,
                &labels,
                &new,
                None,
                None,
                share_model,
                2,
                lac,
                alpha,
                1,
            )
            .map(|_| ()),
            jackknife_plus_regression(&x, &y, &new, None, None, mean_model, alpha).map(|_| ()),
            jackknife_plus_regression_strict(&x, &y, &new, None, None, mean_model, alpha)
                .map(|_| ()),
        ]
    };
    assert!(run(4, 0.5).iter().all(Result::is_ok));
    for n in [2, 3] {
        for r in run(n, 0.9) {
            let e = r.unwrap_err();
            assert!(e.to_string().contains("at least 4"), "{e}");
        }
    }
    for alpha in [0.0, 1.0, -0.5, 1.5] {
        for r in run(8, alpha) {
            assert_eq!(parameter(&r.unwrap_err()), "alpha", "{alpha}");
        }
        assert_eq!(parameter(&conformal_rank(8, alpha).unwrap_err()), "alpha");
    }
    assert_eq!(
        parameter(&validate_split_inputs(8, 1, 0.0, 0.5).unwrap_err()),
        "cal_fraction"
    );
    assert_eq!(empirical_coverage(&[1.0, 2.0, 3.0, 4.0], 2.0), 0.5);
}
