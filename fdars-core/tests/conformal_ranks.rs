//! Ranks of conformal scores for levels where `(n + 1) (1 - alpha)` is an integer that rounding lifts a little.
//! The expected ranks are computed with integers.

use fdars_core::conformal::{
    conformal_rank, cv_conformal_regression, jackknife_plus_regression, ConformalRegressionResult,
};
use fdars_core::explain::conformal_prediction_residuals;
use fdars_core::matrix::FdMatrix;
use fdars_core::scalar_on_function::fregre_lm;
use fdars_core::tolerance::{
    conformal_prediction_band, conformal_prediction_band_strict, try_conformal_prediction_band,
    NonConformityScore,
};

type Predictions = Option<(Vec<f64>, Vec<f64>)>;

/// Predicts 0 for every curve, so the score of curve i is |y_i|.
fn zero(
    _: &FdMatrix,
    _: &[f64],
    _: Option<&FdMatrix>,
    new: &FdMatrix,
    _: Option<&FdMatrix>,
) -> Predictions {
    Some((vec![0.0; new.nrows()], Vec::new()))
}

/// Scores 1, 2, ..., n: the k-th smallest is k.
fn responses(n: usize) -> (FdMatrix, Vec<f64>, FdMatrix) {
    let y = (1..=n).map(|i| i as f64).collect();
    (FdMatrix::zeros(n, 3), y, FdMatrix::zeros(1, 3))
}

fn jackknife(n: usize, percent: usize) -> ConformalRegressionResult {
    let (x, y, new) = responses(n);
    jackknife_plus_regression(&x, &y, &new, None, None, zero, percent as f64 / 100.0).unwrap()
}

#[test]
fn split_and_cross_conformal_quantiles_have_the_documented_rank() {
    // 150 * 0.82 = 123 is computed as 123.00000000000001.
    for n in [49, 99, 149, 199, 299] {
        let (x, y, new) = responses(n);
        for percent in 1..=99usize {
            let k = ((n + 1) * (100 - percent)).div_ceil(100);
            if k > n {
                continue;
            }
            let alpha = percent as f64 / 100.0;
            assert_eq!(conformal_rank(n, alpha).unwrap(), k);
            let r = cv_conformal_regression(&x, &y, &new, None, None, zero, 5, alpha, 1).unwrap();
            assert_eq!(r.residual_quantile, k as f64, "n {n}, {percent} %");
            assert_eq!((r.lower[0], r.upper[0]), (-(k as f64), k as f64));
            assert!((r.coverage - k as f64 / n as f64).abs() < 1e-15);
        }
    }
}

#[test]
fn jackknife_bounds_have_the_documented_ranks() {
    for (n, levels) in [
        (149, vec![10, 36]),
        (199, vec![10, 29, 57]),
        (99, vec![20, 58]),
    ] {
        for percent in levels {
            let r = jackknife(n, percent);
            // The k-th smallest of -n, ..., -1 with k = floor((n + 1) alpha / 2), and of 1, ..., n
            let lower = ((n + 1) * percent) / 200;
            let upper = ((n + 1) * (200 - percent)).div_ceil(200);
            assert_eq!(
                r.lower[0],
                lower as f64 - 1.0 - n as f64,
                "n {n}, {percent} %"
            );
            assert_eq!(r.upper[0], upper as f64, "n {n}, {percent} %");
        }
    }
}

/// Smallest k with `k / (n + 1) >= percent / 100`.
fn rank(n: usize, percent: usize) -> usize {
    ((n + 1) * percent).div_ceil(100)
}

/// Constant curves with the values 1, 2, 4, ...: the center times the number of training curves is a sum of
/// different powers of 2, whose binary digits say which curves were used for the training. The band is then compared
/// with the k-th smallest distance of the others (GH #177).
#[test]
fn conformal_band_takes_the_score_of_the_documented_rank() {
    for (n, n_cal) in [(50, 25), (44, 22), (40, 10)] {
        let values: Vec<f64> = (0..n).map(|i| 2f64.powi(i)).collect();
        let n = values.len();
        let x = FdMatrix::from_column_major([&values[..], &values[..]].concat(), n, 2).unwrap();
        let fraction = n_cal as f64 / n as f64;
        for percent in 1..=99 {
            let coverage = percent as f64 / 100.0;
            let (sup, seed) = (NonConformityScore::SupNorm, percent as u64);
            let band = conformal_prediction_band(&x, fraction, coverage, sup, seed).unwrap();
            let training = (band.center[0] * (n - n_cal) as f64).round() as u64;
            let mut scores: Vec<f64> = (0..n)
                .filter(|&i| training >> i & 1 == 0)
                .map(|i| (values[i] - band.center[0]).abs())
                .collect();
            assert_eq!(scores.len(), n_cal);
            scores.sort_by(f64::total_cmp);
            let k = rank(n_cal, percent);
            let expected = scores[k.min(n_cal) - 1];
            let what = format!("{n_cal} curves, {percent} %");
            assert!(
                (band.half_width[0] / expected - 1.0).abs() < 1e-12,
                "{what}"
            );
            // The L2 distance is sqrt(2) times as large, and the band divides by it.
            let l2 = NonConformityScore::L2;
            let wide = try_conformal_prediction_band(&x, fraction, coverage, l2, seed).unwrap();
            assert!(
                (wide.half_width[1] / expected - 1.0).abs() < 1e-12,
                "{what}"
            );
            let strict = conformal_prediction_band_strict(&x, fraction, coverage, sup, seed);
            assert_eq!(strict.ok(), (k <= n_cal).then_some(band), "{what}");
        }
    }
}

/// The interval has the k-th smallest residual as its half width, not a value between it and the next one.
#[test]
fn intervals_of_fregre_lm_take_the_score_of_the_documented_rank() {
    let n = 60;
    let wave = |i: usize, k: usize| ((i * k + 1) as f64 * 1.7).sin();
    let mut x = FdMatrix::zeros(n, 12);
    for i in 0..n {
        for j in 0..12 {
            x[(i, j)] = wave(i, 3) + wave(i, 5) * j as f64 + wave(i, 7) * (j * j) as f64;
        }
    }
    let y: Vec<f64> = (0..n).map(|i| wave(i, 3) + 0.5 * wave(i, 11)).collect();
    let fit = fregre_lm(&x, &y, None, 2).unwrap();
    for fraction in [0.25, 0.4, 0.5] {
        for percent in 1..=99 {
            let alpha = percent as f64 / 100.0;
            let r =
                conformal_prediction_residuals(&fit, &x, &y, &x, None, None, fraction, alpha, 3)
                    .unwrap();
            let mut scores = r.calibration_scores.clone();
            scores.sort_by(f64::total_cmp);
            let k = rank(scores.len(), 100 - percent).min(scores.len());
            assert_eq!(
                r.residual_quantile,
                scores[k - 1],
                "{fraction}, {percent} %"
            );
            assert!((r.coverage - k as f64 / scores.len() as f64).abs() < 1e-15);
            assert_eq!(r.upper[5], r.predictions[5] + scores[k - 1]);
        }
    }
}
