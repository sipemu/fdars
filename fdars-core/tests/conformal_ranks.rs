//! Ranks of conformal scores for levels where `(n + 1) (1 - alpha)` is an integer that rounding lifts a little.
//! The expected ranks are computed with integers.

use fdars_core::conformal::{
    conformal_rank, cv_conformal_regression, jackknife_plus_regression, ConformalRegressionResult,
};
use fdars_core::matrix::FdMatrix;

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
