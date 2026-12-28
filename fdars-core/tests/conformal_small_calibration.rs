//! Calibration sets that are too small for the coverage, and depths of the reference curves only (GH #128).

use fdars_core::conformal::{
    conformal_rank, cv_conformal_regression, jackknife_plus_regression,
    jackknife_plus_regression_strict,
};
use fdars_core::depth::{
    extremal_depth, extreme_rank_length_depth, total_variation_depth, try_extremal_depth,
    try_extreme_rank_length_depth, try_total_variation_depth,
};
use fdars_core::tolerance::{
    conformal_prediction_band_strict, try_conformal_prediction_band, NonConformityScore,
};
use fdars_core::{Dim, FdMatrix, FdarError};

/// Constant curves with the values of a generator, so that the sup distance is that of the values.
fn constant_curves(n: usize, seed: u64) -> FdMatrix {
    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let x: Vec<f64> = (0..n)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 53) as f64
        })
        .collect();
    FdMatrix::from_column_major(x.repeat(3), n, 3).unwrap()
}

/// The rank from integers: the smallest k with k / (n + 1) >= 1 - 1/q, for alpha = 1/q.
#[test]
fn rank_without_rounding_errors() {
    for q in 2..=200usize {
        let alpha = 1.0 / q as f64;
        for n in 1..=400usize {
            let k = ((n + 1) * (q - 1)).div_ceil(q);
            match conformal_rank(n, alpha) {
                Ok(rank) => assert_eq!(rank, k, "n {n}, alpha 1/{q}"),
                Err(_) => assert_eq!(k, n + 1, "n {n}, alpha 1/{q}"),
            }
        }
    }
    for alpha in [0.0, 1.0, -0.1, f64::NAN] {
        assert!(conformal_rank(100, alpha).is_err());
    }
    let error = conformal_rank(18, 0.05).unwrap_err().to_string();
    assert!(error.contains("at least 19 calibration curves"), "{error}");
}

/// With 5 calibration curves the band for 95 % covers a new curve in 5 of 6 cases. The strict form gives an
/// error, and with enough curves it is the same band.
#[test]
fn a_band_without_the_promised_coverage() {
    let sup = NonConformityScore::SupNorm;
    let trials = 4000;
    let mut covered = 0;
    for seed in 0..trials {
        let data = constant_curves(26, seed);
        let mut sample = FdMatrix::zeros(25, 3);
        for i in 0..25 {
            for j in 0..3 {
                sample[(i, j)] = data[(i, j)];
            }
        }
        let band = try_conformal_prediction_band(&sample, 0.2, 0.95, sup, seed).unwrap();
        covered += usize::from(band.lower[0] <= data[(25, 0)] && data[(25, 0)] <= band.upper[0]);
        assert!(matches!(
            conformal_prediction_band_strict(&sample, 0.2, 0.95, sup, seed),
            Err(FdarError::InvalidDimension { .. })
        ));
        assert_eq!(
            conformal_prediction_band_strict(&sample, 0.2, 0.8, sup, seed),
            try_conformal_prediction_band(&sample, 0.2, 0.8, sup, seed)
        );
    }
    let share = covered as f64 / trials as f64;
    // Four standard errors are 0.024.
    assert!((share - 5.0 / 6.0).abs() < 0.024, "{share}");
}

type Predictions = Option<(Vec<f64>, Vec<f64>)>;

fn mean_model(
    _: &FdMatrix,
    y: &[f64],
    _: Option<&FdMatrix>,
    new: &FdMatrix,
    _: Option<&FdMatrix>,
) -> Predictions {
    let mean = y.iter().sum::<f64>() / y.len() as f64;
    Some((vec![mean; new.nrows()], Vec::new()))
}

#[test]
fn jackknife_with_too_few_curves() {
    let test = FdMatrix::zeros(1, 3);
    for (n, enough) in [(18, false), (19, true), (20, true)] {
        let data = constant_curves(n, 5);
        let y: Vec<f64> = (0..n).map(|i| data[(i, 0)]).collect();
        let plain = jackknife_plus_regression(&data, &y, &test, None, None, mean_model, 0.1);
        let plain = plain.unwrap();
        let strict =
            jackknife_plus_regression_strict(&data, &y, &test, None, None, mean_model, 0.1);
        assert_eq!(strict.is_ok(), enough, "{n}");
        assert_eq!(plain.lower[0].is_finite(), enough, "{n}");
        assert!(plain.upper[0].is_finite());
        if let Ok(strict) = strict {
            assert_eq!(strict.lower, plain.lower);
            assert_eq!(strict.upper, plain.upper);
        }
    }
}

/// The functions with a calibration quantile say so by an infinite interval.
#[test]
fn cross_conformal_with_too_few_curves_is_infinite() {
    let test = FdMatrix::zeros(1, 3);
    for n in [8, 9] {
        let data = constant_curves(n, 5);
        let y: Vec<f64> = (0..n).map(|i| data[(i, 0)]).collect();
        let r = cv_conformal_regression(&data, &y, &test, None, None, mean_model, 4, 0.1, 1);
        let r = r.unwrap();
        assert_eq!(r.residual_quantile.is_finite(), n == 9);
        assert_eq!(
            conformal_rank(r.calibration_scores.len(), 0.1).is_ok(),
            n == 9
        );
    }
}

#[test]
fn self_depths_with_other_curves() {
    let data = constant_curves(6, 1);
    let mut other = data.clone();
    other[(2, 1)] += 1.0;
    let fewer = constant_curves(5, 1);
    let one = Dim::One;
    for x in [&other, &fewer] {
        // The depths of the reference curves, as before.
        assert_eq!(
            extremal_depth(x, &data, one),
            extremal_depth(&data, &data, one)
        );
        assert_eq!(
            extreme_rank_length_depth(x, &data, one),
            extreme_rank_length_depth(&data, &data, one)
        );
        assert_eq!(
            total_variation_depth(x, &data, one),
            total_variation_depth(&data, &data, one)
        );
        assert!(try_extremal_depth(x, &data, one).is_err());
        assert!(try_extreme_rank_length_depth(x, &data, one).is_err());
        assert!(try_total_variation_depth(x, &data, one).is_err());
    }
    let error = try_extremal_depth(&other, &data, one).unwrap_err();
    assert!(error.to_string().contains("row 2, column 1"), "{error}");

    // Equal curves in another matrix, with a zero of the other sign and an infinite value.
    let mut a = data.clone();
    a[(0, 0)] = 0.0;
    a[(1, 0)] = f64::INFINITY;
    let mut b = a.clone();
    b[(0, 0)] = -0.0;
    assert_eq!(try_extremal_depth(&b, &a, one), extremal_depth(&a, &a, one));
    // NaN is still the error that names it.
    a[(3, 0)] = f64::NAN;
    let error = try_extremal_depth(&a.clone(), &a, one).unwrap_err();
    assert!(error.to_string().contains("NaN"), "{error}");
}
