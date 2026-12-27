//! GH #174: a penalty weight that is not finite is an error, and the prominences of `detect_peaks` do
//! not depend on the size of the data.

use fdars_core::alignment::{karcher_mean_closed, sobolev_least_squares_score};
use fdars_core::boosting_regression::{
    boost_fosr, gamlss_fosr, stability_selection, BoostingConfig, StabilityConfig,
};
use fdars_core::conformal::{
    conformal_elastic_logistic, conformal_elastic_regression, ClassificationScore,
};
use fdars_core::elastic_regression::{
    elastic_logistic, elastic_multinomial, elastic_regression, scalar_on_shape, ScalarOnShapeConfig,
};
use fdars_core::fem_smoothing::{fem_smooth, fem_smooth_gcv};
use fdars_core::matrix::FdMatrix;
use fdars_core::peer::{lpeer, peer, LambdaChoice, PeerConfig, PeerPenalty};
use fdars_core::scalar_on_function::fregre_basis_cv;
use fdars_core::seasonal::detect_peaks;
use fdars_core::smooth_basis::BasisType;
use fdars_core::spm::{
    arl0_ewma_t2, ewma_scores, spm_amewma_monitor, spm_ewma_monitor, spm_mewma_monitor, spm_phase1,
    AmewmaConfig, ArlConfig, EwmaConfig, MewmaConfig, SpmConfig,
};
use fdars_core::tolerance::{
    elastic_conformal_anomaly, elastic_nonconformity, ConformalAnomalyConfig, NonConformityScore,
};
use fdars_core::FdarError;

const N: usize = 12;
const M: usize = 21;
const BAD: [f64; 3] = [f64::NAN, f64::INFINITY, f64::NEG_INFINITY];

fn grid() -> Vec<f64> {
    (0..M).map(|j| j as f64 / (M - 1) as f64).collect()
}

fn curves() -> FdMatrix {
    let t = grid();
    let mut x = FdMatrix::zeros(N, M);
    for i in 0..N {
        let a = i as f64;
        for j in 0..M {
            let peak = (-((t[j] - 0.45 - 0.1 * (a * 1.7).cos()) / 0.15).powi(2)).exp();
            let wiggle = 0.01 * (a * 13.0 + j as f64 * 7.0).sin();
            x[(i, j)] =
                (1.0 + 0.2 * (a * 2.4).sin()) * peak + 0.3 * (a * 0.9).sin() * t[j] + wiggle;
        }
    }
    x
}

fn covariates() -> FdMatrix {
    let values = (0..2 * N).map(|i| (i as f64 * 1.3).cos()).collect();
    FdMatrix::from_column_major(values, N, 2).unwrap()
}

fn response() -> Vec<f64> {
    (0..N).map(|i| (i as f64 * 2.4).sin()).collect()
}

/// The error must name a parameter that contains `lambda`.
fn assert_names_lambda<T>(result: Result<T, FdarError>, what: &str) {
    match result {
        Err(FdarError::InvalidParameter { parameter, .. }) => {
            assert!(parameter.contains("lambda"), "{what}: {parameter}");
        }
        Err(e) => panic!("{what}: {e}"),
        Ok(_) => panic!("{what}: no error"),
    }
}

#[test]
fn fem_smoothing_requires_a_finite_lambda() {
    let nodes = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]];
    let triangles = [[0, 1, 2], [1, 3, 2]];
    let points = [[0.2, 0.2], [0.7, 0.8], [0.5, 0.1], [0.1, 0.6], [0.8, 0.4]];
    let y = &response()[..5];
    for l in BAD {
        let r = fem_smooth(&nodes, &triangles, &points, y, l);
        assert_names_lambda(r, &format!("fem_smooth {l}"));
        for range in [(l, 1.0), (-2.0, l)] {
            let r = fem_smooth_gcv(&nodes, &triangles, &points, y, range, 4);
            assert_names_lambda(r, &format!("fem_smooth_gcv {range:?}"));
        }
    }
    assert!(fem_smooth(&nodes, &triangles, &points, y, 0.1).is_ok());
}

#[test]
fn boosting_requires_a_finite_lambda() {
    let (x, z, t) = (curves(), covariates(), grid());
    let mut config = BoostingConfig::default();
    (config.mstop, config.nbasis) = (3, 5);
    let mut stability = StabilityConfig::default();
    stability.n_resamples = 2;
    for l in BAD {
        config.lambda = l;
        assert_names_lambda(boost_fosr(&x, &z, &t, &config), "boost_fosr");
        assert_names_lambda(gamlss_fosr(&x, &z, &t, &config), "gamlss_fosr");
        let r = stability_selection(&x, &z, &t, &config, &stability);
        assert_names_lambda(r, "stability_selection");
    }
}

#[test]
fn elastic_functions_require_a_finite_lambda() {
    let (x, y, t) = (curves(), response(), grid());
    let signs: Vec<i8> = (0..N).map(|i| if i % 2 == 0 { 1 } else { -1 }).collect();
    let classes: Vec<usize> = (0..N).map(|i| i % 3).collect();
    let (a, b) = (x.row(0), x.row(1));
    for l in BAD {
        assert_names_lambda(elastic_regression(&x, &y, &t, 5, l, 2, 1e-3), "regression");
        assert_names_lambda(elastic_logistic(&x, &signs, &t, 5, l, 2, 1e-3), "logistic");
        let r = elastic_multinomial(&x, &classes, &t, 5, l, 2, 1e-3);
        assert_names_lambda(r, "multinomial");
        let mut config = ScalarOnShapeConfig::default();
        config.lambda = l;
        assert_names_lambda(scalar_on_shape(&x, &y, &t, &config), "scalar_on_shape");
        let mut config = ScalarOnShapeConfig::default();
        config.dp_lambda = l;
        assert_names_lambda(scalar_on_shape(&x, &y, &t, &config), "dp_lambda");
        let r = conformal_elastic_regression(&x, &y, &x, &t, 5, l, 0.4, 0.2, 1);
        assert_names_lambda(r, "conformal regression");
        let lac = ClassificationScore::Lac;
        let r = conformal_elastic_logistic(&x, &signs, &x, &t, l, lac, 0.4, 0.2, 1);
        assert_names_lambda(r, "conformal logistic");
        assert_names_lambda(karcher_mean_closed(&x, &t, 2, 1e-3, l), "closed mean");
        assert_names_lambda(sobolev_least_squares_score(&x, &t, l), "sobolev");
        let r = elastic_nonconformity(&a, &b, &t, l, NonConformityScore::AmplitudeElastic);
        assert_names_lambda(r, "nonconformity");
        let mut config = ConformalAnomalyConfig::default();
        config.lambda = l;
        let r = elastic_conformal_anomaly(&x, &x, &t, &config);
        assert_names_lambda(r, "conformal anomaly");
    }
    // The criterion of the logistic fit has no minimum for a negative penalty.
    assert_names_lambda(
        elastic_logistic(&x, &signs, &t, 5, -0.1, 2, 1e-3),
        "negative",
    );
}

#[test]
fn penalised_regressions_require_a_finite_lambda() {
    let (x, y, t) = (curves(), response(), grid());
    let subjects: Vec<usize> = (0..N).map(|i| i / 3).collect();
    let basis = BasisType::Bspline { order: 4 };
    for l in BAD {
        let mut config = PeerConfig::default();
        config.penalty = PeerPenalty::Ridge;
        config.lambda = LambdaChoice::Fixed(l);
        assert_names_lambda(peer(&x, &y, &t, &config), "peer");
        assert_names_lambda(lpeer(&x, &y, &t, &subjects, &config), "lpeer");
        let r = fregre_basis_cv(&x, &y, &t, 3, Some(&[0.1, l]), 6, &basis);
        assert_names_lambda(r, "fregre_basis_cv");
    }
}

/// Here `lambda` is the weight of the newest value, documented to be in (0, 1].
#[test]
fn moving_averages_require_a_weight_that_is_a_number() {
    let (x, t) = (curves(), grid());
    let mut config = SpmConfig::default();
    config.ncomp = 2;
    let chart = spm_phase1(&x, &t, &config).unwrap();
    for l in BAD {
        assert_names_lambda(ewma_scores(&covariates(), l), "ewma_scores");
        let r = arl0_ewma_t2(&[1.0, 0.5], 5.0, l, &ArlConfig::default());
        assert_names_lambda(r, "arl0_ewma_t2");
        let mut c = EwmaConfig::default();
        (c.ncomp, c.lambda) = (2, l);
        assert_names_lambda(spm_ewma_monitor(&chart, &x, &t, &c), "ewma");
        let mut c = MewmaConfig::default();
        (c.ncomp, c.lambda) = (2, l);
        assert_names_lambda(spm_mewma_monitor(&chart, &x, &t, &c), "mewma");
        for which in 0..3 {
            let mut c = AmewmaConfig::default();
            c.ncomp = 2;
            *[&mut c.lambda_min, &mut c.lambda_max, &mut c.lambda_init][which] = l;
            let r = spm_amewma_monitor(&chart, &x, &t, &c);
            assert_names_lambda(r, &format!("amewma {which}"));
        }
    }
}

/// Prominences are fractions of the range, but a range below 1e-15 counted as 1e-15.
#[test]
fn prominences_do_not_depend_on_the_size_of_the_data() {
    let t = grid();
    // Range 4; the peaks stand 4 and 1 above the higher of their valleys.
    let mut curve = [0.0; M];
    (curve[5], curve[12]) = (4.0, 1.0);
    for factor in [1.0, 1e10, 1e-14, 1e-16, 1e-20, 1e-200] {
        let values = curve.iter().map(|v| v * factor).collect();
        let x = FdMatrix::from_column_major(values, 1, M).unwrap();
        let peaks = detect_peaks(&x, &t, None, Some(0.2), false, None).peaks;
        let prominences: Vec<f64> = peaks[0].iter().map(|p| p.prominence).collect();
        assert_eq!(prominences.len(), 2, "times {factor}");
        assert!((prominences[0] - 1.0).abs() < 1e-12, "times {factor}");
        assert!((prominences[1] - 0.25).abs() < 1e-12, "times {factor}");
    }
}

/// The ripples that smoothing leaves on a constant curve are rounding errors, not peaks of full height.
#[test]
fn ripples_of_rounding_errors_get_no_large_prominence() {
    let t = grid();
    let ripple = |j: usize| {
        if j % 2 == 0 {
            1.0
        } else {
            1.0 + 2.0 * f64::EPSILON
        }
    };
    let x = FdMatrix::from_column_major((0..M).map(ripple).collect(), 1, M).unwrap();
    let peaks = detect_peaks(&x, &t, None, Some(0.5), false, None).peaks;
    assert!(peaks[0].is_empty());
}
