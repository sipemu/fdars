//! GH #162: `elastic_conformal_anomaly_full` keeps the nominal rate of false alarms without a template.

use fdars_core::alignment::karcher_mean;
use fdars_core::matrix::FdMatrix;
use fdars_core::tolerance::{
    elastic_conformal_anomaly_full, elastic_nonconformity, ConformalAnomalyConfig,
    NonConformityScore,
};
use fdars_core::FdarError;
use rand::prelude::*;
use rand_distr::StandardNormal;

const M: usize = 31;

fn grid() -> Vec<f64> {
    (0..M).map(|j| j as f64 / (M - 1) as f64).collect()
}

/// Two peaks with random heights and a random warp.
fn curves(n: usize, seed: u64) -> FdMatrix {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut x = FdMatrix::zeros(n, M);
    for i in 0..n {
        let [a, b, c]: [f64; 3] = std::array::from_fn(|_| rng.sample(StandardNormal));
        let c = (0.25 * c).clamp(-0.9, 0.9);
        for (j, t) in grid().into_iter().enumerate() {
            let w = t + c * t * (1.0 - t);
            let peak = |centre: f64| (-((w - centre) / 0.1).powi(2) / 2.0).exp();
            x[(i, j)] = (1.0 + 0.2 * a) * peak(0.3) + (1.0 + 0.2 * b) * peak(0.7);
        }
    }
    x
}

fn rows(x: &FdMatrix, keep: impl Fn(usize) -> bool) -> FdMatrix {
    let idx: Vec<usize> = (0..x.nrows()).filter(|&i| keep(i)).collect();
    let mut out = FdMatrix::zeros(idx.len(), x.ncols());
    for j in 0..x.ncols() {
        for (r, &i) in idx.iter().enumerate() {
            out[(r, j)] = x[(i, j)];
        }
    }
    out
}

fn config(variant: NonConformityScore, alpha: f64) -> ConformalAnomalyConfig {
    let mut c = ConformalAnomalyConfig::default();
    c.variant = variant;
    c.alpha = alpha;
    c.max_iter = 5;
    c
}

const VARIANTS: [NonConformityScore; 3] = [
    NonConformityScore::AmplitudeElastic,
    NonConformityScore::PhaseElastic,
    NonConformityScore::CombinedElastic,
];

/// Each of 11 curves is the new one once. For exchangeable scores the p-values are 1/11, ..., 11/11, so
/// exactly 2 curves are flagged at level 0.2, whatever the curves are.
#[test]
fn every_curve_of_a_pool_as_the_new_one() {
    let t = grid();
    let n = 11;
    for variant in VARIANTS {
        let cfg = config(variant, 0.2);
        for seed in 0..2 {
            let pool = curves(n, seed);
            let mut p = Vec::new();
            for i in 0..n {
                let (calibration, new) = (rows(&pool, |r| r != i), rows(&pool, |r| r == i));
                let full = elastic_conformal_anomaly_full(&calibration, &new, &t, &cfg).unwrap();
                assert_eq!(full.flags[0], full.scores[0] > full.thresholds[0]);
                p.push(full.p_values[0]);
            }
            p.sort_by(f64::total_cmp);
            for (k, v) in p.iter().enumerate() {
                let expected = (k + 1) as f64 / n as f64;
                assert!((v - expected).abs() < 1e-12, "{variant:?}: {p:?}");
            }
        }
    }
}

#[test]
fn scores_use_the_mean_of_all_curves() {
    let t = grid();
    let (calibration, new) = (curves(12, 1), curves(3, 2));
    for variant in VARIANTS {
        let cfg = config(variant, 0.1);
        let r = elastic_conformal_anomaly_full(&calibration, &new, &t, &cfg).unwrap();
        for j in 0..3 {
            let mut all = FdMatrix::zeros(13, M);
            for c in 0..M {
                for i in 0..12 {
                    all[(i, c)] = calibration[(i, c)];
                }
                all[(12, c)] = new[(j, c)];
            }
            let mean = karcher_mean(&all, &t, cfg.max_iter, cfg.tol, cfg.lambda).mean;
            let s: Vec<f64> = (0..13)
                .map(|i| elastic_nonconformity(&all.row(i), &mean, &t, 0.0, variant).unwrap())
                .collect();
            assert_eq!(r.scores[j], s[12]);
            let larger = s[..12].iter().filter(|&&v| v >= s[12]).count();
            assert_eq!(r.p_values[j], (1 + larger) as f64 / 13.0);
            // ceil(13 * 0.9) = 12: the largest calibration score.
            assert_eq!(r.thresholds[j], s[..12].iter().copied().fold(0.0, f64::max));
        }
    }
}

#[test]
fn invalid_input() {
    let t = grid();
    let (calibration, new) = (curves(12, 1), curves(2, 2));
    let run = |c: &FdMatrix, x: &FdMatrix, cfg: &ConformalAnomalyConfig| {
        elastic_conformal_anomaly_full(c, x, &t, cfg)
    };
    let mut cfg = config(NonConformityScore::CombinedElastic, 0.1);
    let mut nan = curves(2, 2);
    nan[(1, 4)] = f64::NAN;
    assert!(run(&calibration, &nan, &cfg).is_err());
    let short = FdMatrix::zeros(2, M - 1);
    let r = run(&calibration, &short, &cfg);
    assert!(matches!(
        r,
        Err(FdarError::InvalidDimension {
            parameter: "test",
            ..
        })
    ));
    cfg.template = Some(vec![0.0; M]);
    let r = run(&calibration, &new, &cfg);
    let name = "config.template";
    assert!(matches!(r, Err(FdarError::InvalidParameter { parameter, .. }) if parameter == name));
    let r = run(&calibration, &new, &config(NonConformityScore::L2, 0.1));
    assert!(matches!(r, Err(FdarError::InvalidParameter { .. })));
}
