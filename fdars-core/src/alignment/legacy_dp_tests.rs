//! `WarpOptimConfig::legacy()` reproduces the pre-#102 default DP
//! (35-move `nbhd_dim = 7`, piecewise-constant edge cost) bit-for-bit.
//!
//! The pinned hashes below were captured from the *plain* entry points
//! (`elastic_align_pair`, `karcher_mean`, …) **before** the default DP was
//! switched to the fdasrvf 2.6.0 setting (GH #102). Each test now runs the
//! matching `*_with_config` entry point (or config field) with
//! [`WarpOptimConfig::legacy`] and must hit the same hash: an FNV-1a hash of the
//! exact `{:?}` (shortest round-trip) rendering of every output float.

#![allow(clippy::field_reassign_with_default)]

use super::*;
use crate::matrix::{FdCurveSet, FdMatrix};

fn fnv(s: &str) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in s.bytes() {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

fn grid(m: usize) -> Vec<f64> {
    (0..m).map(|i| i as f64 / (m - 1) as f64).collect()
}

fn bump(t: &[f64], c: f64, w: f64, a: f64) -> Vec<f64> {
    t.iter()
        .map(|&s| a * (-(s - c).powi(2) / w).exp() + 0.3 * (3.0 * s).sin())
        .collect()
}

fn data(t: &[f64]) -> FdMatrix {
    let rows: Vec<Vec<f64>> = (0..5)
        .map(|i| {
            bump(
                t,
                0.35 + 0.06 * i as f64,
                0.01 + 0.002 * i as f64,
                1.0 + 0.1 * i as f64,
            )
        })
        .collect();
    let (n, m) = (rows.len(), t.len());
    let mut d = FdMatrix::zeros(n, m);
    for (i, r) in rows.iter().enumerate() {
        for (j, &v) in r.iter().enumerate() {
            d[(i, j)] = v;
        }
    }
    d
}

fn curve2(t: &[f64], phase: f64) -> FdCurveSet {
    let m = t.len();
    let mut x = FdMatrix::zeros(1, m);
    let mut y = FdMatrix::zeros(1, m);
    for (j, &s) in t.iter().enumerate() {
        let u = s + phase * s * (1.0 - s);
        x[(0, j)] = (2.0 * std::f64::consts::PI * u).cos() + 0.2 * u;
        y[(0, j)] = (4.0 * std::f64::consts::PI * u).sin() * 0.5;
    }
    FdCurveSet::from_dims(vec![x, y]).unwrap()
}

fn planar(m: usize, phase: f64) -> FdMatrix {
    let mut b = FdMatrix::zeros(2, m);
    for j in 0..m {
        let s = j as f64 / (m - 1) as f64;
        let u = s + phase * s * (1.0 - s);
        b[(0, j)] = u + 0.3 * (5.0 * u).sin();
        b[(1, j)] = (3.0 * u).cos() * 0.6 + 0.2 * u * u;
    }
    b
}

fn h<T: std::fmt::Debug>(x: &T) -> u64 {
    fnv(&format!("{x:?}"))
}

fn legacy() -> WarpOptimConfig {
    WarpOptimConfig::legacy()
}

fn legacy_lambda(lambda: f64) -> WarpOptimConfig {
    let mut c = legacy();
    c.lambda = lambda;
    c
}

// Pre-#102 values: `elastic_align_pair(&f1, &f2, &t, λ)` etc. on fdars-core
// 0.48.1 + commits up to 90097a36 (the plain functions, i.e. the old default DP).
const PIN_PAIR: u64 = 0xe0be_d211_c699_6aa6;
const PIN_PAIR_LAMBDA: u64 = 0x2523_0cbc_3c8a_f40d;
const PIN_SELF_DIST: u64 = 0x04d7_c5f7_13cb_7bb0;
const PIN_KARCHER: u64 = 0x91d4_2683_fc50_186a;
const PIN_CLOSED: u64 = 0xe736_99e5_3b1b_96f2;
const PIN_CONSTRAINED: u64 = 0xbf11_c482_776a_46f0;
const PIN_ND: u64 = 0x64ec_d5c5_8808_7fc8;
const PIN_MEDIAN: u64 = 0xd726_1f28_09a6_1923;
const PIN_RBFGS: u64 = 0x0b3c_f05a_4002_220f;
const PIN_CURVE_SHAPE: u64 = 0x48d2_73db_d767_7af0;

fn fixture() -> (Vec<f64>, FdMatrix, Vec<f64>, Vec<f64>) {
    let t = grid(41);
    let d = data(&t);
    let (f1, f2) = (d.row(0), d.row(3));
    (t, d, f1, f2)
}

#[test]
fn legacy_pair_matches_pre_102() {
    let (t, _, f1, f2) = fixture();
    let r = elastic_align_pair_with_config(&f1, &f2, &t, &legacy()).unwrap();
    assert_eq!(h(&(&r.gamma, &r.f_aligned, r.distance)), PIN_PAIR);
    let r = elastic_align_pair_with_config(&f1, &f2, &t, &legacy_lambda(0.05)).unwrap();
    assert_eq!(h(&(&r.gamma, &r.f_aligned, r.distance)), PIN_PAIR_LAMBDA);
}

#[test]
fn legacy_distance_matrix_and_karcher_match_pre_102() {
    let (t, d, _, _) = fixture();
    let dm = elastic_self_distance_matrix_with_config(&d, &t, &legacy()).unwrap();
    assert_eq!(h(&dm), PIN_SELF_DIST);
    let k = karcher_mean_with_config(&d, &t, 4, 1e-4, &legacy()).unwrap();
    assert_eq!(h(&(&k.mean, &k.gammas, k.n_iter)), PIN_KARCHER);
    let cfg = RobustKarcherConfig {
        max_iter: 3,
        ..Default::default()
    };
    let rk = karcher_median_with_config(&d, &t, &cfg, &legacy()).unwrap();
    assert_eq!(h(&(&rk.mean, &rk.weights)), PIN_MEDIAN);
}

#[test]
fn legacy_closed_constrained_nd_match_pre_102() {
    let (t, _, f1, f2) = fixture();
    let c = elastic_align_pair_closed_with_config(&f1, &f2, &t, &legacy()).unwrap();
    assert_eq!(h(&(&c.gamma, c.distance, c.optimal_rotation)), PIN_CLOSED);
    let lc =
        elastic_align_pair_constrained_with_config(&f1, &f2, &t, &[(0.4, 0.5)], &legacy()).unwrap();
    assert_eq!(h(&(&lc.gamma, lc.distance)), PIN_CONSTRAINED);
    let nd = elastic_align_pair_nd_with_config(&curve2(&t, 0.0), &curve2(&t, 0.6), &t, &legacy())
        .unwrap();
    assert_eq!(h(&(&nd.gamma, nd.distance)), PIN_ND);
}

#[test]
fn legacy_rbfgs_seed_and_curve_shape_match_pre_102() {
    let (t, _, f1, f2) = fixture();
    let mut rb = legacy();
    rb.method = WarpOptimMethod::Rbfgs;
    let r = elastic_align_pair_with_config(&f1, &f2, &t, &rb).unwrap();
    assert_eq!(h(&(&r.gamma, r.distance)), PIN_RBFGS);
    let mut cfg = CurveShapeConfig::default();
    cfg.warp_optim = legacy();
    let cs = curve_shape_align_pair(&planar(41, 0.0), &planar(41, 0.5), &cfg).unwrap();
    assert_eq!(h(&(&cs.gamma, cs.distance)), PIN_CURVE_SHAPE);
}

/// The plain entry points now run the default (fdasrvf 2.6.0) DP, which moves
/// these results away from the pre-#102 values.
#[test]
fn default_differs_from_legacy() {
    let (t, _, f1, f2) = fixture();
    let r = elastic_align_pair(&f1, &f2, &t, 0.0);
    assert_ne!(h(&(&r.gamma, &r.f_aligned, r.distance)), PIN_PAIR);
    assert_eq!(
        r,
        elastic_align_pair_with_config(&f1, &f2, &t, &WarpOptimConfig::default()).unwrap()
    );
}
