//! Sub-sample circular-shift refinement of the 1-D closed alignment (GH #95).

use super::periodic_refine::periodic_spline_shift;
use super::{
    elastic_align_pair_closed, elastic_align_pair_closed_with_config,
    elastic_align_pair_closed_with_options, elastic_distance_closed_with_options,
    karcher_mean_closed_with_config, karcher_mean_closed_with_options, ClosedAlignConfig,
    WarpOptimConfig, WarpOptimMethod,
};
use crate::matrix::FdMatrix;
use crate::test_helpers::uniform_grid;
use std::f64::consts::PI;

/// Smooth periodic profile without rotational symmetry.
fn g(x: f64) -> f64 {
    let a = 2.0 * PI * x;
    a.sin() + 0.6 * (2.0 * a).cos() + 0.3 * (3.0 * a + 0.4).sin()
}

/// `g` sampled at `m` points with period `m` in the sample index, started
/// `s` samples later: `f[j] = g((j − s)/m)`. A circular shift by `k + δ`
/// (`k + δ ≡ s`) maps it back onto `curve(m, 0)`.
fn curve(m: usize, s: f64) -> Vec<f64> {
    (0..m).map(|j| g((j as f64 - s) / m as f64)).collect()
}

fn opts(method: WarpOptimMethod, lambda: f64, refine: bool) -> ClosedAlignConfig {
    let mut o = ClosedAlignConfig::default();
    o.warp_optim.method = method;
    o.warp_optim.lambda = lambda;
    o.seed_refine = refine;
    o
}

/// Total circular shift folded into `(−m/2, m/2]`.
fn fold(total: f64, m: usize) -> f64 {
    let mf = m as f64;
    let t = total.rem_euclid(mf);
    if t > mf / 2.0 {
        t - mf
    } else {
        t
    }
}

#[test]
fn spline_shift_matches_integer_shift_and_analytic_fraction() {
    for m in [30usize, 45] {
        let f = curve(m, 0.0);
        for k in [0usize, 1, 7, m - 1] {
            // circular_shift(f, k)[j] = f[(j + k) % m] == spline shift by −k
            let s = periodic_spline_shift(&f, -(k as f64));
            for j in 0..m {
                assert!((s[j] - f[(j + k) % m]).abs() < 1e-12, "m={m} k={k} j={j}");
            }
        }
    }
    // fractional: restarting at −0.37 samples reproduces curve(m, −0.37)
    // up to the spline error, which falls at 4th order in h
    let err = |m: usize| {
        let s = periodic_spline_shift(&curve(m, 0.0), -0.37);
        let e = curve(m, -0.37);
        s.iter()
            .zip(&e)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max)
    };
    let (e40, e80) = (err(40), err(80));
    assert!(e40 < 5e-3, "m=40 spline error {e40}");
    assert!(e80 < e40 / 10.0, "4th-order decay: {e40} -> {e80}");
}

#[test]
fn known_fractional_shift_is_recovered() {
    for m in [30usize, 45, 60] {
        let t = uniform_grid(m);
        let (f1, f2) = (curve(m, 0.0), curve(m, 7.37));
        for (method, lambda) in [
            (WarpOptimMethod::Dp, 0.0),
            (WarpOptimMethod::Dp, 1.0),
            (WarpOptimMethod::Rbfgs, 0.0),
        ] {
            let int =
                elastic_align_pair_closed_with_options(&f1, &f2, &t, &opts(method, lambda, false))
                    .unwrap();
            let r =
                elastic_align_pair_closed_with_options(&f1, &f2, &t, &opts(method, lambda, true))
                    .unwrap();
            let total = fold(r.optimal_rotation as f64 + r.rotation_offset, m);
            eprintln!(
                "m={m} {method:?} lam={lambda}: int d={:.4e} (k={}) refined d={:.4e} total={total:.4}",
                int.distance, int.optimal_rotation, r.distance
            );
            // The 0.37-sample offset is the only error source: refinement
            // must remove it (measured 1e3–1e4× reduction, see SUMMARY).
            assert!(
                r.distance < 0.01 * int.distance,
                "m={m} {method:?} lam={lambda}: {} -> {}",
                int.distance,
                r.distance
            );
            assert!((total - 7.37).abs() < 0.01, "recovered shift {total}");
            assert_eq!(int.rotation_offset, 0.0);
            assert!(r.rotation_offset.abs() < 1.0);
            assert!(r.distance <= int.distance);
        }
    }
}

/// `curve(m, s)` with a small smooth amplitude perturbation (a different
/// curve, so distances stay bounded away from 0).
fn perturbed(m: usize, s: f64) -> Vec<f64> {
    curve(m, s)
        .iter()
        .enumerate()
        .map(|(j, v)| v + 0.15 * (2.0 * PI * (j as f64 - s) / m as f64 * 2.0).sin())
        .collect()
}

#[test]
fn refinement_never_increases_distance() {
    let m = 36;
    let t = uniform_grid(m);
    let f1 = curve(m, 0.0);
    let mut improved = 0;
    let mut cases = 0;
    for s in [0.0, 3.0, 3.05, 3.5, 3.95, 11.37] {
        for f2 in [curve(m, s), perturbed(m, s)] {
            for (method, lambda) in [
                (WarpOptimMethod::Dp, 0.0),
                (WarpOptimMethod::Dp, 1.0),
                (WarpOptimMethod::Rbfgs, 0.0),
            ] {
                let int = elastic_align_pair_closed_with_options(
                    &f1,
                    &f2,
                    &t,
                    &opts(method, lambda, false),
                )
                .unwrap();
                let r = elastic_align_pair_closed_with_options(
                    &f1,
                    &f2,
                    &t,
                    &opts(method, lambda, true),
                )
                .unwrap();
                assert!(
                    r.distance <= int.distance,
                    "s={s} {method:?} lam={lambda}: {} > {}",
                    r.distance,
                    int.distance
                );
                assert_eq!(r.optimal_rotation, int.optimal_rotation);
                if r.rotation_offset == 0.0 {
                    // not accepted: the integer result is returned unchanged
                    assert_eq!(r, int);
                } else {
                    improved += 1;
                    assert!(r.distance < int.distance);
                }
                cases += 1;
            }
        }
    }
    eprintln!("improved {improved}/{cases}");
    assert!(improved > cases / 2, "improved only {improved}/{cases}");
}

#[test]
fn start_point_invariance() {
    let m = 40;
    let t = uniform_grid(m);
    let f1 = curve(m, 0.0);
    let shifts = [0.0, 2.2, 5.5, 7.37, 13.81, 20.2];
    let spread = |refine: bool| {
        let d: Vec<f64> = shifts
            .iter()
            .map(|&s| {
                elastic_distance_closed_with_options(
                    &f1,
                    &curve(m, s),
                    &t,
                    &opts(WarpOptimMethod::Dp, 0.0, refine),
                )
                .unwrap()
            })
            .collect();
        let max = d.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let min = d.iter().copied().fold(f64::INFINITY, f64::min);
        max - min
    };
    let (si, sr) = (spread(false), spread(true));
    eprintln!("start-point spread: integer {si:.3e}, refined {sr:.3e}");
    assert!(sr < 0.01 * si, "spread {si} -> {sr}");
    assert!(sr < 1e-3);
}

#[test]
fn symmetry_and_identity() {
    let m = 40;
    let t = uniform_grid(m);
    // identity: integer rotation 0 is already optimal, nothing to accept
    let f = curve(m, 0.0);
    for (method, lambda) in [(WarpOptimMethod::Dp, 0.0), (WarpOptimMethod::Rbfgs, 0.0)] {
        let r = elastic_align_pair_closed_with_options(&f, &f, &t, &opts(method, lambda, true))
            .unwrap();
        assert_eq!(r.optimal_rotation, 0);
        assert_eq!(r.rotation_offset, 0.0);
        assert!(r.distance < 1e-10, "d(f,f) = {}", r.distance);
    }
    // symmetry: pure fractional shift (both ~0) and a different curve
    for (a, b) in [
        (curve(m, 0.0), curve(m, 4.63)),
        (curve(m, 0.0), perturbed(m, 4.63)),
    ] {
        for (method, lambda) in [(WarpOptimMethod::Dp, 0.0), (WarpOptimMethod::Rbfgs, 0.0)] {
            let o = opts(method, lambda, true);
            let d12 = elastic_distance_closed_with_options(&a, &b, &t, &o).unwrap();
            let d21 = elastic_distance_closed_with_options(&b, &a, &t, &o).unwrap();
            let oi = opts(method, lambda, false);
            let i12 = elastic_distance_closed_with_options(&a, &b, &t, &oi).unwrap();
            let i21 = elastic_distance_closed_with_options(&b, &a, &t, &oi).unwrap();
            eprintln!(
                "{method:?}: refined d12={d12:.4e} d21={d21:.4e}; integer {i12:.4e} {i21:.4e}"
            );
            assert!(
                (d12 - d21).abs() <= 0.1 * d12.max(d21) + 1e-4,
                "{method:?}: d12={d12} d21={d21}"
            );
        }
    }
}

#[test]
fn default_options_are_bit_identical() {
    let m = 32;
    let t = uniform_grid(m);
    let (f1, f2) = (curve(m, 0.0), perturbed(m, 6.4));
    for lambda in [0.0, 0.3] {
        let wc = WarpOptimConfig {
            lambda,
            ..Default::default()
        };
        let o = ClosedAlignConfig {
            warp_optim: wc.clone(),
            ..Default::default()
        };
        assert!(!o.seed_refine);
        let new = elastic_align_pair_closed_with_options(&f1, &f2, &t, &o).unwrap();
        assert_eq!(
            new,
            elastic_align_pair_closed_with_config(&f1, &f2, &t, &wc).unwrap()
        );
        assert_eq!(
            new,
            elastic_align_pair_closed(&f1, &f2, &t, lambda).unwrap()
        );
        assert_eq!(new.rotation_offset, 0.0);
        let mut data = FdMatrix::zeros(3, m);
        for (i, s) in [0.0, 3.3, 8.8].into_iter().enumerate() {
            for (j, v) in perturbed(m, s).into_iter().enumerate() {
                data[(i, j)] = v;
            }
        }
        let k_new = karcher_mean_closed_with_options(&data, &t, 3, 1e-4, &o).unwrap();
        let k_old = karcher_mean_closed_with_config(&data, &t, 3, 1e-4, &wc).unwrap();
        assert_eq!(k_new, k_old);
        assert!(k_new.rotation_offsets.iter().all(|&d| d == 0.0));
    }
    // invalid config is rejected
    let mut bad = ClosedAlignConfig::default();
    bad.warp_optim.lambda = -1.0;
    assert!(elastic_align_pair_closed_with_options(&f1, &f2, &t, &bad).is_err());
}

#[test]
fn karcher_mean_with_fractional_shifts() {
    let m = 40;
    let t = uniform_grid(m);
    let shifts = [0.0, 5.37, 12.71];
    let mut data = FdMatrix::zeros(3, m);
    for (i, &s) in shifts.iter().enumerate() {
        for (j, v) in curve(m, s).into_iter().enumerate() {
            data[(i, j)] = v;
        }
    }
    let residual = |refine: bool| {
        let km = karcher_mean_closed_with_options(
            &data,
            &t,
            5,
            1e-6,
            &opts(WarpOptimMethod::Dp, 0.0, refine),
        )
        .unwrap();
        // aligned curves should coincide (same profile, only restarted)
        let mut r = 0.0f64;
        for i in 1..3 {
            for j in 0..m {
                r = r.max((km.aligned_data[(i, j)] - km.aligned_data[(0, j)]).abs());
            }
        }
        (r, km)
    };
    let (ri, ki) = residual(false);
    let (rr, kr) = residual(true);
    eprintln!(
        "karcher residual: integer {ri:.3e}, refined {rr:.3e}; rotations {:?} offsets {:?}",
        kr.rotations, kr.rotation_offsets
    );
    assert!(ki.rotation_offsets.iter().all(|&d| d == 0.0));
    assert!(rr < 0.1 * ri, "residual {ri} -> {rr}");
    // relative shifts between curves are recovered
    let tot: Vec<f64> = (0..3)
        .map(|i| kr.rotations[i] as f64 + kr.rotation_offsets[i])
        .collect();
    for i in 1..3 {
        let rel = fold(tot[i] - tot[0], m);
        assert!(
            (rel - shifts[i]).abs() < 0.05,
            "curve {i}: relative shift {rel}, expected {}",
            shifts[i]
        );
    }
}
