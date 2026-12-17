//! Tests of the fallible constrained alignment functions (GH #94) and of
//! `try_elastic_align_pair_constrained_with_config` /
//! `try_elastic_align_pair_penalized` (GH #105).

use super::*;
use crate::alignment::AlignmentResult;
use crate::landmark::LandmarkKind;

fn grid(m: usize) -> Vec<f64> {
    (0..m).map(|j| j as f64 / (m - 1) as f64).collect()
}

/// Non-uniform, strictly increasing grid on [0, 2].
fn warped_grid(m: usize) -> Vec<f64> {
    (0..m)
        .map(|j| {
            let u = j as f64 / (m - 1) as f64;
            2.0 * (u + 0.15 * (std::f64::consts::PI * u).sin() * u * (1.0 - u))
        })
        .collect()
}

fn bumps(t: &[f64], centers: &[f64], width: f64) -> Vec<f64> {
    t.iter()
        .map(|&s| {
            centers
                .iter()
                .map(|&c| (-((s - c) / width).powi(2)).exp())
                .sum()
        })
        .collect()
}

fn assert_bitwise(a: &ConstrainedAlignmentResult, b: &ConstrainedAlignmentResult) {
    let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&a.gamma), bits(&b.gamma));
    assert_eq!(bits(&a.f_aligned), bits(&b.f_aligned));
    assert_eq!(a.distance.to_bits(), b.distance.to_bits());
    let pair_bits = |v: &[(f64, f64)]| {
        v.iter()
            .map(|p| (p.0.to_bits(), p.1.to_bits()))
            .collect::<Vec<_>>()
    };
    assert_eq!(
        pair_bits(&a.enforced_landmarks),
        pair_bits(&b.enforced_landmarks)
    );
}

fn param_of(e: &FdarError) -> &'static str {
    match e {
        FdarError::InvalidParameter { parameter, .. }
        | FdarError::InvalidDimension { parameter, .. } => parameter,
        other => panic!("unexpected error variant: {other:?}"),
    }
}

fn expect_param(
    r: Result<ConstrainedAlignmentResult, FdarError>,
    parameter: &str,
    dim: bool,
) -> String {
    let e = r.expect_err("expected an error");
    assert_eq!(param_of(&e), parameter, "{e:?}");
    match (&e, dim) {
        (FdarError::InvalidDimension { .. }, true)
        | (FdarError::InvalidParameter { .. }, false) => {}
        _ => panic!("wrong variant for {parameter}: {e:?}"),
    }
    e.to_string()
}

// ─── try_elastic_align_pair_constrained: bit identity ───────────────────────

#[test]
fn constrained_bitwise_identical_on_valid_input() {
    let t = grid(81);
    let f1 = bumps(&t, &[0.3, 0.7], 0.08);
    let f2 = bumps(&t, &[0.4, 0.75], 0.08);
    let cases: Vec<(Vec<(f64, f64)>, f64)> = vec![
        (vec![], 0.0),
        (vec![], 0.3),
        (vec![(0.3, 0.4)], 0.0),
        (vec![(0.3, 0.4)], 0.5),
        (vec![(0.3, 0.4), (0.7, 0.75)], 0.0),
        (vec![(0.2, 0.25), (0.5, 0.55), (0.8, 0.82)], 0.1),
        // Endpoint pairs are trivially satisfied.
        (vec![(0.0, 0.0), (0.3, 0.4), (1.0, 1.0)], 0.0),
        // Off-grid values snap to the nearest grid point.
        (vec![(0.301, 0.398)], 0.0),
    ];
    for (pairs, lam) in &cases {
        let a = try_elastic_align_pair_constrained(&f1, &f2, &t, pairs, *lam).unwrap();
        let b = elastic_align_pair_constrained(&f1, &f2, &t, pairs, *lam);
        assert_bitwise(&a, &b);
    }
}

#[test]
fn constrained_bitwise_identical_non_uniform_grid() {
    let t = warped_grid(70);
    let f1 = bumps(&t, &[0.6, 1.4], 0.2);
    let f2 = bumps(&t, &[0.8, 1.5], 0.2);
    for pairs in [vec![(0.6, 0.8)], vec![(0.6, 0.8), (1.4, 1.5)]] {
        let a = try_elastic_align_pair_constrained(&f1, &f2, &t, &pairs, 0.05).unwrap();
        let b = elastic_align_pair_constrained(&f1, &f2, &t, &pairs, 0.05);
        assert_bitwise(&a, &b);
        assert_eq!(a.enforced_landmarks.len(), pairs.len());
    }
}

#[test]
fn constrained_enforces_every_interior_pair() {
    // Independent check: γ passes through every (snapped) landmark and the
    // enforced list is exactly the snapped input (no silent drop).
    let t = grid(81);
    let f1 = bumps(&t, &[0.3, 0.7], 0.08);
    let f2 = bumps(&t, &[0.4, 0.75], 0.08);
    let pairs = [(0.3, 0.4), (0.7, 0.75)];
    let r = try_elastic_align_pair_constrained(&f1, &f2, &t, &pairs, 0.0).unwrap();
    assert_eq!(r.enforced_landmarks, vec![(t[24], t[32]), (t[56], t[60])]);
    assert!((r.gamma[24] - t[32]).abs() < 1e-12);
    assert!((r.gamma[56] - t[60]).abs() < 1e-12);
    assert!(r.gamma.windows(2).all(|w| w[1] >= w[0]));
    // Endpoint pairs are not listed as enforced landmarks.
    let r =
        try_elastic_align_pair_constrained(&f1, &f2, &t, &[(0.0, 0.0), (1.0, 1.0)], 0.0).unwrap();
    assert!(r.enforced_landmarks.is_empty());
}

// ─── try_elastic_align_pair_constrained: errors ─────────────────────────────

#[test]
fn constrained_rejects_bad_dimensions() {
    let t = grid(41);
    let f = bumps(&t, &[0.5], 0.1);
    let r = try_elastic_align_pair_constrained(&f[..40], &f, &t, &[], 0.0);
    expect_param(r, "f1", true);
    let r = try_elastic_align_pair_constrained(&f, &f[..40], &t, &[], 0.0);
    expect_param(r, "f2", true);
    let r = try_elastic_align_pair_constrained(&[], &[], &[], &[], 0.0);
    expect_param(r, "argvals", true);
    let r = try_elastic_align_pair_constrained(&[1.0], &[1.0], &[0.0], &[], 0.0);
    expect_param(r, "argvals", true);
}

#[test]
fn constrained_rejects_bad_values() {
    let t = grid(41);
    let f = bumps(&t, &[0.5], 0.1);
    let mut t_bad = t.clone();
    t_bad.swap(3, 4);
    let r = try_elastic_align_pair_constrained(&f, &f, &t_bad, &[], 0.0);
    expect_param(r, "argvals", false);
    let mut t_inf = t.clone();
    t_inf[40] = f64::INFINITY;
    let r = try_elastic_align_pair_constrained(&f, &f, &t_inf, &[], 0.0);
    expect_param(r, "argvals", false);
    let mut f_nan = f.clone();
    f_nan[7] = f64::NAN;
    let msg = expect_param(
        try_elastic_align_pair_constrained(&f_nan, &f, &t, &[], 0.0),
        "f1",
        false,
    );
    assert!(msg.contains("index 7"), "{msg}");
    let r = try_elastic_align_pair_constrained(&f, &f_nan, &t, &[], 0.0);
    expect_param(r, "f2", false);
    for lam in [-0.1, f64::NAN, f64::INFINITY] {
        let r = try_elastic_align_pair_constrained(&f, &f, &t, &[], lam);
        expect_param(r, "lambda", false);
    }
}

#[test]
fn constrained_rejects_bad_landmark_pairs() {
    let t = grid(41);
    let f1 = bumps(&t, &[0.4], 0.1);
    let f2 = bumps(&t, &[0.6], 0.1);
    let run = |pairs: &[(f64, f64)]| {
        expect_param(
            try_elastic_align_pair_constrained(&f1, &f2, &t, pairs, 0.0),
            "landmark_pairs",
            false,
        )
    };
    let msg = run(&[(0.2, 0.2), (f64::NAN, 0.5)]);
    assert!(
        msg.contains("pair 1") && msg.contains("not finite"),
        "{msg}"
    );
    let msg = run(&[(0.4, 1.5)]);
    assert!(msg.contains("outside the domain"), "{msg}");
    let msg = run(&[(-0.1, 0.4)]);
    assert!(msg.contains("outside the domain"), "{msg}");
    // Not strictly increasing in the first, then in the second coordinate.
    let msg = run(&[(0.5, 0.5), (0.3, 0.7)]);
    assert!(msg.contains("not strictly after pair 0"), "{msg}");
    let msg = run(&[(0.3, 0.5), (0.6, 0.5)]);
    assert!(msg.contains("not strictly after pair 0"), "{msg}");
    // Distinct values that snap onto the same grid point (spacing 0.025).
    let msg = run(&[(0.500, 0.500), (0.505, 0.6)]);
    assert!(msg.contains("too coarse"), "{msg}");
    // Boundary in one coordinate only: a warp fixes the endpoints.
    let msg = run(&[(0.0, 0.4)]);
    assert!(msg.contains("boundary"), "{msg}");
    let msg = run(&[(0.4, 0.995)]);
    assert!(msg.contains("boundary"), "{msg}");
}

#[test]
fn constrained_errors_match_silent_fallbacks_of_old_function() {
    // The inputs rejected above are the ones the infallible function silently
    // drops: its enforced list is shorter than the input.
    let t = grid(41);
    let f1 = bumps(&t, &[0.4], 0.1);
    let f2 = bumps(&t, &[0.6], 0.1);
    for pairs in [
        vec![(0.5, 0.5), (0.3, 0.7)],
        vec![(0.500, 0.500), (0.505, 0.6)],
        vec![(0.0, 0.4)],
    ] {
        let old = elastic_align_pair_constrained(&f1, &f2, &t, &pairs, 0.0);
        assert!(old.enforced_landmarks.len() < pairs.len());
        assert!(try_elastic_align_pair_constrained(&f1, &f2, &t, &pairs, 0.0).is_err());
    }
}

// ─── try_elastic_align_pair_with_landmarks ──────────────────────────────────

#[test]
fn with_landmarks_bitwise_identical_on_valid_input() {
    let t = grid(101);
    let f1 = bumps(&t, &[0.3, 0.7], 0.08);
    let f2 = bumps(&t, &[0.38, 0.75], 0.08);
    let g1: Vec<f64> = t
        .iter()
        .map(|&s| (2.0 * std::f64::consts::PI * (s + 0.05)).sin())
        .collect();
    let g2: Vec<f64> = t
        .iter()
        .map(|&s| (2.0 * std::f64::consts::PI * (s - 0.03)).sin())
        .collect();
    let cases: Vec<(&[f64], &[f64], LandmarkKind, usize, f64)> = vec![
        (&f1, &f2, LandmarkKind::Peak, 0, 0.0),
        (&f1, &f2, LandmarkKind::Peak, 1, 0.0),
        (&f1, &f2, LandmarkKind::Peak, 2, 0.2),
        (&g1, &g2, LandmarkKind::Valley, 1, 0.0),
        (&g1, &g2, LandmarkKind::ZeroCrossing, 0, 0.0),
        (&g1, &g2, LandmarkKind::ZeroCrossing, 1, 0.1),
        (&g1, &g2, LandmarkKind::Inflection, 0, 0.0),
    ];
    for (a1, a2, kind, count, lam) in cases {
        let new = try_elastic_align_pair_with_landmarks(a1, a2, &t, kind, 0.1, count, lam)
            .unwrap_or_else(|e| panic!("{kind:?} {count}: {e}"));
        let old = elastic_align_pair_with_landmarks(a1, a2, &t, kind, 0.1, count, lam);
        assert_bitwise(&new, &old);
    }
    // Two matched peaks are enforced at the true peak positions.
    let r = try_elastic_align_pair_with_landmarks(&f1, &f2, &t, LandmarkKind::Peak, 0.1, 2, 0.0)
        .unwrap();
    assert_eq!(r.enforced_landmarks, vec![(t[30], t[38]), (t[70], t[75])]);
}

#[test]
fn with_landmarks_rejects_inconsistent_input() {
    let t = grid(101);
    let f1 = bumps(&t, &[0.4], 0.08);
    let f2 = bumps(&t, &[0.6], 0.08);
    let pk = LandmarkKind::Peak;
    let r = try_elastic_align_pair_with_landmarks(&f1[..100], &f2, &t, pk, 0.1, 1, 0.0);
    expect_param(r, "f1", true);
    let r = try_elastic_align_pair_with_landmarks(&f1, &f2[..100], &t, pk, 0.1, 1, 0.0);
    expect_param(r, "f2", true);
    let r = try_elastic_align_pair_with_landmarks(
        &[0.0, 1.0],
        &[0.0, 1.0],
        &[0.0, 1.0],
        pk,
        0.1,
        0,
        0.0,
    );
    expect_param(r, "argvals", true);
    let mut f_inf = f1.clone();
    f_inf[3] = f64::NEG_INFINITY;
    let r = try_elastic_align_pair_with_landmarks(&f_inf, &f2, &t, pk, 0.1, 1, 0.0);
    expect_param(r, "f1", false);
    let r = try_elastic_align_pair_with_landmarks(&f1, &f2, &t, pk, 0.1, 1, -1.0);
    expect_param(r, "lambda", false);
    let r = try_elastic_align_pair_with_landmarks(&f1, &f2, &t, LandmarkKind::Custom, 0.1, 0, 0.0);
    expect_param(r, "kind", false);
    let r = try_elastic_align_pair_with_landmarks(&f1, &f2, &t, pk, f64::NAN, 1, 0.0);
    expect_param(r, "min_prominence", false);
    // One peak per curve, two requested.
    let msg = expect_param(
        try_elastic_align_pair_with_landmarks(&f1, &f2, &t, pk, 0.1, 2, 0.0),
        "expected_count",
        false,
    );
    assert!(msg.contains("only 1 detected in f1"), "{msg}");
    // f2 flat: nothing detected there.
    let flat = vec![0.5; 101];
    let msg = expect_param(
        try_elastic_align_pair_with_landmarks(&f1, &flat, &t, pk, 0.1, 1, 0.0),
        "expected_count",
        false,
    );
    assert!(msg.contains("only 0 detected in f2"), "{msg}");
    // The infallible function silently aligns with fewer constraints there.
    let old = elastic_align_pair_with_landmarks(&f1, &f2, &t, pk, 0.1, 2, 0.0);
    assert_eq!(old.enforced_landmarks.len(), 1);
}

// ─── try_elastic_align_pair_constrained_with_config (GH #105) ───────────────

fn cfg_variants() -> Vec<WarpOptimConfig> {
    use crate::alignment::{DpEdgeCost, WarpObjectivePenalty};
    let d = WarpOptimConfig::default;
    vec![
        d(),
        WarpOptimConfig { lambda: 0.3, ..d() },
        WarpOptimConfig {
            lambda: 0.2,
            penalty: WarpObjectivePenalty::L2Psi,
            dp_cost: DpEdgeCost::PiecewiseLinear,
            nbhd_dim: 5,
            ..d()
        },
        WarpOptimConfig {
            method: WarpOptimMethod::Rbfgs,
            ..d()
        },
        WarpOptimConfig {
            method: WarpOptimMethod::Rbfgs,
            penalty: WarpObjectivePenalty::Roughness,
            lambda: 0.05,
            ..d()
        },
    ]
}

#[test]
fn with_config_bitwise_identical_on_valid_input() {
    let t = grid(61);
    let f1 = bumps(&t, &[0.3, 0.7], 0.08);
    let f2 = bumps(&t, &[0.4, 0.75], 0.08);
    let pair_sets: Vec<Vec<(f64, f64)>> = vec![
        vec![],
        vec![(0.3, 0.4)],
        vec![(0.3, 0.4), (0.7, 0.75)],
        vec![(0.0, 0.0), (0.301, 0.398), (1.0, 1.0)],
    ];
    for cfg in &cfg_variants() {
        for pairs in &pair_sets {
            let a = try_elastic_align_pair_constrained_with_config(&f1, &f2, &t, pairs, cfg)
                .unwrap_or_else(|e| panic!("{cfg:?} {pairs:?}: {e}"));
            let b = elastic_align_pair_constrained_with_config(&f1, &f2, &t, pairs, cfg).unwrap();
            assert_bitwise(&a, &b);
            // Independent check: every interior pair is enforced, γ passes
            // through it and is monotone.
            let interior = pairs.iter().filter(|p| p.0 > 0.0 && p.0 < 1.0).count();
            assert_eq!(a.enforced_landmarks.len(), interior);
            for &(tt, st) in &a.enforced_landmarks {
                let j = t.iter().position(|&v| v == tt).unwrap();
                assert!((a.gamma[j] - st).abs() < 1e-12, "{cfg:?}: γ({tt}) != {st}");
            }
            assert!(a.gamma.windows(2).all(|w| w[1] >= w[0]));
        }
    }
}

#[test]
fn with_config_bitwise_identical_non_uniform_grid() {
    let t = warped_grid(70);
    let f1 = bumps(&t, &[0.6, 1.4], 0.2);
    let f2 = bumps(&t, &[0.8, 1.5], 0.2);
    for cfg in &cfg_variants() {
        let pairs = [(0.6, 0.8), (1.4, 1.5)];
        let a = try_elastic_align_pair_constrained_with_config(&f1, &f2, &t, &pairs, cfg).unwrap();
        let b = elastic_align_pair_constrained_with_config(&f1, &f2, &t, &pairs, cfg).unwrap();
        assert_bitwise(&a, &b);
        assert_eq!(a.enforced_landmarks.len(), 2);
    }
}

#[test]
fn with_config_rejects_what_the_old_function_drops() {
    let t = grid(81);
    let f1 = bumps(&t, &[0.3, 0.7], 0.08);
    let f2 = bumps(&t, &[0.4, 0.75], 0.08);
    let cfg = WarpOptimConfig::default();
    let cases: [(&[(f64, f64)], &str); 4] = [
        (&[(0.5, 0.6), (0.3, 0.4)], "not strictly after pair 0"),
        (&[(0.3, 0.4), (0.5, 0.4)], "not strictly after pair 0"),
        (&[(0.3, -0.5)], "outside the domain"),
        // 0.301 and 0.302 snap to the same grid column (t[24] = 0.3).
        (&[(0.301, 0.4), (0.302, 0.6)], "too coarse"),
    ];
    for (pairs, why) in cases {
        let old = elastic_align_pair_constrained_with_config(&f1, &f2, &t, pairs, &cfg).unwrap();
        assert!(
            old.enforced_landmarks.len() < pairs.len(),
            "{pairs:?}: the old function should drop a pair"
        );
        let r = try_elastic_align_pair_constrained_with_config(&f1, &f2, &t, pairs, &cfg);
        let msg = expect_param(r, "landmark_pairs", false);
        assert!(msg.contains(why), "{pairs:?}: {msg}");
    }
    // Pair snapping to the boundary in only one coordinate.
    let r = try_elastic_align_pair_constrained_with_config(&f1, &f2, &t, &[(0.001, 0.5)], &cfg);
    let msg = expect_param(r, "landmark_pairs", false);
    assert!(msg.contains("boundary"), "{msg}");
}

#[test]
fn with_config_rejects_bad_input() {
    use crate::alignment::WarpObjectivePenalty;
    let t = grid(41);
    let f = bumps(&t, &[0.5], 0.1);
    let g = bumps(&t, &[0.55], 0.1);
    let cfg = WarpOptimConfig::default();
    let call = |f1: &[f64], f2: &[f64], a: &[f64], p: &[(f64, f64)], c: &WarpOptimConfig| {
        try_elastic_align_pair_constrained_with_config(f1, f2, a, p, c)
    };
    expect_param(call(&f[..40], &g, &t, &[], &cfg), "f1", true);
    expect_param(call(&f, &g[..40], &t, &[], &cfg), "f2", true);
    expect_param(call(&[1.0], &[1.0], &[0.0], &[], &cfg), "argvals", true);
    let mut t_nan = t.clone();
    t_nan[40] = f64::NAN;
    expect_param(call(&f, &g, &t_nan, &[], &cfg), "argvals", false);
    let mut t_dec = t.clone();
    t_dec.swap(3, 4);
    expect_param(call(&f, &g, &t_dec, &[], &cfg), "argvals", false);
    let mut f_nan = f.clone();
    f_nan[7] = f64::NAN;
    let msg = expect_param(call(&f_nan, &g, &t, &[], &cfg), "f1", false);
    assert!(msg.contains("index 7"), "{msg}");
    let mut g_inf = g.clone();
    g_inf[2] = f64::INFINITY;
    expect_param(call(&f, &g_inf, &t, &[(0.5, 0.55)], &cfg), "f2", false);
    // The old function accepts the non-finite curve without complaint.
    assert!(elastic_align_pair_constrained_with_config(&f_nan, &g, &t, &[], &cfg).is_ok());
    let c = WarpOptimConfig {
        lambda: -1.0,
        ..WarpOptimConfig::default()
    };
    expect_param(call(&f, &g, &t, &[], &c), "lambda", false);
    let c = WarpOptimConfig {
        band_frac: 0.2,
        ..WarpOptimConfig::default()
    };
    expect_param(call(&f, &g, &t, &[(0.5, 0.55)], &c), "band_frac", false);
    let c = WarpOptimConfig {
        method: WarpOptimMethod::Rbfgs,
        penalty: WarpObjectivePenalty::Geodesic,
        lambda: 0.1,
        ..WarpOptimConfig::default()
    };
    expect_param(call(&f, &g, &t, &[(0.5, 0.55)], &c), "penalty", false);
    let msg = expect_param(
        call(&f, &g, &t, &[(f64::NAN, 0.5)], &cfg),
        "landmark_pairs",
        false,
    );
    assert!(msg.contains("not finite"), "{msg}");
}

// ─── try_elastic_align_pair_penalized (GH #105) ─────────────────────────────

fn assert_alignment_bitwise(a: &AlignmentResult, b: &AlignmentResult) {
    let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&a.gamma), bits(&b.gamma));
    assert_eq!(bits(&a.f_aligned), bits(&b.f_aligned));
    assert_eq!(a.distance.to_bits(), b.distance.to_bits());
}

#[test]
fn penalized_bitwise_identical_on_valid_input() {
    use crate::alignment::{
        elastic_align_pair_penalized, try_elastic_align_pair_penalized, WarpPenaltyType,
    };
    let kinds = [
        WarpPenaltyType::FirstOrder,
        WarpPenaltyType::SecondOrder,
        WarpPenaltyType::Combined {
            second_order_weight: 0.0,
        },
        WarpPenaltyType::Combined {
            second_order_weight: 0.3,
        },
        WarpPenaltyType::Combined {
            second_order_weight: 2.0,
        },
    ];
    for t in [grid(45), warped_grid(50)] {
        let f1 = bumps(&t, &[0.3 * t[t.len() - 1], 0.7 * t[t.len() - 1]], 0.1);
        let f2 = bumps(&t, &[0.4 * t[t.len() - 1], 0.75 * t[t.len() - 1]], 0.1);
        for kind in kinds {
            for lam in [0.0, 0.005, 0.1, 0.7] {
                let a = try_elastic_align_pair_penalized(&f1, &f2, &t, lam, kind).unwrap();
                let b = elastic_align_pair_penalized(&f1, &f2, &t, lam, kind);
                assert_alignment_bitwise(&a, &b);
                // Independent invariants: boundary-preserving monotone warp.
                let m = t.len();
                assert_eq!(a.gamma[0], t[0]);
                assert_eq!(a.gamma[m - 1], t[m - 1]);
                assert!(a.gamma.windows(2).all(|w| w[1] >= w[0]));
                assert!(a.distance.is_finite() && a.distance >= 0.0);
            }
        }
    }
}

#[test]
fn penalized_rejects_bad_input() {
    use crate::alignment::{try_elastic_align_pair_penalized, WarpPenaltyType};
    let t = grid(30);
    let f = bumps(&t, &[0.4], 0.1);
    let g = bumps(&t, &[0.5], 0.1);
    let so = WarpPenaltyType::SecondOrder;
    let e = |r: Result<AlignmentResult, FdarError>| r.expect_err("expected an error");
    let p = |r| {
        let err = e(r);
        (
            param_of(&err),
            matches!(err, FdarError::InvalidDimension { .. }),
        )
    };
    assert_eq!(
        p(try_elastic_align_pair_penalized(&f[..29], &g, &t, 0.1, so)),
        ("f1", true)
    );
    assert_eq!(
        p(try_elastic_align_pair_penalized(&f, &g[..29], &t, 0.1, so)),
        ("f2", true)
    );
    assert_eq!(
        p(try_elastic_align_pair_penalized(
            &[1.0],
            &[1.0],
            &[0.0],
            0.1,
            so
        )),
        ("argvals", true)
    );
    let mut t_bad = t.clone();
    t_bad[5] = t_bad[4];
    assert_eq!(
        p(try_elastic_align_pair_penalized(&f, &g, &t_bad, 0.1, so)),
        ("argvals", false)
    );
    let mut f_nan = f.clone();
    f_nan[11] = f64::NAN;
    let err = e(try_elastic_align_pair_penalized(&f_nan, &g, &t, 0.1, so));
    assert_eq!(param_of(&err), "f1");
    assert!(err.to_string().contains("index 11"), "{err}");
    let mut g_inf = g.clone();
    g_inf[0] = f64::NEG_INFINITY;
    assert_eq!(
        p(try_elastic_align_pair_penalized(&f, &g_inf, &t, 0.1, so)),
        ("f2", false)
    );
    for lam in [-0.1, f64::NAN, f64::INFINITY] {
        assert_eq!(
            p(try_elastic_align_pair_penalized(&f, &g, &t, lam, so)),
            ("lambda", false)
        );
    }
    for w in [-1.0, f64::NAN, f64::INFINITY] {
        let kind = WarpPenaltyType::Combined {
            second_order_weight: w,
        };
        assert_eq!(
            p(try_elastic_align_pair_penalized(&f, &g, &t, 0.1, kind)),
            ("second_order_weight", false)
        );
    }
}
