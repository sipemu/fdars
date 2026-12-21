//! Tests for GH #114: `aligned_mean` (Karcher level drift), `phase_fraction`,
//! and the no-panic contract of the infallible `elastic_align_pair*` functions.

use super::*;
use crate::error::FdarError;
use crate::matrix::FdMatrix;

fn grid(m: usize) -> Vec<f64> {
    (0..m).map(|j| j as f64 / (m - 1).max(1) as f64).collect()
}

fn curve(m: usize, phase: f64) -> Vec<f64> {
    grid(m).iter().map(|&s| (6.0 * s + phase).sin()).collect()
}

/// Park–Miller LCG standard normals (Box–Muller), deterministic.
struct Lcg(f64);
impl Lcg {
    fn unif(&mut self) -> f64 {
        self.0 = (16807.0 * self.0) % 2_147_483_647.0;
        self.0 / 2_147_483_647.0
    }
    fn normal(&mut self) -> f64 {
        let (u1, u2) = (self.unif(), self.unif());
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }
}

/// The issue's example: Gaussian bumps at level 12 with random centres, optional noise.
fn bumps(n: usize, m: usize, noise_sd: f64) -> (FdMatrix, Vec<f64>) {
    let t = grid(m);
    let mut rng = Lcg(4.0);
    let mut x = FdMatrix::zeros(n, m);
    for i in 0..n {
        let c = 0.35 + 0.3 * rng.unif();
        for (j, &s) in t.iter().enumerate() {
            x[(i, j)] = 12.0 + 10.0 * (-((s - c) / 0.08).powi(2)).exp();
        }
    }
    if noise_sd > 0.0 {
        for v in x.as_mut_slice() {
            *v += noise_sd * rng.normal();
        }
    }
    (x, t)
}

// ─── Item 2: aligned_mean ───────────────────────────────────────────────────

#[test]
fn karcher_aligned_mean_is_pointwise_mean_and_tracks_level() {
    let (smooth, t) = bumps(15, 100, 0.0);
    let (noisy, _) = bumps(15, 100, 0.8);
    let last = t.len() - 1;

    let rs = karcher_mean(&smooth, &t, 10, 1e-3, 0.0);
    let am = rs.aligned_mean();
    assert_eq!(am, crate::fdata::mean_1d(&rs.aligned_data));
    // Smooth data: the SRSF mean and the pointwise mean agree closely.
    let gap_smooth = rs
        .mean
        .iter()
        .zip(&am)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max);
    assert!(gap_smooth < 0.5, "smooth gap {gap_smooth}");

    let rn = karcher_mean(&noisy, &t, 10, 1e-3, 0.0);
    let amn = rn.aligned_mean();
    // Warps fix the endpoints, so the aligned mean ends at the data mean ...
    let data_end = crate::fdata::mean_1d(&noisy)[last];
    assert!((amn[last] - data_end).abs() < 1e-9);
    // ... while the SRSF-based `mean` drifts well below it (documented Jensen bias).
    assert!(
        data_end - rn.mean[last] > 1.0,
        "expected level drift, mean end {} vs aligned {}",
        rn.mean[last],
        amn[last]
    );
    // `mean` itself is unchanged by the new method (same start value convention).
    assert_eq!(rn.mean[0], crate::fdata::mean_1d(&noisy)[0]);
}

#[test]
fn shape_aligned_mean_is_pointwise_mean() {
    let (x, t) = bumps(8, 60, 0.0);
    let r = shape_mean(&x, &t, ShapeQuotient::Reparameterization, 0.0, 5, 1e-3).unwrap();
    assert_eq!(r.aligned_mean(), crate::fdata::mean_1d(&r.aligned_data));
}

// ─── Item 3: phase_fraction ─────────────────────────────────────────────────

#[test]
#[allow(deprecated)]
fn phase_fraction_equals_deprecated_field() {
    let (x, t) = bumps(10, 60, 0.0);
    let km = karcher_mean(&x, &t, 5, 1e-3, 0.0);
    let q = alignment_quality(&x, &km, &t);
    assert_eq!(
        q.phase_fraction().to_bits(),
        q.phase_amplitude_ratio.to_bits()
    );
    assert!((q.phase_fraction() - q.phase_variance / q.total_variance).abs() < 1e-15);
    assert!((0.0..=1.0).contains(&q.phase_fraction()));
}

// ─── Item 5: no panics on mismatched lengths ───────────────────────────────

fn assert_nan_flagged(gamma: &[f64], f_aligned: &[f64], distance: f64, t: &[f64], what: &str) {
    assert_eq!(gamma, t, "{what}: identity gamma");
    assert_eq!(f_aligned.len(), t.len(), "{what}: f_aligned length");
    assert!(
        f_aligned.iter().all(|v| v.is_nan()),
        "{what}: NaN f_aligned"
    );
    assert!(distance.is_nan(), "{what}: NaN distance");
}

/// (len f1, len f2, len argvals) cases that panicked before GH #114, incl. the issue's.
const MISMATCHES: [(usize, usize, usize); 7] = [
    (101, 80, 101),
    (80, 101, 101),
    (101, 101, 80),
    (80, 80, 101),
    (120, 101, 101),
    (101, 101, 120),
    (101, 120, 101),
];

#[test]
fn infallible_pair_functions_do_not_panic_on_length_mismatch() {
    for (a, b, c) in MISMATCHES {
        let t = grid(c);
        let (f1, f2) = (curve(a, 0.0), curve(b, 0.3));
        let what = format!("({a}, {b}, {c})");

        let r = elastic_align_pair(&f1, &f2, &t, 0.0);
        assert_nan_flagged(&r.gamma, &r.f_aligned, r.distance, &t, &what);
        let r = elastic_align_pair_banded(&f1, &f2, &t, 0.0, 0.2);
        assert_nan_flagged(&r.gamma, &r.f_aligned, r.distance, &t, &what);
        for kind in [WarpPenaltyType::FirstOrder, WarpPenaltyType::SecondOrder] {
            let r = elastic_align_pair_penalized(&f1, &f2, &t, 0.0, kind);
            assert_nan_flagged(&r.gamma, &r.f_aligned, r.distance, &t, &what);
        }
        for lm in [&[][..], &[(0.5, 0.5)][..]] {
            let r = elastic_align_pair_constrained(&f1, &f2, &t, lm, 0.0);
            assert_nan_flagged(&r.gamma, &r.f_aligned, r.distance, &t, &what);
            assert!(r.enforced_landmarks.is_empty());
        }
        let r = elastic_align_pair_with_landmarks(
            &f1,
            &f2,
            &t,
            crate::landmark::LandmarkKind::Peak,
            0.1,
            0,
            0.0,
        );
        assert_nan_flagged(&r.gamma, &r.f_aligned, r.distance, &t, &what);
        assert!(elastic_distance(&f1, &f2, &t, 0.0).is_nan());
        assert!(elastic_distance_banded(&f1, &f2, &t, 0.0, 0.2).is_nan());

        assert!(matches!(
            try_elastic_align_pair(&f1, &f2, &t, 0.0),
            Err(FdarError::InvalidDimension { .. })
        ));
    }
}

#[test]
fn constrained_with_landmarks_on_tiny_grid_does_not_panic() {
    for m in [0usize, 1] {
        let t = grid(m);
        let f: Vec<f64> = vec![1.0; m];
        let r = elastic_align_pair_constrained(&f, &f, &t, &[(0.5, 0.5)], 0.0);
        assert_nan_flagged(&r.gamma, &r.f_aligned, r.distance, &t, "tiny grid");
        // Without landmarks the (non-panicking) behaviour is unchanged.
        let r0 = elastic_align_pair_constrained(&f, &f, &t, &[], 0.0);
        assert_eq!(r0.gamma.len(), m);
        assert!(!r0.distance.is_nan());
    }
}

#[test]
fn try_elastic_align_pair_matches_on_valid_input_and_validates() {
    let t = grid(40);
    let (f1, f2) = (curve(40, 0.0), curve(40, 0.4));
    for lambda in [0.0, 0.05] {
        let a = elastic_align_pair(&f1, &f2, &t, lambda);
        let b = try_elastic_align_pair(&f1, &f2, &t, lambda).unwrap();
        assert_eq!(a, b);
        assert!(a.distance.is_finite());
    }
    assert!(try_elastic_align_pair(&f1, &f2, &t, -1.0).is_err());
    let mut bad = f1.clone();
    bad[3] = f64::NAN;
    assert!(try_elastic_align_pair(&bad, &f2, &t, 0.0).is_err());
    let one = [0.0];
    assert!(matches!(
        try_elastic_align_pair(&one, &one, &one, 0.0),
        Err(FdarError::InvalidDimension { .. })
    ));
}
