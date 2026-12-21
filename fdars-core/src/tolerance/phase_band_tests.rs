//! Tests for the γ-space phase tolerance band (GH #109).

use super::elastic::phase_band_from_karcher;
use super::warp_envelope::{tangent_to_warp, warp_envelope};
use super::{elastic_tolerance_band_with_config, phase_tolerance_band, BandType};
use super::{ElasticToleranceConfig, PhaseToleranceBand};
use crate::alignment::{elastic_align_pair, karcher_mean, KarcherMeanResult};
use crate::elastic_fpca::{
    shooting_vectors_from_psis, sphere_karcher_mean, warps_to_normalized_psi,
};
use crate::matrix::FdMatrix;
use rand::prelude::*;
use rand_distr::StandardNormal;
use std::sync::OnceLock;

// ─── Helpers ─────────────────────────────────────────────────────────────────

fn grid(m: usize) -> Vec<f64> {
    (0..m).map(|j| j as f64 / (m - 1) as f64).collect()
}

/// Smooth warp `G_a(t) = (e^{a t} − 1)/(e^a − 1)` (identity for a = 0).
fn exp_warp(a: f64, t: f64) -> f64 {
    if a.abs() < 1e-12 {
        t
    } else {
        (a * t).exp_m1() / a.exp_m1()
    }
}

/// Distribution of the warp parameter `a` in `G_a`.
#[derive(Clone, Copy)]
enum WarpLaw {
    /// `a ~ U(−1, 1)` — the issue #109 repro.
    Uniform,
    /// `a ~ N(0, 0.4²)` — Gaussian tangent scores, as the band's model assumes.
    Gaussian,
}

/// One Gaussian bump `exp(−((G_a(t) − 0.5)/0.1)²)` warped by `G_a`.
fn bump_data(n: usize, t: &[f64], law: WarpLaw, seed: u64) -> FdMatrix {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut data = FdMatrix::zeros(n, t.len());
    for i in 0..n {
        let a: f64 = match law {
            WarpLaw::Uniform => rng.gen_range(-1.0..1.0),
            WarpLaw::Gaussian => 0.4 * rng.sample::<f64, _>(StandardNormal),
        };
        for (j, &tj) in t.iter().enumerate() {
            let g = exp_warp(a, tj);
            data[(i, j)] = (-((g - 0.5) / 0.1).powi(2)).exp();
        }
    }
    data
}

/// Training data (n = 40, m = 101), its Karcher alignment (max_iter = 20, as
/// in `phase_tolerance_band(.., max_iter = 20, ..)`), and the warps of 200
/// fresh curves from the same model aligned to the training mean.
struct Fixture {
    t: Vec<f64>,
    data: FdMatrix,
    km: KarcherMeanResult,
    fresh: FdMatrix,
}

fn build_fixture(law: WarpLaw) -> Fixture {
    let t = grid(101);
    let data = bump_data(40, &t, law, 1);
    let km = karcher_mean(&data, &t, 20, 1e-4, 0.0);
    let fresh = fresh_warps(&km.mean, &t, law, 200, 2);
    Fixture { t, data, km, fresh }
}

fn fixture(law: WarpLaw) -> &'static Fixture {
    static UNIFORM: OnceLock<Fixture> = OnceLock::new();
    static GAUSSIAN: OnceLock<Fixture> = OnceLock::new();
    match law {
        WarpLaw::Uniform => UNIFORM.get_or_init(|| build_fixture(law)),
        WarpLaw::Gaussian => GAUSSIAN.get_or_init(|| build_fixture(law)),
    }
}

/// Per-row containment of warps in a band: (pointwise fraction per column,
/// fraction of warps inside at every column). `tol` absorbs rounding only.
fn containment(gammas: &FdMatrix, band: &PhaseToleranceBand) -> (Vec<f64>, f64) {
    let (n, m) = gammas.shape();
    let tol = 1e-9;
    let mut per_t = vec![0.0; m];
    let mut whole = 0usize;
    for i in 0..n {
        let mut all = true;
        for j in 0..m {
            let g = gammas[(i, j)];
            if g >= band.gamma_lower[j] - tol && g <= band.gamma_upper[j] + tol {
                per_t[j] += 1.0 / n as f64;
            } else {
                all = false;
            }
        }
        whole += usize::from(all);
    }
    (per_t, whole as f64 / n as f64)
}

fn assert_warp_envelope(band: &PhaseToleranceBand, t: &[f64]) {
    let m = t.len();
    for j in 0..m {
        assert!(
            band.gamma_lower[j] <= band.gamma_upper[j],
            "lower > upper at j={j}: {} > {}",
            band.gamma_lower[j],
            band.gamma_upper[j]
        );
    }
    for w in [&band.gamma_lower, &band.gamma_upper] {
        assert_eq!(w[0], t[0]);
        assert_eq!(w[m - 1], t[m - 1]);
        assert!(w.windows(2).all(|p| p[0] <= p[1]), "bound not monotone");
    }
}

/// Warps of fresh curves from the same model, aligned to the training mean
/// exactly like the training curves (DP, λ = 0).
fn fresh_warps(mean: &[f64], t: &[f64], law: WarpLaw, n_new: usize, seed: u64) -> FdMatrix {
    let fresh = bump_data(n_new, t, law, seed);
    let mut gammas = FdMatrix::zeros(n_new, t.len());
    for i in 0..n_new {
        let res = elastic_align_pair(mean, &fresh.row(i), t, 0.0);
        for (j, &g) in res.gamma.iter().enumerate() {
            gammas[(i, j)] = g;
        }
    }
    gammas
}

// ─── Envelope construction: hand-computed small case ─────────────────────────

/// Five warps on t = (0, 1/3, 2/3, 1). Interior values
///   col 1: 0.10 0.20 0.30 0.40 0.50   → ranks 0 1 2 3 4
///   col 2: 0.62 0.60 0.70 0.80 0.90   → ranks 1 0 2 3 4
/// Extreme-rank depths min_t min(r, 4 − r) = (0, 0, 2, 1, 0).
fn five_warps() -> FdMatrix {
    let rows = [
        [0.0, 0.10, 0.62, 1.0],
        [0.0, 0.20, 0.60, 1.0],
        [0.0, 0.30, 0.70, 1.0],
        [0.0, 0.40, 0.80, 1.0],
        [0.0, 0.50, 0.90, 1.0],
    ];
    let mut d = FdMatrix::zeros(5, 4);
    for (i, r) in rows.iter().enumerate() {
        for (j, &v) in r.iter().enumerate() {
            d[(i, j)] = v;
        }
    }
    d
}

#[test]
fn envelope_pointwise_hand_computed() {
    // coverage 0.6: ⌊5·0.4⌋ = 2 may lie outside per t → k = 1 per tail.
    let (lo, up) = warp_envelope(&five_warps(), 0.6, BandType::Pointwise);
    assert_eq!(lo, vec![0.0, 0.20, 0.62, 1.0]);
    assert_eq!(up, vec![0.0, 0.40, 0.80, 1.0]);
}

#[test]
fn envelope_simultaneous_hand_computed() {
    // coverage 0.6: allowed 2 outside; sorted depths (0,0,0,1,2) → k = d_(2) = 0,
    // i.e. the full min/max envelope (k = 1 would exclude three warps).
    let (lo, up) = warp_envelope(&five_warps(), 0.6, BandType::Simultaneous);
    assert_eq!(lo, vec![0.0, 0.10, 0.60, 1.0]);
    assert_eq!(up, vec![0.0, 0.50, 0.90, 1.0]);
    // coverage 0.4: allowed 3 → k = d_(3) = 1; warps 2 and 3 (depth ≥ 1) lie inside.
    let (lo, up) = warp_envelope(&five_warps(), 0.4, BandType::Simultaneous);
    assert_eq!(lo, vec![0.0, 0.20, 0.62, 1.0]);
    assert_eq!(up, vec![0.0, 0.40, 0.80, 1.0]);
}

// ─── Tangent → warp map reproduces the training warps ────────────────────────

#[test]
fn tangent_to_warp_round_trips_training_warps() {
    let Fixture { t, km, .. } = fixture(WarpLaw::Uniform);
    let t = t.as_slice();
    let psis = warps_to_normalized_psi(&km.gammas, t);
    let mu = sphere_karcher_mean(&psis, t, 20);
    let v = shooting_vectors_from_psis(&psis, &mu, t);
    let mut max_err = 0.0_f64;
    for i in 0..40 {
        let g = tangent_to_warp(&mu, &v.row(i), t, t);
        for j in 0..t.len() {
            max_err = max_err.max((g[j] - km.gammas[(i, j)]).abs());
        }
    }
    // Only the central-difference ψ and trapezoidal ∫ψ² separate the two.
    assert!(max_err < 0.01, "round-trip error {max_err}");
}

// ─── Issue #109 reproduction and calibration ─────────────────────────────────

/// Interior grid points t ∈ [0.05, 0.95] for per-t and out-of-sample checks.
///
/// Near the domain ends the bump is ≤ e⁻²⁰ of its peak, so the warp is not
/// identified by the data there: the DP warps are grid artefacts (slopes
/// restricted to the DP neighbourhood ratios, e.g. γ(0.01) ∈ {0, 0.005, 0.02,
/// …}), and fresh curves aligned pairwise to the mean are not post-centred
/// like the Karcher warps. The ψ = √γ' finite-difference representation of the
/// tangent model also smooths the first grid steps (round trip ≈ 0.01, see
/// `tangent_to_warp_round_trips_training_warps`). Whole-warp coverage of the
/// *training* warps is checked on all t.
const INTERIOR: std::ops::Range<usize> = 5..96;

struct Coverage {
    /// Mean over interior t of the fraction of warps inside at t.
    mean_pw: f64,
    /// Minimum over interior t of the fraction of warps inside at t.
    min_pw: f64,
    /// Fraction of warps inside at every t (all grid points).
    whole: f64,
    /// Fraction of warps inside at every interior t.
    whole_interior: f64,
}

fn coverage(gammas: &FdMatrix, band: &PhaseToleranceBand) -> Coverage {
    let (per_t, whole) = containment(gammas, band);
    let inner = &per_t[INTERIOR];
    let (n, _) = gammas.shape();
    let inside_interior = (0..n)
        .filter(|&i| {
            INTERIOR.clone().all(|j| {
                let g = gammas[(i, j)];
                g >= band.gamma_lower[j] - 1e-9 && g <= band.gamma_upper[j] + 1e-9
            })
        })
        .count();
    Coverage {
        mean_pw: inner.iter().sum::<f64>() / inner.len() as f64,
        min_pw: inner.iter().copied().fold(1.0, f64::min),
        whole,
        whole_interior: inside_interior as f64 / n as f64,
    }
}

fn band_for(fx: &Fixture, bt: BandType) -> PhaseToleranceBand {
    phase_band_from_karcher(&fx.km, &fx.t, 3, 200, 0.95, bt, 42).unwrap()
}

/// Port of the #109 repro: n = 40 bump curves warped by `G_a`, `a ~ U(−1, 1)`,
/// m = 101, ncomp = 3, nb = 200, coverage 0.95, warps from
/// `karcher_mean(max_iter = 20)`.
///
/// Before the fix (same data, old construction): lower > upper at 49/101
/// points; even after swapping, 0 % of the training warps lie entirely inside
/// either band and 48 % (pointwise) / 62 % (simultaneous) of the (warp, t)
/// pairs are covered; fresh warps 43 % / 58 %.
///
/// Bounds (MC): for a proportion near 0.95 the binomial SD is
/// √(0.95·0.05/40) = 0.034 for the 40 training warps and 0.015 for the 200
/// fresh ones. Uniform `a` has lighter tails than the Gaussian score model,
/// so the band over-covers here (≈ 0.99–1.0); the assertions are lower bounds
/// ~3 SD below nominal: per-t ≥ 0.85, mean per-t ≥ 0.90, and for the
/// simultaneous band whole-warp coverage ≥ 0.85 for the training warps (all t)
/// and ≥ 0.90 for the fresh warps (interior t, see [`INTERIOR`]).
#[test]
fn issue_109_repro_ordered_and_covering() {
    let fx = fixture(WarpLaw::Uniform);
    for bt in [BandType::Pointwise, BandType::Simultaneous] {
        let band = band_for(fx, bt);
        assert_warp_envelope(&band, &fx.t);
        let train = coverage(&fx.km.gammas, &band);
        let fresh = coverage(&fx.fresh, &band);
        for (label, c) in [("train", &train), ("fresh", &fresh)] {
            eprintln!(
                "#109 {bt:?} {label}: per-t mean {:.3} min {:.3}; whole {:.3} (interior {:.3})",
                c.mean_pw, c.min_pw, c.whole, c.whole_interior
            );
            assert!(
                c.mean_pw >= 0.90,
                "{bt:?} {label}: mean per-t coverage {}",
                c.mean_pw
            );
            assert!(
                c.min_pw >= 0.85,
                "{bt:?} {label}: min per-t coverage {}",
                c.min_pw
            );
        }
        if bt == BandType::Simultaneous {
            assert!(
                train.whole >= 0.85,
                "train whole-warp coverage {}",
                train.whole
            );
            assert!(
                fresh.whole_interior >= 0.90,
                "fresh whole-warp {}",
                fresh.whole_interior
            );
        }
    }
}

/// Same design with `a ~ N(0, 0.4²)`, i.e. (approximately) Gaussian tangent
/// scores as the band's model assumes: coverage must be near nominal, not
/// merely conservative.
///
/// 200 fresh warps: SD 0.015 at 0.95; the band is also estimated from only 40
/// warps. Pointwise: mean per-t coverage of fresh warps in [0.90, 0.99], min
/// per-t ≥ 0.85. Simultaneous: whole-warp coverage of the training warps (all
/// t) ≥ 0.85 and of the fresh warps (interior t) ≥ 0.88.
#[test]
fn gaussian_scores_near_nominal_coverage() {
    let fx = fixture(WarpLaw::Gaussian);
    let pw_band = band_for(fx, BandType::Pointwise);
    let sim_band = band_for(fx, BandType::Simultaneous);
    let pw = coverage(&fx.fresh, &pw_band);
    let sim_train = coverage(&fx.km.gammas, &sim_band);
    let sim_fresh = coverage(&fx.fresh, &sim_band);
    eprintln!(
        "gaussian: pointwise fresh per-t mean {:.3} min {:.3}; simultaneous whole train {:.3}, \
         fresh interior {:.3}",
        pw.mean_pw, pw.min_pw, sim_train.whole, sim_fresh.whole_interior
    );
    assert!(
        (0.90..=0.99).contains(&pw.mean_pw),
        "pointwise per-t mean {}",
        pw.mean_pw
    );
    assert!(pw.min_pw >= 0.85, "pointwise per-t min {}", pw.min_pw);
    assert!(
        sim_train.whole >= 0.85,
        "simultaneous train whole {}",
        sim_train.whole
    );
    assert!(
        sim_fresh.whole_interior >= 0.88,
        "simultaneous fresh {}",
        sim_fresh.whole_interior
    );
}

/// The simultaneous envelope contains the pointwise one (k_sim ≤ k_pw).
#[test]
fn simultaneous_contains_pointwise() {
    let fx = fixture(WarpLaw::Uniform);
    let pw = band_for(fx, BandType::Pointwise);
    let sim = band_for(fx, BandType::Simultaneous);
    for j in 0..fx.t.len() {
        assert!(sim.gamma_lower[j] <= pw.gamma_lower[j]);
        assert!(sim.gamma_upper[j] >= pw.gamma_upper[j]);
    }
}

/// Higher coverage gives a nested, wider warp band (order statistics nest).
#[test]
fn higher_coverage_nests_warp_band() {
    let fx = fixture(WarpLaw::Uniform);
    for bt in [BandType::Pointwise, BandType::Simultaneous] {
        let b90 = phase_band_from_karcher(&fx.km, &fx.t, 3, 200, 0.90, bt, 42).unwrap();
        let b99 = phase_band_from_karcher(&fx.km, &fx.t, 3, 200, 0.99, bt, 42).unwrap();
        for j in 0..fx.t.len() {
            assert!(b99.gamma_lower[j] <= b90.gamma_lower[j]);
            assert!(b99.gamma_upper[j] >= b90.gamma_upper[j]);
        }
    }
}

// ─── Public entry points: phase_tolerance_band and the joint band ────────────

/// `phase_tolerance_band`, the phase part of
/// `elastic_tolerance_band_with_config` and `phase_band_from_karcher` on the
/// same alignment are the same band; the joint band's phase part is a valid,
/// covering warp envelope (regression for the joint path of #109).
#[test]
fn joint_band_phase_matches_standalone_and_is_valid() {
    let fx = fixture(WarpLaw::Uniform);
    for bt in [BandType::Pointwise, BandType::Simultaneous] {
        let cfg = ElasticToleranceConfig {
            band_type: bt,
            max_iter: 20,
            tol: 1e-4,
            ..ElasticToleranceConfig::default()
        };
        let joint = elastic_tolerance_band_with_config(&fx.data, &fx.t, &cfg).unwrap();
        let direct = phase_band_from_karcher(&fx.km, &fx.t, 3, 200, 0.95, bt, cfg.seed).unwrap();
        assert_eq!(joint.phase, direct);
        assert_warp_envelope(&joint.phase, &fx.t);
        let c = coverage(&fx.km.gammas, &joint.phase);
        assert!(
            c.min_pw >= 0.85,
            "joint {bt:?}: min per-t coverage {}",
            c.min_pw
        );
        if bt == BandType::Simultaneous {
            assert!(
                c.whole >= 0.85,
                "joint simultaneous whole-warp coverage {}",
                c.whole
            );
            let alone =
                phase_tolerance_band(&fx.data, &fx.t, 3, 200, 0.95, bt, 20, cfg.seed).unwrap();
            assert_eq!(alone, direct);
        }
    }
}
