// Tests for GH #89: residual-standardised sup-norm (simultaneous) amplitude bands and
// the documented limits of the fragmented / sparse regimes.
// Sealed-config idiom (`default()` + field assignment) mirrors external usage.
#![allow(clippy::field_reassign_with_default)]

use super::*;
use rand::prelude::*;
use rand_distr::Normal;

fn grid(m: usize) -> Vec<f64> {
    (0..m).map(|j| j as f64 / (m - 1) as f64).collect()
}

fn base(z1: f64, z2: f64, s: f64) -> f64 {
    z1 * (-((s - 0.3) / 0.09).powi(2) / 2.0).exp() + z2 * (-((s - 0.7) / 0.09).powi(2) / 2.0).exp()
}

fn template(t: &[f64]) -> Vec<f64> {
    t.iter().map(|&s| base(1.0, 1.0, s)).collect()
}

/// Warped two-bump curves (as in `partial_tests.rs`) plus an independent smooth
/// perturbation `0.05 Σ_{k=1..8} ε_k sin(kπ g)`, so that the aligned curves have
/// weakly correlated residuals across t: pointwise intervals then undercover jointly.
fn simulate_noisy(n: usize, t: &[f64], rng: &mut StdRng) -> FdMatrix {
    let m = t.len();
    let nrm = Normal::new(0.0, 1.0).unwrap();
    let mut data = FdMatrix::zeros(n, m);
    for i in 0..n {
        let z1 = 1.0 + 0.3 * nrm.sample(rng);
        let z2 = z1 + 0.1 * nrm.sample(rng);
        let a: f64 = rng.gen_range(-1.0..1.0);
        let eps: Vec<f64> = (0..8).map(|_| nrm.sample(rng)).collect();
        for j in 0..m {
            let g = if a.abs() < 1e-8 {
                t[j]
            } else {
                ((a * t[j]).exp() - 1.0) / (a.exp() - 1.0)
            };
            let pert: f64 = eps
                .iter()
                .enumerate()
                .map(|(k, e)| e * ((k + 1) as f64 * std::f64::consts::PI * g).sin())
                .sum();
            data[(i, j)] = base(z1, z2, g) + 0.05 * pert;
        }
    }
    data
}

fn rows(data: &FdMatrix, idx: impl Iterator<Item = usize>) -> FdMatrix {
    let v: Vec<usize> = idx.collect();
    select_rows(data, &v)
}

fn whole_covered(p: &PartialConformalPrediction, truth: &[f64]) -> bool {
    truth
        .iter()
        .enumerate()
        .all(|(j, &v)| p.amplitude_lower[j] - 1e-9 <= v && v <= p.amplitude_upper[j] + 1e-9)
}

/// Modulation implied by a simultaneous prediction: `(upper − centre) / R`.
fn implied_sigma(p: &PartialConformalPrediction) -> Vec<f64> {
    let r = p.amplitude_radius.unwrap();
    p.amplitude_upper
        .iter()
        .zip(&p.amplitude_center)
        .map(|(u, c)| (u - c) / r)
        .collect()
}

/// Independent re-computation of the residual scale: Gaussian NW with self excluded,
/// median of the pairwise predictor distances as bandwidth, RMS of the residuals,
/// floored at 5 % of its maximum. `pred[i]` are predictor vectors, `w` the quadrature
/// weights of the predictor distance (all ones = Euclidean).
fn reference_scale(pred: &[Vec<f64>], w: &[f64], aligned: &FdMatrix) -> Vec<f64> {
    let (n, m) = aligned.shape();
    let dist = |a: &[f64], b: &[f64]| -> f64 {
        a.iter()
            .zip(b)
            .zip(w)
            .map(|((x, y), wi)| wi * (x - y) * (x - y))
            .sum::<f64>()
            .sqrt()
    };
    let mut pd: Vec<f64> = Vec::new();
    for i in 0..n {
        for l in (i + 1)..n {
            pd.push(dist(&pred[i], &pred[l]));
        }
    }
    pd.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let h = if pd.len() % 2 == 1 {
        pd[pd.len() / 2]
    } else {
        0.5 * (pd[pd.len() / 2 - 1] + pd[pd.len() / 2])
    };
    let mut rms = vec![0.0; m];
    for i in 0..n {
        let k: Vec<f64> = (0..n)
            .map(|l| {
                if l == i {
                    0.0
                } else {
                    (-dist(&pred[i], &pred[l]).powi(2) / (2.0 * h * h)).exp()
                }
            })
            .collect();
        let s: f64 = k.iter().sum();
        for (j, acc) in rms.iter_mut().enumerate() {
            let fit: f64 = (0..n).map(|l| k[l] * aligned[(l, j)]).sum::<f64>() / s;
            *acc += (aligned[(i, j)] - fit).powi(2) / n as f64;
        }
    }
    let rms: Vec<f64> = rms.iter().map(|v| v.sqrt()).collect();
    let mx = rms.iter().copied().fold(0.0, f64::max);
    rms.iter().map(|&v| v.max(0.05 * mx)).collect()
}

fn assert_close(a: &[f64], b: &[f64], rel: f64, what: &str) {
    for (j, (x, y)) in a.iter().zip(b).enumerate() {
        assert!(
            (x - y).abs() <= rel * (1.0 + y.abs()),
            "{what}[{j}]: {x} vs {y}"
        );
    }
}

// ─── σ equals an independent re-computation ─────────────────────────────────

#[test]
fn tuning_residual_scale_matches_independent_recomputation() {
    let t = grid(25);
    let m = t.len();
    let tmpl = template(&t);
    let mut rng = StdRng::seed_from_u64(891);
    let cal = simulate_noisy(30, &t, &mut rng);
    let new = simulate_noisy(1, &t, &mut rng).row(0);
    let mut cfg = PartialConformalConfig::default();
    cfg.alpha = 0.2;
    cfg.n_phase_radii = 1;
    cfg.tuning_fraction = Some(0.4);
    cfg.bandwidth = Some(0.3);
    cfg.band = PartialAmplitudeBand::Simultaneous;
    cfg.band_scale = PartialBandScale::TuningResidualSd;
    let model = partial_conformal_fit_with_template(&cal, &t, &tmpl, &cfg).unwrap();
    assert_eq!(model.tuning_data.nrows(), 12);
    // Sparse pattern exactly on grid points: predictor = values at those columns.
    let cols = [2usize, 7, 11, 16];
    let obs = PartialObservation::Sparse(cols.iter().map(|&c| t[c]).collect());
    let vals: Vec<f64> = cols.iter().map(|&c| new[c]).collect();
    let p = partial_conformal_predict_observed(&model, &obs, &vals, &cfg).unwrap();
    let pred: Vec<Vec<f64>> = (0..model.tuning_data.nrows())
        .map(|i| cols.iter().map(|&c| model.tuning_data[(i, c)]).collect())
        .collect();
    let want = reference_scale(&pred, &[1.0; 4], &model.tuning_aligned);
    assert_close(&implied_sigma(&p), &want, 1e-9, "tuning sigma");
    // Non-trivial modulation (otherwise the test would not distinguish it from Constant).
    let (lo, hi) = want
        .iter()
        .fold((f64::INFINITY, 0.0f64), |(a, b), &v| (a.min(v), b.max(v)));
    assert!(hi / lo > 1.5, "flat scale {lo}..{hi}");
    assert_eq!(want.len(), m);
}

#[test]
fn training_residual_scale_matches_independent_recomputation() {
    let t = grid(25);
    let mut rng = StdRng::seed_from_u64(892);
    let data = simulate_noisy(24, &t, &mut rng);
    let new = simulate_noisy(1, &t, &mut rng).row(0);
    let mut cfg = PartialConformalConfig::default();
    cfg.alpha = 0.2;
    cfg.n_phase_radii = 1;
    cfg.band = PartialAmplitudeBand::Simultaneous;
    cfg.band_scale = PartialBandScale::TrainingResidualSd;
    let model = partial_conformal_fit(&data, &t, &cfg).unwrap();
    assert_eq!(model.training_data.nrows(), model.training_indices.len());
    for (r, &i) in model.training_indices.iter().enumerate() {
        assert_eq!(model.training_data.row(r), data.row(i));
    }
    // Prefix pattern: L² predictor distance with Simpson weights on the prefix.
    let n_obs = 10;
    let w = simpsons_weights(&t[..n_obs]);
    let p = partial_conformal_predict(&model, &new[..n_obs], &cfg).unwrap();
    let pred: Vec<Vec<f64>> = (0..model.training_data.nrows())
        .map(|i| model.training_data.row(i)[..n_obs].to_vec())
        .collect();
    let want = reference_scale(&pred, &w, &model.training_aligned);
    assert_close(&implied_sigma(&p), &want, 1e-9, "training sigma");
}

// ─── Deterministic finite-sample guarantee: (n2 + 1)-rotation ───────────────

/// Each of the n exchangeable curves plays the new curve, the others are the
/// calibration set; the scale curves `s` (training fold / tuning split) are fixed and
/// disjoint. The band contains the full-conformal set of a symmetric score, so at least
/// `k = ⌈(1 − α) n⌉` rotations cover their whole target curve — deterministically.
#[test]
fn rotation_invariant_residual_standardised_bands() {
    let t = grid(25);
    let tmpl = template(&t);
    let mut rng = StdRng::seed_from_u64(893);
    let n = 16;
    let data = simulate_noisy(n, &t, &mut rng);
    let s_raw = simulate_noisy(9, &t, &mut rng);
    let mut s_al = FdMatrix::zeros(9, t.len());
    for i in 0..9 {
        let a = elastic_align_pair(&tmpl, &s_raw.row(i), &t, 0.0).f_aligned;
        for (j, v) in a.iter().enumerate() {
            s_al[(i, j)] = *v;
        }
    }
    let alpha = 0.2;
    let k = ((n as f64) * (1.0 - alpha) - 1e-12).ceil() as usize;
    let patterns = [
        PartialObservation::Prefix(9),
        PartialObservation::Fragments(vec![(2, 7), (14, 19)]),
        PartialObservation::Sparse(vec![0.05, 0.33, 0.61, 0.9]),
    ];
    for scale in [
        PartialBandScale::TrainingResidualSd,
        PartialBandScale::TuningResidualSd,
    ] {
        for obs in &patterns {
            let mut cfg = PartialConformalConfig::default();
            cfg.alpha = alpha;
            cfg.n_phase_radii = 1;
            cfg.band = PartialAmplitudeBand::Simultaneous;
            cfg.band_scale = scale.clone();
            let mut covered = 0;
            for r in 0..n {
                let cal = rows(&data, (0..n).filter(|&i| i != r));
                let mut model = partial_conformal_fit_with_template(&cal, &t, &tmpl, &cfg).unwrap();
                model.training_data = s_raw.clone();
                model.training_aligned = s_al.clone();
                model.tuning_data = s_raw.clone();
                model.tuning_aligned = s_al.clone();
                let truth = elastic_align_pair(&tmpl, &data.row(r), &t, 0.0).f_aligned;
                let vals = extract_observed(obs, &t, &data.row(r));
                let p = partial_conformal_predict_observed(&model, obs, &vals, &cfg).unwrap();
                covered += usize::from(whole_covered(&p, &truth));
            }
            assert!(covered >= k, "{scale:?} {obs:?}: {covered} < k = {k}");
        }
    }
}

// ─── Monte-Carlo joint coverage: simultaneous vs pointwise on the same data ─

#[test]
fn monte_carlo_joint_coverage_simultaneous_vs_pointwise() {
    let t = grid(25);
    let m = t.len();
    let reps = 200;
    let alpha = 0.1;
    let mut rng = StdRng::seed_from_u64(8989);
    // Joint coverage counts: pointwise, simultaneous (const / training-residual /
    // tuning-residual); plus mean pointwise (marginal) coverage.
    let (mut pw_joint, mut sim_c, mut sim_tr, mut sim_tu) = (0usize, 0usize, 0usize, 0usize);
    let mut pw_marg = 0.0;
    let (mut hw_c, mut hw_tr) = (0.0, 0.0);
    for rep in 0..reps {
        let data = simulate_noisy(41, &t, &mut rng);
        let ref_data = rows(&data, 0..40);
        let new = data.row(40);
        let m_obs = rng.gen_range(6..m);
        let mut cfg = PartialConformalConfig::default();
        cfg.alpha = alpha;
        cfg.n_phase_radii = 1;
        cfg.karcher_max_iter = 5;
        cfg.seed = rep as u64;
        let model = partial_conformal_fit(&ref_data, &t, &cfg).unwrap();
        assert_eq!(model.calibration_data.nrows(), 20);
        let truth = elastic_align_pair(&model.template, &new, &t, 0.0).f_aligned;
        let obs = &new[..m_obs];

        let p = partial_conformal_predict(&model, obs, &cfg).unwrap();
        pw_joint += usize::from(whole_covered(&p, &truth));
        pw_marg += (0..m)
            .filter(|&j| p.amplitude_lower[j] <= truth[j] && truth[j] <= p.amplitude_upper[j])
            .count() as f64
            / m as f64;

        cfg.band = PartialAmplitudeBand::Simultaneous;
        let p = partial_conformal_predict(&model, obs, &cfg).unwrap();
        sim_c += usize::from(whole_covered(&p, &truth));
        hw_c += p.amplitude_radius.unwrap();
        cfg.band_scale = PartialBandScale::TrainingResidualSd;
        let p = partial_conformal_predict(&model, obs, &cfg).unwrap();
        sim_tr += usize::from(whole_covered(&p, &truth));
        hw_tr += implied_sigma(&p)
            .iter()
            .map(|s| s * p.amplitude_radius.unwrap())
            .fold(0.0, f64::max);

        // Separate split: move half of the calibration curves into a tuning set.
        let mut tuned = model.clone();
        split_tuning(&mut tuned, 0.5, cfg.seed).unwrap();
        cfg.band_scale = PartialBandScale::TuningResidualSd;
        let p = partial_conformal_predict(&tuned, obs, &cfg).unwrap();
        sim_tu += usize::from(whole_covered(&p, &truth));
    }
    let target = 1.0 - alpha;
    let sd = (target * alpha / reps as f64).sqrt();
    let lower = target - 4.0 * sd;
    let f = |c: usize| c as f64 / reps as f64;
    eprintln!(
        "joint coverage: pointwise {}, sim const {}, sim training-resid {}, sim tuning-resid {}; \
         pointwise marginal {}; mean max half-width const {} vs training-resid {}",
        f(pw_joint),
        f(sim_c),
        f(sim_tr),
        f(sim_tu),
        pw_marg / reps as f64,
        hw_c / reps as f64,
        hw_tr / reps as f64
    );
    for (name, c) in [("const", sim_c), ("training", sim_tr), ("tuning", sim_tu)] {
        assert!(
            f(c) >= lower,
            "simultaneous {name}: joint {} < {lower}",
            f(c)
        );
        assert!(
            c > pw_joint,
            "simultaneous {name} not above pointwise joint"
        );
    }
    // Pointwise bands keep their marginal guarantee but strictly undercover jointly.
    assert!(
        pw_marg / reps as f64 >= lower,
        "pointwise marginal {pw_marg}"
    );
    assert!(
        f(pw_joint) < lower,
        "pointwise joint {} >= {lower}",
        f(pw_joint)
    );
}

// ─── Invariance / sanity ────────────────────────────────────────────────────

#[test]
fn residual_band_is_scale_equivariant() {
    let t = grid(25);
    let tmpl = template(&t);
    let mut rng = StdRng::seed_from_u64(894);
    let cal = simulate_noisy(28, &t, &mut rng);
    let new = simulate_noisy(1, &t, &mut rng).row(0);
    let c = 2.0;
    let scale = |x: &FdMatrix| {
        let mut y = x.clone();
        y.as_mut_slice().iter_mut().for_each(|v| *v *= c);
        y
    };
    let tmpl2: Vec<f64> = tmpl.iter().map(|v| c * v).collect();
    let new2: Vec<f64> = new.iter().map(|v| c * v).collect();
    let mut cfg = PartialConformalConfig::default();
    cfg.alpha = 0.2;
    cfg.n_phase_radii = 1;
    cfg.tuning_fraction = Some(0.4);
    cfg.band = PartialAmplitudeBand::Simultaneous;
    cfg.band_scale = PartialBandScale::TuningResidualSd;
    let m1 = partial_conformal_fit_with_template(&cal, &t, &tmpl, &cfg).unwrap();
    let m2 = partial_conformal_fit_with_template(&scale(&cal), &t, &tmpl2, &cfg).unwrap();
    assert_eq!(m1.calibration_gammas, m2.calibration_gammas);
    let p1 = partial_conformal_predict(&m1, &new[..10], &cfg).unwrap();
    let p2 = partial_conformal_predict(&m2, &new2[..10], &cfg).unwrap();
    // Standardised score: R is scale-free, σ and the band scale with c.
    let (r1, r2) = (p1.amplitude_radius.unwrap(), p2.amplitude_radius.unwrap());
    assert!((r1 - r2).abs() <= 1e-9 * r1, "R {r1} vs {r2}");
    let up1: Vec<f64> = p1.amplitude_upper.iter().map(|v| c * v).collect();
    let lo1: Vec<f64> = p1.amplitude_lower.iter().map(|v| c * v).collect();
    assert_close(&p2.amplitude_upper, &up1, 1e-9, "upper");
    assert_close(&p2.amplitude_lower, &lo1, 1e-9, "lower");
}

#[test]
fn constant_multiple_of_scale_gives_the_same_band() {
    let t = grid(25);
    let m = t.len();
    let tmpl = template(&t);
    let mut rng = StdRng::seed_from_u64(895);
    let cal = simulate_noisy(20, &t, &mut rng);
    let new = simulate_noisy(1, &t, &mut rng).row(0);
    let mut cfg = PartialConformalConfig::default();
    cfg.alpha = 0.2;
    cfg.n_phase_radii = 1;
    cfg.band = PartialAmplitudeBand::Simultaneous;
    let model = partial_conformal_fit_with_template(&cal, &t, &tmpl, &cfg).unwrap();
    let p1 = partial_conformal_predict(&model, &new[..12], &cfg).unwrap();
    cfg.band_scale = PartialBandScale::Custom(vec![4.0; m]);
    let p2 = partial_conformal_predict(&model, &new[..12], &cfg).unwrap();
    assert!((p1.amplitude_radius.unwrap() - 4.0 * p2.amplitude_radius.unwrap()).abs() < 1e-12);
    assert_close(&p1.amplitude_upper, &p2.amplitude_upper, 1e-12, "upper");
    assert_close(&p1.amplitude_lower, &p2.amplitude_lower, 1e-12, "lower");
}

#[test]
fn pointwise_band_ignores_residual_scale_bitwise() {
    let t = grid(25);
    let mut rng = StdRng::seed_from_u64(896);
    let data = simulate_noisy(24, &t, &mut rng);
    let new = simulate_noisy(1, &t, &mut rng).row(0);
    let mut cfg = PartialConformalConfig::default();
    cfg.alpha = 0.2;
    cfg.n_phase_radii = 2;
    let model = partial_conformal_fit(&data, &t, &cfg).unwrap();
    let p0 = partial_conformal_predict(&model, &new[..9], &cfg).unwrap();
    for scale in [
        PartialBandScale::TrainingResidualSd,
        PartialBandScale::TuningResidualSd,
    ] {
        cfg.band_scale = scale;
        let p = partial_conformal_predict(&model, &new[..9], &cfg).unwrap();
        assert_eq!(p, p0);
    }
}

// ─── Rejections and documented limits ───────────────────────────────────────

fn param_of(e: FdarError) -> &'static str {
    match e {
        FdarError::InvalidParameter { parameter, .. } => parameter,
        other => panic!("unexpected error {other:?}"),
    }
}

#[test]
fn fragmented_reference_curves_and_missing_scale_sets_are_rejected() {
    let t = grid(25);
    let tmpl = template(&t);
    let mut rng = StdRng::seed_from_u64(897);
    let data = simulate_noisy(24, &t, &mut rng);
    let cfg = PartialConformalConfig::default();

    // A fragmented (NaN-coded) training / calibration curve.
    let mut frag = data.clone();
    for j in 15..25 {
        frag[(3, j)] = f64::NAN;
    }
    match partial_conformal_fit(&frag, &t, &cfg) {
        Err(FdarError::InvalidParameter { parameter, message }) => {
            assert_eq!(parameter, "data");
            assert!(message.contains("curve 3, grid point 15"), "{message}");
            assert!(message.contains("only the new curve"), "{message}");
        }
        other => panic!("expected rejection, got {other:?}"),
    }
    let e = partial_conformal_fit_with_template(&frag, &t, &tmpl, &cfg).unwrap_err();
    assert_eq!(param_of(e), "data");
    let mut bad_t = tmpl.clone();
    bad_t[4] = f64::INFINITY;
    let e = partial_conformal_fit_with_template(&data, &t, &bad_t, &cfg).unwrap_err();
    assert_eq!(param_of(e), "template");

    // Residual scales need their scale set.
    let new = data.row(0);
    let mut sim = PartialConformalConfig::default();
    sim.alpha = 0.2;
    sim.band = PartialAmplitudeBand::Simultaneous;
    let with_tmpl = partial_conformal_fit_with_template(&data, &t, &tmpl, &sim).unwrap();
    for scale in [
        PartialBandScale::TrainingResidualSd,
        PartialBandScale::TuningResidualSd,
    ] {
        sim.band_scale = scale;
        let e = partial_conformal_predict(&with_tmpl, &new[..8], &sim).unwrap_err();
        assert_eq!(param_of(e), "band_scale");
    }
    // ... and at least 3 curves in it.
    let mut tiny = with_tmpl.clone();
    tiny.tuning_data = rows(&data, 0..2);
    tiny.tuning_aligned = rows(&data, 0..2);
    let e = partial_conformal_predict(&tiny, &new[..8], &sim).unwrap_err();
    assert_eq!(param_of(e), "band_scale");
}
