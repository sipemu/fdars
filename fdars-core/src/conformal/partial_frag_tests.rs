// Tests for GH #99: fragmented / sparse (NaN-coded) training and calibration curves
// (`PartialReferenceMissing::ObservedSupport`).
// Sealed-config idiom (`default()` + field assignment) mirrors external usage.
#![allow(clippy::field_reassign_with_default)]

use super::fragmented::{
    complete_row, masked_pointwise, masked_simultaneous, response_support, MaskedKernel,
};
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

/// Warped two-bump curves with a smooth random perturbation (as in
/// `partial_sup_tests.rs`).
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

/// MCAR mask (independent of the curve): one missing block of length `0..=max_block`
/// at a uniform position plus independent dropouts with probability `p_drop`;
/// redrawn until at least half the grid is observed.
fn random_mask(m: usize, max_block: usize, p_drop: f64, rng: &mut StdRng) -> Vec<bool> {
    loop {
        let len = rng.gen_range(0..=max_block);
        let start = rng.gen_range(0..m);
        let mask: Vec<bool> = (0..m)
            .map(|j| !(j >= start && j < start + len) && rng.gen::<f64>() >= p_drop)
            .collect();
        if 2 * mask.iter().filter(|&&b| b).count() >= m {
            return mask;
        }
    }
}

fn apply_mask(row: &[f64], mask: &[bool]) -> Vec<f64> {
    row.iter()
        .zip(mask)
        .map(|(&v, &o)| if o { v } else { f64::NAN })
        .collect()
}

fn set_row(data: &mut FdMatrix, i: usize, row: &[f64]) {
    for (j, &v) in row.iter().enumerate() {
        data[(i, j)] = v;
    }
}

fn frag_cfg(alpha: f64) -> PartialConformalConfig {
    let mut cfg = PartialConformalConfig::default();
    cfg.alpha = alpha;
    cfg.reference_missing = PartialReferenceMissing::ObservedSupport;
    cfg.n_phase_radii = 2;
    cfg.karcher_max_iter = 5;
    cfg
}

/// Response of a reference-type observation `(row, mask)`: completed curve
/// registered to `tmpl`, aligned values kept on the response support.
fn reference_response(
    row: &[f64],
    mask: &[bool],
    t: &[f64],
    tmpl: &[f64],
) -> (Vec<f64>, Vec<bool>, Vec<f64>) {
    let completed = complete_row(&apply_mask(row, mask), t);
    let r = elastic_align_pair(tmpl, &completed, t, 0.0);
    let support = response_support(t, mask, &r.gamma);
    (r.f_aligned, support, r.gamma)
}

// ─── Building blocks ────────────────────────────────────────────────────────

#[test]
fn completion_and_response_support_by_hand() {
    let t = [0.0, 0.1, 0.3, 0.6, 1.0];
    let row = [f64::NAN, 2.0, f64::NAN, 5.0, f64::NAN];
    let c = complete_row(&row, &t);
    // Constant beyond the ends, linear (in t) inside: 2 + 3 · (0.2 / 0.5) = 3.2.
    assert_eq!(c[0], 2.0);
    assert_eq!(c[1], 2.0);
    assert!((c[2] - 3.2).abs() < 1e-14);
    assert_eq!(c[3], 5.0);
    assert_eq!(c[4], 5.0);
    let obs = [false, true, false, true, false];
    // γ values: below t0 (uses obs[0]), exact observed grid hit, inside an interval
    // touching a missing point, exact observed hit, at the (missing) end.
    let gamma = [-0.1, 0.1, 0.2, 0.6, 1.0];
    assert_eq!(
        response_support(&t, &obs, &gamma),
        vec![false, true, false, true, false]
    );
    // On the response support the aligned value only uses observed data: replacing
    // the completed value at the unobserved point does not change it.
    let row3 = [1.0, 2.0, f64::NAN, 4.0, 5.0];
    let obs3 = [true, true, false, true, true];
    let gamma2 = [0.0, 0.05, 0.1, 0.8, 1.0];
    assert!(response_support(&t, &obs3, &gamma2).iter().all(|&b| b));
    let c3 = complete_row(&row3, &t);
    let aligned = crate::alignment::reparameterize_curve(&c3, &t, &gamma2);
    let other = [1.0, 2.0, 99.0, 4.0, 5.0];
    let aligned2 = crate::alignment::reparameterize_curve(&other, &t, &gamma2);
    assert_eq!(aligned, aligned2);
    // ... while a support-violating γ value would see it.
    let g_bad = [0.2];
    assert!(!response_support(&t, &obs3, &g_bad)[0]);
}

#[test]
fn masked_routines_match_complete_data_routines() {
    let t = grid(25);
    let mut rng = StdRng::seed_from_u64(991);
    let cal = simulate_noisy(20, &t, &mut rng);
    let new = simulate_noisy(1, &t, &mut rng).row(0);
    let cfg = frag_cfg(0.2);
    let model = partial_conformal_fit_with_template(&cal, &t, &template(&t), &cfg).unwrap();
    let obs = PartialObservation::Prefix(10);
    let preds = augmented_predictors(&model.calibration_data, &t, &obs, Some(&new[..10]));
    let dist = pattern_distances(&obs, &t, &preds, &cfg);
    let h = resolve_bandwidth(&dist, 21, None).unwrap();
    let nw = NwWeights::new(&dist, 20, h);
    let kernel = MaskedKernel::new(&dist, 20, h);
    let k = rank_threshold(20, cfg.alpha).unwrap();

    let (c0, lo0, hi0) = amplitude_band(&model.calibration_aligned, &nw, k);
    let pw = masked_pointwise(&model.calibration_aligned, &kernel, cfg.alpha);
    for j in 0..t.len() {
        assert!((pw.center[j] - c0[j]).abs() < 1e-12, "centre {j}");
        assert!((pw.lower[j] - lo0[j]).abs() < 1e-12, "lower {j}");
        assert!((pw.upper[j] - hi0[j]).abs() < 1e-12, "upper {j}");
    }
    let sigma = vec![1.0; t.len()];
    let s0 = simultaneous_band(&model.calibration_aligned, &nw, k, &sigma);
    let s1 = masked_simultaneous(&model.calibration_aligned, &kernel, k, &sigma);
    // Unknown support of the new point can only enlarge the bound.
    assert!(s1.radius.unwrap() >= s0.radius.unwrap() - 1e-12);
    for j in 0..t.len() {
        assert!((s1.center[j] - s0.center[j]).abs() < 1e-12);
    }
}

// ─── Bit identity on complete data ──────────────────────────────────────────

#[test]
fn complete_data_with_observed_support_is_bit_identical() {
    let t = grid(25);
    let mut rng = StdRng::seed_from_u64(990);
    let data = simulate_noisy(30, &t, &mut rng);
    let new = simulate_noisy(1, &t, &mut rng).row(0);
    let mut off = PartialConformalConfig::default();
    off.alpha = 0.2;
    off.karcher_max_iter = 5;
    let mut on = off.clone();
    on.reference_missing = PartialReferenceMissing::ObservedSupport;

    let patterns = [
        (PartialObservation::Prefix(9), new[..9].to_vec()),
        (
            PartialObservation::Fragments(vec![(2, 6), (12, 16)]),
            new[2..=6].iter().chain(&new[12..=16]).copied().collect(),
        ),
        (
            PartialObservation::Sparse(vec![0.13, 0.42, 0.77]),
            vec![0.4, 0.9, 0.7],
        ),
    ];
    for tuning in [None, Some(0.4)] {
        off.tuning_fraction = tuning;
        on.tuning_fraction = tuning;
        let m_off = partial_conformal_fit(&data, &t, &off).unwrap();
        let m_on = partial_conformal_fit(&data, &t, &on).unwrap();
        assert_eq!(m_off, m_on);
        let w_off = partial_conformal_fit_with_template(&data, &t, &template(&t), &off).unwrap();
        let w_on = partial_conformal_fit_with_template(&data, &t, &template(&t), &on).unwrap();
        assert_eq!(w_off, w_on);
        for (band, scale) in [
            (PartialAmplitudeBand::Pointwise, PartialBandScale::Constant),
            (
                PartialAmplitudeBand::Simultaneous,
                PartialBandScale::TrainingResidualSd,
            ),
        ] {
            off.band = band;
            on.band = band;
            off.band_scale = scale.clone();
            on.band_scale = scale;
            for (obs, v) in &patterns {
                let p_off = partial_conformal_predict_observed(&m_off, obs, v, &off).unwrap();
                let p_on = partial_conformal_predict_observed(&m_on, obs, v, &on).unwrap();
                assert_eq!(p_off, p_on);
                assert_eq!(p_on.n_calibration_used, m_on.calibration_data.nrows());
            }
        }
    }
}

// ─── Brute-force check of the masked sets ───────────────────────────────────

/// Direct (definition-level) scores: every point's leave-self-out NW fit at `t` over
/// the other points with a response at `t` (residual 0 if none); `resp` has the new
/// point as last row, `NaN` = no response. Returns `sup_{t ∈ D_p} |r_p(t)| / σ(t)`.
fn direct_scores(resp: &FdMatrix, kr: &[Vec<f64>], sigma: &[f64]) -> Vec<f64> {
    let (np, m) = resp.shape();
    (0..np)
        .map(|p| {
            let mut s = 0.0_f64;
            for j in (0..m).filter(|&j| resp[(p, j)].is_finite()) {
                let others: Vec<usize> = (0..np)
                    .filter(|&q| q != p && resp[(q, j)].is_finite())
                    .collect();
                let wsum: f64 = others.iter().map(|&q| kr[p][q]).sum();
                if wsum > 0.0 {
                    let fit: f64 =
                        others.iter().map(|&q| kr[p][q] * resp[(q, j)]).sum::<f64>() / wsum;
                    s = s.max((resp[(p, j)] - fit).abs() / sigma[j]);
                }
            }
            s
        })
        .collect()
}

#[test]
fn masked_sets_contain_brute_force_conformal_sets() {
    let t = grid(21);
    let m = t.len();
    let mut rng = StdRng::seed_from_u64(992);
    let nc = 12;
    let mut resp = simulate_noisy(nc + 1, &t, &mut rng);
    for i in 0..nc {
        let mask = random_mask(m, 7, 0.1, &mut rng);
        for j in 0..m {
            if !mask[j] {
                resp[(i, j)] = f64::NAN;
            }
        }
    }
    let cal = select_rows(&resp, &(0..nc).collect::<Vec<_>>());
    let preds: Vec<Vec<f64>> = (0..=nc).map(|i| vec![i as f64 * 0.37 % 1.3]).collect();
    let mut dist = vec![0.0; (nc + 1) * (nc + 1)];
    for i in 0..=nc {
        for l in 0..=nc {
            dist[i * (nc + 1) + l] = (preds[i][0] - preds[l][0]).abs();
        }
    }
    let h = 0.4;
    let kernel = MaskedKernel::new(&dist, nc, h);
    let kr: Vec<Vec<f64>> = (0..=nc)
        .map(|i| kernel_row(&dist[i * (nc + 1)..(i + 1) * (nc + 1)], i, h))
        .collect();
    let alpha = 0.25;
    let k = rank_threshold(nc, alpha).unwrap();
    let sigma: Vec<f64> = t.iter().map(|&s| 0.5 + s).collect();

    // Simultaneous: random trial curves and random response supports of the new point.
    let sim = masked_simultaneous(&cal, &kernel, k, &sigma);
    let r = sim.radius.unwrap();
    assert!(r.is_finite());
    let (mut accepted, mut max_ratio) = (0, 0.0_f64);
    for _ in 0..4000 {
        let scale: f64 = rng.gen_range(0.0..2.0);
        let mut aug = resp.clone();
        let mut sup_ratio = 0.0_f64;
        for j in 0..m {
            let in_d = rng.gen::<f64>() < 0.7 && sim.center[j].is_finite();
            let u: f64 = rng.gen_range(-1.0..1.0) * scale;
            aug[(nc, j)] = if in_d {
                sup_ratio = sup_ratio.max(u.abs());
                sim.center[j] + u * r * sigma[j]
            } else {
                f64::NAN
            };
        }
        let s = direct_scores(&aug, &kr, &sigma);
        let below = (0..nc).filter(|&i| s[i] < s[nc] - 1e-12).count();
        if below < k {
            accepted += 1;
            max_ratio = max_ratio.max(sup_ratio);
            assert!(sup_ratio <= 1.0 + 1e-9, "accepted trial outside the band");
        }
    }
    eprintln!("simultaneous brute force: accepted {accepted}, max accepted sup ratio {max_ratio}");
    // The bound is conservative but not vacuous.
    assert!(accepted > 500 && max_ratio > 0.5);

    // Pointwise: scalar trial values at each grid point, new point in the support.
    let pw = masked_pointwise(&cal, &kernel, alpha);
    let mut checked = 0;
    for j in 0..m {
        if !pw.upper[j].is_finite() {
            continue;
        }
        let (lo, hi) = (pw.lower[j], pw.upper[j]);
        let pad = 0.5 * (hi - lo);
        let mut acc_lo = f64::INFINITY;
        let mut acc_hi = f64::NEG_INFINITY;
        for q in 0..=1000 {
            let y = lo - pad + (hi - lo + 2.0 * pad) * q as f64 / 1000.0;
            let mut col = FdMatrix::zeros(nc + 1, 1);
            for i in 0..nc {
                col[(i, 0)] = resp[(i, j)];
            }
            col[(nc, 0)] = y;
            let s = direct_scores(&col, &kr, &[1.0]);
            let n_t = (0..nc).filter(|&i| resp[(i, j)].is_finite()).count();
            let kt = (((n_t + 1) as f64 * (1.0 - alpha) - 1e-12).ceil() as usize).max(1);
            let below = (0..nc)
                .filter(|&i| resp[(i, j)].is_finite() && s[i] < s[nc] - 1e-12)
                .count();
            if below < kt {
                acc_lo = acc_lo.min(y);
                acc_hi = acc_hi.max(y);
                assert!(
                    y >= lo - 1e-9 && y <= hi + 1e-9,
                    "t {j}: {y} not in [{lo}, {hi}]"
                );
            }
        }
        // Tight: the hull of the accepted grid values reaches both ends.
        let step = (hi - lo + 2.0 * pad) / 1000.0;
        assert!(
            acc_lo - lo <= 2.0 * step + 1e-9 && hi - acc_hi <= 2.0 * step + 1e-9,
            "t {j}"
        );
        checked += 1;
    }
    assert!(checked >= m / 2, "only {checked} finite intervals");
}

// ─── Exact finite-sample rotation invariant ─────────────────────────────────

#[test]
fn rotation_invariant_with_fragmented_calibration_curves() {
    let t = grid(21);
    let m = t.len();
    let tmpl = template(&t);
    let mut rng = StdRng::seed_from_u64(993);
    let n = 17;
    let alpha = 0.25;
    let full = simulate_noisy(n, &t, &mut rng);
    let n_obs = 8;
    let mut raw = full.clone();
    for i in 0..n {
        // Missing values only after the observed prefix, so every curve is compatible.
        let mask = random_mask(m - n_obs, 6, 0.1, &mut rng);
        for j in n_obs..m {
            if !mask[j - n_obs] {
                raw[(i, j)] = f64::NAN;
            }
        }
    }
    let cfg = frag_cfg(alpha);
    let all = partial_conformal_fit_with_template(&raw, &t, &tmpl, &cfg).unwrap();
    let k = ((n as f64) * (1.0 - alpha) - 1e-12).ceil() as usize;
    for band in [
        PartialAmplitudeBand::Pointwise,
        PartialAmplitudeBand::Simultaneous,
    ] {
        let mut c = cfg.clone();
        c.band = band;
        let mut covered_t = vec![0usize; m];
        let mut n_t = vec![0usize; m];
        let (mut whole, mut phase) = (0, 0);
        for tau in 0..n {
            let others: Vec<usize> = (0..n).filter(|&i| i != tau).collect();
            let model =
                partial_conformal_fit_with_template(&select_rows(&raw, &others), &t, &tmpl, &c)
                    .unwrap();
            let obs = &full.row(tau)[..n_obs];
            let p = partial_conformal_predict(&model, obs, &c).unwrap();
            assert_eq!(p.n_calibration_used, n - 1);
            let truth = all.calibration_aligned.row(tau);
            let mut all_in = true;
            for j in (0..m).filter(|&j| truth[j].is_finite()) {
                let inside = p.amplitude_lower[j] - 1e-9 <= truth[j]
                    && truth[j] <= p.amplitude_upper[j] + 1e-9;
                n_t[j] += 1;
                covered_t[j] += usize::from(inside);
                all_in &= inside;
            }
            whole += usize::from(all_in);
            phase += usize::from(
                p.phase_set_contains(&all.calibration_gammas.row(tau))
                    .unwrap(),
            );
        }
        assert!(phase >= k, "{band:?}: phase {phase} < {k}");
        match band {
            PartialAmplitudeBand::Simultaneous => {
                assert!(whole >= k, "simultaneous: {whole} < {k}")
            }
            _ => {
                for j in 0..m {
                    let kt = ((n_t[j] as f64) * (1.0 - alpha) - 1e-12).ceil() as usize;
                    assert!(covered_t[j] >= kt, "t {j}: {} < {kt}", covered_t[j]);
                }
            }
        }
    }
}

// ─── Monte-Carlo coverage with fragmented reference curves ──────────────────

#[derive(Default)]
struct Tally {
    pw_hits: [usize; 2],
    pw_n: [usize; 2],
    pw_slack: [f64; 2],
    sim: usize,
    phase: usize,
    complete_target_sim: usize,
    used: usize,
}

#[test]
fn monte_carlo_coverage_with_fragmented_reference_curves() {
    let t = grid(25);
    let m = t.len();
    let reps = 300;
    let alpha = 0.2;
    let probe = [8usize, 18];
    let mut rng = StdRng::seed_from_u64(9999);
    let mut tally = Tally::default();
    for rep in 0..reps {
        let full = simulate_noisy(61, &t, &mut rng);
        let mut raw = FdMatrix::zeros(60, m);
        for i in 0..60 {
            let mask = random_mask(m, 8, 0.02, &mut rng);
            set_row(&mut raw, i, &apply_mask(&full.row(i), &mask));
        }
        let mut cfg = frag_cfg(alpha);
        cfg.seed = rep as u64;
        let model = partial_conformal_fit(&raw, &t, &cfg).unwrap();
        let n_obs = rng.gen_range(6..11);
        // The new curve's reference-type mask, conditioned on covering the observed
        // prefix (the conditioning event of the guarantee).
        let mask_new = loop {
            let mk = random_mask(m, 8, 0.02, &mut rng);
            if mk[..n_obs].iter().all(|&b| b) {
                break mk;
            }
        };
        let new = full.row(60);
        let (y, d, gamma) = reference_response(&new, &mask_new, &t, &model.template);
        let p_pw = partial_conformal_predict(&model, &new[..n_obs], &cfg).unwrap();
        tally.used += p_pw.n_calibration_used;
        for (q, &j) in probe.iter().enumerate() {
            if !d[j] {
                continue;
            }
            tally.pw_n[q] += 1;
            tally.pw_hits[q] +=
                usize::from(p_pw.amplitude_lower[j] <= y[j] && y[j] <= p_pw.amplitude_upper[j]);
            let sub: Vec<usize> = (0..model.calibration_data.nrows())
                .filter(|&i| {
                    model.calibration_data.row(i)[..n_obs]
                        .iter()
                        .all(|v| v.is_finite())
                        && model.calibration_aligned[(i, j)].is_finite()
                })
                .collect();
            tally.pw_slack[q] += 1.0 / (sub.len() + 1) as f64;
        }
        tally.phase += usize::from(p_pw.phase_set_contains(&gamma).unwrap());
        cfg.band = PartialAmplitudeBand::Simultaneous;
        cfg.band_scale = PartialBandScale::TrainingResidualSd;
        let p = partial_conformal_predict(&model, &new[..n_obs], &cfg).unwrap();
        tally.sim += usize::from(
            (0..m).all(|j| !d[j] || (p.amplitude_lower[j] <= y[j] && y[j] <= p.amplitude_upper[j])),
        );
        let complete = elastic_align_pair(&model.template, &new, &t, 0.0).f_aligned;
        tally.complete_target_sim +=
            usize::from((0..m).all(|j| {
                p.amplitude_lower[j] <= complete[j] && complete[j] <= p.amplitude_upper[j]
            }));
    }
    let target = 1.0 - alpha;
    let f = |c: usize, n: usize| c as f64 / n as f64;
    let sd = |n: usize| (target * alpha / n as f64).sqrt();
    eprintln!(
        "fragmented MC: pointwise t{} {} (n {}), t{} {} (n {}); simultaneous {}; phase {}; \
         simultaneous vs complete-curve target {} (informative); mean calibration used {}",
        probe[0],
        f(tally.pw_hits[0], tally.pw_n[0]),
        tally.pw_n[0],
        probe[1],
        f(tally.pw_hits[1], tally.pw_n[1]),
        tally.pw_n[1],
        f(tally.sim, reps),
        f(tally.phase, reps),
        f(tally.complete_target_sim, reps),
        tally.used as f64 / reps as f64
    );
    for q in 0..2 {
        let n = tally.pw_n[q];
        assert!(n >= reps / 2, "probe {q}: only {n} reps with a response");
        let cov = f(tally.pw_hits[q], n);
        let slack = tally.pw_slack[q] / n as f64;
        assert!(cov >= target - 4.0 * sd(n), "pointwise probe {q}: {cov}");
        assert!(
            cov <= target + slack + 4.0 * sd(n),
            "pointwise probe {q}: {cov} (slack {slack})"
        );
    }
    let lower = target - 4.0 * sd(reps);
    assert!(
        f(tally.sim, reps) >= lower,
        "simultaneous {}",
        f(tally.sim, reps)
    );
    assert!(
        f(tally.phase, reps) >= lower,
        "phase {}",
        f(tally.phase, reps)
    );
}

// ─── Other observation patterns, scales, tuning ─────────────────────────────

#[test]
fn fragmented_reference_curves_with_fragments_sparse_tuning_and_scales() {
    let t = grid(25);
    let m = t.len();
    let mut rng = StdRng::seed_from_u64(994);
    let full = simulate_noisy(48, &t, &mut rng);
    let mut raw = full.clone();
    for i in 0..48 {
        let mask = random_mask(m, 8, 0.03, &mut rng);
        set_row(&mut raw, i, &apply_mask(&full.row(i), &mask));
    }
    let new = simulate_noisy(1, &t, &mut rng).row(0);
    let mut cfg = frag_cfg(0.25);
    cfg.tuning_fraction = Some(0.3);
    let model = partial_conformal_fit(&raw, &t, &cfg).unwrap();
    assert!(model.calibration_data.as_slice().iter().any(|v| v.is_nan()));
    assert!(model.tuning_data.as_slice().iter().all(|v| v.is_finite()));
    assert!(model
        .tuning_aligned
        .as_slice()
        .iter()
        .all(|v| v.is_finite()));
    assert!(model.training_data.as_slice().iter().all(|v| v.is_finite()));
    // Aligned values are NaN exactly off the response support.
    for (r, &i) in model.calibration_indices.iter().enumerate() {
        let mask: Vec<bool> = raw.row(i).iter().map(|v| v.is_finite()).collect();
        let sup = response_support(&t, &mask, &model.calibration_gammas.row(r));
        for j in 0..m {
            assert_eq!(model.calibration_aligned[(r, j)].is_finite(), sup[j]);
        }
    }
    let patterns = [
        (PartialObservation::Prefix(7), new[..7].to_vec()),
        (
            PartialObservation::Fragments(vec![(1, 4), (14, 17)]),
            new[1..=4].iter().chain(&new[14..=17]).copied().collect(),
        ),
        (
            PartialObservation::Sparse(vec![0.11, 0.52, 0.9]),
            vec![0.3, 0.8, 0.5],
        ),
    ];
    for scale in [
        PartialBandScale::Constant,
        PartialBandScale::TrainingSd,
        PartialBandScale::TrainingResidualSd,
        PartialBandScale::TuningResidualSd,
    ] {
        cfg.band = PartialAmplitudeBand::Simultaneous;
        cfg.band_scale = scale;
        for (obs, v) in &patterns {
            let p = partial_conformal_predict_observed(&model, obs, v, &cfg).unwrap();
            let n2 = model.calibration_data.nrows();
            assert!(p.n_calibration_used <= n2 && p.n_calibration_used >= 3);
            assert!(p.bandwidth_selection.is_some());
            // Weights live on the compatible curves only and sum to 1.
            let compat: Vec<bool> = (0..n2)
                .map(|i| {
                    extract_observed(obs, &t, &model.calibration_data.row(i))
                        .iter()
                        .all(|x| x.is_finite())
                })
                .collect();
            assert_eq!(compat.iter().filter(|&&b| b).count(), p.n_calibration_used);
            for i in 0..n2 {
                if !compat[i] {
                    assert_eq!(p.weights[i], 0.0);
                }
            }
            assert!((p.weights.iter().sum::<f64>() - 1.0).abs() < 1e-12);
            assert!(p.amplitude_radius.unwrap() > 0.0);
            assert!(p.phase_set_contains(&p.phase_center).unwrap());
        }
    }
    // Missing values only in training curves: calibration complete, regular path.
    let mut train_only = full.clone();
    let (train_idx, _) = conformal_split(48, 0.5, 42);
    for &i in &train_idx {
        train_only[(i, 3)] = f64::NAN;
    }
    let mut c2 = frag_cfg(0.25);
    c2.seed = 42;
    let m2 = partial_conformal_fit(&train_only, &t, &c2).unwrap();
    assert!(m2.calibration_data.as_slice().iter().all(|v| v.is_finite()));
    let p = partial_conformal_predict(&m2, &new[..7], &c2).unwrap();
    assert_eq!(p.n_calibration_used, m2.calibration_data.nrows());
}

// ─── Errors ─────────────────────────────────────────────────────────────────

fn message_of(e: FdarError) -> (&'static str, String) {
    match e {
        FdarError::InvalidParameter { parameter, message } => (parameter, message),
        other => panic!("unexpected error {other:?}"),
    }
}

#[test]
fn fragmented_reference_errors_are_clear() {
    let t = grid(20);
    let tmpl = template(&t);
    let mut rng = StdRng::seed_from_u64(995);
    let data = simulate_noisy(24, &t, &mut rng);
    let cfg = frag_cfg(0.2);

    // Too little observed support (default 0.5 → 10 of 20 needed).
    let mut sparse = data.clone();
    for j in 0..11 {
        sparse[(5, j)] = f64::NAN;
    }
    let (p, msg) = message_of(partial_conformal_fit(&sparse, &t, &cfg).unwrap_err());
    assert_eq!(p, "data");
    assert!(msg.contains("curve 5 observes only 9 of 20"), "{msg}");
    assert!(msg.contains("at least 10"), "{msg}");
    // Lowering the threshold accepts it, but 3 points are always required.
    let mut low = cfg.clone();
    low.min_reference_observed = 0.4;
    assert!(partial_conformal_fit_with_template(&sparse, &t, &tmpl, &low).is_ok());
    low.min_reference_observed = 0.01;
    let mut two = data.clone();
    for j in 2..20 {
        two[(1, j)] = f64::NAN;
    }
    let (_, msg) =
        message_of(partial_conformal_fit_with_template(&two, &t, &tmpl, &low).unwrap_err());
    assert!(
        msg.contains("curve 1 observes only 2") && msg.contains("at least 3"),
        "{msg}"
    );

    // Infinite values are never "missing"; the template must be complete.
    let mut inf = data.clone();
    inf[(2, 4)] = f64::INFINITY;
    let (p, msg) = message_of(partial_conformal_fit(&inf, &t, &cfg).unwrap_err());
    assert_eq!(p, "data");
    assert!(msg.contains("curve 2, grid point 4"), "{msg}");
    let mut bad_t = tmpl.clone();
    bad_t[0] = f64::NAN;
    let (p, _) =
        message_of(partial_conformal_fit_with_template(&data, &t, &bad_t, &cfg).unwrap_err());
    assert_eq!(p, "template");

    // Invalid threshold.
    for f in [0.0, -0.1, 1.5, f64::NAN] {
        let mut c = cfg.clone();
        c.min_reference_observed = f;
        let (p, _) = message_of(partial_conformal_fit(&data, &t, &c).unwrap_err());
        assert_eq!(p, "min_reference_observed");
    }

    // Too few calibration curves observed on the new pattern.
    let mut holes = data.clone();
    for i in 0..21 {
        holes[(i, 2)] = f64::NAN;
    }
    let model = partial_conformal_fit_with_template(&holes, &t, &tmpl, &cfg).unwrap();
    let new = data.row(23);
    let (p, msg) = message_of(partial_conformal_predict(&model, &new[..6], &cfg).unwrap_err());
    assert_eq!(p, "calibration");
    assert!(msg.contains("only 3 of 24"), "{msg}");
    // A pattern avoiding the hole uses every curve.
    let obs = PartialObservation::Fragments(vec![(3, 8)]);
    let pred = partial_conformal_predict_observed(&model, &obs, &new[3..=8], &cfg).unwrap();
    assert_eq!(pred.n_calibration_used, 24);
    assert!(pred.weights.iter().all(|&w| w > 0.0));

    // The default still rejects NaN, now pointing at the option.
    let (p, msg) = message_of(
        partial_conformal_fit(&sparse, &t, &PartialConformalConfig::default()).unwrap_err(),
    );
    assert_eq!(p, "data");
    assert!(msg.contains("ObservedSupport"), "{msg}");
}
