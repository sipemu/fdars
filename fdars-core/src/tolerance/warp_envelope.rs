//! Warp-space (γ-space) envelopes for the phase tolerance band (GH #109).
//!
//! The phase band is modelled in the tangent space of the ψ = √γ' sphere,
//! but the band itself has to be formed in γ-space: the map
//! `v ↦ γ = ∫₀ᵗ exp_μ(v)²` is non-linear and non-local, so pushing the two
//! tangent boundary vectors `c ± h` through it yields neither an ordered pair
//! of curves nor a boundary of the warp distribution.
//!
//! Instead, warps are drawn from the fitted tangent-space FPCA model (with
//! parametric-bootstrap parameter uncertainty), each draw is mapped to γ, and
//! the band is an envelope of pointwise order statistics of these draws:
//!
//! * **pointwise** — per `t`, the `k`-th smallest and `k`-th largest draw with
//!   `k = ⌊N(1 − coverage)/2⌋`, so at least `coverage · N` draws lie inside
//!   at every `t`;
//! * **simultaneous** — the extreme-rank global envelope of Myllymäki,
//!   Mrkvička, Grabarnik, Seijo & Hahn (2017, JRSS-B 79(2), 381–404): every
//!   draw gets the depth `d = min_t min(rank_t, N − 1 − rank_t)` (0-based
//!   pointwise ranks), and `k` is the largest value with
//!   `#{d < k} ≤ ⌊N(1 − coverage)⌋`. The envelope
//!   `[x_(k)(t), x_(N−1−k)(t)]` contains every draw with `d ≥ k`, i.e. at least
//!   `coverage · N` draws entirely.
//!
//! Each draw is a warp (non-decreasing, fixed endpoints). The `k`-th order
//! statistic of non-decreasing functions is non-decreasing, and all draws
//! share the endpoints, so both envelopes are warps themselves and
//! `lower ≤ upper` holds by construction.

use super::fpca::{sample_bootstrap_curve, FpcaScoreModel, ScoreStats};
use super::BandType;
use crate::iter_maybe_parallel;
use crate::matrix::FdMatrix;
use crate::warping::{exp_map_sphere, normalize_warp, psi_to_gam};
use rand::prelude::*;
use rand_distr::StandardNormal;
#[cfg(feature = "parallel")]
use rayon::iter::ParallelIterator;

/// Upper limit on the number of model warps drawn for the γ-space envelope.
pub(super) const MAX_WARP_DRAWS: usize = 20_000;

/// Offset of the warp-draw RNG stream, so that the draws do not reuse the
/// random numbers of the tangent-space bootstrap (which uses `seed + b`).
const DRAW_STREAM: u64 = 0x9E37_79B9_7F4A_7C15;

/// Map a tangent vector `v` at `mu_psi` to a warp on the `argvals` domain.
///
/// `time` is `argvals` rescaled to `[0, 1]`, the grid the ψ-sphere geometry lives on.
pub(super) fn tangent_to_warp(
    mu_psi: &[f64],
    v: &[f64],
    time: &[f64],
    argvals: &[f64],
) -> Vec<f64> {
    let m = argvals.len();
    let psi = exp_map_sphere(mu_psi, v, time);
    let gam01 = psi_to_gam(&psi, time);
    let t0 = argvals[0];
    let domain = argvals[m - 1] - t0;
    let mut gam: Vec<f64> = gam01.iter().map(|&g| t0 + g * domain).collect();
    normalize_warp(&mut gam, argvals);
    gam
}

/// Parametric-bootstrap re-estimate of the score model from `n` draws.
///
/// Draws `n` scores per component from `N(mean_k, std_k²)` and returns their
/// sample mean and standard deviation (denominator `n − 1`), i.e. one draw
/// of the estimation uncertainty of a model fitted to `n` warps.
fn bootstrap_score_stats(rng: &mut StdRng, stats: &ScoreStats, n: usize) -> ScoreStats {
    let nf = n as f64;
    let (means, stds) = stats
        .means
        .iter()
        .zip(&stats.stds)
        .map(|(&mu, &sd)| {
            let s: Vec<f64> = (0..n)
                .map(|_| mu + sd * rng.sample::<f64, _>(StandardNormal))
                .collect();
            let mean = s.iter().sum::<f64>() / nf;
            let var = s.iter().map(|&x| (x - mean) * (x - mean)).sum::<f64>() / (nf - 1.0);
            (mean, var.sqrt().max(1e-15))
        })
        .unzip();
    ScoreStats { means, stds }
}

/// Draw warps from the tangent-space FPCA score model, with parameter
/// uncertainty.
///
/// Draws come in `nb` parametric-bootstrap replicates. Replicate `b` first
/// re-estimates the score means and SDs from `n` simulated score vectors (the
/// sampling error of a model fitted to `n` warps), then draws
/// `per_rep = clamp(MAX_WARP_DRAWS / nb, 1, n)` warps from that re-estimated
/// model. The pooled draws thus follow the bootstrap predictive distribution
/// of a new warp rather than the plug-in model, which would under-cover new
/// warps in the tails. Replicate `b` uses its own RNG seeded from `seed` and
/// `b`, so the result is identical with and without the `parallel` feature.
/// Returns an `(nb · per_rep) × m` matrix, one warp per row.
pub(super) fn draw_model_warps(
    model: &FpcaScoreModel,
    mu_psi: &[f64],
    time: &[f64],
    argvals: &[f64],
    n: usize,
    nb: usize,
    seed: u64,
) -> FdMatrix {
    let m = argvals.len();
    let per_rep = (MAX_WARP_DRAWS / nb).clamp(1, n.max(1));
    let reps: Vec<Vec<Vec<f64>>> = iter_maybe_parallel!(0..nb)
        .map(|b| {
            let mut rng = crate::helpers::seed_for_thread(seed ^ DRAW_STREAM, b);
            let stats_b = bootstrap_score_stats(&mut rng, &model.stats, n);
            let mut v = vec![0.0; m];
            (0..per_rep)
                .map(|_| {
                    sample_bootstrap_curve(
                        &mut rng,
                        &model.fpca.mean,
                        &model.fpca.rotation,
                        &stats_b,
                        &mut v,
                    );
                    tangent_to_warp(mu_psi, &v, time, argvals)
                })
                .collect()
        })
        .collect();

    let mut draws = FdMatrix::zeros(nb * per_rep, m);
    for (i, gam) in reps.into_iter().flatten().enumerate() {
        for (j, &g) in gam.iter().enumerate() {
            draws[(i, j)] = g;
        }
    }
    draws
}

/// Number of draws that may fall outside a band with the given coverage.
fn allowed_outside(n_draws: usize, coverage: f64) -> usize {
    ((n_draws as f64) * (1.0 - coverage)).floor() as usize
}

/// Sort every column of `draws` ascending (one `Vec` per column).
fn sorted_columns(draws: &FdMatrix) -> Vec<Vec<f64>> {
    (0..draws.ncols())
        .map(|j| {
            let mut col = draws.column(j).to_vec();
            col.sort_by(f64::total_cmp);
            col
        })
        .collect()
}

/// Extreme-rank depth `min_t min(rank_t, N − 1 − rank_t)` of every draw.
///
/// Columns on which all draws coincide (the fixed warp endpoints) carry no
/// ranking information and are skipped.
fn extreme_rank_depths(draws: &FdMatrix, sorted: &[Vec<f64>]) -> Vec<usize> {
    let n_draws = draws.nrows();
    let mut depth = vec![n_draws; n_draws];
    let mut order: Vec<usize> = (0..n_draws).collect();
    for (j, col_sorted) in sorted.iter().enumerate() {
        if col_sorted[n_draws - 1] - col_sorted[0] <= 0.0 {
            continue;
        }
        let col = draws.column(j);
        order.sort_by(|&a, &b| col[a].total_cmp(&col[b]));
        for (rank, &i) in order.iter().enumerate() {
            depth[i] = depth[i].min(rank.min(n_draws - 1 - rank));
        }
    }
    depth
}

/// Order-statistic index `k` of the envelope `[x_(k), x_(N−1−k)]`.
fn envelope_index(draws: &FdMatrix, sorted: &[Vec<f64>], coverage: f64, band: BandType) -> usize {
    let n_draws = draws.nrows();
    let allowed = allowed_outside(n_draws, coverage);
    match band {
        BandType::Pointwise => allowed / 2,
        BandType::Simultaneous => {
            let mut depth = extreme_rank_depths(draws, sorted);
            depth.sort_unstable();
            // Largest k with #{d < k} <= allowed is the (allowed + 1)-th smallest depth.
            depth[allowed.min(n_draws - 1)]
        }
    }
}

/// Pointwise or simultaneous γ-space envelope of the warp draws.
///
/// Returns `(gamma_lower, gamma_upper)`; see the module docs for the
/// construction and its guarantees.
pub(super) fn warp_envelope(
    draws: &FdMatrix,
    coverage: f64,
    band: BandType,
) -> (Vec<f64>, Vec<f64>) {
    let n_draws = draws.nrows();
    let sorted = sorted_columns(draws);
    let k = envelope_index(draws, &sorted, coverage, band).min((n_draws - 1) / 2);
    let lower = sorted.iter().map(|c| c[k]).collect();
    let upper = sorted.iter().map(|c| c[n_draws - 1 - k]).collect();
    (lower, upper)
}
