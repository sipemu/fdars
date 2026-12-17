//! Bit-identity of the lane-parallel piecewise-linear DP fill (GH #103)
//! against the retained scalar reference (the per-edge
//! `dp_edge_weight_linear_core` walk through `dp_path_weighted` /
//! `dp_grid_solve_moves`, selected with [`with_dp_linear_reference`]).
//!
//! Engine-level cases compare the optimal path, the whole cost grid
//! (`f64::to_bits`) and the whole parent-pointer grid left in the
//! thread-local DP scratch, so a difference in any relaxed cell — not only
//! one that changes the warp — fails. API-level cases compare every output
//! bit of the public 1-D / closed / R^d / constrained / Karcher / distance
//! functions (the curve-shape path is covered in `curve_shape::optim_tests`).

use super::{
    coprime_nbhd, dp_alignment_core_opts, dp_l2psi_penalty, dp_lambda_penalty, dp_path_opts,
    dp_scratch_snapshot, with_dp_linear_reference, DpEdgeCost, DpEngineOptions, DpMoves,
};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

/// Rough SRSF-like samples: a random walk plus a sinusoid, some sign changes.
fn random_q(rng: &mut StdRng, m: usize) -> Vec<f64> {
    let freq = rng.gen_range(0.5..4.0);
    let phase = rng.gen_range(0.0..6.3);
    let mut walk = 0.0;
    (0..m)
        .map(|j| {
            walk += rng.gen_range(-0.4..0.4);
            (freq * j as f64 / m.max(2) as f64 * 6.3 + phase).sin() + walk
        })
        .collect()
}

/// Uniform grid on `[a, a + len]` or a strictly increasing non-uniform grid.
fn random_grid(rng: &mut StdRng, m: usize, uniform: bool) -> Vec<f64> {
    let a = rng.gen_range(-2.0..2.0);
    let len = rng.gen_range(0.3..5.0);
    if uniform {
        (0..m)
            .map(|j| a + len * j as f64 / (m - 1) as f64)
            .collect()
    } else {
        let mut t = a;
        (0..m)
            .map(|_| {
                let v = t;
                t += rng.gen_range(0.05..1.0) * len / m as f64;
                v
            })
            .collect()
    }
}

#[derive(Debug, Clone, Copy)]
enum Pen {
    L2Gam,
    L2Psi,
}

/// One case: optimized vs reference path, cost grid and parents bitwise.
#[allow(clippy::too_many_arguments)]
fn assert_identical(
    q1: &[f64],
    q2: &[f64],
    argvals: &[f64],
    band: Option<usize>,
    nbhd: &[(usize, usize)],
    prune: bool,
    scl: usize,
    pen: Pen,
    lambda: f64,
    label: &str,
) {
    let opts = DpEngineOptions {
        moves: DpMoves { nbhd, prune },
        scl,
        cost: DpEdgeCost::PiecewiseLinear,
    };
    let penalty = |sc, tc, sr, tr| match pen {
        Pen::L2Gam => dp_lambda_penalty(argvals, sc, tc, sr, tr, lambda),
        Pen::L2Psi => dp_l2psi_penalty(argvals, sc, tc, sr, tr, lambda),
    };
    let fast = dp_path_opts(q1, q2, argvals, band, &opts, penalty);
    let (e_fast, p_fast) = dp_scratch_snapshot();
    let (reference, (e_ref, p_ref)) = with_dp_linear_reference(|| {
        let path = dp_path_opts(q1, q2, argvals, band, &opts, penalty);
        (path, dp_scratch_snapshot())
    });
    assert_eq!(fast, reference, "path differs: {label}");
    assert_eq!(p_fast, p_ref, "parent grid differs: {label}");
    let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&e_fast), bits(&e_ref), "cost grid differs: {label}");
}

/// Randomized sweep: sizes 2..=48, nbhd 1/3/7/10/12, pruning on/off, bands,
/// `dp_scl` 1–3, uniform and non-uniform grids, `l2gam`/`l2psi`, `λ` incl.
/// negative (where pruning is not exact — both fills must still agree).
#[test]
fn linear_fill_bit_identical_randomized() {
    let nbhds = [1usize, 3, 7, 10, 10, 10, 12];
    let lambdas = [0.0, 0.0, 0.02, 0.3, -0.5];
    for seed in 0..240u64 {
        let mut rng = StdRng::seed_from_u64(0x103_0000 + seed);
        let m = if seed % 8 == 0 {
            rng.gen_range(2..6)
        } else {
            rng.gen_range(6..49)
        };
        let uniform = seed % 3 != 2;
        let argvals = random_grid(&mut rng, m, uniform);
        let q1 = random_q(&mut rng, m);
        let q2 = random_q(&mut rng, m);
        let nbhd_dim = nbhds[rng.gen_range(0..nbhds.len())];
        let nbhd = coprime_nbhd(nbhd_dim);
        let prune = rng.gen_bool(0.6);
        let scl = [1, 1, 1, 2, 3][rng.gen_range(0..5)];
        let band = match rng.gen_range(0..4) {
            0 => Some(rng.gen_range(0..4)),
            1 => Some(1 + m / 5),
            _ => None,
        };
        let pen = if rng.gen_bool(0.7) {
            Pen::L2Gam
        } else {
            Pen::L2Psi
        };
        let lambda = lambdas[rng.gen_range(0..lambdas.len())];
        let label = format!(
            "seed {seed} m {m} uniform {uniform} nbhd {nbhd_dim} prune {prune} scl {scl} \
             band {band:?} {pen:?} λ {lambda}"
        );
        assert_identical(
            &q1, &q2, &argvals, band, &nbhd, prune, scl, pen, lambda, &label,
        );
    }
}

/// The default engine at the sizes the issue benchmarks (m = 100, plus the
/// fdasrvf golden size m = 101) and a self-alignment (many exact ties).
#[test]
fn linear_fill_bit_identical_default_engine_sizes() {
    for (seed, m) in [(1u64, 100usize), (2, 101), (3, 64)] {
        let mut rng = StdRng::seed_from_u64(seed);
        let argvals = random_grid(&mut rng, m, true);
        let q1 = random_q(&mut rng, m);
        let q2 = random_q(&mut rng, m);
        let nbhd = coprime_nbhd(10);
        for (prune, lambda) in [(true, 0.0), (false, 0.0), (true, 0.1)] {
            let label = format!("default m {m} prune {prune} λ {lambda}");
            assert_identical(
                &q1,
                &q2,
                &argvals,
                None,
                &nbhd,
                prune,
                1,
                Pen::L2Gam,
                lambda,
                &label,
            );
            assert_identical(
                &q1,
                &q1,
                &argvals,
                None,
                &nbhd,
                prune,
                1,
                Pen::L2Gam,
                lambda,
                &format!("self {label}"),
            );
        }
    }
}

/// Closed-curve style inputs: the rotation search aligns circularly shifted
/// SRSFs; also degenerate constant / zero curves (norm clamp, all ties).
#[test]
fn linear_fill_bit_identical_shifted_and_degenerate() {
    let m = 40;
    let mut rng = StdRng::seed_from_u64(77);
    let argvals = random_grid(&mut rng, m, true);
    let q1 = random_q(&mut rng, m);
    let nbhd = coprime_nbhd(10);
    for shift in [0usize, 1, 7, 20, 39] {
        let q2: Vec<f64> = (0..m).map(|j| q1[(j + shift) % m]).collect();
        assert_identical(
            &q1,
            &q2,
            &argvals,
            None,
            &nbhd,
            true,
            1,
            Pen::L2Gam,
            0.0,
            &format!("shift {shift}"),
        );
    }
    let zero = vec![0.0; m];
    let constant = vec![2.5; m];
    for (a, b, name) in [(&zero, &q1, "zero-q1"), (&constant, &constant, "const")] {
        assert_identical(a, b, &argvals, None, &nbhd, true, 1, Pen::L2Gam, 0.0, name);
    }
}

/// End to end through `dp_alignment_core_opts` (path → γ): identical warps.
#[test]
fn linear_fill_bit_identical_gamma() {
    let m = 33;
    let mut rng = StdRng::seed_from_u64(5);
    let argvals = random_grid(&mut rng, m, false);
    let q1 = random_q(&mut rng, m);
    let q2 = random_q(&mut rng, m);
    let opts = DpEngineOptions::DEFAULT;
    let pen = |sc, tc, sr, tr| dp_lambda_penalty(&argvals, sc, tc, sr, tr, 0.05);
    let gamma = dp_alignment_core_opts(&q1, &q2, &argvals, None, &opts, pen);
    let gamma_ref =
        with_dp_linear_reference(|| dp_alignment_core_opts(&q1, &q2, &argvals, None, &opts, pen));
    let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&gamma), bits(&gamma_ref));
}

fn bits(v: &[f64]) -> Vec<u64> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// Smooth test curves on `[0, 1]` with phase and amplitude variation.
fn curves(n: usize, m: usize, seed: u64) -> (crate::matrix::FdMatrix, Vec<f64>) {
    let mut rng = StdRng::seed_from_u64(seed);
    let t: Vec<f64> = (0..m).map(|j| j as f64 / (m - 1) as f64).collect();
    let mut data = crate::matrix::FdMatrix::zeros(n, m);
    for i in 0..n {
        let (ph, a, b) = (
            rng.gen_range(-0.15..0.15),
            rng.gen_range(0.7..1.3),
            rng.gen_range(-0.3..0.3),
        );
        for (j, &tj) in t.iter().enumerate() {
            let s = tj + ph * (std::f64::consts::PI * tj).sin();
            data[(i, j)] = a * (2.0 * std::f64::consts::PI * s).sin() + b * s * s;
        }
    }
    (data, t)
}

/// Public 1-D API (default config and `dp_scl` / band / λ / `l2psi`
/// variants), closed curves, self-distance matrix and Karcher mean: every
/// output bit equal with the lane-parallel fill and the scalar reference.
#[test]
#[allow(clippy::field_reassign_with_default)]
fn public_1d_outputs_bit_identical() {
    use super::{
        elastic_align_pair, elastic_align_pair_closed, elastic_align_pair_with_config,
        elastic_self_distance_matrix, karcher_mean, WarpObjectivePenalty, WarpOptimConfig,
    };
    let (data, t) = curves(6, 45, 11);
    let (f1, f2) = (data.row(0), data.row(1));
    let mut cfgs = vec![WarpOptimConfig::default()];
    let mut c = WarpOptimConfig::default();
    c.dp_scl = 2;
    c.lambda = 0.05;
    cfgs.push(c);
    let mut c = WarpOptimConfig::default();
    c.band_frac = 0.2;
    c.penalty = WarpObjectivePenalty::L2Psi;
    c.lambda = 0.1;
    cfgs.push(c);
    let mut c = WarpOptimConfig::default();
    c.dp_prune = false;
    cfgs.push(c);
    let run = || {
        let mut out: Vec<Vec<u64>> = Vec::new();
        let r = elastic_align_pair(&f1, &f2, &t, 0.0);
        out.extend([bits(&r.gamma), bits(&r.f_aligned), bits(&[r.distance])]);
        for cfg in &cfgs {
            let r = elastic_align_pair_with_config(&f1, &f2, &t, cfg).unwrap();
            out.extend([bits(&r.gamma), bits(&[r.distance])]);
        }
        let r = elastic_align_pair_closed(&f1, &f2, &t, 0.0).unwrap();
        out.extend([bits(&r.gamma), bits(&[r.distance])]);
        let d = elastic_self_distance_matrix(&data, &t, 0.0);
        out.push(bits(d.as_slice()));
        let k = karcher_mean(&data, &t, 5, 1e-4, 0.0);
        out.extend([bits(&k.mean), bits(k.gammas.as_slice())]);
        out
    };
    let fast = run();
    let reference = with_dp_linear_reference(run);
    assert_eq!(fast, reference);
}

/// R^d (`elastic_align_pair_nd`, several dimensions) and landmark-constrained
/// alignment: every output bit equal with both fills.
#[test]
fn public_nd_and_constrained_outputs_bit_identical() {
    use super::{elastic_align_pair_constrained, elastic_align_pair_nd};
    use crate::matrix::{FdCurveSet, FdMatrix};
    let (data, t) = curves(6, 40, 21);
    let m = t.len();
    let curve = |rows: &[usize]| {
        let dims = rows
            .iter()
            .map(|&i| FdMatrix::from_column_major(data.row(i), 1, m).unwrap())
            .collect();
        FdCurveSet::from_dims(dims).unwrap()
    };
    let (a2, b2) = (curve(&[0, 1]), curve(&[2, 3]));
    let (a3, b3) = (curve(&[0, 1, 4]), curve(&[2, 3, 5]));
    let (f1, f2) = (data.row(0), data.row(3));
    let run = || {
        let mut out: Vec<Vec<u64>> = Vec::new();
        for (a, b, lam) in [(&a2, &b2, 0.0), (&a3, &b3, 0.0), (&a2, &b2, 0.1)] {
            let r = elastic_align_pair_nd(a, b, &t, lam);
            out.extend([bits(&r.gamma), bits(&[r.distance])]);
        }
        for (lms, lam) in [
            (vec![(0.5, 0.45)], 0.0),
            (vec![(0.3, 0.35), (0.7, 0.66)], 0.05),
        ] {
            let r = elastic_align_pair_constrained(&f1, &f2, &t, &lms, lam);
            out.extend([bits(&r.gamma), bits(&[r.distance])]);
        }
        out
    };
    let fast = run();
    let reference = with_dp_linear_reference(run);
    assert_eq!(fast, reference);
}
