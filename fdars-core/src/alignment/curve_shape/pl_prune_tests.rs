//! Tests of the Theorem-6(3) slope-window pruning of the exact
//! piecewise-linear `(a, b)` elastic program (GH #97).
//!
//! The pruning must not change anything: every output of the pruned program
//! (distance, similarity, lengths, matching path, rotation, cut) is compared
//! **bit for bit** with the full enumeration (`AbPlConfig::prune = false`) on
//! the fixtures of the existing PL tests, on degenerate polygons (collinear
//! subdivisions, repeated directions, zero-weight cells) and on random
//! polygons over many seeds — open / closed, with / without rotation, planar
//! and space curves, five `(a, b)` pairs.

use super::*;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use std::f64::consts::PI;

/// `2 × n` vertex matrix from vertex rows.
fn poly(pts: &[[f64; 2]]) -> FdMatrix {
    let mut out = FdMatrix::zeros(2, pts.len());
    for (j, p) in pts.iter().enumerate() {
        out[(0, j)] = p[0];
        out[(1, j)] = p[1];
    }
    out
}

/// Polygon from tangent angles and segment lengths, starting at the origin.
fn turtle(angles: &[f64], lengths: &[f64]) -> FdMatrix {
    let mut pts = vec![[0.0, 0.0]];
    for (&a, &l) in angles.iter().zip(lengths) {
        let p = pts[pts.len() - 1];
        pts.push([p[0] + l * a.cos(), p[1] + l * a.sin()]);
    }
    poly(&pts)
}

/// Random `d × (n + 1)` polygon: a smoothed random walk of tangent directions
/// (`spread` = typical turning per segment), lengths in `[0.2, 1.2]`.
fn random_poly(rng: &mut StdRng, d: usize, n: usize, spread: f64) -> FdMatrix {
    let mut out = FdMatrix::zeros(d, n + 1);
    let mut dir: Vec<f64> = (0..d).map(|_| rng.gen_range(-1.0..1.0)).collect();
    for j in 0..n {
        for v in &mut dir {
            *v += spread * rng.gen_range(-1.0..1.0);
        }
        let nrm = dir.iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-3);
        let len = rng.gen_range(0.2..1.2);
        for k in 0..d {
            out[(k, j + 1)] = out[(k, j)] + len * dir[k] / nrm;
        }
    }
    out
}

const AB: [(f64, f64); 5] = [(1.0, 0.5), (1.0, 2.0), (1.0, 1.0), (3.0, 1.0), (2.0, 0.5)];

fn config(rotation: bool, closed: bool, prune: bool) -> AbPlConfig {
    AbPlConfig {
        rotation,
        closed,
        prune,
        ..AbPlConfig::default()
    }
}

/// Assert that the pruned and the full program give bit-identical results.
fn assert_identical(c1: &FdMatrix, c2: &FdMatrix, a: f64, b: f64, rotation: bool, closed: bool) {
    let full = ab_elastic_match_pl_with(c1, c2, a, b, &config(rotation, closed, false)).unwrap();
    let pruned = ab_elastic_match_pl_with(c1, c2, a, b, &config(rotation, closed, true)).unwrap();
    let ctx = format!("(a, b) = ({a}, {b}), rotation = {rotation}, closed = {closed}");
    assert_eq!(
        full.distance.to_bits(),
        pruned.distance.to_bits(),
        "distance {ctx}: {} vs {}",
        full.distance,
        pruned.distance
    );
    assert_eq!(
        full.similarity.to_bits(),
        pruned.similarity.to_bits(),
        "similarity {ctx}"
    );
    let bits = |p: &[(f64, f64)]| -> Vec<(u64, u64)> {
        p.iter().map(|&(x, y)| (x.to_bits(), y.to_bits())).collect()
    };
    assert_eq!(bits(&full.path), bits(&pruned.path), "path {ctx}");
    let rbits = |r: &FdMatrix| -> Vec<u64> { r.as_slice().iter().map(|v| v.to_bits()).collect() };
    assert_eq!(
        rbits(&full.rotation),
        rbits(&pruned.rotation),
        "rotation {ctx}"
    );
    assert_eq!(full, pruned, "{ctx}");
}

#[test]
fn default_is_pruned_and_plain_entry_points_agree() {
    assert!(AbPlConfig::default().prune);
    let c1 = turtle(&[0.1, 0.5, -0.2, 0.3], &[1.0, 0.6, 0.9, 0.5]);
    let c2 = turtle(&[-0.3, 0.2, 0.6, -0.1, 0.4], &[0.7, 0.8, 0.4, 0.6, 0.5]);
    for &(a, b) in &AB {
        let plain = ab_elastic_match_pl(&c1, &c2, a, b).unwrap();
        let full = ab_elastic_match_pl_with(&c1, &c2, a, b, &config(false, false, false)).unwrap();
        assert_eq!(plain, full);
    }
}

/// The fixtures of `pl_exact_tests.rs` and `pl_exact_quotient_tests.rs`.
#[test]
fn existing_fixtures_bit_identical() {
    let fixtures = [
        turtle(&[0.1, 0.5, -0.2, 0.3], &[1.0, 0.6, 0.9, 0.5]),
        turtle(&[-0.3, 0.2, 0.6, -0.1, 0.4], &[0.7, 0.8, 0.4, 0.6, 0.5]),
        turtle(&[0.7, -0.6, 0.0], &[0.5, 1.1, 0.8]),
        turtle(&[0.0, 1.2, 2.5, -2.0], &[1.0, 0.7, 0.9, 0.6]),
        turtle(&[0.0, 0.3, 0.6, 0.9, 1.2, 1.5], &[0.4; 6]),
        poly(&[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]]),
        poly(&[[0.0, 0.0], [0.3, 0.0], [1.0, 0.0], [1.0, 1.0]]),
        poly(&[[0.0, 0.0], [2.0, 0.0], [0.5, 1.0]]),
    ];
    for c1 in &fixtures {
        for c2 in &fixtures {
            for &(a, b) in &AB {
                for (rotation, closed) in [(false, false), (true, false), (false, true)] {
                    assert_identical(c1, c2, a, b, rotation, closed);
                }
            }
        }
    }
}

/// Collinear subdivisions (all weights equal: the window collapses to a
/// single slope), scaled copies, repeated directions and right angles (zero
/// cells for λ ≥ 1).
#[test]
fn degenerate_polygons_bit_identical() {
    let base = turtle(&[0.0, 0.8, -0.4], &[1.0, 0.7, 0.9]);
    let sub = turtle(
        &[0.0, 0.0, 0.0, 0.8, 0.8, -0.4, -0.4],
        &[0.25, 0.5, 0.25, 0.3, 0.4, 0.45, 0.45],
    );
    let scaled = turtle(&[0.0, 0.8, -0.4], &[2.0, 1.4, 1.8]);
    let square = turtle(&[0.0, PI / 2.0, PI, -PI / 2.0], &[1.0; 4]);
    let zigzag = turtle(&[0.5, -0.5, 0.5, -0.5, 0.5], &[0.6; 5]);
    let line = turtle(&[0.2; 5], &[0.3, 0.6, 0.2, 0.5, 0.4]);
    let all = [base, sub, scaled, square, zigzag, line];
    for c1 in &all {
        for c2 in &all {
            for &(a, b) in &AB {
                for (rotation, closed) in [(false, false), (false, true), (true, true)] {
                    assert_identical(c1, c2, a, b, rotation, closed);
                }
            }
        }
    }
}

/// Polygon whose middle segment has length `tiny`; with `collinear` every
/// second segment continues in the same direction (subdivision vertices).
fn poly_with_tiny_segment(rng: &mut StdRng, n: usize, tiny: f64, collinear: bool) -> FdMatrix {
    let mut angles = Vec::with_capacity(n);
    let mut lengths = Vec::with_capacity(n);
    let mut ang: f64 = rng.gen_range(-1.0..1.0);
    for k in 0..n {
        if !(collinear && k % 2 == 1) {
            ang += rng.gen_range(-0.8..0.8);
        }
        angles.push(ang);
        lengths.push(if k == n / 2 {
            tiny
        } else {
            rng.gen_range(0.2..1.2)
        });
    }
    turtle(&angles, &lengths)
}

/// Very short segments, from well resolved (pruned) down to rounding level
/// (below `PRUNE_MIN_REL_LENGTH`: solved without pruning, where the
/// theorem's strict improvement can be smaller than one ulp of `S`).
#[test]
fn short_segments_bit_identical() {
    for e in [3, 6, 9, 12, 14, 16] {
        let tiny = 10f64.powi(-e);
        for seed in 0..40u64 {
            let mut rng = StdRng::seed_from_u64(9600 + seed);
            let (n1, n2) = (rng.gen_range(3..9), rng.gen_range(3..9));
            let collinear = seed % 2 == 0;
            let c1 = poly_with_tiny_segment(&mut rng, n1, tiny, collinear);
            let c2 = poly_with_tiny_segment(&mut rng, n2, 0.5, collinear);
            let (a, b) = AB[seed as usize % AB.len()];
            assert_identical(&c1, &c2, a, b, false, false);
            assert_identical(&c2, &c1, a, b, false, false);
            if seed % 5 == 0 {
                assert_identical(&c1, &c2, a, b, false, true);
            }
        }
    }
}

#[test]
fn random_open_planar_bit_identical() {
    for seed in 0..60u64 {
        let mut rng = StdRng::seed_from_u64(9700 + seed);
        let (n1, n2) = (rng.gen_range(2..13), rng.gen_range(2..13));
        let spread = [0.2, 0.6, 1.5][seed as usize % 3];
        let c1 = random_poly(&mut rng, 2, n1, spread);
        let c2 = random_poly(&mut rng, 2, n2, spread);
        for &(a, b) in &AB {
            assert_identical(&c1, &c2, a, b, false, false);
        }
    }
}

#[test]
fn random_closed_and_rotation_bit_identical() {
    for seed in 0..16u64 {
        let mut rng = StdRng::seed_from_u64(9800 + seed);
        let (n1, n2) = (rng.gen_range(3..8), rng.gen_range(3..8));
        let spread = [0.4, 1.0][seed as usize % 2];
        let c1 = random_poly(&mut rng, 2, n1, spread);
        let c2 = random_poly(&mut rng, 2, n2, spread);
        let (a, b) = AB[seed as usize % AB.len()];
        assert_identical(&c1, &c2, a, b, true, false);
        assert_identical(&c1, &c2, a, b, false, true);
        if seed % 4 == 0 {
            assert_identical(&c1, &c2, a, b, true, true);
        }
    }
}

#[test]
fn random_space_curves_bit_identical() {
    for seed in 0..24u64 {
        let mut rng = StdRng::seed_from_u64(9900 + seed);
        let (n1, n2) = (rng.gen_range(2..10), rng.gen_range(2..10));
        let c1 = random_poly(&mut rng, 3, n1, 0.7);
        let c2 = random_poly(&mut rng, 3, n2, 0.7);
        for &(a, b) in &AB {
            assert_identical(&c1, &c2, a, b, false, false);
        }
        let (a, b) = AB[seed as usize % AB.len()];
        assert_identical(&c1, &c2, a, b, false, true);
        if seed % 6 == 0 {
            assert_identical(&c1, &c2, a, b, true, false);
        }
    }
}

/// Wall-clock comparison of the pruned and the full program (release build:
/// `cargo test --release -p fdars-core --lib pl_prune_timing -- --ignored
/// --nocapture`)
///
/// Recorded 2026-12-16 (open, N = 10/20/40/80: 1.3×/3.7×/5.6×/7.7×; N = 160,
/// run once: 215 s → 19.3 s, 11.1×; closed N = 8/16: 3.3×/2.0×).
#[test]
#[ignore = "timing diagnostic"]
fn pl_prune_timing() {
    use std::time::Instant;
    let time = |c1: &FdMatrix, c2: &FdMatrix, cfg: &AbPlConfig, reps: usize| -> (f64, f64) {
        let t = Instant::now();
        let mut d = 0.0;
        for _ in 0..reps {
            d = ab_elastic_match_pl_with(c1, c2, 1.0, 0.5, cfg)
                .unwrap()
                .distance;
        }
        (t.elapsed().as_secs_f64() / reps as f64, d)
    };
    for &(n, reps, closed) in &[
        (10, 50, false),
        (20, 20, false),
        (40, 5, false),
        (80, 2, false),
        (8, 5, true),
        (16, 1, true),
    ] {
        let mut rng = StdRng::seed_from_u64(97 + n as u64);
        let c1 = random_poly(&mut rng, 2, n, 0.5);
        let c2 = random_poly(&mut rng, 2, n, 0.5);
        let (tf, df) = time(&c1, &c2, &config(false, closed, false), reps);
        let (tp, dp) = time(&c1, &c2, &config(false, closed, true), reps);
        assert_eq!(df.to_bits(), dp.to_bits());
        println!(
            "N = {n:4} closed = {closed:5}: full {:10.3} ms, pruned {:10.3} ms, speed-up {:6.2}x",
            tf * 1e3,
            tp * 1e3,
            tf / tp
        );
    }
}
