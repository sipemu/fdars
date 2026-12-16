//! Sub-sample start-point refinement for closed contours (GH #92).
#![allow(clippy::field_reassign_with_default)]

use super::geometry;
use super::*;
use std::f64::consts::PI;

/// Asymmetric closed contour, parameter in turns. Egg-shaped (dominant
/// `cos a` term) so that it is far from any rotational symmetry: a nearly
/// 3-fold symmetric contour gives the coarse integer seed stride competing
/// start-point basins, which is a limitation of the integer search, not of
/// the sub-sample refinement tested here.
fn contour(u: f64) -> [f64; 2] {
    let a = 2.0 * PI * u;
    let r = 1.0 + 0.3 * a.cos() + 0.12 * (2.0 * a).sin() + 0.08 * (3.0 * a).cos();
    [r * a.cos(), r * a.sin()]
}

/// A periodic warp of the circle parameter (`u ↦ u + 0.05 sin 2πu / π`,
/// strictly increasing).
fn circle_warp(u: f64) -> f64 {
    u + 0.05 * (2.0 * PI * u).sin() / PI
}

/// `m` samples (closed: last = first) of `contour(warp(t) + shift/(m−1))`,
/// rotated by `rot` rad, scaled by `scale` and translated.
fn sampled(m: usize, shift: f64, warp: fn(f64) -> f64, rot: f64, scale: f64) -> FdMatrix {
    let p = (m - 1) as f64;
    let (s, c) = rot.sin_cos();
    let mut b = FdMatrix::zeros(2, m);
    for j in 0..m {
        let u = warp(j as f64 / p) + shift / p;
        let [x, y] = contour(u);
        b[(0, j)] = scale * (c * x - s * y) + 0.7;
        b[(1, j)] = scale * (s * x + c * y) - 1.3;
    }
    b
}

fn ident(u: f64) -> f64 {
    u
}

fn rigid_cfg(refine: bool) -> CurveShapeConfig {
    let mut c = CurveShapeConfig::default();
    c.closed = true;
    c.reparam = false;
    c.seed_refine = refine;
    c
}

fn dp_cfg(refine: bool) -> CurveShapeConfig {
    let mut c = CurveShapeConfig::default();
    c.closed = true;
    c.seed_refine = refine;
    c
}

fn rbfgs_cfg(refine: bool) -> CurveShapeConfig {
    let mut c = dp_cfg(refine);
    c.warp_optim.method = crate::alignment::WarpOptimMethod::Rbfgs;
    c.align_iter = 4;
    c
}

/// Circular distance (samples) between two start-point shifts on `p` samples.
fn circ_dist(a: f64, b: f64, p: f64) -> f64 {
    let d = (a - b).rem_euclid(p);
    d.min(p - d)
}

#[test]
fn shift_frac_integer_matches_shift_closed() {
    let m = 37;
    let b = sampled(m, 0.0, ident, 0.3, 1.0);
    for tau in [0usize, 1, 5, 17, 35] {
        let a = geometry::shift_closed(&b, tau);
        let f = geometry::shift_closed_frac(&b, tau as f64);
        let err = a
            .as_slice()
            .iter()
            .zip(f.as_slice())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0, f64::max);
        assert!(err < 1e-12, "tau {tau}: {err}");
    }
    // closure kept
    let f = geometry::shift_closed_frac(&b, 2.37);
    assert_eq!(f[(0, 0)], f[(0, m - 1)]);
    assert_eq!(f[(1, 0)], f[(1, m - 1)]);
}

/// The periodic spline shift reproduces the analytic curve started `τ`
/// samples later, with 4th-order convergence.
#[test]
fn shift_frac_matches_analytic_and_converges() {
    let err = |m: usize| {
        let b = sampled(m, 0.0, ident, 0.0, 1.0);
        let tau = 0.37;
        // new sample j = old position j − τ = contour at (j − τ)/(m − 1)
        let exact = sampled(m, -tau, ident, 0.0, 1.0);
        let f = geometry::shift_closed_frac(&b, tau);
        f.as_slice()
            .iter()
            .zip(exact.as_slice())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0, f64::max)
    };
    let (e40, e80) = (err(40), err(80));
    eprintln!("spline shift error m=40 {e40:.3e}, m=80 {e80:.3e}");
    assert!(e40 < 1e-3);
    assert!(e80 < e40 / 10.0, "order < 3.3: {e40} -> {e80}");
}

/// Rigid alignment (rotation + scale + start point) of a contour started a
/// fractional number of samples later: the refinement recovers the shift and
/// the distance drops far below the integer-seed distance.
#[test]
fn rigid_fractional_shift_recovered() {
    for m in [30usize, 45, 60] {
        let p = (m - 1) as f64;
        let b1 = sampled(m, 0.0, ident, 0.0, 1.0);
        let shift = 7.37;
        let b2 = sampled(m, shift, ident, 0.8, 2.5);
        let int = curve_shape_align_pair(&b1, &b2, &rigid_cfg(false)).unwrap();
        let fr = curve_shape_align_pair(&b1, &b2, &rigid_cfg(true)).unwrap();
        eprintln!(
            "rigid m={m}: int {:.3e} (seed {}), refined {:.3e} (seed {} + {:.4})",
            int.distance, int.seed, fr.distance, fr.seed, fr.seed_offset
        );
        assert_eq!(int.seed_offset, 0.0);
        assert!(fr.distance <= int.distance);
        assert!(fr.distance < 0.02 * int.distance);
        assert!(fr.seed_offset.abs() < 1.0);
        assert!(circ_dist(fr.seed as f64 + fr.seed_offset, shift, p) < 0.01);
        // the recovered rotation undoes the 0.8 rad rotation
        let ang = fr.rotation[(1, 0)].atan2(fr.rotation[(0, 0)]);
        assert!((ang + 0.8).abs() < 1e-3, "rotation {ang}");
    }
}

/// Warped + fractionally shifted contours: the refined distance is never
/// larger, and strictly smaller with the RBFGS warp optimiser. At these small
/// `m` the residual is dominated by the warp optimiser itself (the same warped
/// contour started at an *integer* shift leaves 0.024–0.045 with RBFGS), so the
/// large relative gains are asserted on the rigid case above, where the
/// start-point offset is the only error source. Measured (m = 30/45/60):
/// DP 0.099/0.038/0.040 → 0.053/0.037/0.040, RBFGS 0.0153/0.0170/0.0147 →
/// 0.0134/0.0096/0.0077.
#[test]
fn warped_fractional_shift_refined() {
    for m in [30usize, 45, 60] {
        let b1 = sampled(m, 0.0, ident, 0.0, 1.0);
        let b2 = sampled(m, 7.37, circle_warp, 0.8, 2.5);
        let dp_int = curve_shape_distance(&b1, &b2, &dp_cfg(false)).unwrap();
        let dp_ref = curve_shape_distance(&b1, &b2, &dp_cfg(true)).unwrap();
        let rb_int = curve_shape_distance(&b1, &b2, &rbfgs_cfg(false)).unwrap();
        let rb_ref = curve_shape_distance(&b1, &b2, &rbfgs_cfg(true)).unwrap();
        eprintln!(
            "warped m={m}: dp {dp_int:.3e} -> {dp_ref:.3e}; rbfgs {rb_int:.3e} -> {rb_ref:.3e}"
        );
        assert!(dp_ref <= dp_int);
        assert!(rb_ref <= rb_int);
        // with RBFGS the start-point component is visible: strict improvement
        assert!(rb_ref < rb_int);
    }
}

/// The refinement only accepts improvements: never larger than the integer
/// search, for integer, near-integer and half-sample shifts.
#[test]
fn refined_never_larger() {
    let m = 41;
    let b1 = sampled(m, 0.0, ident, 0.0, 1.0);
    for shift in [0.0, 3.0, 3.05, 3.5, 3.95, 11.37] {
        for warp in [ident as fn(f64) -> f64, circle_warp] {
            let b2 = sampled(m, shift, warp, -0.4, 1.3);
            for (a, b) in [
                (rigid_cfg(false), rigid_cfg(true)),
                (dp_cfg(false), dp_cfg(true)),
            ] {
                let di = curve_shape_distance(&b1, &b2, &a).unwrap();
                let dr = curve_shape_distance(&b1, &b2, &b).unwrap();
                assert!(dr <= di, "shift {shift}: {dr} > {di}");
            }
        }
    }
}

/// Start-point invariance: the refined distance of a fixed shape pair barely
/// depends on where (between samples) the second contour starts, while the
/// integer search varies by O(h).
#[test]
fn refined_start_point_invariance() {
    let m = 40;
    let b1 = sampled(m, 0.0, ident, 0.0, 1.0);
    let spread = |cfg: &CurveShapeConfig| {
        let d: Vec<f64> = [0.0, 0.37, 3.5, 10.81, 20.2]
            .iter()
            .map(|&s| {
                let b2 = sampled(m, s, ident, 0.5, 1.7);
                curve_shape_distance(&b1, &b2, cfg).unwrap()
            })
            .collect();
        let max = d.iter().copied().fold(0.0, f64::max);
        let min = d.iter().copied().fold(f64::INFINITY, f64::min);
        (min, max)
    };
    let (imin, imax) = spread(&rigid_cfg(false));
    let (rmin, rmax) = spread(&rigid_cfg(true));
    eprintln!("invariance: int [{imin:.3e}, {imax:.3e}] refined [{rmin:.3e}, {rmax:.3e}]");
    assert!(rmax < 1e-3);
    assert!(rmax - rmin < 0.1 * (imax - imin));
}

/// Symmetry d(β1, β2) ≈ d(β2, β1) and identity d(β, β) = 0 with refinement.
#[test]
fn refined_symmetry_and_identity() {
    let m = 45;
    let b1 = sampled(m, 0.0, ident, 0.0, 1.0);
    let b2 = sampled(m, 4.37, circle_warp, 1.1, 0.6);
    for cfg in [rigid_cfg(true), dp_cfg(true), rbfgs_cfg(true)] {
        let d12 = curve_shape_distance(&b1, &b2, &cfg).unwrap();
        let d21 = curve_shape_distance(&b2, &b1, &cfg).unwrap();
        let d11 = curve_shape_distance(&b1, &b1, &cfg).unwrap();
        eprintln!("symmetry: {d12:.4e} vs {d21:.4e}, self {d11:.1e}");
        assert!((d12 - d21).abs() < 0.25 * d12.max(d21) + 1e-6);
        assert!(d11 < 1e-10);
        let a11 = curve_shape_align_pair(&b1, &b1, &cfg).unwrap();
        assert_eq!(a11.seed, 0);
        assert_eq!(a11.seed_offset, 0.0);
    }
}

/// Default behaviour is untouched: `seed_refine` defaults to `false`, and the
/// option is ignored for open curves and without the seed search.
#[test]
fn seed_refine_default_and_ignored_cases() {
    assert!(!CurveShapeConfig::default().seed_refine);
    let m = 41;
    let b1 = sampled(m, 0.0, ident, 0.0, 1.0);
    let b2 = sampled(m, 2.37, circle_warp, 0.3, 1.0);
    let def = curve_shape_align_pair(&b1, &b2, &dp_cfg(false)).unwrap();
    let mut explicit = CurveShapeConfig::default();
    explicit.closed = true;
    assert_eq!(
        def,
        curve_shape_align_pair(&b1, &b2, &explicit).unwrap(),
        "explicit default"
    );
    assert_eq!(def.seed_offset, 0.0);
    // open curves
    let mut open_off = CurveShapeConfig::default();
    let open_a = curve_shape_align_pair(&b1, &b2, &open_off).unwrap();
    open_off.seed_refine = true;
    assert_eq!(open_a, curve_shape_align_pair(&b1, &b2, &open_off).unwrap());
    // closed without seed search
    let mut ns = dp_cfg(false);
    ns.seed_search = false;
    let a = curve_shape_align_pair(&b1, &b2, &ns).unwrap();
    ns.seed_refine = true;
    assert_eq!(a, curve_shape_align_pair(&b1, &b2, &ns).unwrap());
}

/// The refinement flows through the group paths (single seed-search site):
/// distance matrix entries equal pairwise distances, and the Karcher mean of
/// sub-sample-shifted rigid copies has (near-)zero residuals.
#[test]
fn refined_distance_matrix_and_karcher() {
    let m = 40;
    let curves = [
        sampled(m, 0.0, ident, 0.0, 1.0),
        sampled(m, 5.37, ident, 0.9, 1.4),
        sampled(m, 12.71, ident, -0.6, 0.8),
    ];
    let set = curves_to_set(&curves).unwrap();
    let cfg = rigid_cfg(true);
    let dm = curve_shape_self_distance_matrix(&set, &cfg).unwrap();
    let d01 = curve_shape_distance(&curves[0], &curves[1], &cfg).unwrap();
    assert_eq!(dm[(0, 1)], d01);

    let km_int = curve_shape_karcher_mean(&set, &rigid_cfg(false), 10, 1e-6).unwrap();
    let km_ref = curve_shape_karcher_mean(&set, &cfg, 10, 1e-6).unwrap();
    let max = |v: &[f64]| v.iter().copied().fold(0.0, f64::max);
    eprintln!(
        "karcher: int {:?} refined {:?} offsets {:?}",
        km_int.distances, km_ref.distances, km_ref.seed_offsets
    );
    assert!(km_int.seed_offsets.iter().all(|&o| o == 0.0));
    assert!(km_ref.seed_offsets.iter().any(|&o| o != 0.0));
    assert!(max(&km_ref.distances) < 0.1 * max(&km_int.distances));
    let ts = curve_shape_tsrvf(&km_ref, &set).unwrap();
    assert_eq!(ts.seed_offsets.len(), 3);
}

#[test]
fn seed_refine_cheap_when_rigid_integer_exact() {
    // integer shift: refinement keeps (numerically) zero distance
    let m = 33;
    let b1 = sampled(m, 0.0, ident, 0.0, 1.0);
    let b2 = sampled(m, 6.0, ident, 0.2, 1.0);
    let r = curve_shape_align_pair(&b1, &b2, &rigid_cfg(true)).unwrap();
    assert!(r.distance < 1e-6);
    assert!(circ_dist(r.seed as f64 + r.seed_offset, 6.0, (m - 1) as f64) < 1e-2);
}
