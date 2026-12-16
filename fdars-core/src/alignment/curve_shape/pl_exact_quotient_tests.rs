//! Tests of the rotation quotient and closed piecewise-linear curves of the
//! exact `(a, b)` elastic distance (GH #91).

use super::*;
use crate::test_helpers::ValuePin;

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

fn poly_a() -> FdMatrix {
    turtle(&[0.1, 0.5, -0.2, 0.3], &[1.0, 0.6, 0.9, 0.5])
}
fn poly_b() -> FdMatrix {
    turtle(&[-0.3, 0.2, 0.6, -0.1, 0.4], &[0.7, 0.8, 0.4, 0.6, 0.5])
}
fn poly_c() -> FdMatrix {
    turtle(&[0.7, -0.6, 0.0], &[0.5, 1.1, 0.8])
}

const AB: [(f64, f64); 5] = [(1.0, 0.5), (1.0, 2.0), (1.0, 1.0), (3.0, 1.0), (2.0, 0.5)];

fn default_outputs() -> ValuePin {
    let mut pin = ValuePin::new();
    for &(a, b) in &AB {
        for (c1, c2) in [
            (poly_a(), poly_b()),
            (poly_c(), poly_a()),
            (poly_b(), poly_c()),
        ] {
            let r = ab_elastic_match_pl(&c1, &c2, a, b).unwrap();
            pin.push(&[r.distance, r.similarity, r.length1, r.length2]);
            let flat: Vec<f64> = r.path.iter().flat_map(|&(x, y)| [x, y]).collect();
            pin.push(&flat);
        }
    }
    pin
}

/// Default-path outputs recorded on 837a5bde (before the GH #91 options).
#[test]
fn default_path_unchanged() {
    default_outputs().assert_close(DEFAULT_PIN, 1e-12, "pl exact default path");
}

#[test]
fn with_default_config_equals_plain() {
    for &(a, b) in &AB {
        for (c1, c2) in [(poly_a(), poly_b()), (poly_c(), poly_a())] {
            let plain = ab_elastic_match_pl(&c1, &c2, a, b).unwrap();
            let with = ab_elastic_match_pl_with(&c1, &c2, a, b, &AbPlConfig::default()).unwrap();
            assert_eq!(plain, with);
            assert_eq!(plain.rotation, rot(0.0));
            assert_eq!((plain.start1, plain.start2), (0, 0));
        }
    }
}

// ─── Helpers ────────────────────────────────────────────────────────────────

fn rot(phi: f64) -> FdMatrix {
    let (s, c) = phi.sin_cos();
    FdMatrix::from_column_major(vec![c, s, -s, c], 2, 2).unwrap()
}

/// `R · c` for a `d × d` matrix `R`.
fn apply(r: &FdMatrix, c: &FdMatrix) -> FdMatrix {
    let (d, n) = c.shape();
    let mut out = FdMatrix::zeros(d, n);
    for j in 0..n {
        for a in 0..d {
            out[(a, j)] = (0..d).map(|k| r[(a, k)] * c[(k, j)]).sum();
        }
    }
    out
}

/// Cyclic relabelling: vertex `k` of the result is vertex `k + shift` of `c`.
fn relabel(c: &FdMatrix, shift: usize) -> FdMatrix {
    let (d, n) = c.shape();
    let mut out = FdMatrix::zeros(d, n);
    for j in 0..n {
        for k in 0..d {
            out[(k, j)] = c[(k, (j + shift) % n)];
        }
    }
    out
}

/// Insert vertices at fractions `fr` of every segment (closing one included if `closed`).
fn subdivide(c: &FdMatrix, fr: &[f64], closed: bool) -> FdMatrix {
    let (d, n) = c.shape();
    let ends = if closed { n } else { n - 1 };
    let mut cols: Vec<Vec<f64>> = Vec::new();
    for j in 0..n {
        cols.push((0..d).map(|k| c[(k, j)]).collect());
        if j < ends {
            let nx = (j + 1) % n;
            for &f in fr {
                cols.push(
                    (0..d)
                        .map(|k| c[(k, j)] + f * (c[(k, nx)] - c[(k, j)]))
                        .collect(),
                );
            }
        }
    }
    let data: Vec<f64> = cols.concat();
    FdMatrix::from_column_major(data, d, cols.len()).unwrap()
}

fn cfg(rotation: bool, closed: bool) -> AbPlConfig {
    AbPlConfig {
        rotation,
        closed,
        ..AbPlConfig::default()
    }
}

fn angle_of(r: &FdMatrix) -> f64 {
    r[(1, 0)].atan2(r[(0, 0)])
}

fn wrap(x: f64) -> f64 {
    (x + std::f64::consts::PI).rem_euclid(std::f64::consts::TAU) - std::f64::consts::PI
}

/// Closed test polygons (no repeated first vertex), irregular, no symmetry.
fn closed_a() -> FdMatrix {
    poly(&[[0.0, 0.0], [1.4, -0.1], [1.9, 0.8], [1.0, 1.5], [0.1, 1.1]])
}
fn closed_b() -> FdMatrix {
    poly(&[
        [0.0, 0.1],
        [0.8, -0.2],
        [1.6, 0.1],
        [1.8, 0.9],
        [0.9, 1.6],
        [-0.1, 0.9],
    ])
}

// ─── Rotation quotient (planar) ─────────────────────────────────────────────

#[test]
fn planar_rotation_invariance_and_recovery() {
    let rcfg = cfg(true, false);
    for &(a, b) in &AB {
        for c in [poly_a(), poly_b()] {
            for phi in [0.4, 2.5, -1.9] {
                let r = ab_elastic_match_pl_with(&c, &apply(&rot(phi), &c), a, b, &rcfg).unwrap();
                assert!(r.distance < 1e-6, "a={a} b={b} φ={phi}: {}", r.distance);
                assert!(
                    wrap(angle_of(&r.rotation) + phi).abs() < 1e-6,
                    "rotation {} vs {}",
                    angle_of(&r.rotation),
                    -phi
                );
            }
        }
        let d0 = ab_elastic_distance_pl_with(&poly_a(), &poly_b(), a, b, &rcfg).unwrap();
        let plain = ab_elastic_distance_pl(&poly_a(), &poly_b(), a, b).unwrap();
        assert!(d0 <= plain, "a={a} b={b}: {d0} > {plain}");
        for phi in [0.7, -2.2, 3.0] {
            let rb = apply(&rot(phi), &poly_b());
            let d = ab_elastic_distance_pl_with(&poly_a(), &rb, a, b, &rcfg).unwrap();
            assert!((d - d0).abs() < 1e-6, "a={a} b={b} φ={phi}: {d} vs {d0}");
            let ra = apply(&rot(-phi), &poly_a());
            let ds = ab_elastic_distance_pl_with(&rb, &ra, a, b, &rcfg).unwrap();
            assert!((ds - d0).abs() < 1e-6, "symmetry a={a} b={b}: {ds} vs {d0}");
        }
    }
}

#[test]
fn planar_rotation_search_matches_a_dense_angle_scan() {
    // independent check of the global 1-D search: 1440 exact evaluations
    for &(a, b) in &[(1.0, 0.5), (1.0, 1.0), (3.0, 1.0)] {
        for (c1, c2) in [(poly_a(), poly_b()), (poly_c(), poly_b())] {
            let r = ab_elastic_match_pl_with(&c1, &c2, a, b, &cfg(true, false)).unwrap();
            // the reported rotation reproduces the reported distance
            let again = ab_elastic_distance_pl(&c1, &apply(&r.rotation, &c2), a, b).unwrap();
            assert!((again - r.distance).abs() < 1e-12);
            let scan = (0..1440)
                .map(|k| {
                    let phi = std::f64::consts::TAU * k as f64 / 1440.0;
                    ab_elastic_distance_pl(&c1, &apply(&rot(phi), &c2), a, b).unwrap()
                })
                .fold(f64::INFINITY, f64::min);
            assert!(
                r.distance <= scan + 1e-12,
                "a={a} b={b}: {} > {scan}",
                r.distance
            );
            assert!(
                scan - r.distance < 1e-3 * scan,
                "a={a} b={b}: {} vs {scan}",
                r.distance
            );
        }
    }
}

// ─── Rotation quotient (space curves) ───────────────────────────────────────

fn rot3(axis: [f64; 3], angle: f64) -> FdMatrix {
    let n = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
    let (x, y, z) = (axis[0] / n, axis[1] / n, axis[2] / n);
    let (s, c) = angle.sin_cos();
    let t = 1.0 - c;
    let rows = [
        [t * x * x + c, t * x * y - s * z, t * x * z + s * y],
        [t * x * y + s * z, t * y * y + c, t * y * z - s * x],
        [t * x * z - s * y, t * y * z + s * x, t * z * z + c],
    ];
    let mut r = FdMatrix::zeros(3, 3);
    for (i, row) in rows.iter().enumerate() {
        for (j, &v) in row.iter().enumerate() {
            r[(i, j)] = v;
        }
    }
    r
}

fn poly3(pts: &[[f64; 3]]) -> FdMatrix {
    let mut out = FdMatrix::zeros(3, pts.len());
    for (j, p) in pts.iter().enumerate() {
        for k in 0..3 {
            out[(k, j)] = p[k];
        }
    }
    out
}

#[test]
fn space_rotation_invariance() {
    let c1 = poly3(&[
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.1],
        [1.3, 0.8, 0.3],
        [1.1, 1.5, 1.0],
        [0.4, 1.9, 1.4],
    ]);
    let c2 = poly3(&[
        [0.0, 0.0, 0.0],
        [0.8, 0.3, 0.0],
        [1.2, 1.1, 0.6],
        [0.8, 1.9, 1.3],
    ]);
    let rcfg = cfg(true, false);
    for &(a, b) in &AB {
        let d0 = ab_elastic_distance_pl_with(&c1, &c2, a, b, &rcfg).unwrap();
        assert!(d0 <= ab_elastic_distance_pl(&c1, &c2, a, b).unwrap());
        for (axis, ang) in [([1.0, 2.0, 3.0], 0.6), ([-1.0, 0.5, 0.2], 2.4)] {
            let o = rot3(axis, ang);
            let r = ab_elastic_match_pl_with(&c1, &apply(&o, &c1), a, b, &rcfg).unwrap();
            assert!(r.distance < 1e-6, "a={a} b={b}: {}", r.distance);
            // R O = I
            let ro = apply(&r.rotation, &o);
            for i in 0..3 {
                for j in 0..3 {
                    let e = if i == j { 1.0 } else { 0.0 };
                    assert!((ro[(i, j)] - e).abs() < 1e-6);
                }
            }
            let d = ab_elastic_distance_pl_with(&c1, &apply(&o, &c2), a, b, &rcfg).unwrap();
            assert!((d - d0).abs() < 1e-6, "a={a} b={b}: {d} vs {d0}");
        }
    }
}

// ─── Closed polygons ────────────────────────────────────────────────────────

#[test]
fn closed_start_point_invariance_identity_and_symmetry() {
    let (c1, c2) = (closed_a(), closed_b());
    for rotation in [false, true] {
        let ccfg = cfg(rotation, true);
        for &(a, b) in &AB {
            let d0 = ab_elastic_distance_pl_with(&c1, &c2, a, b, &ccfg).unwrap();
            assert!(d0 > 0.0);
            for s1 in 0..c1.ncols() {
                for s2 in [1, 4] {
                    let d = ab_elastic_distance_pl_with(
                        &relabel(&c1, s1),
                        &relabel(&c2, s2),
                        a,
                        b,
                        &ccfg,
                    )
                    .unwrap();
                    assert!(
                        (d - d0).abs() < 1e-12,
                        "rot={rotation} a={a} b={b}: {d} vs {d0}"
                    );
                }
            }
            // repeating the first vertex (sampling convention) changes nothing
            let rep = subdivide(&c2, &[], false);
            let mut pts: Vec<f64> = rep.as_slice().to_vec();
            pts.extend_from_slice(&[c2[(0, 0)], c2[(1, 0)]]);
            let c2r = FdMatrix::from_column_major(pts, 2, c2.ncols() + 1).unwrap();
            let dr = ab_elastic_distance_pl_with(&c1, &c2r, a, b, &ccfg).unwrap();
            assert!(
                (dr - d0).abs() < 1e-12,
                "repeated first vertex: {dr} vs {d0}"
            );
            // symmetry and identity
            let ds = ab_elastic_distance_pl_with(&c2, &c1, a, b, &ccfg).unwrap();
            assert!((ds - d0).abs() < 1e-12, "symmetry: {ds} vs {d0}");
            let di = ab_elastic_distance_pl_with(&c1, &relabel(&c1, 3), a, b, &ccfg).unwrap();
            assert!(di < 1e-7, "identity: {di}");
        }
    }
}

#[test]
fn closed_reports_the_cut_and_never_exceeds_the_open_distance() {
    for &(a, b) in &AB {
        let (c1, c2) = (closed_a(), relabel(&closed_a(), 2));
        let r = ab_elastic_match_pl_with(&c1, &c2, a, b, &cfg(false, true)).unwrap();
        assert!(r.distance < 1e-7);
        // vertex k of c2 is vertex k + 2 of c1
        assert_eq!(r.start1, (r.start2 + 2) % 5);
        // the open match of the explicitly closed polygons is the (0, 0) cut
        let close = |c: &FdMatrix| subdivide(&relabel(c, 0), &[], false);
        let (x, y) = (closed_a(), closed_b());
        let mut px = close(&x).as_slice().to_vec();
        px.extend_from_slice(&[x[(0, 0)], x[(1, 0)]]);
        let mut py = close(&y).as_slice().to_vec();
        py.extend_from_slice(&[y[(0, 0)], y[(1, 0)]]);
        let (xo, yo) = (
            FdMatrix::from_column_major(px, 2, x.ncols() + 1).unwrap(),
            FdMatrix::from_column_major(py, 2, y.ncols() + 1).unwrap(),
        );
        let open = ab_elastic_distance_pl(&xo, &yo, a, b).unwrap();
        let closed = ab_elastic_distance_pl_with(&x, &y, a, b, &cfg(false, true)).unwrap();
        assert!(closed <= open, "a={a} b={b}: {closed} > {open}");
        let rc = ab_elastic_match_pl_with(&x, &y, a, b, &cfg(true, true)).unwrap();
        assert!(rc.distance <= closed, "a={a} b={b}");
        assert_eq!(rc.path[0], (0.0, 0.0));
        assert_eq!(*rc.path.last().unwrap(), (1.0, 1.0));
    }
}

#[test]
fn closed_cut_points_inside_segments_do_not_help() {
    // Subdividing the segments adds interior points of the original segments
    // as candidate starting points (the curves themselves are unchanged): if
    // the vertex-cut search missed a better start inside a segment, the
    // subdivided distance would be smaller.
    let (c1, c2) = (closed_a(), closed_b());
    for &(a, b) in &AB {
        let ccfg = cfg(false, true);
        let d0 = ab_elastic_distance_pl_with(&c1, &c2, a, b, &ccfg).unwrap();
        for fr in [&[0.5][..], &[0.2, 0.45, 0.7][..]] {
            let d = ab_elastic_distance_pl_with(
                &subdivide(&c1, fr, true),
                &subdivide(&c2, fr, true),
                a,
                b,
                &ccfg,
            )
            .unwrap();
            assert!((d - d0).abs() < 1e-7, "a={a} b={b} {fr:?}: {d} vs {d0}");
        }
    }
}

#[test]
fn closed_rotation_invariance() {
    let rcfg = cfg(true, true);
    for &(a, b) in &AB {
        let d0 = ab_elastic_distance_pl_with(&closed_a(), &closed_b(), a, b, &rcfg).unwrap();
        for (phi, shift) in [(0.9, 1), (-2.6, 4)] {
            let o = rot(phi);
            let self_d = ab_elastic_distance_pl_with(
                &closed_a(),
                &relabel(&apply(&o, &closed_a()), shift),
                a,
                b,
                &rcfg,
            )
            .unwrap();
            assert!(self_d < 1e-6, "a={a} b={b}: {self_d}");
            let d = ab_elastic_distance_pl_with(
                &closed_a(),
                &relabel(&apply(&o, &closed_b()), shift),
                a,
                b,
                &rcfg,
            )
            .unwrap();
            assert!((d - d0).abs() < 1e-6, "a={a} b={b}: {d} vs {d0}");
        }
    }
}

// ─── Against the F-transform DP of curve_shape ──────────────────────────────

/// `m` samples uniform in arc length (closed: along the closed polygon, last = first).
fn sample(c: &FdMatrix, m: usize, closed: bool) -> FdMatrix {
    let n = c.ncols();
    let ends = if closed { n } else { n - 1 };
    let segs: Vec<([f64; 2], [f64; 2], f64)> = (0..ends)
        .map(|j| {
            let p = [c[(0, j)], c[(1, j)]];
            let q = [c[(0, (j + 1) % n)], c[(1, (j + 1) % n)]];
            (p, q, (q[0] - p[0]).hypot(q[1] - p[1]))
        })
        .collect();
    let total: f64 = segs.iter().map(|s| s.2).sum();
    let mut out = FdMatrix::zeros(2, m);
    for k in 0..m {
        let mut s = total * k as f64 / (m - 1) as f64;
        let mut pt = segs[ends - 1].1;
        for &(p, q, l) in &segs {
            if s <= l {
                let f = s / l;
                pt = [p[0] + f * (q[0] - p[0]), p[1] + f * (q[1] - p[1])];
                break;
            }
            s -= l;
        }
        out[(0, k)] = pt[0];
        out[(1, k)] = pt[1];
    }
    if closed {
        out[(0, m - 1)] = out[(0, 0)];
        out[(1, m - 1)] = out[(1, 0)];
    }
    out
}

/// Relative gaps `(d_DP − d_PL)/d_PL` over `ms` for one configuration. For
/// closed curves both polygons are sampled from the starting vertices of the
/// exact optimal cut and, unless `seed_search`, the DP keeps that seed (an
/// upper bound of the seed-searched closed DP; one DP per run).
fn dp_gaps(
    c1: &FdMatrix,
    c2: &FdMatrix,
    (a, b): (f64, f64),
    (rotation, closed, seed_search): (bool, bool, bool),
    ms: &[usize],
) -> Vec<f64> {
    let r = ab_elastic_match_pl_with(c1, c2, a, b, &cfg(rotation, closed)).unwrap();
    let (x, y) = if closed {
        (relabel(c1, r.start1), relabel(c2, r.start2))
    } else {
        (c1.clone(), c2.clone())
    };
    let dcfg = CurveShapeConfig {
        metric: CurveShapeMetric::Elastic { a, b },
        rotation,
        closed,
        seed_search,
        scale: false,
        // A polygon's SRVF is piecewise constant, the legacy DP's edge-cost
        // model; the default piecewise-linear cost (GH #102) additionally
        // smooths the rounded corners and dips further below the exact value
        // at small m (see `pl_exact_tests::exact_lower_bounds_the_curve_shape_dp_and_is_approached`).
        warp_optim: crate::alignment::WarpOptimConfig::legacy(),
        ..CurveShapeConfig::default()
    };
    ms.iter()
        .map(|&m| {
            let d = curve_shape_distance(&sample(&x, m, closed), &sample(&y, m, closed), &dcfg)
                .unwrap();
            (d - r.distance) / r.distance
        })
        .collect()
}

#[test]
fn rotation_and_closed_variants_lower_bound_the_curve_shape_dp() {
    // As in pl_exact_tests: the sampled polygons' transforms round the corners
    // (O(1/m), may push the DP slightly below the exact value; shrinking with
    // m), and the remaining gap is the DP slope-quantisation floor.
    let o = rot(0.8);
    let (rb, rcb) = (apply(&o, &poly_b()), relabel(&apply(&o, &closed_b()), 2));
    for &ab in &[(1.0, 0.5), (1.0, 1.0), (3.0, 1.0)] {
        let gaps = dp_gaps(&poly_a(), &rb, ab, (true, false, true), &[101, 401]);
        assert!(gaps[1].abs() < gaps[0].abs(), "open+rot {ab:?}: {gaps:?}");
        assert!(
            gaps[0] > -0.03 && gaps[1] > -5e-3,
            "open+rot {ab:?}: {gaps:?}"
        );
        assert!(gaps[1] < 0.05, "open+rot {ab:?}: {gaps:?}");
        // The closed test polygons turn by 0.9–1.4 rad at each of their 5–6
        // corners (the open ones by ≤ 0.8 rad at 3–4), so the O(1/m)
        // corner-rounding term (the DP approaches the exact value from below;
        // the same gaps arise with the open DP on the same samples, so this
        // is not a closure-projection effect) dominates at these m. Check the
        // 1/m rate (factor ≤ 0.6 per doubling of the interval count) and
        // that the Richardson extrapolation `2 g(400) − g(200)` of the gap
        // lands within the DP slope floor: in [−1%, 5%).
        for (label, c2, rotation) in [
            ("closed", closed_b(), false),
            ("closed+rot", rcb.clone(), true),
        ] {
            let gaps = dp_gaps(
                &closed_a(),
                &c2,
                ab,
                (rotation, true, false),
                &[101, 201, 401],
            );
            assert!(
                gaps[1].abs() <= 0.6 * gaps[0].abs() && gaps[2].abs() <= 0.6 * gaps[1].abs(),
                "{label} {ab:?}: {gaps:?}"
            );
            let extrapolated = 2.0 * gaps[2] - gaps[1];
            assert!(
                extrapolated > -0.01 && extrapolated < 0.05,
                "{label} {ab:?}: {gaps:?} → {extrapolated}"
            );
        }
    }
}

/// Slow (minutes in release): the seed-searched closed DP. Recorded in
/// release on the development machine for `(a, b) = (1, 1/2)`: relative gaps
/// −4.9%, −2.3%, −1.1%, −0.39% at m = 101, 201, 401, 801 without rotation and
/// +0.44%, −1.3%, −0.40% at m = 101, 201, 401 with rotation — O(1/m)
/// convergence to the exact closed distance.
#[test]
#[ignore = "slow: seed-searched closed DP at m = 401"]
fn closed_variants_against_the_seed_searched_dp() {
    let rcb = relabel(&apply(&rot(0.8), &closed_b()), 2);
    for (rotation, c2) in [(false, closed_b()), (true, rcb)] {
        let gaps = dp_gaps(
            &closed_a(),
            &c2,
            (1.0, 0.5),
            (rotation, true, true),
            &[101, 201, 401],
        );
        assert!(gaps[2].abs() < gaps[0].abs(), "rot={rotation}: {gaps:?}");
        assert!(gaps[2].abs() < 0.015, "rot={rotation}: {gaps:?}");
    }
}

#[test]
fn config_validation() {
    let (c1, c2) = (poly_a(), poly_b());
    let bad = AbPlConfig {
        rotation_grid: 3,
        ..AbPlConfig::default()
    };
    assert!(ab_elastic_match_pl_with(&c1, &c2, 1.0, 1.0, &bad).is_err());
    let bad = AbPlConfig {
        rotation_tol: 0.0,
        ..AbPlConfig::default()
    };
    assert!(bad.validate().is_err());
    let bad = AbPlConfig {
        max_iter: 0,
        ..AbPlConfig::default()
    };
    assert!(bad.validate().is_err());
    assert!(ab_elastic_match_pl_with(&c1, &c2, -1.0, 1.0, &cfg(true, true)).is_err());
    assert!(
        ab_elastic_match_pl_with(&c1, &FdMatrix::zeros(3, 4), 1.0, 1.0, &cfg(true, false)).is_err()
    );
    assert!(matches!(
        ab_elastic_match_pl_with(&c1, &FdMatrix::zeros(2, 3), 1.0, 1.0, &cfg(false, true)),
        Err(FdarError::ComputationFailed { .. })
    ));
}

const DEFAULT_PIN: &[f64] = &[
    9.33715530318321,
    9.33715530318321,
    26.639881448499615,
    6.811250659207267,
    6.896743635171365,
    6.896743635171365,
    4.861323532697222,
    4.983776838875361,
    8.591392597832026,
    8.591392597832026,
    20.909264933105458,
    6.1784975987530135,
    6.217534764463731,
    6.217534764463731,
    4.761335433824693,
    4.5746658142847965,
    8.599890421103703,
    8.599890421103703,
    20.56442987538908,
    5.996244215815676,
    8.515240084183192,
    8.515240084183192,
    6.442269655858878,
    6.052208114109524,
    9.578286246778994,
    9.578286246778994,
    27.282117691726423,
    6.891860022727159,
    9.78900705106259,
    9.78900705106259,
    6.967726789568631,
    6.709838518209775,
    9.334727997651747,
    9.334727997651747,
    23.428343882549058,
    6.445752777176594,
    7.144670223793296,
    7.144670223793296,
    5.1496587424991365,
    5.13751362719201,
    9.496963275444,
    9.496963275444,
    23.835942739154536,
    6.332497797442812,
    8.165030727822534,
    8.165030727822534,
    5.793149113756337,
    5.785478023416391,
    9.505638025689114,
    9.505638025689114,
    27.07490596603678,
    6.867215326554561,
    9.755649603744343,
    9.755649603744343,
    6.939643476590481,
    6.698292698588359,
    9.05282521630113,
    9.05282521630113,
    22.470631413267345,
    6.3500059966288145,
    7.126313040285343,
    7.126313040285343,
    5.1300775787801225,
    5.129035404038313,
    9.159646494631174,
    9.159646494631174,
    22.60273409472848,
    6.215517605382221,
    8.335969820806238,
    8.335969820806238,
    6.035105914203479,
    5.906258603281284,
    9.994179710705879,
    9.994179710705879,
    27.366967783011702,
    6.956251434012599,
    6.871595245234536,
    6.871595245234536,
    4.861288807834558,
    4.977588217017319,
    9.69617118215227,
    9.69617118215227,
    23.99448803850361,
    6.397434463249934,
    6.198262072689355,
    6.198262072689355,
    4.766710384736411,
    4.575580132356695,
    9.76973052830278,
    9.76973052830278,
    24.379217156650387,
    6.241232998904791,
    7.643408419418161,
    7.643408419418161,
    6.095986267218375,
    5.522777524630609,
    9.45990722432795,
    9.45990722432795,
    26.038320071689956,
    6.800746245672033,
    6.0022013979453295,
    6.0022013979453295,
    4.5004451257419795,
    4.461661460597444,
    8.547162733979054,
    8.547162733979054,
    19.83582627886987,
    6.04231231843709,
    6.158354311807698,
    6.158354311807698,
    4.770673150439941,
    4.5703758041161056,
    8.550978856378837,
    8.550978856378837,
    19.862012405941858,
    5.89721016559296,
    7.659305180206055,
    7.659305180206055,
    6.125314038577678,
    5.534296307109831,
];

#[test]
fn space_rotation_search_beats_a_dense_rotation_sample() {
    let c1 = poly3(&[
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.1],
        [1.3, 0.8, 0.3],
        [1.1, 1.5, 1.0],
        [0.4, 1.9, 1.4],
    ]);
    let c2 = poly3(&[
        [0.0, 0.0, 0.0],
        [0.8, 0.3, 0.0],
        [1.2, 1.1, 0.6],
        [0.8, 1.9, 1.3],
    ]);
    for &(a, b) in &AB {
        let r = ab_elastic_match_pl_with(&c1, &c2, a, b, &cfg(true, false)).unwrap();
        let again = ab_elastic_distance_pl(&c1, &apply(&r.rotation, &c2), a, b).unwrap();
        assert!((again - r.distance).abs() < 1e-12);
        // 2000 rotations, independent of the search's start set (axis–angle grid)
        let mut best = f64::INFINITY;
        for k in 0..2000 {
            let u = (k as f64 + 0.5) / 2000.0;
            let axis = [
                (1.0 - (2.0 * u - 1.0).powi(2)).sqrt() * (k as f64 * 2.399_963).cos(),
                (1.0 - (2.0 * u - 1.0).powi(2)).sqrt() * (k as f64 * 2.399_963).sin(),
                2.0 * u - 1.0,
            ];
            let ang = std::f64::consts::PI * ((k * 7919) % 2000) as f64 / 2000.0;
            let d = ab_elastic_distance_pl(&c1, &apply(&rot3(axis, ang), &c2), a, b).unwrap();
            best = best.min(d);
        }
        assert!(
            r.distance <= best + 1e-12,
            "a={a} b={b}: {} > {best}",
            r.distance
        );
    }
}
