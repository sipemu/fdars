//! Rotation quotient and closed curves for the exact piecewise-linear
//! `(a, b)` elastic distance (GH #91, extending [`ab_elastic_match_pl`](super::ab_elastic_match_pl)).
//!
//! * **Rotation** (`SO(d)`): the similarity `S(R)` of `(c1, R c2)` is evaluated
//!   exactly by the PL dynamic program. For planar curves `R = Rot(φ)` and
//!   `S(φ)` is maximised by a global 1-D search (uniform angle grid, then
//!   golden-section refinement of the brackets of the best grid angles). For
//!   `d ≥ 3` the rotation is optimised by alternation: exact PL match →
//!   weighted Kabsch on the matched cell pieces (masses `√(Δs Δt)`, unit
//!   tangents) → exact re-evaluation, accepting improvements only, from
//!   several starts (identity, the Kabsch rotation of the
//!   arc-length-proportional correspondence and, for `d = 3`, quasi-uniform
//!   rotations of it), followed by a compass-search polish.
//! * **Closed curves**: the polygon is closed by the segment from the last
//!   vertex back to the first (dropped when the first vertex is repeated). A
//!   closed matching is a closed monotone path on the torus
//!   `[0, L1) × [0, L2)`; cutting it at a grid vertex `(i, j)` gives an open
//!   matching of the cyclically relabelled polygons, so the distance is the
//!   minimum of the open exact distance over all `N1 · N2` vertex cuts.

use super::pl_exact::{
    indexed_segments, match_pl_open, pl_backtrack, pl_similarity, validate_ab, PlGrid,
};
use super::AbPlMatching;
use crate::error::FdarError;
use crate::iter_maybe_parallel;
use crate::matrix::FdMatrix;
#[cfg(feature = "parallel")]
use rayon::iter::ParallelIterator;

/// Options of [`ab_elastic_match_pl_with`]. The default (`rotation = false`,
/// `closed = false`) is the plain exact distance of [`ab_elastic_match_pl`](super::ab_elastic_match_pl).
///
/// ```
/// use fdars_core::alignment::AbPlConfig;
/// let mut cfg = AbPlConfig::default();
/// cfg.rotation = true; // quotient out SO(d)
/// cfg.closed = true; // closed polygons: search all vertex cuts
/// assert!(cfg.validate().is_ok());
/// ```
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct AbPlConfig {
    /// Quotient out rotations `R ∈ SO(d)` applied to `c2`. Default `false`.
    pub rotation: bool,
    /// Treat both polygons as closed (closing segment last → first vertex)
    /// and minimise over all vertex starting points. Default `false`.
    pub closed: bool,
    /// Rotation search: number of initial rotations (≥ 4) — planar curves:
    /// uniformly spaced angles (default 36, 10° spacing); `d = 3`:
    /// quasi-uniform start rotations of the alternation. Default 36.
    pub rotation_grid: usize,
    /// Rotation search: angular tolerance (radians) of the planar
    /// golden-section refinement and of the `d ≥ 3` compass-search polish
    /// (> 0). Default `1e-8`.
    pub rotation_tol: f64,
    /// `d ≥ 3` rotation search: maximum rounds of the match ↔ Kabsch
    /// alternation per start (≥ 1). Default 20.
    pub max_iter: usize,
    /// Restrict the searchlight sweep of the exact program to the P-segment
    /// slopes admitted by Lahiri–Robinson–Klassen (2015) Theorem 6(3) (see
    /// the `pl_exact` module notes). The result is unchanged — the pruned
    /// slopes provably cannot occur on an optimal matching — only faster;
    /// `false` enumerates every P-segment (reference / diagnostics).
    /// Default `true`.
    pub prune: bool,
}

impl Default for AbPlConfig {
    fn default() -> Self {
        Self {
            rotation: false,
            closed: false,
            rotation_grid: 36,
            rotation_tol: 1e-8,
            max_iter: 20,
            prune: true,
        }
    }
}

impl AbPlConfig {
    /// Check the numeric options.
    ///
    /// # Errors
    /// [`FdarError::InvalidParameter`] if `rotation_grid < 4`, `rotation_tol`
    /// is not finite and positive, or `max_iter == 0`.
    pub fn validate(&self) -> Result<(), FdarError> {
        if self.rotation_grid < 4 {
            return Err(FdarError::InvalidParameter {
                parameter: "rotation_grid",
                message: format!("must be >= 4, got {}", self.rotation_grid),
            });
        }
        if !(self.rotation_tol.is_finite() && self.rotation_tol > 0.0) {
            return Err(FdarError::InvalidParameter {
                parameter: "rotation_tol",
                message: format!("must be finite and > 0, got {}", self.rotation_tol),
            });
        }
        if self.max_iter == 0 {
            return Err(FdarError::InvalidParameter {
                parameter: "max_iter",
                message: "must be >= 1".to_string(),
            });
        }
        Ok(())
    }
}

/// The two segment lists (with the input vertex index each segment starts at).
struct Problem {
    s1: Vec<Vec<f64>>,
    s2: Vec<Vec<f64>>,
    start1: Vec<usize>,
    start2: Vec<usize>,
    lam: f64,
    closed: bool,
    prune: bool,
}

/// Best similarity for one rotation, with the vertex cut that attains it.
#[derive(Debug, Clone, Copy)]
struct Eval {
    sim: f64,
    cut: (usize, usize),
}

/// Cyclic relabelling `v[k..] ++ v[..k]`.
fn cycled(v: &[Vec<f64>], k: usize) -> Vec<Vec<f64>> {
    v[k..].iter().chain(&v[..k]).cloned().collect()
}

impl Problem {
    fn grid(&self, r: Option<&FdMatrix>, (i, j): (usize, usize)) -> PlGrid {
        let g = if (i, j) == (0, 0) {
            PlGrid::from_segments(&self.s1, &self.s2, r, self.lam)
        } else {
            PlGrid::from_segments(&cycled(&self.s1, i), &cycled(&self.s2, j), r, self.lam)
        };
        g.with_prune(self.prune)
    }

    /// Exact similarity of `(c1, R c2)` (maximised over the vertex cuts if closed).
    fn eval(&self, r: Option<&FdMatrix>) -> Eval {
        if !self.closed {
            return Eval {
                sim: pl_similarity(&self.grid(r, (0, 0))),
                cut: (0, 0),
            };
        }
        let (n1, n2) = (self.s1.len(), self.s2.len());
        let sims: Vec<f64> = iter_maybe_parallel!(0..n1 * n2)
            .map(|k| pl_similarity(&self.grid(r, (k % n1, k / n1))))
            .collect();
        // deterministic: first maximiser in (j, i) order
        let mut best = Eval {
            sim: f64::NEG_INFINITY,
            cut: (0, 0),
        };
        for (k, &s) in sims.iter().enumerate() {
            if s > best.sim {
                best = Eval {
                    sim: s,
                    cut: (k % n1, k / n1),
                };
            }
        }
        best
    }

    /// Similarity, optimal normalised matching path (arc length measured
    /// from the cut) and lengths `(L1, L2)`.
    fn path(
        &self,
        r: Option<&FdMatrix>,
        cut: (usize, usize),
    ) -> (f64, Vec<(f64, f64)>, (f64, f64)) {
        pl_backtrack(&self.grid(r, cut))
    }
}

fn rot2(phi: f64) -> FdMatrix {
    let (s, c) = phi.sin_cos();
    FdMatrix::from_column_major(vec![c, s, -s, c], 2, 2).expect("2 x 2")
}

/// Golden-section maximisation of `f` on `[lo, hi]` to width `tol`.
fn golden_max(f: &impl Fn(f64) -> f64, mut lo: f64, mut hi: f64, tol: f64) -> (f64, f64) {
    let g = 0.5 * (5f64.sqrt() - 1.0);
    let mut x1 = hi - g * (hi - lo);
    let mut x2 = lo + g * (hi - lo);
    let (mut f1, mut f2) = (f(x1), f(x2));
    while hi - lo > tol {
        if f1 >= f2 {
            hi = x2;
            x2 = x1;
            f2 = f1;
            x1 = hi - g * (hi - lo);
            f1 = f(x1);
        } else {
            lo = x1;
            x1 = x2;
            f1 = f2;
            x2 = lo + g * (hi - lo);
            f2 = f(x2);
        }
    }
    if f1 >= f2 {
        (x1, f1)
    } else {
        (x2, f2)
    }
}

/// Planar rotation search: grid over `[0, 2π)` (angle 0 = identity included,
/// so the result never falls below the non-rotated similarity), then
/// golden-section refinement of the brackets of the three best grid angles.
fn search_planar(p: &Problem, cfg: &AbPlConfig) -> (FdMatrix, Eval) {
    let k = cfg.rotation_grid;
    let step = std::f64::consts::TAU / k as f64;
    let mut grid: Vec<(f64, Eval)> = (0..k)
        .map(|i| {
            let phi = step * i as f64;
            (phi, p.eval(Some(&rot2(phi))))
        })
        .collect();
    let (mut best_phi, mut best) = grid[0];
    for &(phi, e) in &grid {
        if e.sim > best.sim {
            (best_phi, best) = (phi, e);
        }
    }
    grid.sort_by(|x, y| y.1.sim.total_cmp(&x.1.sim));
    let f = |phi: f64| p.eval(Some(&rot2(phi))).sim;
    for &(phi0, _) in grid.iter().take(3) {
        let (phi, _) = golden_max(&f, phi0 - step, phi0 + step, cfg.rotation_tol);
        let e = p.eval(Some(&rot2(phi)));
        if e.sim > best.sim {
            (best_phi, best) = (phi, e);
        }
    }
    (rot2(best_phi), best)
}

/// Rotation `argmax_{R ∈ SO(d)} tr(R Aᵀ)` for the cross-covariance `A = Σ m u wᵀ`;
/// `None` if `A` is not finite (overflowing segment lengths).
fn kabsch(a: nalgebra::DMatrix<f64>) -> Option<FdMatrix> {
    let d = a.nrows();
    let svd = crate::linalg::svd_checked(a, true, true, "Kabsch SVD").ok()?;
    let (u, vt) = (svd.u?, svd.v_t?);
    let mut s = nalgebra::DMatrix::<f64>::identity(d, d);
    if (&u * &vt).determinant() < 0.0 {
        s[(d - 1, d - 1)] = -1.0;
    }
    Some(FdMatrix::from_dmatrix(&(u * s * vt)))
}

fn unit(u: &[f64]) -> Vec<f64> {
    let n = u.iter().map(|v| v * v).sum::<f64>().sqrt();
    u.iter().map(|v| v / n).collect()
}

/// Cumulative arc length at the vertices.
fn cum_len(s: &[Vec<f64>]) -> Vec<f64> {
    let mut out = vec![0.0];
    for u in s {
        let l = u.iter().map(|v| v * v).sum::<f64>().sqrt();
        out.push(out[out.len() - 1] + l);
    }
    out
}

/// Cell index of arc length `x` (`x` interior to a cell).
fn cell_of(cum: &[f64], x: f64) -> usize {
    cum.partition_point(|&v| v <= x).clamp(1, cum.len() - 1) - 1
}

/// Cross-covariance `Σ m û_i ŵ_jᵀ` of a matching polyline in normalised arc
/// length of the polygons `s1`, `s2`.
fn cross_cov(s1: &[Vec<f64>], s2: &[Vec<f64>], path: &[(f64, f64)]) -> nalgebra::DMatrix<f64> {
    let d = s1[0].len();
    let (cum1, cum2) = (cum_len(s1), cum_len(s2));
    let (l1, l2) = (cum1[cum1.len() - 1], cum2[cum2.len() - 1]);
    let path: Vec<(f64, f64)> = path.iter().map(|&(x, y)| (x * l1, y * l2)).collect();
    let mut a = nalgebra::DMatrix::<f64>::zeros(d, d);
    for p in path.windows(2) {
        let (dx, dy) = (p[1].0 - p[0].0, p[1].1 - p[0].1);
        if dx <= 0.0 || dy <= 0.0 {
            continue;
        }
        let m = (dx * dy).sqrt();
        let i = cell_of(&cum1, 0.5 * (p[0].0 + p[1].0));
        let j = cell_of(&cum2, 0.5 * (p[0].1 + p[1].1));
        let (u, w) = (unit(&s1[i]), unit(&s2[j]));
        for r in 0..d {
            for c in 0..d {
                a[(r, c)] += m * u[r] * w[c];
            }
        }
    }
    a
}

/// Arc-length-proportional correspondence `s/L1 = t/L2` as a normalised polyline.
fn proportional_path(s1: &[Vec<f64>], s2: &[Vec<f64>]) -> Vec<(f64, f64)> {
    let (cum1, cum2) = (cum_len(s1), cum_len(s2));
    let (l1, l2) = (cum1[cum1.len() - 1], cum2[cum2.len() - 1]);
    let mut u: Vec<f64> = cum1.iter().map(|v| v / l1).collect();
    u.extend(cum2.iter().map(|v| v / l2));
    u.sort_by(f64::total_cmp);
    u.dedup();
    u.iter().map(|&x| (x, x)).collect()
}

/// Alternating match ↔ Kabsch ascent from `r0` (improvements only).
fn ascend(p: &Problem, r0: FdMatrix, max_iter: usize) -> (FdMatrix, Eval) {
    let mut r = r0;
    let mut e = p.eval(Some(&r));
    for _ in 0..max_iter {
        let (_, path, _) = p.path(Some(&r), e.cut);
        let (i, j) = e.cut;
        let a = cross_cov(&cycled(&p.s1, i), &cycled(&p.s2, j), &path);
        let Some(rn) = kabsch(a) else { break };
        let en = p.eval(Some(&rn));
        if en.sim <= e.sim {
            break;
        }
        (r, e) = (rn, en);
    }
    (r, e)
}

/// `n` quasi-uniform rotations of SO(3) (super-Fibonacci spiral of unit
/// quaternions, Alexa, CVPR 2022).
fn so3_spiral(n: usize) -> Vec<FdMatrix> {
    let phi = std::f64::consts::SQRT_2;
    let psi = 1.533_751_168_755_204_3;
    (0..n)
        .map(|i| {
            let s = i as f64 + 0.5;
            let (r, big_r) = ((s / n as f64).sqrt(), (1.0 - s / n as f64).sqrt());
            let (al, be) = (
                std::f64::consts::TAU * s / phi,
                std::f64::consts::TAU * s / psi,
            );
            let (x, y, z, w) = (
                r * al.sin(),
                r * al.cos(),
                big_r * be.sin(),
                big_r * be.cos(),
            );
            let rows = [
                [
                    1.0 - 2.0 * (y * y + z * z),
                    2.0 * (x * y - z * w),
                    2.0 * (x * z + y * w),
                ],
                [
                    2.0 * (x * y + z * w),
                    1.0 - 2.0 * (x * x + z * z),
                    2.0 * (y * z - x * w),
                ],
                [
                    2.0 * (x * z - y * w),
                    2.0 * (y * z + x * w),
                    1.0 - 2.0 * (x * x + y * y),
                ],
            ];
            let mut q = FdMatrix::zeros(3, 3);
            for (a, row) in rows.iter().enumerate() {
                for (b, &v) in row.iter().enumerate() {
                    q[(a, b)] = v;
                }
            }
            q
        })
        .collect()
}

/// `A · B` of two `d × d` matrices.
fn matmul(a: &FdMatrix, b: &FdMatrix) -> FdMatrix {
    let d = a.nrows();
    let mut out = FdMatrix::zeros(d, d);
    for i in 0..d {
        for j in 0..d {
            out[(i, j)] = (0..d).map(|k| a[(i, k)] * b[(k, j)]).sum();
        }
    }
    out
}

/// `d ≥ 3` rotation search. Starts: the identity, the Kabsch rotation `R0`
/// of the arc-length-proportional correspondence and, for `d = 3`, `Q_k R0`
/// for `rotation_grid` quasi-uniform rotations `Q_k` (left multiplication
/// keeps the search equivariant: rotating `c2` by `O` maps every start to
/// `start · Oᵀ`). Each start is improved by the match ↔ Kabsch alternation;
/// the three best are polished.
fn search_alternating(p: &Problem, cfg: &AbPlConfig, d: usize) -> (FdMatrix, Eval) {
    let mut starts = vec![FdMatrix::from_dmatrix(&nalgebra::DMatrix::<f64>::identity(
        d, d,
    ))];
    let a = cross_cov(&p.s1, &p.s2, &proportional_path(&p.s1, &p.s2));
    if let Some(r0) = kabsch(a) {
        if d == 3 {
            starts.extend(so3_spiral(cfg.rotation_grid).iter().map(|q| matmul(q, &r0)));
        }
        starts.push(r0);
    }
    let mut ascended: Vec<(FdMatrix, Eval)> = starts
        .into_iter()
        .map(|r| ascend(p, r, cfg.max_iter))
        .collect();
    // stable: ties keep the start order
    ascended.sort_by(|x, y| y.1.sim.total_cmp(&x.1.sim));
    let mut best: Option<(FdMatrix, Eval)> = None;
    for cand in ascended.into_iter().take(3) {
        let cand = polish(p, cand, cfg.rotation_tol);
        if best.as_ref().map_or(true, |b| cand.1.sim > b.1.sim) {
            best = Some(cand);
        }
    }
    best.expect("at least the identity start")
}

/// `G · R` for the plane rotation `G` by `delta` in coordinates `(i, k)`.
fn givens_left(r: &FdMatrix, i: usize, k: usize, delta: f64) -> FdMatrix {
    let (s, c) = delta.sin_cos();
    let mut out = r.clone();
    for col in 0..r.ncols() {
        let (x, y) = (r[(i, col)], r[(k, col)]);
        out[(i, col)] = c * x - s * y;
        out[(k, col)] = s * x + c * y;
    }
    out
}

/// Derivative-free polish of a `d ≥ 3` rotation: compass search over the
/// plane rotations `G_ik(±δ) R` with `δ` halved down to `tol`, accepting
/// improvements only. The weighted-Kabsch fixed point of the alternation
/// maximises `Σ m cos θ`, which is the exact objective only for `λ = 1`
/// without clipped cells; the polish removes the remaining offset.
fn polish(p: &Problem, (mut r, mut e): (FdMatrix, Eval), tol: f64) -> (FdMatrix, Eval) {
    let d = r.nrows();
    let mut delta = 0.05;
    while delta >= tol {
        let mut improved = false;
        for i in 0..d {
            for k in i + 1..d {
                for sgn in [1.0, -1.0] {
                    let rn = givens_left(&r, i, k, sgn * delta);
                    let en = p.eval(Some(&rn));
                    if en.sim > e.sim {
                        (r, e) = (rn, en);
                        improved = true;
                    }
                }
            }
        }
        if !improved {
            delta *= 0.5;
        }
    }
    (r, e)
}

/// Exact `(a, b)` elastic matching of two piecewise-linear curves with
/// optional rotation quotient and closed curves (GH #91); extends
/// [`ab_elastic_match_pl`](super::ab_elastic_match_pl), which is the `AbPlConfig::default()` case
/// (bit-identical).
///
/// * `rotation = true`: the distance is minimised over `R ∈ SO(d)` applied
///   to `c2` (reported in [`AbPlMatching::rotation`]). Planar curves: global
///   1-D search over the angle (uniform grid of `rotation_grid` angles
///   including 0, golden-section refinement to `rotation_tol` around the
///   three best), every evaluation exact; the result is never worse than the
///   non-rotated distance. `d ≥ 3`: alternating exact match ↔ weighted
///   Kabsch from several starts (the identity, the Procrustes rotation `R0`
///   of the arc-length-proportional correspondence and, for `d = 3`,
///   `rotation_grid` quasi-uniform rotations of `R0`), improvements only,
///   then a compass-search polish of the three best — a multi-start local
///   method, never worse than the non-rotated distance but not certified
///   global.
///   `d = 1`: `SO(1)` is trivial.
/// * `closed = true`: both polygons are closed by the segment from the last
///   vertex back to the first (no extra segment when the first vertex is
///   repeated, the sampling convention of
///   [`CurveShapeConfig::closed`](super::CurveShapeConfig::closed)). The
///   distance is the minimum of the open exact distance over all `N1 · N2`
///   pairs of starting vertices (cuts of the closed matching on the torus at
///   a grid vertex), so it does not depend on the vertex labelling; the cut
///   is reported in [`AbPlMatching::start1`] / [`AbPlMatching::start2`] and
///   [`AbPlMatching::path`] is in the arc length measured from it.
///
/// Cost: `N1 N2` exact problems per rotation evaluation if closed, times
/// about `rotation_grid + 120` evaluations for the planar rotation search.
///
/// # Errors
/// As [`ab_elastic_match_pl`](super::ab_elastic_match_pl), plus [`AbPlConfig::validate`] errors.
///
/// # Example
/// ```
/// use fdars_core::alignment::{ab_elastic_match_pl_with, AbPlConfig};
/// use fdars_core::matrix::FdMatrix;
/// // a closed triangle and the same triangle rotated by 0.7 rad, relabelled
/// let tri = [(0.0, 0.0), (2.0, 0.0), (0.5, 1.0)];
/// let (s, c) = 0.7f64.sin_cos();
/// let rot: Vec<(f64, f64)> = tri.iter().map(|&(x, y)| (c * x - s * y, s * x + c * y)).collect();
/// let flat = |p: &[(f64, f64)]| p.iter().flat_map(|&(x, y)| [x, y]).collect::<Vec<f64>>();
/// let c1 = FdMatrix::from_column_major(flat(&tri), 2, 3).unwrap();
/// let c2 = FdMatrix::from_column_major(flat(&[rot[1], rot[2], rot[0]]), 2, 3).unwrap();
/// let mut cfg = AbPlConfig::default();
/// cfg.rotation = true;
/// cfg.closed = true;
/// let res = ab_elastic_match_pl_with(&c1, &c2, 1.0, 0.5, &cfg).unwrap();
/// assert!(res.distance < 1e-6);
/// assert!((res.rotation[(1, 0)] + s).abs() < 1e-6); // R = Rot(−0.7)
/// // vertex k of c2 is the image of vertex k + 1 of c1: the cut respects it
/// assert_eq!(res.start1, (res.start2 + 1) % 3);
/// ```
#[must_use = "expensive computation whose result should not be discarded"]
pub fn ab_elastic_match_pl_with(
    c1: &FdMatrix,
    c2: &FdMatrix,
    a: f64,
    b: f64,
    cfg: &AbPlConfig,
) -> Result<AbPlMatching, FdarError> {
    cfg.validate()?;
    if !cfg.rotation && !cfg.closed {
        return match_pl_open(c1, c2, a, b, cfg.prune);
    }
    validate_ab(c1, c2, a, b)?;
    let (s1, start1) = indexed_segments(c1, "c1", cfg.closed)?;
    let (s2, start2) = indexed_segments(c2, "c2", cfg.closed)?;
    let p = Problem {
        s1,
        s2,
        start1,
        start2,
        lam: a / (2.0 * b),
        closed: cfg.closed,
        prune: cfg.prune,
    };
    let d = c1.nrows();
    let (r, e) = match (cfg.rotation, d) {
        (true, 2) => {
            let (r, e) = search_planar(&p, cfg);
            (Some(r), e)
        }
        (true, d) if d >= 3 => {
            let (r, e) = search_alternating(&p, cfg, d);
            (Some(r), e)
        }
        _ => (None, p.eval(None)),
    };
    let (sim, path, (l1, l2)) = p.path(r.as_ref(), e.cut);
    let rotation =
        r.unwrap_or_else(|| FdMatrix::from_dmatrix(&nalgebra::DMatrix::<f64>::identity(d, d)));
    Ok(AbPlMatching {
        distance: 2.0 * b * (l1 + l2 - 2.0 * sim).max(0.0).sqrt(),
        similarity: sim,
        length1: l1,
        length2: l2,
        path,
        rotation,
        start1: p.start1[e.cut.0],
        start2: p.start2[e.cut.1],
    })
}

/// Exact `(a, b)` elastic distance between two piecewise-linear curves with
/// the options of [`AbPlConfig`]; the distance of [`ab_elastic_match_pl_with`].
///
/// # Errors
/// As [`ab_elastic_match_pl_with`].
///
/// # Example
/// ```
/// use fdars_core::alignment::{ab_elastic_distance_pl, ab_elastic_distance_pl_with, AbPlConfig};
/// use fdars_core::matrix::FdMatrix;
/// let c1 = FdMatrix::from_column_major(vec![0.0, 0.0, 1.0, 0.0, 1.0, 1.0], 2, 3).unwrap();
/// let c2 = FdMatrix::from_column_major(vec![0.0, 0.0, 0.0, 1.0, -1.0, 1.0], 2, 3).unwrap();
/// let mut cfg = AbPlConfig::default();
/// cfg.rotation = true; // c2 is c1 rotated by 90°
/// assert!(ab_elastic_distance_pl_with(&c1, &c2, 1.0, 1.0, &cfg).unwrap() < 1e-6);
/// assert!(ab_elastic_distance_pl(&c1, &c2, 1.0, 1.0).unwrap() > 0.5);
/// ```
#[must_use = "expensive computation whose result should not be discarded"]
pub fn ab_elastic_distance_pl_with(
    c1: &FdMatrix,
    c2: &FdMatrix,
    a: f64,
    b: f64,
    cfg: &AbPlConfig,
) -> Result<f64, FdarError> {
    ab_elastic_match_pl_with(c1, c2, a, b, cfg).map(|r| r.distance)
}

#[cfg(test)]
mod definition_tests {
    use super::*;

    /// Two sides of the lengths 4 and 2 against two of 1 and 2 (GH #134)
    #[test]
    fn matching_of_two_polygons_by_hand() {
        let s1 = [vec![4.0, 0.0], vec![0.0, 2.0]];
        let s2 = [vec![0.0, 1.0], vec![2.0, 0.0]];
        let path = proportional_path(&s1, &s2);
        assert_eq!(path.len(), 4);
        for (p, x) in path.iter().zip([0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0]) {
            assert!(
                (p.0 - x).abs() < 1e-14 && (p.1 - x).abs() < 1e-14,
                "{path:?}"
            );
        }
        // Three pieces, each 2 of the first and 1 of the second: right and up, right twice, up and right
        let a = cross_cov(&s1, &s2, &path);
        let root = 2.0f64.sqrt();
        for (at, value) in [
            ((0, 0), root),
            ((0, 1), root),
            ((1, 0), root),
            ((1, 1), 0.0),
        ] {
            assert!((a[at] - value).abs() < 1e-12, "{a}");
        }
    }

    /// Rotations that leave no large gap: from every rotation of the test one of 60 is at most 60 degrees away.
    #[test]
    fn rotations_of_the_spiral() {
        let all = so3_spiral(60);
        for r in &all {
            let r = r.to_dmatrix();
            let gap = (r.transpose() * &r - nalgebra::DMatrix::identity(3, 3))
                .abs()
                .max();
            assert!(gap < 1e-12, "{gap}");
            assert!((r.determinant() - 1.0).abs() < 1e-12);
        }
        for k in 0..200 {
            let angles = [1.7, 2.3, 0.9].map(|f| f * k as f64);
            let target = nalgebra::Rotation3::from_euler_angles(angles[0], angles[1], angles[2]);
            let nearest = all.iter().map(|r| {
                let r = r.to_dmatrix();
                let trace: f64 = (0..3)
                    .flat_map(|i| (0..3).map(move |j| (i, j)))
                    .map(|(i, j)| r[(i, j)] * target[(i, j)])
                    .sum();
                ((trace - 1.0) / 2.0).clamp(-1.0, 1.0).acos().to_degrees()
            });
            let nearest = nearest.fold(f64::INFINITY, f64::min);
            assert!(nearest < 60.0, "{k}: {nearest}");
        }
    }

    /// The best proper rotation, also where a reflection would fit better: no rotation of a fine set is better.
    #[test]
    fn best_rotation_is_never_a_reflection() {
        let all = so3_spiral(2000);
        for mirror in [1.0, -1.0] {
            let a = [2.0, 0.3, -0.4, 0.1, 1.5 * mirror, 0.6, 0.2, -0.5, 1.0];
            let a = nalgebra::DMatrix::from_row_slice(3, 3, &a);
            assert!(a.determinant() * mirror > 0.0);
            let fit = |r: &FdMatrix| r.to_dmatrix().component_mul(&a).sum();
            let best = kabsch(a.clone()).unwrap();
            assert!((best.to_dmatrix().determinant() - 1.0).abs() < 1e-12);
            let others = all.iter().map(fit).fold(f64::NEG_INFINITY, f64::max);
            assert!(
                fit(&best) >= others && others > fit(&best) - 0.1,
                "{others}"
            );
        }
        let a = FdMatrix::from_column_major(vec![1.0, 2.0, 3.0, 4.0], 2, 2).unwrap();
        let b = FdMatrix::from_column_major(vec![5.0, 6.0, 7.0, 9.0], 2, 2).unwrap();
        assert_eq!(matmul(&a, &b).as_slice(), [23.0, 34.0, 34.0, 50.0]);
    }
}
