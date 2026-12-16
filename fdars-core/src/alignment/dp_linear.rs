//! Lane-parallel grid fill of the piecewise-linear elastic DP (GH #103).
//!
//! The default elastic DP (fdasrvf 2.6.0: 63 coprime moves, piecewise-linear
//! edge cost) spends almost all of its time in the merged-breakpoint walk of
//! [`dp_edge_weight_linear_core`](super::dp_edge_weight_linear_core): a short,
//! branchy, data-dependent loop evaluated up to `m²·63` times. This module
//! computes **bit-identical** results faster by restructuring *where* the
//! arithmetic happens without changing *which* floating-point operations are
//! applied to *which* operands in *which* order:
//!
//! * **Per-move segment tables.** The walk of a move `(dr, dc)` (or its
//!   `dp_scl`-refined `(dr·s, dc·s)`) is position-independent: the list of
//!   non-empty merged sub-intervals `(i1, i2, w10, w11, w20, w21, dt)` is built
//!   once per call with the same expressions as the walk, which removes the
//!   integer bookkeeping and its unpredictable branches from the hot loop.
//! * **Row-constant q2 side.** Every move has `dr ≥ 1`, so along a DP row `tr`
//!   the source row `sr = tr − dr` of a move is fixed; the per-segment q2
//!   interpolants `a2 + w·(b2 − a2)` (times `√γ'` on a uniform grid) are
//!   computed once per (row, move) instead of once per cell, and the q1
//!   increments `b1 − a1` once per call.
//! * **Move-major rows, lane-parallel cells.** All predecessors of row `tr`
//!   lie in earlier rows, so the cells of a row are independent of each other.
//!   The row is relaxed move by move (in neighbourhood order, so every cell
//!   still sees its moves in the reference order): the cells that relax the
//!   move are selected with exactly the `dp_relax_cell` conditions (bounds,
//!   `+∞` source, exact pruning against the cell's current cost), packed
//!   densely, and their edge weights are evaluated [`LANES`] at a time — each
//!   lane running the reference operation sequence, so LLVM vectorises across
//!   lanes. Relaxation uses the same `e[src] + (weight + penalty)` with the
//!   strict `<` tie rule. Packing keeps pruning fully effective (no lane is
//!   evaluated for a pruned cell).
//!
//! The reference path (`dp_path_weighted` + `dp_edge_weight_linear_core`) is
//! retained; `dp_linear_tests` asserts bitwise equality of paths, cost grids
//! and parent grids over randomized seeds, sizes, `λ`, bands, pruning,
//! `dp_scl`, neighbourhoods and non-uniform grids.

use super::{dp_band_cols, dp_edge_rslope_span, dp_traceback, uniform_spacing, DpMoves};

/// Target cells evaluated side by side.
const LANES: usize = 4;

/// One non-empty merged sub-interval of a move's breakpoint walk.
#[derive(Debug, Clone, Copy)]
struct LinSeg {
    /// Sub-interval index in the q1 (column) direction.
    i1: usize,
    /// Sub-interval index in the q2 (row) direction.
    i2: usize,
    w10: f64,
    w11: f64,
    w20: f64,
    w21: f64,
    /// Integer sub-interval length `right − left`, as `f64`.
    dt: f64,
}

/// One coarse move with its segment range in the shared segment table.
#[derive(Debug, Clone, Copy)]
struct MoveTab {
    dr: usize,
    dc: usize,
    lo: usize,
    hi: usize,
    /// `(n1·n2) as f64` of the (refined) move.
    denom: f64,
    /// Uniform grid: `√(dr/dc)` (as the reference `rslope_tab`).
    rslope: f64,
    /// Uniform grid: `dc·h`.
    span: f64,
}

/// Append the non-empty sub-intervals of the `n1 × n2` merged-breakpoint walk,
/// with exactly the expressions of `dp_edge_weight_linear_core`.
fn push_linear_segments(n1: usize, n2: usize, out: &mut Vec<LinSeg>) {
    let (inv1, inv2) = (1.0 / n2 as f64, 1.0 / n1 as f64);
    let (mut i1, mut i2) = (0usize, 0usize);
    while i1 < n1 && i2 < n2 {
        let (base1, base2) = (i1 * n2, i2 * n1);
        let left = base1.max(base2);
        let right1 = base1 + n2;
        let right2 = base2 + n1;
        let right = right1.min(right2);
        if right > left {
            out.push(LinSeg {
                i1,
                i2,
                w10: (left - base1) as f64 * inv1,
                w11: (right - base1) as f64 * inv1,
                w20: (left - base2) as f64 * inv2,
                w21: (right - base2) as f64 * inv2,
                dt: (right - left) as f64,
            });
        }
        if right1 <= right2 {
            i1 += 1;
        }
        if right2 <= right1 {
            i2 += 1;
        }
    }
}

/// The lane samples `v[bases[l] + i1]`; `CONTIG` (`bases[l] = bases[0] + l`)
/// reads them as one slice.
#[inline(always)]
fn lane_load<const CONTIG: bool>(v: &[f64], bases: &[usize; LANES], i1: usize) -> [f64; LANES] {
    if CONTIG {
        let j0 = bases[0] + i1;
        let w = &v[j0..j0 + LANES];
        std::array::from_fn(|l| w[l])
    } else {
        std::array::from_fn(|l| v[bases[l] + i1])
    }
}

/// Lane-parallel `weight_scaled` of one move: lane `l` evaluates, segment by
/// segment in walk order, `f0 = a1 + w10·(b1 − a1) − √γ'·(a2 + w20·(b2 − a2))`
/// (likewise `f1`) and `acc += (f0² + f0·f1 + f1²) / 3 · dt` — the reference
/// expressions, with `b1 − a1` read from `d1` and the q2 interpolants from
/// `c0`/`c1`. On a uniform grid `c0`/`c1` already hold `√γ'·(…)`; otherwise
/// the per-lane `rs` multiplies them here. The fixed-width lane arrays let
/// LLVM vectorise across lanes; every lane keeps the scalar evaluation order.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn lane_accumulate<const UNIFORM: bool, const CONTIG: bool>(
    segs: &[LinSeg],
    c0: &[f64],
    c1: &[f64],
    q1: &[f64],
    d1: &[f64],
    bases: &[usize; LANES],
    rs: &[f64; LANES],
) -> [f64; LANES] {
    let mut acc = [0.0f64; LANES];
    let (c0, c1) = (&c0[..segs.len()], &c1[..segs.len()]);
    for (g, seg) in segs.iter().enumerate() {
        let q = lane_load::<CONTIG>(q1, bases, seg.i1);
        let d = lane_load::<CONTIG>(d1, bases, seg.i1);
        let (r0, r1): ([f64; LANES], [f64; LANES]) = if UNIFORM {
            ([c0[g]; LANES], [c1[g]; LANES])
        } else {
            (
                std::array::from_fn(|l| rs[l] * c0[g]),
                std::array::from_fn(|l| rs[l] * c1[g]),
            )
        };
        for l in 0..LANES {
            let f0 = q[l] + seg.w10 * d[l] - r0[l];
            let f1 = q[l] + seg.w11 * d[l] - r1[l];
            acc[l] += (f0 * f0 + f0 * f1 + f1 * f1) / 3.0 * seg.dt;
        }
    }
    acc
}

/// Prepared state of one piecewise-linear DP fill.
struct LinearDp<'a, P> {
    /// Fine (normalised, `dp_scl`-refined) q1 samples.
    q1e: &'a [f64],
    /// Fine q1 increments `q1[f+1] − q1[f]`.
    d1: Vec<f64>,
    /// Fine q2 samples.
    q2e: &'a [f64],
    argvals: &'a [f64],
    /// Refinement factor `dp_scl`.
    s: usize,
    ncols: usize,
    moves: Vec<MoveTab>,
    segs: Vec<LinSeg>,
    /// Per-segment q2 interpolants at the two sub-interval ends for the
    /// current (row, move) (multiplied by `√γ'` on a uniform grid).
    c0: Vec<f64>,
    c1: Vec<f64>,
    penalty: P,
}

impl<'a, P> LinearDp<'a, P>
where
    P: Fn(usize, usize, usize, usize) -> f64,
{
    fn new(
        q1e: &'a [f64],
        q2e: &'a [f64],
        argvals: &'a [f64],
        nbhd: &[(usize, usize)],
        s: usize,
        h: Option<f64>,
        penalty: P,
    ) -> Self {
        let mut moves = Vec::with_capacity(nbhd.len());
        let mut segs = Vec::new();
        for &(dr, dc) in nbhd {
            let lo = segs.len();
            let (n1, n2) = (dc * s, dr * s);
            push_linear_segments(n1, n2, &mut segs);
            let (rslope, span) = match h {
                Some(h) => ((dr as f64 / dc as f64).sqrt(), dc as f64 * h),
                None => (0.0, 0.0),
            };
            moves.push(MoveTab {
                dr,
                dc,
                lo,
                hi: segs.len(),
                denom: (n1 * n2) as f64,
                rslope,
                span,
            });
        }
        let d1 = q1e.windows(2).map(|w| w[1] - w[0]).collect();
        let nseg = segs.len();
        Self {
            q1e,
            d1,
            q2e,
            argvals,
            s,
            ncols: argvals.len(),
            moves,
            segs,
            c0: vec![0.0; nseg],
            c1: vec![0.0; nseg],
            penalty,
        }
    }

    /// Fill `c0`/`c1` for the segments of move `k` with target row `tr`.
    fn prepare_move<const UNIFORM: bool>(&mut self, k: &MoveTab, tr: usize) {
        let base = (tr - k.dr) * self.s;
        for g in k.lo..k.hi {
            let seg = &self.segs[g];
            let (a2, b2) = (self.q2e[base + seg.i2], self.q2e[base + seg.i2 + 1]);
            let p0 = a2 + seg.w20 * (b2 - a2);
            let p1 = a2 + seg.w21 * (b2 - a2);
            if UNIFORM {
                self.c0[g] = k.rslope * p0;
                self.c1[g] = k.rslope * p1;
            } else {
                self.c0[g] = p0;
                self.c1[g] = p1;
            }
        }
    }

    /// Per-lane `(√γ', span)` of move `k` into the target cells `tcs` of row `tr`.
    fn lane_slopes<const UNIFORM: bool>(
        &self,
        k: &MoveTab,
        tr: usize,
        tcs: &[usize; LANES],
    ) -> ([f64; LANES], [f64; LANES]) {
        if UNIFORM {
            return ([k.rslope; LANES], [k.span; LANES]);
        }
        let (mut rs, mut span) = ([0.0; LANES], [0.0; LANES]);
        for l in 0..LANES {
            let tc = tcs[l];
            (rs[l], span[l]) = dp_edge_rslope_span(self.argvals, tc - k.dc, tc, tr - k.dr, tr);
        }
        (rs, span)
    }

    /// Data edge weights of move `k` into the target cells `tcs` of row `tr`
    /// (per lane the result of `dp_edge_weight_linear_core`).
    #[inline]
    fn lane_weights<const UNIFORM: bool, const CONTIG: bool>(
        &self,
        k: &MoveTab,
        tr: usize,
        tcs: &[usize; LANES],
    ) -> [f64; LANES] {
        let (rs, span) = self.lane_slopes::<UNIFORM>(k, tr, tcs);
        let bases: [usize; LANES] = std::array::from_fn(|l| (tcs[l] - k.dc) * self.s);
        let acc = lane_accumulate::<UNIFORM, CONTIG>(
            &self.segs[k.lo..k.hi],
            &self.c0[k.lo..k.hi],
            &self.c1[k.lo..k.hi],
            self.q1e,
            &self.d1,
            &bases,
            &rs,
        );
        std::array::from_fn(|l| acc[l] / k.denom * span[l])
    }

    /// Target cells of row `tr` (within `cols`) that relax move `k`, in
    /// ascending order — the `dp_relax_cell` conditions: `tc ≥ dc`, a finite
    /// source, and (with `PRUNE`) a source cost below the cell's current cost.
    fn collect_candidates<const PRUNE: bool>(
        &self,
        e: &[f64],
        k: &MoveTab,
        tr: usize,
        cols: std::ops::Range<usize>,
        cand: &mut Vec<usize>,
    ) {
        cand.clear();
        let ncols = self.ncols;
        let (src_row, dst_row) = ((tr - k.dr) * ncols, tr * ncols);
        for tc in cols.start.max(k.dc)..cols.end {
            let es = e[src_row + tc - k.dc];
            if es == f64::INFINITY || (PRUNE && es >= e[dst_row + tc]) {
                continue;
            }
            cand.push(tc);
        }
    }

    /// Relax move `k` into the candidate cells `cand` of row `tr`, `LANES`
    /// at a time (a short last group repeats its last cell in the idle lanes,
    /// whose results are discarded).
    fn relax_candidates<const UNIFORM: bool, const UNIT: bool>(
        &self,
        e: &mut [f64],
        parent: &mut [u32],
        k: &MoveTab,
        tr: usize,
        cand: &[usize],
    ) {
        let ncols = self.ncols;
        let sr = tr - k.dr;
        for group in cand.chunks(LANES) {
            let n = group.len();
            let tcs: [usize; LANES] = std::array::from_fn(|l| group[l.min(n - 1)]);
            let w = if UNIT && n == LANES && tcs[LANES - 1] - tcs[0] == LANES - 1 {
                self.lane_weights::<UNIFORM, true>(k, tr, &tcs)
            } else {
                self.lane_weights::<UNIFORM, false>(k, tr, &tcs)
            };
            for (l, &tc) in group.iter().enumerate() {
                let (sc, idx) = (tc - k.dc, tr * ncols + tc);
                let src = sr * ncols + sc;
                let cost = e[src] + (w[l] + (self.penalty)(sc, tc, sr, tr));
                if cost < e[idx] {
                    e[idx] = cost;
                    parent[idx] = src as u32;
                }
            }
        }
    }

    /// Row-major, move-major fill (rows `1..nrows`; row 0 has no predecessors).
    fn fill<const PRUNE: bool, const UNIFORM: bool, const UNIT: bool>(
        &mut self,
        e: &mut [f64],
        parent: &mut [u32],
        band: Option<usize>,
    ) {
        let mut cand = Vec::with_capacity(self.ncols);
        for tr in 1..self.ncols {
            let cols = dp_band_cols(tr, self.ncols, band);
            for ki in 0..self.moves.len() {
                let k = self.moves[ki];
                if k.dr > tr {
                    continue;
                }
                self.collect_candidates::<PRUNE>(e, &k, tr, cols.clone(), &mut cand);
                if cand.is_empty() {
                    continue;
                }
                self.prepare_move::<UNIFORM>(&k, tr);
                self.relax_candidates::<UNIFORM, UNIT>(e, parent, &k, tr, &cand);
            }
        }
    }

    /// Dispatch the fill on pruning / grid kind / refinement.
    fn fill_dispatch(
        &mut self,
        e: &mut [f64],
        parent: &mut [u32],
        band: Option<usize>,
        prune: bool,
        uniform: bool,
    ) {
        let unit = self.s == 1;
        match (prune, uniform, unit) {
            (true, true, true) => self.fill::<true, true, true>(e, parent, band),
            (true, true, false) => self.fill::<true, true, false>(e, parent, band),
            (true, false, true) => self.fill::<true, false, true>(e, parent, band),
            (true, false, false) => self.fill::<true, false, false>(e, parent, band),
            (false, true, true) => self.fill::<false, true, true>(e, parent, band),
            (false, true, false) => self.fill::<false, true, false>(e, parent, band),
            (false, false, true) => self.fill::<false, false, true>(e, parent, band),
            (false, false, false) => self.fill::<false, false, false>(e, parent, band),
        }
    }
}

/// Optimal DP path of the piecewise-linear cost on the prepared (normalised,
/// `scl`-refined) SRSFs `q1e`, `q2e` — bit-identical (path, cost grid and
/// parent grid) to `dp_path_weighted` with `dp_edge_weight_linear_core` on the
/// `scl`-refined indices. Requires `argvals.len() ≥ 2`.
pub(super) fn dp_path_linear<P>(
    q1e: &[f64],
    q2e: &[f64],
    argvals: &[f64],
    band: Option<usize>,
    moves: DpMoves<'_>,
    scl: usize,
    penalty: P,
) -> Vec<(usize, usize)>
where
    P: Fn(usize, usize, usize, usize) -> f64,
{
    let m = argvals.len();
    let h = uniform_spacing(argvals);
    let mut dp = LinearDp::new(q1e, q2e, argvals, moves.nbhd, scl, h, penalty);
    super::with_dp_scratch(m, m, |e, parent| {
        dp.fill_dispatch(e, parent, band, moves.prune, h.is_some());
        dp_traceback(parent, m, m)
    })
}
