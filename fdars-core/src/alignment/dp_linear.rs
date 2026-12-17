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
/// `c0`/`c1`. With [`EdgeSlopes::Table`] `c0`/`c1` already hold `√γ'·(…)`; otherwise
/// the per-lane `rs` multiplies them here. The fixed-width lane arrays let
/// LLVM vectorise across lanes; every lane keeps the scalar evaluation order.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn lane_accumulate<const TABLE: bool, const CONTIG: bool>(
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
        let (r0, r1): ([f64; LANES], [f64; LANES]) = if TABLE {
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

/// How `(√γ', span)` of an edge are obtained (mirroring each caller's
/// reference closure).
#[derive(Debug, Clone, Copy)]
pub(super) enum EdgeSlopes {
    /// Uniform spacing `h`: `√(dr/dc)` and `dc·h` (the `rslope` table paths).
    Table(f64),
    /// [`dp_edge_rslope_span`] on `argvals` at global indices.
    General,
}

/// DP grid geometry of one piecewise-linear fill: a local `nrows × ncols`
/// grid whose cell `(r, c)` is the global grid point `(row_off + r,
/// col_off + c)` (SRSF samples, `argvals`). The penalty closure receives
/// local indices.
#[derive(Debug, Clone, Copy)]
pub(super) struct LinearGrid<'a> {
    pub argvals: &'a [f64],
    pub nrows: usize,
    pub ncols: usize,
    pub row_off: usize,
    pub col_off: usize,
    pub slopes: EdgeSlopes,
}

/// Prepared state of one piecewise-linear DP fill.
struct LinearDp<'a, P> {
    /// Fine (normalised, `dp_scl`-refined) q1 samples per channel.
    q1: &'a [&'a [f64]],
    /// Fine q1 increments `q1[f+1] − q1[f]` per channel.
    d1: Vec<Vec<f64>>,
    /// Fine q2 samples per channel.
    q2: &'a [&'a [f64]],
    grid: LinearGrid<'a>,
    /// Combine channels with `Iterator::sum` (R^d callers) instead of taking
    /// the single channel's weight as is.
    sum_channels: bool,
    /// Refinement factor `dp_scl`.
    s: usize,
    moves: Vec<MoveTab>,
    segs: Vec<LinSeg>,
    /// Per-channel, per-segment q2 interpolants at the two sub-interval ends
    /// for the current (row, move) (times `√γ'` with [`EdgeSlopes::Table`]);
    /// channel `ch` occupies `ch·segs.len()..(ch+1)·segs.len()`.
    c0: Vec<f64>,
    c1: Vec<f64>,
    penalty: P,
}

impl<'a, P> LinearDp<'a, P>
where
    P: Fn(usize, usize, usize, usize) -> f64,
{
    fn new(
        q1: &'a [&'a [f64]],
        q2: &'a [&'a [f64]],
        grid: LinearGrid<'a>,
        nbhd: &[(usize, usize)],
        s: usize,
        sum_channels: bool,
        penalty: P,
    ) -> Self {
        let mut moves = Vec::with_capacity(nbhd.len());
        let mut segs = Vec::new();
        for &(dr, dc) in nbhd {
            let lo = segs.len();
            let (n1, n2) = (dc * s, dr * s);
            push_linear_segments(n1, n2, &mut segs);
            let (rslope, span) = match grid.slopes {
                EdgeSlopes::Table(h) => ((dr as f64 / dc as f64).sqrt(), dc as f64 * h),
                EdgeSlopes::General => (0.0, 0.0),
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
        let d1 = q1
            .iter()
            .map(|q| q.windows(2).map(|w| w[1] - w[0]).collect())
            .collect();
        let n = segs.len() * q1.len();
        Self {
            q1,
            d1,
            q2,
            grid,
            sum_channels,
            s,
            moves,
            segs,
            c0: vec![0.0; n],
            c1: vec![0.0; n],
            penalty,
        }
    }

    /// Fill `c0`/`c1` for the segments of move `k` with target row `tr`.
    fn prepare_move<const TABLE: bool>(&mut self, k: &MoveTab, tr: usize) {
        let base = (self.grid.row_off + tr - k.dr) * self.s;
        let nseg = self.segs.len();
        for (ch, q2) in self.q2.iter().enumerate() {
            for g in k.lo..k.hi {
                let seg = &self.segs[g];
                let (a2, b2) = (q2[base + seg.i2], q2[base + seg.i2 + 1]);
                let p0 = a2 + seg.w20 * (b2 - a2);
                let p1 = a2 + seg.w21 * (b2 - a2);
                let at = ch * nseg + g;
                if TABLE {
                    self.c0[at] = k.rslope * p0;
                    self.c1[at] = k.rslope * p1;
                } else {
                    self.c0[at] = p0;
                    self.c1[at] = p1;
                }
            }
        }
    }

    /// Per-lane `(√γ', span)` of move `k` into the target cells `tcs` of row `tr`.
    fn lane_slopes<const TABLE: bool>(
        &self,
        k: &MoveTab,
        tr: usize,
        tcs: &[usize; LANES],
    ) -> ([f64; LANES], [f64; LANES]) {
        if TABLE {
            return ([k.rslope; LANES], [k.span; LANES]);
        }
        let (ro, co) = (self.grid.row_off, self.grid.col_off);
        let (mut rs, mut span) = ([0.0; LANES], [0.0; LANES]);
        for l in 0..LANES {
            let tc = co + tcs[l];
            (rs[l], span[l]) =
                dp_edge_rslope_span(self.grid.argvals, tc - k.dc, tc, ro + tr - k.dr, ro + tr);
        }
        (rs, span)
    }

    /// Data edge weights of move `k` into the target cells `tcs` of row `tr`:
    /// per lane and channel the result of `dp_edge_weight_linear_core`,
    /// channels combined as the reference closures do. `ws` is scratch.
    #[inline]
    fn lane_weights<const TABLE: bool, const CONTIG: bool>(
        &self,
        k: &MoveTab,
        tr: usize,
        tcs: &[usize; LANES],
        ws: &mut [[f64; LANES]],
    ) -> [f64; LANES] {
        let (rs, span) = self.lane_slopes::<TABLE>(k, tr, tcs);
        let s = self.s;
        let bases: [usize; LANES] =
            std::array::from_fn(|l| (self.grid.col_off + tcs[l] - k.dc) * s);
        let nseg = self.segs.len();
        for (ch, w) in ws.iter_mut().enumerate() {
            let (lo, hi) = (ch * nseg + k.lo, ch * nseg + k.hi);
            let acc = lane_accumulate::<TABLE, CONTIG>(
                &self.segs[k.lo..k.hi],
                &self.c0[lo..hi],
                &self.c1[lo..hi],
                self.q1[ch],
                &self.d1[ch],
                &bases,
                &rs,
            );
            *w = std::array::from_fn(|l| acc[l] / k.denom * span[l]);
        }
        if self.sum_channels {
            std::array::from_fn(|l| ws.iter().map(|w| w[l]).sum::<f64>())
        } else {
            ws[0]
        }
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
        let ncols = self.grid.ncols;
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
    #[allow(clippy::too_many_arguments)]
    fn relax_candidates<const TABLE: bool, const UNIT: bool>(
        &self,
        e: &mut [f64],
        parent: &mut [u32],
        k: &MoveTab,
        tr: usize,
        cand: &[usize],
        ws: &mut [[f64; LANES]],
    ) {
        let ncols = self.grid.ncols;
        let sr = tr - k.dr;
        for group in cand.chunks(LANES) {
            let n = group.len();
            let tcs: [usize; LANES] = std::array::from_fn(|l| group[l.min(n - 1)]);
            let w = if UNIT && n == LANES && tcs[LANES - 1] - tcs[0] == LANES - 1 {
                self.lane_weights::<TABLE, true>(k, tr, &tcs, ws)
            } else {
                self.lane_weights::<TABLE, false>(k, tr, &tcs, ws)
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
    fn fill<const PRUNE: bool, const TABLE: bool, const UNIT: bool>(
        &mut self,
        e: &mut [f64],
        parent: &mut [u32],
        band: Option<usize>,
    ) {
        let (nrows, ncols) = (self.grid.nrows, self.grid.ncols);
        let mut cand = Vec::with_capacity(ncols);
        let mut ws = vec![[0.0; LANES]; self.q1.len()];
        for tr in 1..nrows {
            let cols = dp_band_cols(tr, ncols, band);
            for ki in 0..self.moves.len() {
                let k = self.moves[ki];
                if k.dr > tr {
                    continue;
                }
                self.collect_candidates::<PRUNE>(e, &k, tr, cols.clone(), &mut cand);
                if cand.is_empty() {
                    continue;
                }
                self.prepare_move::<TABLE>(&k, tr);
                self.relax_candidates::<TABLE, UNIT>(e, parent, &k, tr, &cand, &mut ws);
            }
        }
    }

    /// Dispatch the fill on pruning / slope model / refinement.
    fn fill_dispatch(
        &mut self,
        e: &mut [f64],
        parent: &mut [u32],
        band: Option<usize>,
        prune: bool,
    ) {
        let table = matches!(self.grid.slopes, EdgeSlopes::Table(_));
        let unit = self.s == 1;
        match (prune, table, unit) {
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

/// Optimal path (local `(row, col)` indices) of the piecewise-linear DP over
/// `grid` with SRSF channels `q1`, `q2` (prepared: normalised and
/// `scl`-refined, one slice per coordinate, `q1.len() == q2.len() ≥ 1`).
///
/// Bit-identical (path, cost grid and parent grid) to
/// [`dp_grid_solve_moves`](super::dp_grid_solve_moves) with the edge closure
/// `data + penalty(sc, tc, sr, tr)` where `data` is
/// `dp_edge_weight_linear_core` on the `scl`-refined global indices with
/// `(√γ', span)` from `grid.slopes` — taken as is for one channel
/// (`sum_channels = false`) or `Iterator::sum`med over the channels in order.
#[allow(clippy::too_many_arguments)]
pub(super) fn dp_path_linear_channels<P>(
    q1: &[&[f64]],
    q2: &[&[f64]],
    grid: LinearGrid<'_>,
    band: Option<usize>,
    moves: DpMoves<'_>,
    scl: usize,
    sum_channels: bool,
    penalty: P,
) -> Vec<(usize, usize)>
where
    P: Fn(usize, usize, usize, usize) -> f64,
{
    debug_assert!(!q1.is_empty() && q1.len() == q2.len());
    debug_assert!(grid.nrows >= 1 && grid.ncols >= 1);
    let (nrows, ncols) = (grid.nrows, grid.ncols);
    let mut dp = LinearDp::new(q1, q2, grid, moves.nbhd, scl, sum_channels, penalty);
    super::with_dp_scratch(nrows, ncols, |e, parent| {
        dp.fill_dispatch(e, parent, band, moves.prune);
        dp_traceback(parent, nrows, ncols)
    })
}

/// 1-D square-grid form of [`dp_path_linear_channels`] used by
/// `dp_path_opts`: slopes from the `√(dr/dc)` table on a uniform grid
/// (`uniform_spacing`), otherwise from `argvals`. Requires `argvals.len() ≥ 2`.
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
    let grid = LinearGrid {
        argvals,
        nrows: m,
        ncols: m,
        row_off: 0,
        col_off: 0,
        slopes: uniform_spacing(argvals).map_or(EdgeSlopes::General, EdgeSlopes::Table),
    };
    dp_path_linear_channels(&[q1e], &[q2e], grid, band, moves, scl, false, penalty)
}
