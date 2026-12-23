//! Spatial-median distances for PERMDISP (`vegan::betadisper(type = "median")`).
//!
//! Reproduces vegan 2.7.8 step by step:
//!
//! 1. PCoA of the distance matrix: eigen-decomposition of `−½ J D² J`, axes with
//!    `|λ| ≤ max(√ε, √ε·λ₁)` dropped, eigenvectors scaled by `√|λ|`.
//! 2. Per group, the spatial median is computed **separately** on the
//!    positive-eigenvalue (real) axes and on the negative-eigenvalue
//!    (imaginary) axes by `vegan:::ordimedian`, i.e. `optim()` with
//!    `method = "BFGS"` minimising `Σ‖xᵢ − m‖` from the coordinate-wise median,
//!    with the analytic gradient and optim's defaults (`maxit = 100`,
//!    `reltol = √ε`, `abstol = −∞`). The BFGS minimiser is a line-for-line port
//!    of R's `vmmin` (`src/appl/optim.c`), so the (approximate) median is the
//!    one vegan returns, not a more accurate one.
//! 3. `zᵢ = √max(0, ‖vᵢ⁺ − m⁺‖² − ‖vᵢ⁻ − m⁻‖²)`.

use crate::error::FdarError;
use crate::linalg::symmetric_eigen_checked;
use crate::matrix::FdMatrix;
use nalgebra::DMatrix;

/// `sqrt(.Machine$double.eps)`.
const TOL: f64 = 1.490_116_119_384_765_6e-8;

/// PCoA embedding of `dist`: one coordinate column per retained axis (length
/// `n`) and whether its eigenvalue is positive, axes in decreasing eigenvalue
/// order (R `eigen()`).
fn pcoa_axes(dist: &FdMatrix) -> Result<Vec<(Vec<f64>, bool)>, FdarError> {
    let n = dist.nrows();
    // Squared distances from the lower triangle (vegan squares the `dist` object).
    let mut x = DMatrix::<f64>::zeros(n, n);
    for j in 0..n {
        for i in (j + 1)..n {
            let d = dist[(i, j)];
            x[(i, j)] = d * d;
            x[(j, i)] = d * d;
        }
    }
    // dblcen: column means, then row means of the column-centred matrix.
    for j in 0..n {
        let m = x.column(j).sum() / n as f64;
        x.column_mut(j).add_scalar_mut(-m);
    }
    for i in 0..n {
        let m = x.row(i).sum() / n as f64;
        x.row_mut(i).add_scalar_mut(-m);
    }
    let g = x * -0.5;
    let g = (&g + g.transpose()) * 0.5;
    let eig = symmetric_eigen_checked(g, "permdisp PCoA")?;
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| eig.eigenvalues[b].total_cmp(&eig.eigenvalues[a]));
    let lambda1 = eig.eigenvalues[order[0]];
    let cut = TOL.max(TOL * lambda1);
    Ok(order
        .into_iter()
        .filter(|&a| eig.eigenvalues[a].abs() > cut)
        .map(|a| {
            let lam = eig.eigenvalues[a];
            let s = lam.abs().sqrt();
            let col = eig.eigenvectors.column(a).iter().map(|v| v * s).collect();
            (col, lam > 0.0)
        })
        .collect())
}

/// R `median()` of a slice.
fn r_median(v: &mut [f64]) -> f64 {
    v.sort_by(f64::total_cmp);
    let n = v.len();
    if n % 2 == 1 {
        v[n / 2]
    } else {
        (v[n / 2 - 1] + v[n / 2]) / 2.0
    }
}

/// Points of one group restricted to some axes, row-major `rows × dims`.
struct GroupPoints {
    rows: usize,
    dims: usize,
    data: Vec<f64>,
}

impl GroupPoints {
    fn row(&self, r: usize) -> &[f64] {
        &self.data[r * self.dims..(r + 1) * self.dims]
    }

    /// `medfun`: `Σ_r ‖x_r − m‖`.
    fn objective(&self, m: &[f64]) -> f64 {
        (0..self.rows)
            .map(|r| {
                self.row(r)
                    .iter()
                    .zip(m)
                    .map(|(a, b)| (a - b) * (a - b))
                    .sum::<f64>()
                    .sqrt()
            })
            .sum()
    }

    /// `dmedfun`: `Σ_r −(x_r − m)/‖x_r − m‖` (NaN at a data point, as in R).
    fn gradient(&self, m: &[f64], g: &mut [f64]) {
        g.iter_mut().for_each(|v| *v = 0.0);
        for r in 0..self.rows {
            let row = self.row(r);
            let dn = row
                .iter()
                .zip(m)
                .map(|(a, b)| (a - b) * (a - b))
                .sum::<f64>()
                .sqrt();
            for ((gc, a), b) in g.iter_mut().zip(row).zip(m) {
                *gc += -(a - b) / dn;
            }
        }
    }

    /// Coordinate-wise median (BFGS start of `ordimedian`).
    fn coordinate_median(&self) -> Vec<f64> {
        (0..self.dims)
            .map(|c| {
                let mut col: Vec<f64> = (0..self.rows).map(|r| self.row(r)[c]).collect();
                r_median(&mut col)
            })
            .collect()
    }
}

const STEPREDN: f64 = 0.2;
const ACCTOL: f64 = 0.0001;
const RELTEST: f64 = 10.0;
/// optim defaults: `maxit = 100`, `reltol = sqrt(.Machine$double.eps)`, `abstol = -Inf`.
const MAXIT: usize = 100;

/// Lower-triangular storage of the BFGS inverse-Hessian approximation `B`.
struct InvHessian(Vec<Vec<f64>>);

impl InvHessian {
    fn reset(&mut self) {
        for (i, row) in self.0.iter_mut().enumerate() {
            row.iter_mut().for_each(|v| *v = 0.0);
            row[i] = 1.0;
        }
    }

    /// `(B·v)_i`, summed in vmmin's order.
    fn times(&self, v: &[f64], i: usize) -> f64 {
        let mut s = 0.0;
        for (j, vj) in v.iter().enumerate() {
            s += if j <= i { self.0[i][j] } else { self.0[j][i] } * vj;
        }
        s
    }

    /// BFGS update with step `t`, gradient change `c` and `D1 = t·c > 0`.
    fn update(&mut self, t: &[f64], c: &[f64], d1: f64) {
        let n = t.len();
        let x: Vec<f64> = (0..n).map(|i| self.times(c, i)).collect();
        let mut d2 = 0.0;
        for i in 0..n {
            d2 += x[i] * c[i];
        }
        let d2 = 1.0 + d2 / d1;
        for i in 0..n {
            for j in 0..=i {
                self.0[i][j] += (d2 * t[i] * t[j] - x[i] * t[j] - t[i] * x[j]) / d1;
            }
        }
    }
}

/// vmmin backtracking line search from `x` along `t`; writes the trial point
/// into `b`. Returns `(count, f, steplength)`; `f` is left unchanged when no
/// coordinate moved (as in vmmin).
fn line_search(
    pts: &GroupPoints,
    x: &[f64],
    t: &[f64],
    b: &mut [f64],
    gradproj: f64,
    fmin: f64,
    mut f: f64,
) -> (usize, f64, f64) {
    let n = x.len();
    let mut steplength = 1.0;
    loop {
        let mut count = 0;
        for i in 0..n {
            b[i] = x[i] + steplength * t[i];
            if RELTEST + x[i] == RELTEST + b[i] {
                count += 1;
            }
        }
        if count == n {
            return (count, f, steplength);
        }
        f = pts.objective(b);
        if f.is_finite() && f <= fmin + gradproj * steplength * ACCTOL {
            return (count, f, steplength);
        }
        steplength *= STEPREDN;
    }
}

/// Mutable state of R's `vmmin` (BFGS, `src/appl/optim.c`).
struct Vmmin<'a> {
    pts: &'a GroupPoints,
    /// Current point (`b`).
    b: Vec<f64>,
    /// Gradient at the last accepted point.
    g: Vec<f64>,
    /// Search direction / step (`t`).
    t: Vec<f64>,
    /// Gradient at the start of the iteration, then gradient change (`c`).
    c: Vec<f64>,
    hess: InvHessian,
    f: f64,
    fmin: f64,
    gradcount: usize,
    iter: usize,
    ilast: usize,
}

impl Vmmin<'_> {
    /// `t = −B g`; returns `gradproj = t·g`.
    fn direction(&mut self) -> f64 {
        let mut gradproj = 0.0;
        for i in 0..self.g.len() {
            self.t[i] = -self.hess.times(&self.g, i);
            gradproj += self.t[i] * self.g[i];
        }
        gradproj
    }

    /// Accept the step: new gradient and BFGS update (or restart when `D1 ≤ 0`).
    fn accept(&mut self, steplength: f64) {
        self.fmin = self.f;
        self.pts.gradient(&self.b, &mut self.g);
        self.gradcount += 1;
        self.iter += 1;
        let mut d1 = 0.0;
        for i in 0..self.g.len() {
            self.t[i] *= steplength;
            self.c[i] = self.g[i] - self.c[i];
            d1 += self.t[i] * self.c[i];
        }
        if d1 > 0.0 {
            self.hess.update(&self.t, &self.c, d1);
        } else {
            self.ilast = self.gradcount;
        }
    }

    /// Downhill branch of one iteration; returns vmmin's `count`.
    fn downhill(&mut self, x: &[f64], gradproj: f64) -> usize {
        let n = x.len();
        let (mut count, f, steplength) = line_search(
            self.pts,
            x,
            &self.t,
            &mut self.b,
            gradproj,
            self.fmin,
            self.f,
        );
        self.f = f;
        let enough = f > f64::NEG_INFINITY && (f - self.fmin).abs() > TOL * (self.fmin.abs() + TOL);
        if !enough {
            count = n;
            self.fmin = f;
        }
        if count < n {
            self.accept(steplength);
        } else if self.ilast < self.gradcount {
            count = 0;
            self.ilast = self.gradcount;
        }
        count
    }

    /// Uphill branch: reset unless just reset (then stop).
    fn uphill(&mut self) -> usize {
        if self.ilast == self.gradcount {
            self.b.len()
        } else {
            self.ilast = self.gradcount;
            0
        }
    }

    /// One outer iteration; returns `true` when vmmin terminates.
    fn step(&mut self) -> bool {
        let n = self.b.len();
        if self.ilast == self.gradcount {
            self.hess.reset();
        }
        let x = self.b.clone();
        self.c.copy_from_slice(&self.g);
        let gradproj = self.direction();
        let count = if gradproj < 0.0 {
            self.downhill(&x, gradproj)
        } else {
            self.uphill()
        };
        if self.iter >= MAXIT {
            return true;
        }
        if self.gradcount - self.ilast > 2 * n {
            self.ilast = self.gradcount;
        }
        count == n && self.ilast == self.gradcount
    }
}

/// Port of R's `vmmin` (BFGS, `src/appl/optim.c`) with optim's defaults,
/// minimising [`GroupPoints::objective`] from `b`.
fn vmmin(pts: &GroupPoints, b: Vec<f64>) -> Vec<f64> {
    let n = b.len();
    let f = pts.objective(&b);
    if n == 0 || !f.is_finite() {
        return b;
    }
    let mut g = vec![0.0; n];
    pts.gradient(&b, &mut g);
    let mut state = Vmmin {
        pts,
        b,
        g,
        t: vec![0.0; n],
        c: vec![0.0; n],
        hess: InvHessian(vec![vec![0.0; n]; n]),
        f,
        fmin: f,
        gradcount: 1,
        iter: 1,
        ilast: 1,
    };
    while !state.step() {}
    state.b
}

/// `vegan:::ordimedian` of each group on the given axes; returns the median
/// per group (`k × axes.len()`, row per group).
fn group_medians(axes: &[&[f64]], ids: &[usize], k: usize) -> Vec<Vec<f64>> {
    (0..k)
        .map(|grp| {
            let members: Vec<usize> = (0..ids.len()).filter(|&i| ids[i] == grp).collect();
            let dims = axes.len();
            let mut data = Vec::with_capacity(members.len() * dims);
            for &i in &members {
                data.extend(axes.iter().map(|a| a[i]));
            }
            let pts = GroupPoints {
                rows: members.len(),
                dims,
                data,
            };
            let start = pts.coordinate_median();
            vmmin(&pts, start)
        })
        .collect()
}

/// Squared distance of every observation to its group median on `axes`.
fn squared_residuals(axes: &[&[f64]], ids: &[usize], k: usize) -> Vec<f64> {
    if axes.is_empty() {
        return vec![0.0; ids.len()];
    }
    let med = group_medians(axes, ids, k);
    (0..ids.len())
        .map(|i| {
            axes.iter()
                .zip(&med[ids[i]])
                .map(|(a, m)| (a[i] - m) * (a[i] - m))
                .sum()
        })
        .collect()
}

/// Distances `zᵢ` of each observation to its group spatial median in the
/// PCoA embedding, as `vegan::betadisper(d, g, type = "median")`.
pub(crate) fn median_distances(
    dist: &FdMatrix,
    ids: &[usize],
    k: usize,
) -> Result<Vec<f64>, FdarError> {
    let axes = pcoa_axes(dist)?;
    let pos: Vec<&[f64]> = axes
        .iter()
        .filter(|(_, p)| *p)
        .map(|(a, _)| a.as_slice())
        .collect();
    let neg: Vec<&[f64]> = axes
        .iter()
        .filter(|(_, p)| !*p)
        .map(|(a, _)| a.as_slice())
        .collect();
    let dp = squared_residuals(&pos, ids, k);
    let dn = squared_residuals(&neg, ids, k);
    Ok(dp
        .iter()
        .zip(&dn)
        .map(|(p, q)| (p - q).max(0.0).sqrt())
        .collect())
}
