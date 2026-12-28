//! Roughness penalty `∫ f''(t)² dt` for functions given by their values on any grid (GH #125).
//!
//! The smoothers minimise `∫ (y − f)² dt + α ∫ f''² dt`. Both integrals are taken over the domain, so a
//! given `α` means the same on a coarse, a fine and an uneven grid. The penalties of
//! [`smooth_basis`](crate::smooth_basis) are for basis coefficients; the one of
//! [`fosr`](crate::function_on_scalar::fosr) is for the index of a point.

use nalgebra::DMatrix;

use crate::error::FdarError;
use crate::function_on_scalar::{BandLdl, SecondDiffBand};
use crate::linalg::symmetric_eigen_checked;
use crate::matrix::FdMatrix;

/// `∫ f''²` as `Σ_i cells[i] (Σ_q rows[i][q] f[i + q])²`, exact for polynomials up to degree 2.
pub(crate) struct CurvaturePenalty {
    /// Trapezoidal weights of the grid points (1 for a single point).
    weights: Vec<f64>,
    /// Divided differences: the second derivative at point `i + 1` from the points `i..i + 3`.
    rows: Vec<[f64; 3]>,
    /// Width of the domain that belongs to each inner point. The first and the last one also take
    /// the half cell at the end, so the widths add up to the length of the domain.
    cells: Vec<f64>,
}

impl CurvaturePenalty {
    /// `argvals` must be finite and strictly increasing. Fewer than 3 points have no penalty.
    pub(crate) fn new(argvals: &[f64]) -> Self {
        let m = argvals.len();
        let h: Vec<f64> = argvals.windows(2).map(|w| w[1] - w[0]).collect();
        let mut weights = vec![0.0; m];
        for (j, &h) in h.iter().enumerate() {
            weights[j] += 0.5 * h;
            weights[j + 1] += 0.5 * h;
        }
        if m == 1 {
            weights[0] = 1.0;
        }
        let rows: Vec<[f64; 3]> = h
            .windows(2)
            .map(|h| {
                let sum = h[0] + h[1];
                [2.0 / (h[0] * sum), -2.0 / (h[0] * h[1]), 2.0 / (h[1] * sum)]
            })
            .collect();
        let mut cells: Vec<f64> = h.windows(2).map(|h| 0.5 * (h[0] + h[1])).collect();
        if let Some(first) = cells.first_mut() {
            *first += 0.5 * h[0];
        }
        if let Some(last) = cells.last_mut() {
            *last += 0.5 * h[m - 2];
        }
        Self {
            weights,
            rows,
            cells,
        }
    }

    /// The penalty `Σ (Δ²f)²` of the second differences of `m` values, and equal weights.
    pub(crate) fn of_differences(m: usize) -> Self {
        let inner = m.saturating_sub(2);
        Self {
            weights: vec![1.0; m],
            rows: vec![[1.0, -2.0, 1.0]; inner],
            cells: vec![1.0; inner],
        }
    }

    /// `Σ_j w_j v_j / Σ_j w_j`: mean over the domain.
    pub(crate) fn domain_mean(&self, values: &[f64]) -> f64 {
        let sum: f64 = values.iter().zip(&self.weights).map(|(v, w)| v * w).sum();
        sum / self.weights.iter().sum::<f64>()
    }

    /// The matrix `K` with `f'Kf = ∫ f''²`.
    fn matrix(&self) -> DMatrix<f64> {
        let m = self.weights.len();
        let mut k = DMatrix::zeros(m, m);
        for (i, (row, cell)) in self.rows.iter().zip(&self.cells).enumerate() {
            for (a, ra) in row.iter().enumerate() {
                for (b, rb) in row.iter().enumerate() {
                    k[(i + a, i + b)] += cell * ra * rb;
                }
            }
        }
        k
    }

    /// Matrix `T` for `f = Tθ` with `∫ f''² = θ_2² + θ_3² + …`; the first two columns are a constant and a line.
    ///
    /// Column `i + 2` has the kink at point `i + 1` that gives row `i` the value `1/√cells[i]` and all others 0.
    /// With `θ` as unknowns a large penalty does not swamp the straight lines, as it does in `W + αK`.
    pub(crate) fn unit_basis(&self, argvals: &[f64]) -> DMatrix<f64> {
        let m = argvals.len();
        let (start, length) = (argvals[0], argvals[m - 1] - argvals[0]);
        DMatrix::from_fn(m, m, |j, k| match k {
            0 => 1.0,
            1 => (argvals[j] - start) / length - 0.5,
            _ => {
                let kink = argvals[k - 1];
                let steps = argvals[k] - argvals[k - 2];
                0.5 * steps * (argvals[j] - kink).max(0.0) / self.cells[k - 2].sqrt()
            }
        })
    }

    /// `F'KF` for the columns of `F`, row-major.
    pub(crate) fn quadratic_form(&self, f: &FdMatrix) -> Vec<f64> {
        let p = f.ncols();
        let second = |k: usize| -> Vec<f64> {
            let f = f.column(k);
            let value =
                |(i, r): (usize, &[f64; 3])| r[0] * f[i] + r[1] * f[i + 1] + r[2] * f[i + 2];
            self.rows.iter().enumerate().map(value).collect()
        };
        let second: Vec<Vec<f64>> = (0..p).map(second).collect();
        let entry = |q: usize| -> f64 {
            let pairs = second[q / p].iter().zip(&second[q % p]);
            pairs.zip(&self.cells).map(|((a, b), c)| a * b * c).sum()
        };
        (0..p * p).map(entry).collect()
    }

    /// The smoother for one `alpha > 0`, or `None` if the numbers are out of range.
    pub(crate) fn smoother(&self, alpha: f64) -> Option<CurvatureSmoother<'_>> {
        let (rows, w) = (&self.rows, &self.weights);
        let k = rows.len();
        // C⁻¹ + α D W⁻¹ D' with the second derivatives as unknowns. In contrast to W + αK this
        // stays well conditioned for a large α, where W is lost in the rounding of αK.
        let entry = |i: usize, lag: usize| -> f64 {
            (lag..3)
                .map(|q| rows[i][q] * rows[i + lag][q - lag] / w[i + q])
                .sum::<f64>()
                * alpha
        };
        let band = SecondDiffBand {
            d0: (0..k).map(|i| 1.0 / self.cells[i] + entry(i, 0)).collect(),
            d1: (0..k)
                .map(|i| if i + 1 < k { entry(i, 1) } else { 0.0 })
                .collect(),
            d2: (0..k)
                .map(|i| if i + 2 < k { entry(i, 2) } else { 0.0 })
                .collect(),
        };
        Some(CurvatureSmoother {
            penalty: self,
            alpha,
            factor: BandLdl::new(&band, 0.0, 1.0)?,
        })
    }
}

/// `S` with `S y = argmin_f ∫ (y − f)² + α ∫ f''²`, that is `S = I − α W⁻¹D'(C⁻¹ + αDW⁻¹D')⁻¹D`.
pub(crate) struct CurvatureSmoother<'a> {
    penalty: &'a CurvaturePenalty,
    alpha: f64,
    factor: BandLdl,
}

impl CurvatureSmoother<'_> {
    pub(crate) fn apply(&self, y: &[f64]) -> Vec<f64> {
        let rows = &self.penalty.rows;
        let curvature: Vec<f64> = rows
            .iter()
            .enumerate()
            .map(|(i, r)| r[0] * y[i] + r[1] * y[i + 1] + r[2] * y[i + 2])
            .collect();
        let g = self.factor.solve(&curvature);
        let mut correction = vec![0.0; y.len()];
        for (i, (r, g)) in rows.iter().zip(&g).enumerate() {
            for (q, r) in r.iter().enumerate() {
                correction[i + q] += r * g;
            }
        }
        y.iter()
            .zip(&correction)
            .zip(&self.penalty.weights)
            .map(|((y, c), w)| y - self.alpha * c / w)
            .collect()
    }

    /// Mean over the domain of the diagonal of `S`.
    pub(crate) fn mean_leverage(&self) -> f64 {
        self.penalty.domain_mean(&self.leverage())
    }

    /// Diagonal of `S`.
    fn leverage(&self) -> Vec<f64> {
        let rows = &self.penalty.rows;
        let k = rows.len();
        let inverse = self.factor.inverse_band();
        let mut diagonal = vec![0.0; k + 2];
        for i in 0..k {
            for lag in 0..3.min(k - i) {
                let z = inverse[lag][i] * if lag == 0 { 1.0 } else { 2.0 };
                for q in lag..3 {
                    diagonal[i + q] += rows[i][q] * rows[i + lag][q - lag] * z;
                }
            }
        }
        let weights = &self.penalty.weights;
        (0..weights.len())
            .map(|j| 1.0 - self.alpha * diagonal.get(j).unwrap_or(&0.0) / weights[j])
            .collect()
    }
}

/// Candidates for the automatic choice of a smoothing parameter, in units of (length of the
/// domain)⁴ and in increasing order, with `per_decade` values per factor of 10.
///
/// They go from 1e-4 (mean step)⁴, where the penalty has no effect, to 100 (length)⁴, where the fit
/// is a straight line. The values are the same on every grid of the domain; a finer grid only adds
/// smaller ones. Empty for fewer than 3 points.
pub(crate) fn lambda_candidates(argvals: &[f64], per_decade: i32) -> Vec<f64> {
    let m = argvals.len();
    if m < 3 {
        return Vec::new();
    }
    let length = argvals[m - 1] - argvals[0];
    let decades = 6.0 + 4.0 * ((m - 1) as f64).log10();
    let steps = (decades * f64::from(per_decade)).floor() as i32;
    (0..=steps)
        .rev()
        .map(|s| length.powi(4) * 10f64.powf(2.0 - f64::from(s) / f64::from(per_decade)))
        .collect()
}

/// One axis of [`SurfaceSmoother`]: eigenvectors `V` of `K v = κ W v`, normalised to `V'WV = I`.
struct Axis {
    penalty: CurvaturePenalty,
    kappa: Vec<f64>,
    vectors: DMatrix<f64>,
    /// `V'W`.
    analysis: DMatrix<f64>,
    /// Mean over the domain of the squared eigenvectors times the weight, per eigenvector.
    leverage: Vec<f64>,
}

impl Axis {
    fn new(argvals: &[f64]) -> Result<Self, FdarError> {
        let m = argvals.len();
        let penalty = CurvaturePenalty::new(argvals);
        let root: Vec<f64> = penalty.weights.iter().map(|w| w.sqrt()).collect();
        let mut k = penalty.matrix();
        for a in 0..m {
            for b in 0..m {
                k[(a, b)] /= root[a] * root[b];
            }
        }
        let eigen = symmetric_eigen_checked(k, "fosr_2d penalty")?;
        let mut kappa: Vec<f64> = eigen.eigenvalues.iter().map(|v| v.max(0.0)).collect();
        // Straight lines have no penalty; their eigenvalues are rounding errors.
        let mut order: Vec<usize> = (0..m).collect();
        order.sort_by(|&a, &b| kappa[a].total_cmp(&kappa[b]));
        for &a in order.iter().take(2) {
            kappa[a] = 0.0;
        }
        let q = &eigen.eigenvectors;
        let leverage = (0..m)
            .map(|a| penalty.domain_mean(&q.column(a).iter().map(|v| v * v).collect::<Vec<_>>()))
            .collect();
        Ok(Self {
            kappa,
            vectors: DMatrix::from_fn(m, m, |i, a| q[(i, a)] / root[i]),
            analysis: DMatrix::from_fn(m, m, |a, i| q[(i, a)] * root[i]),
            leverage,
            penalty,
        })
    }
}

/// Minimises `∬ (y − f)² + λ_s ∬ (∂²f/∂s²)² + λ_t ∬ (∂²f/∂t²)²` on a grid in which `s` varies fastest.
pub(crate) struct SurfaceSmoother {
    s: Axis,
    t: Axis,
}

impl SurfaceSmoother {
    /// Both grids must be finite and strictly increasing.
    pub(crate) fn new(argvals_s: &[f64], argvals_t: &[f64]) -> Result<Self, FdarError> {
        Ok(Self {
            s: Axis::new(argvals_s)?,
            t: Axis::new(argvals_t)?,
        })
    }

    fn shrinkage(&self, a: usize, b: usize, lambda_s: f64, lambda_t: f64) -> f64 {
        1.0 / (1.0 + lambda_s * self.s.kappa[a] + lambda_t * self.t.kappa[b])
    }

    pub(crate) fn apply(&self, y: &[f64], lambda_s: f64, lambda_t: f64) -> Vec<f64> {
        let y = DMatrix::from_column_slice(self.s.kappa.len(), self.t.kappa.len(), y);
        let mut c = &self.s.analysis * y * self.t.analysis.transpose();
        for b in 0..c.ncols() {
            for a in 0..c.nrows() {
                c[(a, b)] *= self.shrinkage(a, b, lambda_s, lambda_t);
            }
        }
        let f = &self.s.vectors * c * self.t.vectors.transpose();
        f.as_slice().to_vec()
    }

    /// Mean over the domain of the diagonal of the smoother.
    pub(crate) fn mean_leverage(&self, lambda_s: f64, lambda_t: f64) -> f64 {
        let mut sum = 0.0;
        for (a, u) in self.s.leverage.iter().enumerate() {
            for (b, v) in self.t.leverage.iter().enumerate() {
                sum += u * v * self.shrinkage(a, b, lambda_s, lambda_t);
            }
        }
        sum
    }

    /// Mean over the domain of values on the grid.
    pub(crate) fn domain_mean(&self, values: &[f64]) -> f64 {
        let columns: Vec<f64> = values
            .chunks(self.s.kappa.len())
            .map(|column| self.s.penalty.domain_mean(column))
            .collect();
        self.t.penalty.domain_mean(&columns)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn uneven(m: usize, length: f64) -> Vec<f64> {
        let u = |j: usize| (j as f64 / (m - 1) as f64).powf(1.6);
        (0..m).map(|j| 5.0 + length * u(j)).collect()
    }

    fn quadratic_form(t: &[f64], f: impl Fn(f64) -> f64) -> f64 {
        let k = CurvaturePenalty::new(t).matrix();
        let f = nalgebra::DVector::from_iterator(t.len(), t.iter().map(|&t| f(t)));
        f.dot(&(k * &f))
    }

    #[test]
    fn penalty_of_polynomials() {
        for (m, length) in [(3, 2.0), (4, 1.0), (20, 1.0), (57, 3.0)] {
            let t = uneven(m, length);
            // f'' = 0 and f'' = 6.
            let line = quadratic_form(&t, |t| 2.0 - 0.7 * (t - 5.0));
            assert!(line.abs() < 1e-8, "{line}");
            let square = quadratic_form(&t, |t| 3.0 * (t - 5.0).powi(2) + t);
            assert!((square / (36.0 * length) - 1.0).abs() < 1e-8, "{square}");
        }
        // f'' = 6u, integral 12 length³
        let cube = quadratic_form(&uneven(400, 2.0), |t| (t - 5.0).powi(3));
        assert!((cube / 96.0 - 1.0).abs() < 1e-4, "{cube}");
    }

    #[test]
    fn unit_basis_diagonalises_the_penalty() {
        for m in [3, 4, 5, 23] {
            let t = uneven(m, 1.3);
            let p = CurvaturePenalty::new(&t);
            let basis = p.unit_basis(&t);
            let form = p.quadratic_form(&FdMatrix::from_dmatrix(&basis));
            let dense = basis.transpose() * p.matrix() * &basis;
            for a in 0..m {
                for b in 0..m {
                    let expected = f64::from(u8::from(a == b && a >= 2));
                    assert!((form[a * m + b] - expected).abs() < 1e-8, "{m} {a} {b}");
                    assert!((dense[(a, b)] - expected).abs() < 1e-8, "{m} {a} {b}");
                }
            }
        }
    }

    /// The band solver against a dense solution of `(W + αK) f = W y`.
    #[test]
    fn smoother_solves_the_normal_equations() {
        for m in [3, 4, 5, 17] {
            let t = uneven(m, 1.3);
            let p = CurvaturePenalty::new(&t);
            for alpha in [1e-9, 1e-4, 0.3] {
                let w = DMatrix::from_diagonal(&nalgebra::DVector::from_vec(p.weights.clone()));
                let dense = (&w + p.matrix() * alpha).try_inverse().unwrap() * &w;
                let s = p.smoother(alpha).unwrap();
                let leverage = s.leverage();
                for j in 0..m {
                    let unit: Vec<f64> = (0..m).map(|i| f64::from(u8::from(i == j))).collect();
                    for (i, v) in s.apply(&unit).iter().enumerate() {
                        assert!((v - dense[(i, j)]).abs() < 1e-9, "{m} {alpha}");
                    }
                    assert!((leverage[j] - dense[(j, j)]).abs() < 1e-9, "{m} {alpha}");
                }
            }
        }
    }

    #[test]
    fn surface_smoother_solves_the_normal_equations() {
        let (s, t) = (uneven(5, 1.0), uneven(4, 2.0));
        let smoother = SurfaceSmoother::new(&s, &t).unwrap();
        let (p, q) = (CurvaturePenalty::new(&s), CurvaturePenalty::new(&t));
        let (ks, kt) = (p.matrix(), q.matrix());
        let (ls, lt) = (0.02, 0.3);
        // Index i + 5 j: s varies fastest.
        let w = |g: usize| p.weights[g % 5] * q.weights[g / 5];
        let a = DMatrix::from_fn(20, 20, |g, h| {
            let (i, j, k, l) = (g % 5, g / 5, h % 5, h / 5);
            let same = |a: usize, b: usize, v: f64| if a == b { v } else { 0.0 };
            same(g, h, w(g))
                + ls * same(j, l, q.weights[j]) * ks[(i, k)]
                + lt * same(i, k, p.weights[i]) * kt[(j, l)]
        });
        let dense = a.try_inverse().unwrap()
            * DMatrix::from_fn(20, 20, |g, h| if g == h { w(g) } else { 0.0 });
        let mut diagonal = Vec::new();
        for h in 0..20 {
            let unit: Vec<f64> = (0..20).map(|g| f64::from(u8::from(g == h))).collect();
            for (g, v) in smoother.apply(&unit, ls, lt).iter().enumerate() {
                assert!((v - dense[(g, h)]).abs() < 1e-10);
            }
            diagonal.push(dense[(h, h)]);
        }
        let mean = smoother.domain_mean(&diagonal);
        assert!((smoother.mean_leverage(ls, lt) - mean).abs() < 1e-10);
    }

    #[test]
    fn candidates_do_not_depend_on_the_grid() {
        let coarse = lambda_candidates(&uneven(11, 2.0), 2);
        let fine = lambda_candidates(&uneven(101, 2.0), 2);
        assert!(fine.ends_with(&coarse));
        assert_eq!(fine.len(), coarse.len() + 8);
        assert!((fine[fine.len() - 1] / 1600.0 - 1.0).abs() < 1e-12);
        assert!(lambda_candidates(&[0.0, 1.0], 2).is_empty());
    }
}
