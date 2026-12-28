//! Criterion and damped Gauss-Newton steps of [`smooth_monotone`](crate::smooth_basis::smooth_monotone).
//!
//! The plain Gauss-Newton steps solve one system for the data and the penalty `λR`. A constant and a linear
//! `w` have no penalty, but with a large λ the rounding errors of `λR` exceed what the data say about them.
//! Here the coefficients are split into these two directions, for which the penalty is exactly 0, and the
//! rest, which is eliminated first. So any λ gives a system that can be solved. A step has to lower the
//! penalised sum of squares.

use crate::error::FdarError;
use crate::linalg::cholesky_solve;
use nalgebra::DMatrix;

/// Levenberg ridge, relative to the squared Jacobian columns.
pub(crate) const MONOTONE_RIDGE: f64 = 1e-6;

/// The parameters `(β₀, β₁, α)`.
#[derive(Debug, Clone)]
pub(crate) struct MonotoneParams {
    pub beta0: f64,
    pub beta1: f64,
    pub alpha: Vec<f64>,
}

/// Data, basis and penalty of a monotone smooth.
pub(crate) struct MonotoneProblem<'a> {
    pub data: &'a [f64],
    pub argvals: &'a [f64],
    /// `Ψ_j(t_i)`, column-major with one row per point; missing columns are 0.
    pub basis: &'a [f64],
    /// Number of coefficients of `w`.
    pub k: usize,
    pub lambda: f64,
    /// Range of the data and of the grid.
    pub y_unit: f64,
    pub t_unit: f64,
    /// Orthonormal directions of `α`, one per column: first the constant and the linear `w`.
    directions: DMatrix<f64>,
    /// `λR` in these directions, exactly 0 for the first two.
    penalty: DMatrix<f64>,
}

/// Result of [`MonotoneProblem::damped_fit`].
pub(crate) struct DampedFit {
    pub params: MonotoneParams,
    pub criterion: f64,
    pub iterations: usize,
    pub converged: bool,
}

impl DampedFit {
    /// Parameters, number of iterations and whether they converged.
    pub(crate) fn into_parts(self) -> (MonotoneParams, usize, bool) {
        (self.params, self.iterations, self.converged)
    }
}

/// Normal equations of one step; the directions are in reverse order, so that those with a penalty come
/// first, then `β₀` and `β₁`.
struct NormalEquations {
    matrix: Vec<f64>,
    gradient: Vec<f64>,
}

/// Orthonormal directions of the coefficients: a constant and a linear `w`, then all others. Coefficients
/// without a penalty of their own (basis functions that are 0 on the domain) are left out.
fn penalty_directions(penalty_col: &[f64], size: usize, k: usize) -> DMatrix<f64> {
    let active: Vec<usize> = (0..k)
        .filter(|&j| penalty_col[j + j * size] > 0.0)
        .collect();
    let n = active.len();
    if n < 3 {
        return DMatrix::identity(k, k);
    }
    // The knots are evenly spaced, so linear functions have linear coefficients.
    let spanning = DMatrix::from_fn(n, n, |i, j| match j {
        0 => 1.0,
        1 => i as f64 - 0.5 * (n - 1) as f64,
        _ => f64::from(u8::from(i == j)),
    });
    let q = spanning.qr().q();
    let mut directions = DMatrix::zeros(k, n);
    for (i, &row) in active.iter().enumerate() {
        for j in 0..n {
            directions[(row, j)] = q[(i, j)];
        }
    }
    directions
}

impl<'a> MonotoneProblem<'a> {
    /// `penalty_col` is the matrix R with `size` rows.
    pub(crate) fn new(
        data: &'a [f64],
        argvals: &'a [f64],
        basis: &'a [f64],
        k: usize,
        (penalty_col, size): (&[f64], usize),
        lambda: f64,
        y_unit: f64,
    ) -> Self {
        let directions = penalty_directions(penalty_col, size, k);
        let r = DMatrix::from_fn(k, k, |a, b| penalty_col[a + b * size]);
        let projected = directions.transpose() * r * &directions;
        let penalty = DMatrix::from_fn(projected.nrows(), projected.nrows(), |a, b| {
            if a < 2 || b < 2 {
                0.0
            } else {
                lambda * 0.5 * (projected[(a, b)] + projected[(b, a)])
            }
        });
        Self {
            data,
            argvals,
            basis,
            k,
            lambda,
            y_unit,
            t_unit: argvals[argvals.len() - 1] - argvals[0],
            directions,
            penalty,
        }
    }

    fn psi(&self, i: usize, j: usize) -> f64 {
        self.basis
            .get(i + j * self.data.len())
            .copied()
            .unwrap_or(0.0)
    }

    /// Cumulative trapezoidal integrals `W[i] = ∫ exp(w(u)) du` and `∫ exp(w(u))·Ψ_j(u) du` (row-major)
    /// from the start of the grid to point `i`.
    pub(crate) fn integrals(&self, alpha: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let (m, k) = (self.data.len(), self.k);
        let mut exp_w = vec![0.0_f64; m];
        for i in 0..m {
            let w_i: f64 = (0..k).map(|j| alpha[j] * self.psi(i, j)).sum();
            exp_w[i] = w_i.clamp(-30.0, 30.0).exp();
        }
        let mut w_int = vec![0.0_f64; m];
        let mut iexp_psi = vec![0.0_f64; m * k];
        for i in 1..m {
            let dt = self.argvals[i] - self.argvals[i - 1];
            w_int[i] = w_int[i - 1] + 0.5 * (exp_w[i - 1] + exp_w[i]) * dt;
            for j in 0..k {
                let integrand_prev = exp_w[i - 1] * self.psi(i - 1, j);
                let integrand_cur = exp_w[i] * self.psi(i, j);
                iexp_psi[i * k + j] =
                    iexp_psi[(i - 1) * k + j] + 0.5 * (integrand_prev + integrand_cur) * dt;
            }
        }
        (w_int, iexp_psi)
    }

    /// Coefficients of `α` in the directions.
    fn components(&self, alpha: &[f64]) -> Vec<f64> {
        (0..self.directions.ncols())
            .map(|c| {
                (0..self.k)
                    .map(|j| self.directions[(j, c)] * alpha[j])
                    .sum()
            })
            .collect()
    }

    /// Penalised sum of squares, with `w_int` from [`integrals`](Self::integrals).
    pub(crate) fn criterion(&self, params: &MonotoneParams, w_int: &[f64]) -> f64 {
        let sse: f64 = self
            .data
            .iter()
            .zip(w_int)
            .map(|(y, w)| (y - (params.beta0 + params.beta1 * w)).powi(2))
            .sum();
        let g = self.components(&params.alpha);
        let n = g.len();
        let rough: f64 = (0..n * n)
            .map(|c| g[c % n] * self.penalty[(c % n, c / n)] * g[c / n])
            .sum();
        sse + rough
    }

    fn normal_equations(&self, params: &MonotoneParams) -> NormalEquations {
        let (w_int, iexp_psi) = self.integrals(&params.alpha);
        let (n, m, k) = (self.directions.ncols(), self.data.len(), self.k);
        let p = n + 2;
        let mut matrix = vec![0.0; p * p];
        let mut gradient = vec![0.0; p];
        let mut row = vec![0.0; p];
        for i in 0..m {
            let resid = self.data[i] - (params.beta0 + params.beta1 * w_int[i]);
            for c in 0..n {
                let slope: f64 = (0..k)
                    .map(|j| iexp_psi[i * k + j] * self.directions[(j, c)])
                    .sum();
                row[n - 1 - c] = params.beta1 * slope;
            }
            row[n] = 1.0;
            row[n + 1] = w_int[i];
            for a in 0..p {
                gradient[a] += row[a] * resid;
                for b in 0..p {
                    matrix[a * p + b] += row[a] * row[b];
                }
            }
        }
        let g = self.components(&params.alpha);
        for a in 0..n {
            let (ra, diagonal) = (n - 1 - a, (n - 1 - a) * (p + 1));
            matrix[diagonal] += MONOTONE_RIDGE * (self.y_unit * self.y_unit + matrix[diagonal]);
            for b in 0..n {
                matrix[ra * p + (n - 1 - b)] += self.penalty[(a, b)];
                gradient[ra] -= self.penalty[(a, b)] * g[b];
            }
        }
        for (d, unit) in [(n, 1.0), (n + 1, self.t_unit * self.t_unit)] {
            matrix[d * (p + 1)] += MONOTONE_RIDGE * (unit + matrix[d * (p + 1)]);
        }
        NormalEquations { matrix, gradient }
    }

    /// Parameters after the step `delta`.
    fn moved(&self, params: &MonotoneParams, delta: &[f64]) -> MonotoneParams {
        let n = self.directions.ncols();
        let alpha = (0..self.k)
            .map(|j| {
                let step: f64 = (0..n)
                    .map(|c| self.directions[(j, c)] * delta[n - 1 - c])
                    .sum();
                params.alpha[j] + step
            })
            .collect();
        MonotoneParams {
            beta0: params.beta0 + delta[n],
            beta1: params.beta1 + delta[n + 1],
            alpha,
        }
    }

    /// Whether the full step shows that the parameters are at a minimum: it is tiny, or it is small and
    /// promises no decrease above the rounding errors of the criterion.
    fn at_minimum(&self, delta: &[f64], gradient: &[f64]) -> bool {
        let n = self.directions.ncols();
        let (d0, d1) = (
            delta[n] / self.y_unit,
            delta[n + 1] * self.t_unit / self.y_unit,
        );
        let squares: f64 = delta[..n].iter().map(|d| d * d).sum();
        let norm = (squares + d0 * d0 + d1 * d1).sqrt();
        let decrease: f64 = gradient.iter().zip(delta).map(|(g, d)| g * d).sum();
        norm < 1e-8 || (norm < 1e-4 && decrease <= 1e-12 * self.y_unit * self.y_unit)
    }

    /// Minimise the penalised sum of squares from `start`; every step lowers it.
    ///
    /// # Errors
    ///
    /// [`FdarError::ComputationFailed`] if the first system cannot be solved.
    pub(crate) fn damped_fit(
        &self,
        start: MonotoneParams,
        max_iter: usize,
    ) -> Result<DampedFit, FdarError> {
        let criterion = self.criterion(&start, &self.integrals(&start.alpha).0);
        let mut fit = DampedFit {
            params: start,
            criterion,
            iterations: 0,
            converged: false,
        };
        let mut damping = 0.0;
        while fit.iterations < max_iter && !fit.converged {
            let system = self.normal_equations(&fit.params);
            let full = cholesky_solve(&system.matrix, &system.gradient, system.gradient.len());
            if fit.iterations == 0 {
                full.clone()?;
            }
            fit.iterations += 1;
            fit.converged = full.is_ok_and(|d| self.at_minimum(&d, &system.gradient));
            if !self.lower(&mut fit, &system, &mut damping) {
                break;
            }
        }
        Ok(fit)
    }

    /// Damp the step until it lowers the criterion; `false` if no step does.
    fn lower(&self, fit: &mut DampedFit, system: &NormalEquations, damping: &mut f64) -> bool {
        let p = system.gradient.len();
        for _ in 0..40 {
            let mut matrix = system.matrix.clone();
            for d in 0..p {
                matrix[d * (p + 1)] *= 1.0 + *damping;
            }
            if let Ok(delta) = cholesky_solve(&matrix, &system.gradient, p) {
                let params = self.moved(&fit.params, &delta);
                let criterion = self.criterion(&params, &self.integrals(&params.alpha).0);
                if criterion < fit.criterion {
                    fit.params = params;
                    fit.criterion = criterion;
                    *damping = if *damping > 1e-6 { 0.2 * *damping } else { 0.0 };
                    return true;
                }
            }
            *damping = (4.0 * *damping).max(1e-4);
        }
        false
    }
}
