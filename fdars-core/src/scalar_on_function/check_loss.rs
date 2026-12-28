//! Exact minimum of the check loss `Σ ρ_τ(yᵢ − xᵢᵀb)` with `ρ_τ(r) = r (τ − 1{r < 0})`, for `fregre_quantile`.
//!
//! The loss is linear between the hyperplanes on which a residual is 0, so it has its minimum at a vertex: a point
//! where p residuals are 0. As in the simplex method of Koenker & d'Orey (1987), the search goes from vertex to
//! vertex along the edges on which the loss decreases, each time to the minimum on the edge.
//!
//! Two cases need rules, so that the search ends and the result does not depend on the order of the rows:
//!
//! * More than p residuals are 0 at a vertex. The responses are treated as `yᵢ + ε eᵢ` with fixed random numbers eᵢ
//!   and an infinitely small ε. This only decides on which side of 0 such a residual is; ε is never a number.
//! * The minimum is not unique. The minimum with the smallest `(b₀, b₁, ...)` in lexicographic order is found by
//!   also going along edges on which the loss is constant and the first changing coefficient decreases.

use crate::error::FdarError;
use nalgebra::{DMatrix, DVector};
use rand::prelude::*;

/// Size of rounding errors relative to the terms of a sum.
const ROUNDING: f64 = 1e-13;

/// Design (n × p, row-major) and response, both around 1 in size.
pub(super) struct CheckLoss {
    x: Vec<f64>,
    y: Vec<f64>,
    /// The numbers eᵢ.
    side: Vec<f64>,
    p: usize,
}

/// A number `value + ε side`.
#[derive(Clone, Copy)]
struct Perturbed {
    value: f64,
    side: f64,
}

impl Perturbed {
    fn is_positive(self) -> bool {
        self.value > 0.0 || (self.value == 0.0 && self.side > 0.0)
    }
}

/// The point where the residuals of the rows `basis` are 0.
struct Vertex {
    basis: Vec<usize>,
    /// Inverse of the rows `basis` of the design. Column k is the direction in which only the k-th of these fitted
    /// values changes.
    inverse: DMatrix<f64>,
    b: DVector<f64>,
    residuals: Vec<Perturbed>,
    /// Rounding errors of the residuals.
    errors: Vec<f64>,
}

/// An edge of a vertex on which the loss decreases, or a coefficient if the loss is constant.
struct Edge {
    /// Position in the basis of the row whose residual does not stay 0.
    leaving: usize,
    direction: DVector<f64>,
    /// Derivative of the loss along `direction`.
    slope: f64,
    /// Absolute value below which `slope` is a rounding error.
    slope_error: f64,
}

fn failed(detail: &str) -> FdarError {
    FdarError::ComputationFailed {
        operation: "quantile regression",
        detail: detail.to_string(),
    }
}

/// Whether the first entry that is not a rounding error is negative.
fn first_change_is_negative(direction: &DVector<f64>) -> bool {
    let limit = 1e-9 * direction.amax();
    direction
        .iter()
        .find(|d| d.abs() > limit)
        .is_some_and(|&d| d < 0.0)
}

/// `row` without its projections on orthonormal vectors.
fn orthogonal_part(mut row: DVector<f64>, orthonormal: &[DVector<f64>]) -> DVector<f64> {
    // Twice, against rounding errors.
    for q in orthonormal.iter().chain(orthonormal) {
        row.axpy(-q.dot(&row), q, 1.0);
    }
    row
}

impl CheckLoss {
    /// `x` has the p columns of the n rows, row by row.
    pub(super) fn new(x: Vec<f64>, y: Vec<f64>, p: usize) -> Self {
        let mut rng = StdRng::seed_from_u64(129);
        let side = y.iter().map(|_| rng.gen_range(1.0..2.0)).collect();
        Self { x, y, side, p }
    }

    fn row(&self, i: usize) -> &[f64] {
        &self.x[i * self.p..(i + 1) * self.p]
    }

    fn dot(&self, i: usize, b: &DVector<f64>) -> f64 {
        self.row(i).iter().zip(b.iter()).map(|(x, b)| x * b).sum()
    }

    /// Coefficients with the minimum loss at the level `tau`.
    ///
    /// `guess` are approximate residuals. They only affect the time.
    pub(super) fn minimize(&self, tau: f64, guess: &[f64]) -> Result<Vec<f64>, FdarError> {
        let n = self.y.len();
        let mut vertex = self.vertex(self.first_basis(guess)?)?;
        for _ in 0..200 + 20 * (n + self.p) {
            let Some(edge) = self.descending_edge(&vertex, tau) else {
                return Ok(vertex.b.iter().copied().collect());
            };
            let entering = self
                .minimum_on_edge(&vertex, &edge)
                .ok_or_else(|| failed("the check loss has no minimum on an edge"))?;
            let mut basis = vertex.basis;
            basis[edge.leaving] = entering;
            vertex = self.vertex(basis)?;
        }
        Err(failed(
            "no minimum found; the design may be nearly collinear, try fewer components",
        ))
    }

    /// p independent rows, those with small residuals first.
    fn first_basis(&self, guess: &[f64]) -> Result<Vec<usize>, FdarError> {
        let n = self.y.len();
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| guess[a].abs().total_cmp(&guess[b].abs()));
        let mut basis: Vec<usize> = Vec::with_capacity(self.p);
        let mut orthogonal: Vec<DVector<f64>> = Vec::with_capacity(self.p);
        // Rows that are nearly dependent on the ones before are taken only if there are no others.
        for limit in [1e-2, 1e-5, 1e-10] {
            for &i in &order {
                if basis.len() == self.p {
                    return Ok(basis);
                }
                let row = DVector::from_row_slice(self.row(i));
                let norm = row.norm();
                let rest = orthogonal_part(row, &orthogonal);
                let rest_norm = rest.norm();
                if rest_norm > limit * norm && !basis.contains(&i) {
                    orthogonal.push(rest / rest_norm);
                    basis.push(i);
                }
            }
        }
        if basis.len() == self.p {
            Ok(basis)
        } else {
            Err(failed("the design is singular"))
        }
    }

    fn vertex(&self, basis: Vec<usize>) -> Result<Vertex, FdarError> {
        let p = self.p;
        let rows = DMatrix::from_fn(p, p, |k, j| self.row(basis[k])[j]);
        let inverse = rows
            .clone()
            .try_inverse()
            .ok_or_else(|| failed("singular vertex; the design may be nearly collinear"))?;
        let y = DVector::from_fn(p, |k, _| self.y[basis[k]]);
        let mut b = &inverse * &y;
        let correction = &inverse * (&y - &rows * &b);
        b += correction;
        let b_side = &inverse * DVector::from_fn(p, |k, _| self.side[basis[k]]);
        let b_size = inverse.abs() * y.abs();

        let n = self.y.len();
        let mut errors = vec![0.0; n];
        let mut residuals = Vec::with_capacity(n);
        for i in 0..n {
            let size: f64 = self
                .row(i)
                .iter()
                .zip(b_size.iter())
                .map(|(x, b)| x.abs() * b)
                .sum();
            errors[i] = ROUNDING * (self.y[i].abs() + size);
            let value = self.y[i] - self.dot(i, &b);
            residuals.push(Perturbed {
                value: if value.abs() <= errors[i] { 0.0 } else { value },
                side: self.side[i] - self.dot(i, &b_side),
            });
        }
        for &i in &basis {
            residuals[i] = Perturbed {
                value: 0.0,
                side: 0.0,
            };
        }
        Ok(Vertex {
            basis,
            inverse,
            b,
            residuals,
            errors,
        })
    }

    /// Sum of the rows times the derivatives of their losses, without the basis, and the sum of its absolute terms.
    fn gradient(&self, vertex: &Vertex, tau: f64) -> (DVector<f64>, DVector<f64>) {
        let mut gradient = DVector::zeros(self.p);
        let mut size = DVector::zeros(self.p);
        let mut in_basis = vec![false; self.y.len()];
        vertex.basis.iter().for_each(|&i| in_basis[i] = true);
        for i in (0..self.y.len()).filter(|&i| !in_basis[i]) {
            let positive = vertex.residuals[i].is_positive();
            let weight = if positive { tau } else { tau - 1.0 };
            for (j, x) in self.row(i).iter().enumerate() {
                gradient[j] += weight * x;
                size[j] += (weight * x).abs();
            }
        }
        (gradient, size)
    }

    /// The edge with the steepest descent of the loss. If the loss does not decrease on any edge, one on which it is
    /// constant and the first changing coefficient decreases.
    fn descending_edge(&self, vertex: &Vertex, tau: f64) -> Option<Edge> {
        let (gradient, size) = self.gradient(vertex, tau);
        let mut steepest: Option<Edge> = None;
        let mut constant: Option<Edge> = None;
        for leaving in 0..self.p {
            let column = vertex.inverse.column(leaving);
            let g = gradient.dot(&column);
            let slope_error = ROUNDING * (1.0 + size.dot(&column.abs()));
            for (sign, slope) in [(1.0, 1.0 - tau - g), (-1.0, tau + g)] {
                let edge = Edge {
                    leaving,
                    direction: sign * column,
                    slope,
                    slope_error,
                };
                if slope < -slope_error {
                    if steepest.as_ref().map_or(true, |e| slope < e.slope) {
                        steepest = Some(edge);
                    }
                } else if slope <= slope_error && first_change_is_negative(&edge.direction) {
                    constant = constant.or(Some(edge));
                }
            }
        }
        steepest.or(constant)
    }

    /// The row whose residual gets 0 where the loss stops decreasing along the edge.
    fn minimum_on_edge(&self, vertex: &Vertex, edge: &Edge) -> Option<usize> {
        let steepest = edge.direction.amax();
        // Rows whose residuals cross 0, with the position on the edge and its rounding error.
        let mut crossings: Vec<(Perturbed, f64, usize, f64)> = Vec::new();
        for (i, r) in vertex.residuals.iter().enumerate() {
            let change = self.dot(i, &edge.direction);
            let size: f64 = self.row(i).iter().map(|x| x.abs()).sum::<f64>() * steepest;
            let in_basis = r.value == 0.0 && r.side == 0.0;
            if in_basis || change.abs() <= 1e-11 * size || r.is_positive() != (change > 0.0) {
                continue;
            }
            let at = Perturbed {
                value: r.value / change,
                side: r.side / change,
            };
            crossings.push((at, vertex.errors[i] / change.abs(), i, change.abs()));
        }
        crossings.sort_by(|a, b| a.0.value.total_cmp(&b.0.value));
        order_ties(&mut crossings);

        let mut slope = edge.slope;
        let decreases = first_change_is_negative(&edge.direction);
        for (_, _, i, change) in crossings {
            slope += change;
            let constant = slope.abs() <= edge.slope_error;
            let descends = slope < -edge.slope_error || (constant && decreases);
            if !descends {
                return Some(i);
            }
        }
        None
    }
}

/// Order crossings at the same position, up to rounding errors, by the side.
fn order_ties(crossings: &mut [(Perturbed, f64, usize, f64)]) {
    let mut start = 0;
    while start < crossings.len() {
        let (first, error, ..) = crossings[start];
        let same = crossings[start..]
            .iter()
            .take_while(|c| c.0.value - first.value <= error + c.1)
            .count();
        let end = start + same.max(1);
        crossings[start..end].sort_by(|a, b| a.0.side.total_cmp(&b.0.side));
        start = end;
    }
}
