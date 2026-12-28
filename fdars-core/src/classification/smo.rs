//! Sequential minimal optimization for the C-support vector machine (Fan, Chen & Lin 2005), with Newton steps over all
//! multipliers between the bounds in between.

use super::svm::SvmKernel;
use crate::error::FdarError;
use crate::linalg::{cholesky_d, cholesky_forward_back};

/// Most points between the bounds for a step of [`Dual::newton_step`], whose cost grows with the third power.
const MAX_FREE: usize = 400;

/// Most steps of this kind in a row.
const MAX_NEWTON_STEPS: usize = 50;

/// Memory for columns of the kernel matrix.
const CACHE_BYTES: usize = 100_000_000;

/// Value of the kernel for two points.
pub(super) fn kernel_value(kernel: SvmKernel, a: &[f64], b: &[f64]) -> f64 {
    match kernel {
        SvmKernel::Linear => a.iter().zip(b).map(|(a, b)| a * b).sum(),
        SvmKernel::Rbf { gamma } => {
            let square: f64 = a.iter().zip(b).map(|(a, b)| (a - b).powi(2)).sum();
            (-gamma.unwrap_or(1.0) * square).exp()
        }
    }
}

/// Columns of the kernel matrix. The least recently used one is replaced when the memory is used up.
struct KernelColumns<'a> {
    points: &'a [Vec<f64>],
    kernel: SvmKernel,
    capacity: usize,
    slot: Vec<Option<usize>>,
    columns: Vec<Vec<f64>>,
    owner: Vec<usize>,
    last_use: Vec<usize>,
    clock: usize,
}

impl<'a> KernelColumns<'a> {
    fn new(points: &'a [Vec<f64>], kernel: SvmKernel) -> Self {
        let n = points.len();
        Self {
            points,
            kernel,
            capacity: (CACHE_BYTES / (8 * n)).max(2),
            slot: vec![None; n],
            columns: Vec::new(),
            owner: Vec::new(),
            last_use: Vec::new(),
            clock: 0,
        }
    }

    /// Compute column `i` if it is not there. The column loaded before stays.
    fn load(&mut self, i: usize) -> usize {
        self.clock += 1;
        if let Some(s) = self.slot[i] {
            self.last_use[s] = self.clock;
            return s;
        }
        let point = &self.points[i];
        let values = self
            .points
            .iter()
            .map(|p| kernel_value(self.kernel, p, point));
        let s = if self.columns.len() < self.capacity {
            self.columns.push(values.collect());
            self.owner.push(i);
            self.last_use.push(self.clock);
            self.columns.len() - 1
        } else {
            let oldest = (0..self.capacity)
                .min_by_key(|&s| self.last_use[s])
                .unwrap_or(0);
            self.columns[oldest].clear();
            self.columns[oldest].extend(values);
            self.slot[self.owner[oldest]] = None;
            self.owner[oldest] = i;
            self.last_use[oldest] = self.clock;
            oldest
        };
        self.slot[i] = Some(s);
        s
    }
}

/// Solution for two classes with the decision function `Σ coefficients_i K(x_i, x) + intercept`.
pub(super) struct Solution {
    pub coefficients: Vec<f64>,
    pub intercept: f64,
    pub objective: f64,
    pub violation: f64,
    pub iterations: usize,
}

/// State of the dual problem in the signed multipliers `b_i = y_i a_i`.
///
/// Minimize `b'Kb / 2 - y'b` with `Σ b_i = 0` and `0 <= y_i b_i <= C`. `slopes` is the negative gradient
/// `y - K b`: at the solution it is the intercept for all points with `0 < y_i b_i < C`.
struct Dual<'a> {
    signs: &'a [f64],
    cost: f64,
    multipliers: Vec<f64>,
    slopes: Vec<f64>,
    diagonal: Vec<f64>,
}

impl Dual<'_> {
    /// How much multiplier `i` can still increase.
    fn room_above(&self, i: usize) -> f64 {
        let upper = if self.signs[i] > 0.0 { self.cost } else { 0.0 };
        upper - self.multipliers[i]
    }

    /// How much multiplier `i` can still decrease.
    fn room_below(&self, i: usize) -> f64 {
        let lower = if self.signs[i] > 0.0 { 0.0 } else { -self.cost };
        self.multipliers[i] - lower
    }

    /// Point with the largest slope among those that can increase.
    fn first(&self) -> Option<usize> {
        let mut best = None;
        let mut largest = f64::NEG_INFINITY;
        for (i, &s) in self.slopes.iter().enumerate() {
            if s > largest && self.room_above(i) > 0.0 {
                (best, largest) = (Some(i), s);
            }
        }
        best
    }

    /// Smallest slope among the points that can decrease.
    fn smallest_slope(&self) -> f64 {
        let can_decrease = (0..self.slopes.len()).filter(|&i| self.room_below(i) > 0.0);
        can_decrease.fold(f64::INFINITY, |low, i| low.min(self.slopes[i]))
    }

    /// Curvature of the objective when `i` increases and `j` decreases. For equal points it is 0, and a very small
    /// value takes the step to the bound.
    fn curvature(&self, i: usize, j: usize, k_ij: f64) -> f64 {
        let curvature = self.diagonal[i] + self.diagonal[j] - 2.0 * k_ij;
        if curvature > 0.0 {
            curvature
        } else {
            1e-12
        }
    }

    /// Point that decreases the objective most together with `i`, and the smallest slope of all points that can
    /// decrease.
    fn second(&self, i: usize, column: &[f64]) -> (Option<usize>, f64) {
        let mut best = None;
        let mut largest_gain = 0.0;
        let mut smallest = f64::INFINITY;
        for (j, &s) in self.slopes.iter().enumerate() {
            if self.room_below(j) <= 0.0 {
                continue;
            }
            smallest = smallest.min(s);
            let difference = self.slopes[i] - s;
            if difference > 0.0 {
                let gain = difference * difference / self.curvature(i, j, column[j]);
                if gain > largest_gain {
                    (best, largest_gain) = (Some(j), gain);
                }
            }
        }
        (best, smallest)
    }

    /// Move `i` up and `j` down to the minimum of the objective. False if the step is lost by rounding.
    fn step(&mut self, i: usize, j: usize, column_i: &[f64], column_j: &[f64]) -> bool {
        let (above, below) = (self.room_above(i), self.room_below(j));
        let free = (self.slopes[i] - self.slopes[j]) / self.curvature(i, j, column_i[j]);
        let step = free.min(above).min(below);
        let before = (self.multipliers[i], self.multipliers[j]);
        // At a bound the value is exact.
        self.multipliers[i] = if step == above {
            self.signs[i].max(0.0) * self.cost
        } else {
            before.0 + step
        };
        self.multipliers[j] = if step == below {
            self.signs[j].min(0.0) * self.cost
        } else {
            before.1 - step
        };
        for ((s, a), b) in self.slopes.iter_mut().zip(column_i).zip(column_j) {
            *s -= step * (a - b);
        }
        before != (self.multipliers[i], self.multipliers[j])
    }

    /// Points with a multiplier between the bounds.
    fn free(&self) -> Vec<usize> {
        let is_free = |&i: &usize| self.room_above(i) > 0.0 && self.room_below(i) > 0.0;
        (0..self.slopes.len()).filter(is_free).collect()
    }

    /// Minimize the objective over the multipliers between the bounds, or move them in this direction until one of them
    /// reaches a bound. Returns whether another such step is useful, which is the case after a bound was reached.
    ///
    /// Steps with two points need very many iterations if the cost is large and the kernel matrix has a low rank.
    fn newton_step(&mut self, columns: &mut KernelColumns) -> bool {
        let free = self.free();
        let f = free.len();
        if !(2..=MAX_FREE.min(columns.capacity)).contains(&f) {
            return false;
        }
        let slots: Vec<usize> = free.iter().map(|&i| columns.load(i)).collect();
        let kernel = |a: usize, b: usize| columns.columns[slots[a]][free[b]];
        let Some(direction) = self.newton_direction(&free, kernel) else {
            return false;
        };

        let slope: f64 = free
            .iter()
            .zip(&direction)
            .map(|(&i, d)| self.slopes[i] * d)
            .sum();
        let mut change = vec![0.0; self.slopes.len()];
        for (&slot, d) in slots.iter().zip(&direction) {
            for (c, k) in change.iter_mut().zip(&columns.columns[slot]) {
                *c += d * k;
            }
        }
        let curvature: f64 = free
            .iter()
            .zip(&direction)
            .map(|(&i, d)| change[i] * d)
            .sum();
        if slope.is_nan() || slope <= 0.0 {
            return false;
        }
        let to_minimum = if curvature > 0.0 {
            slope / curvature
        } else {
            f64::INFINITY
        };
        let to_bound = |(&i, &d): (&usize, &f64)| {
            if d > 0.0 {
                self.room_above(i) / d
            } else if d < 0.0 {
                self.room_below(i) / -d
            } else {
                f64::INFINITY
            }
        };
        let limits: Vec<f64> = free.iter().zip(&direction).map(to_bound).collect();
        let step = limits.iter().copied().fold(to_minimum, f64::min);
        if !step.is_finite() {
            return false;
        }
        for ((&i, d), limit) in free.iter().zip(&direction).zip(&limits) {
            let (lower, upper) = (
                self.signs[i].min(0.0) * self.cost,
                self.signs[i].max(0.0) * self.cost,
            );
            self.multipliers[i] = match *limit <= step {
                true if *d > 0.0 => upper,
                true => lower,
                false => (self.multipliers[i] + step * d).clamp(lower, upper),
            };
        }
        for (s, c) in self.slopes.iter_mut().zip(&change) {
            *s -= step * c;
        }
        step < to_minimum
    }

    /// Direction from the multipliers of the points `free` to the minimum of the objective with the same sum. A small
    /// ridge makes it unique.
    fn newton_direction(
        &self,
        free: &[usize],
        kernel: impl Fn(usize, usize) -> f64,
    ) -> Option<Vec<f64>> {
        let f = free.len();
        let ridge = 1e-10 * free.iter().map(|&i| self.diagonal[i]).fold(0.0, f64::max);
        let mut matrix = vec![0.0; f * f];
        for a in 0..f {
            for b in 0..f {
                matrix[a * f + b] = kernel(a, b);
            }
            matrix[a * f + a] += ridge;
        }
        let factor = cholesky_d(&matrix, f).ok()?;
        let slopes: Vec<f64> = free.iter().map(|&i| self.slopes[i]).collect();
        let to_slopes = cholesky_forward_back(&factor, &slopes, f);
        let to_ones = cholesky_forward_back(&factor, &vec![1.0; f], f);
        let shift = to_slopes.iter().sum::<f64>() / to_ones.iter().sum::<f64>();
        let direction = to_slopes.iter().zip(&to_ones).map(|(s, o)| s - shift * o);
        let direction: Vec<f64> = direction.collect();
        // The sum is 0 except for rounding errors, which are removed.
        let mean = direction.iter().sum::<f64>() / f as f64;
        Some(direction.iter().map(|d| d - mean).collect())
    }

    /// Set multipliers that differ from a bound only by the rounding errors of many steps to the bound. Otherwise their
    /// points would count as between the bounds and decide on the intercept.
    fn clear_rounding(&mut self) {
        let largest = self.multipliers.iter().fold(0.0_f64, |m, b| m.max(b.abs()));
        for i in 0..self.multipliers.len() {
            if self.multipliers[i].abs() <= 1e-13 * largest {
                self.multipliers[i] = 0.0;
            } else if self.cost - self.multipliers[i].abs() <= 1e-13 * largest {
                self.multipliers[i] = self.signs[i] * self.cost;
            }
        }
    }

    /// Compute the slopes again from the multipliers. Returns the size of their rounding errors.
    fn refresh(&mut self, points: &[Vec<f64>], kernel: SvmKernel) -> f64 {
        let support: Vec<usize> = (0..points.len())
            .filter(|&j| self.multipliers[j] != 0.0)
            .collect();
        let mut largest = 0.0_f64;
        for (i, p) in points.iter().enumerate() {
            let (mut sum, mut size) = (0.0, 0.0);
            for &j in &support {
                let term = self.multipliers[j] * kernel_value(kernel, &points[j], p);
                sum += term;
                size += term.abs();
            }
            self.slopes[i] = self.signs[i] - sum;
            largest = largest.max(size);
        }
        1e-14 * largest
    }

    /// Largest violation of the optimality conditions, 0 if there is none.
    fn violation(&self) -> f64 {
        let up = self.first().map_or(f64::NEG_INFINITY, |i| self.slopes[i]);
        (up - self.smallest_slope()).max(0.0)
    }

    /// Mean slope of the points between the bounds; without any, the middle of the possible values.
    fn intercept(&self) -> f64 {
        let free = self.free();
        if !free.is_empty() {
            return free.iter().map(|&i| self.slopes[i]).sum::<f64>() / free.len() as f64;
        }
        let up = self.first().map_or(0.0, |i| self.slopes[i]);
        0.5 * (up + self.smallest_slope())
    }

    /// `b'Kb / 2 - y'b`, with `Kb = y - slopes`.
    fn objective(&self) -> f64 {
        let terms = self.multipliers.iter().zip(self.signs).zip(&self.slopes);
        -0.5 * terms.map(|((b, y), s)| b * (y + s)).sum::<f64>()
    }
}

/// Solve the dual problem for `points` with the classes `signs` (1 or −1, both present).
///
/// Stops if the largest violation of the optimality conditions, computed from the final multipliers, is below
/// `tolerance` or in the range of the rounding errors.
pub(super) fn solve(
    points: &[Vec<f64>],
    signs: &[f64],
    kernel: SvmKernel,
    cost: f64,
    tolerance: f64,
    max_iterations: usize,
) -> Result<Solution, FdarError> {
    let mut columns = KernelColumns::new(points, kernel);
    let mut dual = Dual {
        signs,
        cost,
        multipliers: vec![0.0; points.len()],
        slopes: signs.to_vec(),
        diagonal: points.iter().map(|p| kernel_value(kernel, p, p)).collect(),
    };
    let mut iterations = 0;
    let mut rounding = 0.0;
    loop {
        let moved = improve(
            &mut dual,
            &mut columns,
            tolerance.max(rounding),
            max_iterations,
            &mut iterations,
        );
        dual.clear_rounding();
        rounding = dual.refresh(points, kernel);
        if !rounding.is_finite() {
            return Err(FdarError::ComputationFailed {
                operation: "support vector machine",
                detail: "the kernel values overflow; use scaled features".to_string(),
            });
        }
        let violation = dual.violation();
        if violation <= tolerance.max(rounding) {
            return Ok(Solution {
                intercept: dual.intercept(),
                objective: dual.objective(),
                coefficients: dual.multipliers,
                violation,
                iterations,
            });
        }
        if !moved || iterations >= max_iterations {
            return Err(FdarError::ComputationFailed {
                operation: "support vector machine",
                detail: format!(
                    "the optimality conditions are violated by {violation:e} after {iterations} iterations; \
                     use a smaller cost, scaled features or a larger tolerance"
                ),
            });
        }
    }
}

/// Take steps until the updated slopes violate the conditions by at most `tolerance`. False if no step was possible.
fn improve(
    dual: &mut Dual,
    columns: &mut KernelColumns,
    tolerance: f64,
    max_iterations: usize,
    iterations: &mut usize,
) -> bool {
    let start = *iterations;
    let newton_period = dual.slopes.len().max(1000);
    while *iterations < max_iterations {
        let Some(i) = dual.first() else { break };
        let slot_i = columns.load(i);
        let (second, smallest) = dual.second(i, &columns.columns[slot_i]);
        if dual.slopes[i] - smallest <= tolerance {
            break;
        }
        let Some(j) = second else { break };
        let slot_j = columns.load(j);
        *iterations += 1;
        if !dual.step(i, j, &columns.columns[slot_i], &columns.columns[slot_j]) {
            break;
        }
        if *iterations % newton_period == 0 {
            let mut steps = 0;
            while steps < MAX_NEWTON_STEPS && dual.newton_step(columns) {
                steps += 1;
            }
        }
    }
    *iterations > start
}
