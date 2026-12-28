//! Partial likelihood of the Cox model, for [`fregre_cox`](super::fregre_cox).

use super::cox::CoxTies;
use crate::error::FdarError;
use crate::linalg::{cholesky_factor, cholesky_forward_back, sum_of_squares, varies};
use crate::matrix::FdMatrix;

const MAX_ITERATIONS: usize = 100;

/// Curves with the same time, as positions in [`TimeOrder::order`]: first the events, then the censored ones.
#[derive(Clone, Copy)]
struct TimeGroup {
    start: usize,
    end_events: usize,
    end: usize,
}

/// The curves in the order of decreasing time, so that those before the end of a group are its risk set.
pub(super) struct TimeOrder {
    order: Vec<usize>,
    groups: Vec<TimeGroup>,
    /// Number of curves in the risk set of the first event.
    at_risk: usize,
}

impl TimeOrder {
    pub(super) fn new(times: &[f64], events: &[bool]) -> Self {
        let mut order: Vec<usize> = (0..times.len()).collect();
        // Adding 0 makes -0 and 0 the same time.
        let time = |i: usize| times[i] + 0.0;
        order.sort_by(|&a, &b| {
            time(b)
                .total_cmp(&time(a))
                .then_with(|| events[b].cmp(&events[a]))
        });
        let mut groups = Vec::new();
        let mut at_risk = 0;
        let mut start = 0;
        for tied in order.chunk_by(|&a, &b| time(a) == time(b)) {
            let n_events = tied.iter().filter(|&&i| events[i]).count();
            let end = start + tied.len();
            groups.push(TimeGroup {
                start,
                end_events: start + n_events,
                end,
            });
            if n_events > 0 {
                at_risk = end;
            }
            start = end;
        }
        Self {
            order,
            groups,
            at_risk,
        }
    }

    /// The times with events, in increasing order.
    pub(super) fn event_times(&self, times: &[f64]) -> Vec<f64> {
        let with_events = self.groups.iter().rev().filter(|g| g.end_events > g.start);
        with_events
            .map(|g| times[self.order[g.start]] + 0.0)
            .collect()
    }

    /// Harrell's concordance index: the share of the comparable pairs in which the curve with the shorter time has
    /// the larger `risk`; pairs with the same risk count one half. O(n log n).
    pub(super) fn concordance(&self, risk: &[f64]) -> f64 {
        let rank = tied_ranks(risk);
        let mut later = RankCounts::new(risk.len());
        let (mut twice_concordant, mut comparable) = (0u64, 0u64);
        for g in &self.groups {
            for &i in &self.order[g.end_events..g.end] {
                later.add(rank[i]);
            }
            for &i in &self.order[g.start..g.end_events] {
                let below = later.count_below(rank[i]);
                let tied = later.count_below(rank[i] + 1) - below;
                twice_concordant += 2 * below + tied;
                comparable += later.total;
            }
            for &i in &self.order[g.start..g.end_events] {
                later.add(rank[i]);
            }
        }
        twice_concordant as f64 / (2 * comparable) as f64
    }
}

/// Ranks from 0, the same for values that differ only by rounding errors.
fn tied_ranks(values: &[f64]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..values.len()).collect();
    order.sort_by(|&a, &b| values[a].total_cmp(&values[b]));
    let largest = values.iter().fold(0.0, |m: f64, v| m.max(v.abs()));
    let mut ranks = vec![0; values.len()];
    for w in order.windows(2) {
        let differ = values[w[1]] - values[w[0]] > 1e-12 * largest;
        ranks[w[1]] = ranks[w[0]] + usize::from(differ);
    }
    ranks
}

/// Number of added ranks below a rank, both in O(log n) (Fenwick tree).
struct RankCounts {
    tree: Vec<u64>,
    total: u64,
}

impl RankCounts {
    fn new(n: usize) -> Self {
        Self {
            tree: vec![0; n + 1],
            total: 0,
        }
    }

    fn add(&mut self, rank: usize) {
        self.total += 1;
        let mut i = rank + 1;
        while i < self.tree.len() {
            self.tree[i] += 1;
            i += i & i.wrapping_neg();
        }
    }

    fn count_below(&self, rank: usize) -> u64 {
        let mut i = rank;
        let mut count = 0;
        while i > 0 {
            count += self.tree[i];
            i &= i - 1;
        }
        count
    }
}

/// `a += factor * v v'`, lower triangle of a row-major matrix.
fn add_outer(a: &mut [f64], factor: f64, v: &[f64]) {
    let q = v.len();
    for (r, row) in a.chunks_exact_mut(q).enumerate() {
        let f = factor * v[r];
        for (a, v) in row[..=r].iter_mut().zip(v) {
            *a += f * v;
        }
    }
}

fn add_scaled(a: &mut [f64], factor: f64, b: &[f64]) {
    for (a, b) in a.iter_mut().zip(b) {
        *a += factor * b;
    }
}

/// Sum of the weights of a set of curves, their weighted mean, and the weighted scatter around this mean.
///
/// The scatter is updated without the difference of large numbers, so that it is accurate also if nearly all the
/// weight is on one curve.
struct Moments {
    weight: f64,
    mean: Vec<f64>,
    scatter: Vec<f64>,
    difference: Vec<f64>,
}

impl Moments {
    fn new(q: usize) -> Self {
        Self {
            weight: 0.0,
            mean: vec![0.0; q],
            scatter: vec![0.0; q * q],
            difference: vec![0.0; q],
        }
    }

    fn clear(&mut self) {
        self.weight = 0.0;
        self.mean.fill(0.0);
        self.scatter.fill(0.0);
    }

    fn scale(&mut self, factor: f64) {
        self.weight *= factor;
        self.scatter.iter_mut().for_each(|v| *v *= factor);
    }

    /// Add a set with this weight and mean and no scatter.
    fn add(&mut self, weight: f64, mean: &[f64]) {
        if weight == 0.0 {
            return;
        }
        let total = self.weight + weight;
        for ((d, a), b) in self.difference.iter_mut().zip(mean).zip(&self.mean) {
            *d = a - b;
        }
        if self.weight > 0.0 {
            add_outer(
                &mut self.scatter,
                self.weight / total * weight,
                &self.difference,
            );
        }
        add_scaled(&mut self.mean, weight / total, &self.difference);
        self.weight = total;
    }
}

/// Log partial likelihood at one coefficient vector, with derivatives.
#[derive(Clone)]
pub(super) struct Evaluation {
    pub(super) log_likelihood: f64,
    pub(super) gradient: Vec<f64>,
    /// Negative second derivative (row-major).
    pub(super) information: Vec<f64>,
    /// Logarithm of the increments of the cumulative hazard for a linear predictor of 0, by increasing time.
    pub(super) log_hazard: Vec<f64>,
}

pub(super) struct PartialLikelihood<'a> {
    time_order: &'a TimeOrder,
    /// Predictors, one row per curve in the order of `time_order`.
    x: Vec<f64>,
    q: usize,
    ties: CoxTies,
}

impl<'a> PartialLikelihood<'a> {
    pub(super) fn new(
        time_order: &'a TimeOrder,
        ties: CoxTies,
        q: usize,
        value: impl Fn(usize, usize) -> f64,
    ) -> Self {
        let rows = time_order.order.iter();
        let x = rows
            .flat_map(|&i| (0..q).map(move |j| (i, j)))
            .map(|(i, j)| value(i, j))
            .collect();
        Self {
            time_order,
            x,
            q,
            ties,
        }
    }

    fn row(&self, position: usize) -> &[f64] {
        &self.x[position * self.q..(position + 1) * self.q]
    }

    fn linear_predictor(&self, b: &[f64]) -> Vec<f64> {
        self.x
            .chunks_exact(self.q)
            .map(|row| row.iter().zip(b).map(|(x, b)| x * b).sum())
            .collect()
    }

    /// One pass over the curves, O(n q²).
    ///
    /// Weights are `exp(eta - shift)`, where `shift` is at most 50 below the largest linear predictor so far:
    /// they do not overflow, and no risk set has a weight of 0.
    pub(super) fn evaluate(&self, b: &[f64]) -> Evaluation {
        let eta = self.linear_predictor(b);
        let mut result = Evaluation {
            log_likelihood: 0.0,
            gradient: vec![0.0; self.q],
            information: vec![0.0; self.q * self.q],
            log_hazard: Vec::new(),
        };
        let mut survivors = Moments::new(self.q);
        let mut events = Moments::new(self.q);
        let mut shift = f64::NEG_INFINITY;
        for g in &self.time_order.groups {
            let largest = eta[g.start..g.end].iter().copied().fold(shift, f64::max);
            if largest > shift + 50.0 {
                survivors.scale((shift - largest).exp());
                shift = largest;
            }
            for i in g.end_events..g.end {
                survivors.add((eta[i] - shift).exp(), self.row(i));
            }
            if g.end_events == g.start {
                continue;
            }
            events.clear();
            for i in g.start..g.end_events {
                events.add((eta[i] - shift).exp(), self.row(i));
                result.log_likelihood += eta[i] - shift;
            }
            self.add_event_time(*g, &survivors, &mut events, shift, &mut result);
            add_scaled(&mut survivors.scatter, 1.0, &events.scatter);
            survivors.add(events.weight, &events.mean);
        }
        for r in 0..self.q {
            for c in 0..r {
                result.information[c * self.q + r] = result.information[r * self.q + c];
            }
        }
        result.log_hazard.reverse();
        result
    }

    /// Contribution of the events of one time. With d events, factor l is that of the risk set with the share
    /// `1 - l/d` (Efron) or 1 (Breslow) of the weight of the events.
    fn add_event_time(
        &self,
        g: TimeGroup,
        survivors: &Moments,
        events: &mut Moments,
        shift: f64,
        result: &mut Evaluation,
    ) {
        let d = g.end_events - g.start;
        let (mut hazard, mut event_share, mut event_scatter, mut between) = (0.0, 0.0, 0.0, 0.0);
        for l in 0..d {
            let share = match self.ties {
                CoxTies::Efron => 1.0 - l as f64 / d as f64,
                CoxTies::Breslow => 1.0,
            };
            let from_events = share * events.weight;
            let total = survivors.weight + from_events;
            result.log_likelihood -= total.ln();
            hazard += 1.0 / total;
            event_share += from_events / total;
            event_scatter += share / total;
            between += from_events / total * (survivors.weight / total);
        }
        result.log_hazard.push(hazard.ln() - shift);

        let center = if survivors.weight > 0.0 {
            &survivors.mean
        } else {
            &events.mean
        };
        for i in g.start..g.end_events {
            for ((s, x), c) in result.gradient.iter_mut().zip(self.row(i)).zip(center) {
                *s += x - c;
            }
        }
        for ((d, a), c) in events.difference.iter_mut().zip(&events.mean).zip(center) {
            *d = a - c;
        }
        add_scaled(&mut result.gradient, -event_share, &events.difference);
        add_scaled(&mut result.information, hazard, &survivors.scatter);
        add_scaled(&mut result.information, event_scatter, &events.scatter);
        add_outer(&mut result.information, between, &events.difference);
    }

    /// Largest minus smallest linear predictor of the curves that are in a risk set.
    fn range(&self, eta: &[f64]) -> f64 {
        let at_risk = eta[..self.time_order.at_risk].iter();
        let (low, high) = at_risk.fold((f64::INFINITY, f64::NEG_INFINITY), |(l, h), &v| {
            (l.min(v), h.max(v))
        });
        high - low
    }

    /// Whether every event has the largest linear predictor of its risk set, up to rounding errors. The likelihood
    /// then increases for ever in this direction.
    fn separates(&self, eta: &[f64]) -> bool {
        let limit = 1e-9 * self.range(eta);
        let mut largest = f64::NEG_INFINITY;
        limit > 0.0
            && self.time_order.groups.iter().all(|g| {
                largest = eta[g.start..g.end].iter().copied().fold(largest, f64::max);
                eta[g.start..g.end_events]
                    .iter()
                    .all(|v| largest - v <= limit)
            })
    }

    /// Newton's method from 0 with step halving.
    ///
    /// Without a finite maximum every step changes the linear predictors by about 1, so the iteration does not
    /// end by itself, and its direction tends to one in which the events are separated.
    pub(super) fn maximize(&self) -> Result<Maximum, FdarError> {
        let mut b = vec![0.0; self.q];
        let null = self.evaluate(&b);
        cholesky_factor(&null.information, self.q).map_err(|_| not_determined())?;
        let mut current = null.clone();
        for iterations in 1..=MAX_ITERATIONS {
            let l = cholesky_factor(&current.information, self.q).map_err(|_| infinite())?;
            let mut step = cholesky_forward_back(&l, &current.gradient, self.q);
            let change = self.linear_predictor(&step);
            if self.separates(&change) {
                return Err(infinite());
            }
            let Some(factor) = self.increase(&mut b, &mut step, &mut current) else {
                break;
            };
            let size = self.range(&self.linear_predictor(&b)).max(1.0);
            if factor * self.range(&change) <= 1e-9 * size {
                return Ok(Maximum {
                    b,
                    null,
                    at_maximum: current,
                    iterations,
                });
            }
        }
        Err(FdarError::ComputationFailed {
            operation: "fregre_cox",
            detail: "Newton's method did not find the maximum of the partial likelihood; use fewer components or \
                     covariates"
                .to_string(),
        })
    }

    /// Add the step to `b`, halved until the likelihood does not decrease. Returns the factor of the
    /// step, or `None` if it always decreases.
    fn increase(&self, b: &mut [f64], step: &mut [f64], current: &mut Evaluation) -> Option<f64> {
        let limit = current.log_likelihood - 1e-12 * (1.0 + current.log_likelihood.abs());
        let mut factor = 1.0;
        while factor > 1e-12 {
            let next: Vec<f64> = b.iter().zip(step.iter()).map(|(b, s)| b + s).collect();
            let evaluation = self.evaluate(&next);
            if evaluation.log_likelihood >= limit {
                b.copy_from_slice(&next);
                *current = evaluation;
                return Some(factor);
            }
            step.iter_mut().for_each(|s| *s *= 0.5);
            factor *= 0.5;
        }
        None
    }
}

pub(super) struct Maximum {
    pub(super) b: Vec<f64>,
    pub(super) null: Evaluation,
    pub(super) at_maximum: Evaluation,
    pub(super) iterations: usize,
}

fn not_determined() -> FdarError {
    FdarError::ComputationFailed {
        operation: "fregre_cox",
        detail: "the events do not determine the coefficients: scores and covariates are collinear within the risk \
                 sets, or no event has other curves at risk; use fewer components or covariates"
            .to_string(),
    }
}

fn infinite() -> FdarError {
    FdarError::ComputationFailed {
        operation: "fregre_cox",
        detail: "the partial likelihood has no finite maximum: a combination of scores and covariates is largest for \
                 the curve with the event in every risk set, so its coefficient is infinite; use fewer components or \
                 covariates"
            .to_string(),
    }
}

/// Mean and root mean square deviation of the columns, for the curves in the risk set of the first event: the others
/// have no influence. An error for a column that is constant there. With these units every diagonal element of the
/// information matrix at 0 is at least 1, so that a singular matrix is found.
pub(super) fn column_scales(
    time_order: &TimeOrder,
    design: &FdMatrix,
) -> Result<Vec<(f64, f64)>, FdarError> {
    let at_risk = &time_order.order[..time_order.at_risk];
    let n = at_risk.len() as f64;
    (0..design.ncols())
        .map(|j| {
            let column: Vec<f64> = at_risk.iter().map(|&i| design[(i, j)]).collect();
            let mean = column.iter().sum::<f64>() / n;
            let centered: f64 = column.iter().map(|v| (v - mean).powi(2)).sum();
            let raw = sum_of_squares(&column);
            if !raw.is_finite() || !centered.is_finite() {
                return Err(FdarError::ComputationFailed {
                    operation: "fregre_cox",
                    detail: "the squares of the values overflow; use other units".to_string(),
                });
            }
            if !varies(centered, raw) {
                return Err(not_determined());
            }
            Ok((mean, (centered / n).sqrt()))
        })
        .collect()
}

/// Log partial likelihood of given linear predictors.
pub(super) fn log_partial_likelihood(time_order: &TimeOrder, ties: CoxTies, eta: &[f64]) -> f64 {
    PartialLikelihood::new(time_order, ties, 1, |i, _| eta[i])
        .evaluate(&[1.0])
        .log_likelihood
}
