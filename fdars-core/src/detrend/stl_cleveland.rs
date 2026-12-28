//! STL as published by Cleveland et al. (1990) and used by R's `stl`, evaluated at every point.
//!
//! A direct implementation of the algorithm of the original Fortran program: cycle-subseries smoothed one
//! period beyond both ends, moving averages of exactly `period`, `period` and 3 points, and LOESS windows
//! that keep their size at the ends.

use super::stl::StlParts;

/// Windows (odd) and numbers of iterations. Seasonal, trend and low-pass smoothing are locally linear.
pub(super) struct Windows {
    pub period: usize,
    pub seasonal: usize,
    pub trend: usize,
    pub low_pass: usize,
    pub inner: usize,
    /// Passes through the inner loop: one more than `outer` of R's `stl`.
    pub passes: usize,
    pub robust: bool,
}

pub(super) fn decompose(y: &[f64], w: &Windows) -> StlParts {
    let n = y.len();
    let mut trend = vec![0.0; n];
    let mut seasonal = vec![0.0; n];
    let mut weights = vec![1.0; n];
    for pass in 0..w.passes {
        if w.robust && pass > 0 {
            weights = robustness_weights(&remainder(y, &trend, &seasonal));
        }
        for _ in 0..w.inner {
            let detrended = difference(y, &trend);
            let cycles = extended_cycles(&detrended, w.period, w.seasonal, &weights);
            let averages = moving_average(&moving_average(&cycles, w.period), w.period);
            let low_pass = loess(&moving_average(&averages, 3), w.low_pass, None);
            seasonal = difference(&cycles[w.period..w.period + n], &low_pass);
            trend = loess(&difference(y, &seasonal), w.trend, Some(&weights));
        }
    }
    let rest = remainder(y, &trend, &seasonal);
    (trend, seasonal, rest, weights)
}

fn difference(a: &[f64], b: &[f64]) -> Vec<f64> {
    a.iter().zip(b).map(|(a, b)| a - b).collect()
}

fn remainder(y: &[f64], trend: &[f64], seasonal: &[f64]) -> Vec<f64> {
    difference(&difference(y, trend), seasonal)
}

/// Smoothed cycle-subseries from one period before the first point to one period after the last one.
fn extended_cycles(y: &[f64], period: usize, window: usize, weights: &[f64]) -> Vec<f64> {
    let mut result = vec![0.0; y.len() + 2 * period];
    let every = |v: &[f64], start: usize| -> Vec<f64> {
        v.iter().skip(start).step_by(period).copied().collect()
    };
    for start in 0..period {
        let values = every(y, start);
        let w = every(weights, start);
        let k = values.len();
        let inner = loess(&values, window, Some(&w));
        let size = window.min(k);
        let before = local_line(&values, window, -1.0, 0..size, Some(&w)).unwrap_or(inner[0]);
        let after =
            local_line(&values, window, k as f64, k - size..k, Some(&w)).unwrap_or(inner[k - 1]);
        let all = std::iter::once(before).chain(inner).chain([after]);
        for (cycle, value) in all.enumerate() {
            result[start + cycle * period] = value;
        }
    }
    result
}

/// Averages of `len` successive values: `len - 1` fewer than `x`.
fn moving_average(x: &[f64], len: usize) -> Vec<f64> {
    let mut sum: f64 = x[..len].iter().sum();
    let mut result = vec![sum / len as f64];
    for (new, old) in x[len..].iter().zip(x) {
        sum += new - old;
        result.push(sum / len as f64);
    }
    result
}

/// LOESS at every point, from the `window` nearest points: near an end those next to it.
fn loess(y: &[f64], window: usize, weights: Option<&[f64]>) -> Vec<f64> {
    let n = y.len();
    let size = window.min(n);
    (0..n)
        .map(|i| {
            let left = i.saturating_sub(size / 2).min(n - size);
            local_line(y, window, i as f64, left..left + size, weights).unwrap_or(y[i])
        })
        .collect()
}

/// Value at `x` of the line fitted to the points in `range` with tricube weights. `None` if all weights are 0.
fn local_line(
    y: &[f64],
    window: usize,
    x: f64,
    range: std::ops::Range<usize>,
    weights: Option<&[f64]>,
) -> Option<f64> {
    let n = y.len();
    let mut h = (x - range.start as f64).max((range.end - 1) as f64 - x);
    // A window longer than the series.
    h += (window.saturating_sub(n) / 2) as f64;
    let mut w: Vec<f64> = range
        .clone()
        .map(|j| {
            let r = (j as f64 - x).abs();
            let tricube = if r <= 0.001 * h {
                1.0
            } else if r <= 0.999 * h {
                (1.0 - (r / h).powi(3)).powi(3)
            } else {
                0.0
            };
            tricube * weights.map_or(1.0, |v| v[j])
        })
        .collect();
    let total: f64 = w.iter().sum();
    if total <= 0.0 {
        return None;
    }
    w.iter_mut().for_each(|v| *v /= total);
    let center: f64 = w.iter().zip(range.clone()).map(|(w, j)| w * j as f64).sum();
    let spread: f64 = w
        .iter()
        .zip(range.clone())
        .map(|(w, j)| w * (j as f64 - center).powi(2))
        .sum();
    // Otherwise the points with weight are too close to each other for a slope.
    if spread.sqrt() > 0.001 * (n - 1) as f64 {
        let slope = (x - center) / spread;
        for (w, j) in w.iter_mut().zip(range.clone()) {
            *w *= slope * (j as f64 - center) + 1.0;
        }
    }
    Some(w.iter().zip(&y[range]).map(|(w, y)| w * y).sum())
}

/// Bisquare weights with six times the median of the absolute remainder as the limit.
fn robustness_weights(remainder: &[f64]) -> Vec<f64> {
    let sizes: Vec<f64> = remainder.iter().map(|r| r.abs()).collect();
    let mut sorted = sizes.clone();
    crate::helpers::sort_nan_safe(&mut sorted);
    let n = sorted.len();
    let limit = 3.0 * (sorted[n / 2] + sorted[n - n / 2 - 1]);
    let weight = |r: f64| {
        if r <= 0.001 * limit {
            1.0
        } else if r <= 0.999 * limit {
            (1.0 - (r / limit).powi(2)).powi(2)
        } else {
            0.0
        }
    };
    sizes.into_iter().map(weight).collect()
}
