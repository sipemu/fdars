//! SHAP and Friedman H-statistic helpers.

use crate::matrix::FdMatrix;
use rand::prelude::*;

/// Largest number of components for which all coalitions are evaluated: about 10^6 predictions per
/// curve.
pub(crate) const MAX_EXACT_SHAP_COMPONENTS: usize = 20;

/// Weights `|S|! (ncomp - |S| - 1)! / ncomp!` of a coalition S without the component, by size.
fn shapley_weights(ncomp: usize) -> Vec<f64> {
    // 1 / (ncomp * C(ncomp - 1, s))
    let mut binomial = 1.0;
    (0..ncomp)
        .map(|s| {
            if s > 0 {
                binomial *= (ncomp - s) as f64 / s as f64;
            }
            1.0 / (ncomp as f64 * binomial)
        })
        .collect()
}

/// Predictions of all coalitions: bit `k` of the index says whether score `k` is that of the
/// curve or the mean.
fn coalition_predictions(
    predict: &dyn Fn(&[f64]) -> f64,
    obs_scores: &[f64],
    mean_scores: &[f64],
) -> Vec<f64> {
    let mut s = vec![0.0; obs_scores.len()];
    (0..1usize << obs_scores.len())
        .map(|mask| {
            for (k, v) in s.iter_mut().enumerate() {
                *v = if mask >> k & 1 == 1 {
                    obs_scores[k]
                } else {
                    mean_scores[k]
                };
            }
            predict(&s)
        })
        .collect()
}

/// Shapley value of component `k` from the predictions of all coalitions.
fn shapley_value(f: &[f64], weights: &[f64], k: usize) -> f64 {
    let bit = 1usize << k;
    (0..f.len())
        .filter(|mask| mask & bit == 0)
        .map(|mask| weights[mask.count_ones() as usize] * (f[mask | bit] - f[mask]))
        .sum()
}

/// Shapley values of one curve from all `2^ncomp` coalitions, its base value and its prediction.
pub(crate) fn exact_shapley(
    predict: &dyn Fn(&[f64]) -> f64,
    obs_scores: &[f64],
    mean_scores: &[f64],
) -> (Vec<f64>, f64, f64) {
    let weights = shapley_weights(obs_scores.len());
    let f = coalition_predictions(predict, obs_scores, mean_scores);
    let phi = (0..obs_scores.len())
        .map(|k| shapley_value(&f, &weights, k))
        .collect();
    (phi, f[0], f[f.len() - 1])
}

/// Shapley values of one curve from about `n_samples` predictions, at least `ncomp + 1`. Exact if
/// these are enough for all coalitions.
///
/// Otherwise the mean over random orders of the components: the scores of the curve replace the
/// mean scores one after the other, and each change of the prediction counts for the replaced
/// component. For each order, the changes add up to the prediction minus the base value. Every
/// second order is the reverse of the one before, which cancels interactions of two components.
pub(crate) fn sampled_shapley(
    predict: &dyn Fn(&[f64]) -> f64,
    obs_scores: &[f64],
    mean_scores: &[f64],
    n_samples: usize,
    rng: &mut StdRng,
) -> Vec<f64> {
    let ncomp = obs_scores.len();
    if ncomp == 1 || (ncomp <= MAX_EXACT_SHAP_COMPONENTS && 1 << ncomp <= n_samples) {
        return exact_shapley(predict, obs_scores, mean_scores).0;
    }
    let base = predict(mean_scores);
    let prediction = predict(obs_scores);
    let n_orders = (n_samples.saturating_sub(2) / (ncomp - 1)).max(1);

    let mut order: Vec<usize> = (0..ncomp).collect();
    let mut phi = vec![0.0; ncomp];
    for r in 0..n_orders {
        if r % 2 == 0 {
            order.shuffle(rng);
        } else {
            order.reverse();
        }
        let mut s = mean_scores.to_vec();
        let mut before = base;
        for (step, &k) in order.iter().enumerate() {
            s[k] = obs_scores[k];
            let after = if step + 1 < ncomp {
                predict(&s)
            } else {
                prediction
            };
            phi[k] += after - before;
            before = after;
        }
    }
    phi.iter_mut().for_each(|v| *v /= n_orders as f64);
    phi
}

/// Compute H^2 statistic from 1D and 2D PDPs.
pub(crate) fn compute_h_squared(
    pdp_2d: &FdMatrix,
    pdp_j: &[f64],
    pdp_k: &[f64],
    f_bar: f64,
    n_grid: usize,
) -> f64 {
    let mut num = 0.0;
    let mut den = 0.0;
    for gj in 0..n_grid {
        for gk in 0..n_grid {
            let f2 = pdp_2d[(gj, gk)];
            let interaction = f2 - pdp_j[gj] - pdp_k[gk] + f_bar;
            num += interaction * interaction;
            let centered = f2 - f_bar;
            den += centered * centered;
        }
    }
    if den > 0.0 {
        num / den
    } else {
        0.0
    }
}
