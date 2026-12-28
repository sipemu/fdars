//! Which peak of an autocorrelation shows the period (GH #157).
//!
//! The first local maximum does not: noise gives one at lag 2 or 3, and a shape with two humps gives one at
//! half the period. Nor does the highest one: with a trend or few cycles it can be a multiple. The period is
//! the first peak that stands out about as much as the most prominent one.

use super::{autocorrelation, find_peaks_1d, middle_index, peak_top};

/// Smallest prominence of the peak at the period, relative to the most prominent peak.
///
/// Later peaks of an autocorrelation are lower, so that the first one is the most prominent without noise.
/// In simulations larger values give multiples of short periods in noise, smaller ones half periods.
pub(super) const MIN_RELATIVE_PROMINENCE: f64 = 0.75;

/// A local maximum of an autocorrelation. For two or more equal values it is their middle, by the rules of
/// [`find_peaks_1d`](super::find_peaks_1d).
#[derive(Clone, Copy)]
pub(super) struct AcfPeak {
    pub(super) lag: usize,
    pub(super) value: f64,
    /// Height above the higher one of the two valleys beside the peak. A valley reaches up to a point that
    /// is at least as high as the peak, or to the end.
    pub(super) prominence: f64,
}

/// All local maxima after lag 0.
pub(super) fn acf_peaks(acf: &[f64]) -> Vec<AcfPeak> {
    if acf.len() < 3 {
        return Vec::new();
    }
    let last = acf.len() - 1;
    let left = running_valleys(acf.iter().copied());
    let right = running_valleys(acf.iter().rev().copied());
    find_peaks_1d(acf, 1)
        .into_iter()
        .filter_map(|lag| {
            let (start, end) = peak_top(acf, lag)?;
            Some(AcfPeak {
                lag,
                value: acf[lag],
                prominence: acf[lag] - left[start].max(right[last - end]),
            })
        })
        .collect()
}

/// For each value, the smallest one since the last value that is at least as large.
fn running_valleys(values: impl Iterator<Item = f64>) -> Vec<f64> {
    let mut higher: Vec<(f64, f64)> = Vec::new(); // values in decreasing order, with their valleys
    values
        .map(|v| {
            let mut valley = v;
            while let Some(&(value, low)) = higher.last() {
                if value >= v {
                    break;
                }
                valley = valley.min(low);
                higher.pop();
            }
            higher.push((v, valley));
            valley
        })
        .collect()
}

/// The peak at the period, if there is a peak.
pub(super) fn period_peak(peaks: &[AcfPeak]) -> Option<AcfPeak> {
    let highest = peaks.iter().fold(0.0, |a: f64, p| a.max(p.prominence));
    peaks
        .iter()
        .find(|p| p.prominence >= MIN_RELATIVE_PROMINENCE * highest)
        .copied()
}

/// The autocorrelation that shows the period of a series, and its peak at the period (GH #171).
///
/// `flat` is the series without its trend. A trend lowers the peaks and moves them to shorter lags, the more the
/// longer the period. Two things decide which peak it is:
///
/// * If the peak without the trend is clearly higher, in units of the data, the trend hid the period, and this peak is
///   used. The factor is larger for a peak within an eighth of the series, where the trend matters little.
/// * Otherwise the peak with the trend is right. For a long lag the nearest peak without the trend gives the
///   exact position.
///
/// The limits are from simulations of 12 shapes with 2.2 to 80 cycles, with and without a linear trend.
pub(super) fn trend_free_peak(
    data: &[f64],
    flat: &[f64],
    max_lag: usize,
) -> Option<(Vec<f64>, AcfPeak)> {
    let acf = autocorrelation(data, max_lag);
    let peak = period_peak(&acf_peaks(&acf));
    if data == flat {
        return peak.map(|p| (acf, p));
    }
    let flat_acf = autocorrelation(flat, max_lag);
    let flat_peaks = acf_peaks(&flat_acf);
    let Some(flat_peak) = period_peak(&flat_peaks) else {
        return peak.map(|p| (acf, p));
    };
    let Some(peak) = peak else {
        return Some((flat_acf, flat_peak));
    };
    let is_long = |p: AcfPeak| 8 * p.lag > data.len();
    let factor = if is_long(peak) { 1.25 } else { 2.0 };
    let height = flat_peak.prominence * squares(flat);
    if height > factor * peak.prominence * squares(data) {
        Some((flat_acf, flat_peak))
    } else if is_long(peak) {
        let nearest = flat_peaks.iter().min_by_key(|p| p.lag.abs_diff(peak.lag));
        nearest.map(|&p| (flat_acf, p))
    } else {
        Some((acf, peak))
    }
}

/// Sum of squares around the mean.
fn squares(y: &[f64]) -> f64 {
    let mean = y.iter().sum::<f64>() / y.len() as f64;
    y.iter().map(|v| (v - mean).powi(2)).sum()
}

/// Lag of the period with a fraction, from the peak at the period and those at its multiples.
///
/// `acf` belongs to a series of `n` values, `lag` is the first peak. Each peak lies up to half a step beside its
/// lag; the parabola through its three values gives the place. A peak at `k` periods fixes the period `k` times as
/// well, so the places are fitted by least squares as multiples of one period. The series ends at the
/// first multiple without a peak.
pub(super) fn period_between_lags(acf: &[f64], lag: usize, n: usize) -> f64 {
    // The sum for a lag has n - lag products, which moves peaks to shorter lags.
    let value = |l: usize| acf[l] * n as f64 / (n - l) as f64;
    let place = |l: usize| {
        let (left, here, right) = (value(l - 1), value(l), value(l + 1));
        let bend = left - 2.0 * here + right;
        let shift = if bend < 0.0 {
            (0.5 * (left - right) / bend).clamp(-0.5, 0.5)
        } else {
            0.0
        };
        l as f64 + shift
    };
    let end = acf.len().min(n);
    let mut period = place(lag);
    let (mut products, mut squares) = (period, 1.0);
    for k in 2.. {
        let expected = k as f64 * period;
        let reach = (0.25 * period).max(1.0);
        let first = (expected - reach).round() as usize;
        let last = (expected + reach).round() as usize;
        if last + 1 >= end {
            break;
        }
        let highest = (first..=last)
            .max_by(|&a, &b| acf[a].total_cmp(&acf[b]))
            .unwrap_or(first);
        let Some((start, end)) = peak_top(acf, highest).filter(|_| acf[highest] > 0.0) else {
            break;
        };
        products += k as f64 * place(middle_index(start, end));
        squares += (k * k) as f64;
        period = products / squares;
    }
    period
}
