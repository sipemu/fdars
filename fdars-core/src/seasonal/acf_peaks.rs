//! Which peak of an autocorrelation shows the period (GH #157).
//!
//! The first local maximum does not: noise gives one at lag 2 or 3, and a shape with two humps gives one at
//! half the period. Nor does the highest one: with a trend or few cycles it can be a multiple. The period is
//! the first peak that stands out about as much as the most prominent one.

/// Smallest prominence of the peak at the period, relative to the most prominent peak.
///
/// Later peaks of an autocorrelation are lower, so that the first one is the most prominent without noise.
/// In simulations larger values give multiples of short periods in noise, smaller ones half periods.
pub(super) const MIN_RELATIVE_PROMINENCE: f64 = 0.75;

/// A local maximum of an autocorrelation.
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
    (1..last)
        .filter(|&i| acf[i] > acf[i - 1] && acf[i] > acf[i + 1])
        .map(|i| AcfPeak {
            lag: i,
            value: acf[i],
            prominence: acf[i] - left[i].max(right[last - i]),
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
