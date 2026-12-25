//! Alignment of new curves to a Karcher mean, as its last iteration aligned the training curves.

use super::optim::{optimal_warp, WarpOptimConfig};
use super::srsf::{reparameterize_curve_unchecked, srsf_transform};
use crate::error::FdarError;
use crate::iter_maybe_parallel;
use crate::linalg::check_finite_input;
use crate::matrix::FdMatrix;
use crate::new_data::check_curve_length;
#[cfg(feature = "parallel")]
use rayon::iter::ParallelIterator;

/// What a model needs to align a new curve to a Karcher mean exactly as the training curves.
///
/// The last iteration of [`karcher_mean`](super::karcher_mean) aligns each curve to `srsf`. After
/// it, all warps are composed with one `centering_warp`, so that their mean is the identity, and the
/// mean is warped with it, which gives [`KarcherMeanResult::mean_srsf`](super::KarcherMeanResult::mean_srsf).
/// A curve aligned directly to this centred mean gets another warp: the penalty of `lambda` is on the
/// distance of the uncentred warp from the identity, the last update of the mean is not in the
/// warps, and on a grid the alignment is not exactly invariant to a warp of both curves.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub struct KarcherTemplate {
    /// SRSF to which the last iteration aligned the curves (length m).
    pub srsf: Vec<f64>,
    /// Warp with which all warps were composed after the last iteration (length m).
    pub centering_warp: Vec<f64>,
}

impl KarcherTemplate {
    /// Require one finite value per grid point.
    pub(crate) fn check(&self, m: usize) -> Result<(), FdarError> {
        check_curve_length(self.srsf.len(), m, "template.srsf")?;
        check_curve_length(self.centering_warp.len(), m, "template.centering_warp")?;
        check_finite_input(&self.srsf, "template.srsf")?;
        check_finite_input(&self.centering_warp, "template.centering_warp")
    }

    /// Warps and aligned curves (both n x m) of new curves. A training curve gets its own warp, bit
    /// for bit, if `cfg` is that of the fit. A curve with a value that is not finite gets NaN.
    ///
    /// The grid and `self` must be valid for `data`.
    pub(crate) fn align(
        &self,
        data: &FdMatrix,
        argvals: &[f64],
        cfg: &WarpOptimConfig,
    ) -> (FdMatrix, FdMatrix) {
        let (n, m) = data.shape();
        let q = srsf_transform(data, argvals);
        let rows: Vec<(Vec<f64>, Vec<f64>)> = iter_maybe_parallel!(0..n)
            .map(|i| {
                let f = data.row(i);
                if f.iter().any(|v| !v.is_finite()) {
                    return (vec![f64::NAN; m], vec![f64::NAN; m]);
                }
                let warp = optimal_warp(&self.srsf, &q.row(i), argvals, cfg, None);
                let warp = reparameterize_curve_unchecked(&warp, argvals, &self.centering_warp);
                let aligned = reparameterize_curve_unchecked(&f, argvals, &warp);
                (warp, aligned)
            })
            .collect();

        let mut gammas = FdMatrix::zeros(n, m);
        let mut aligned_data = FdMatrix::zeros(n, m);
        for (i, (warp, aligned)) in rows.iter().enumerate() {
            for j in 0..m {
                gammas[(i, j)] = warp[j];
                aligned_data[(i, j)] = aligned[j];
            }
        }
        (gammas, aligned_data)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::alignment::try_karcher_mean_with_template;
    use crate::test_helpers::uniform_grid;

    fn curves(n: usize, t: &[f64]) -> FdMatrix {
        let mut data = FdMatrix::zeros(n, t.len());
        for i in 0..n {
            let (a, c) = (1.5 + (1.7 * i as f64).sin(), 0.1 * (2.9 * i as f64).sin());
            for (j, &s) in t.iter().enumerate() {
                data[(i, j)] = a * (-40.0 * (s - 0.4 - c).powi(2)).exp() + 0.3 * (5.0 * s).cos();
            }
        }
        data
    }

    #[test]
    fn training_curves_get_their_own_warps_bit_for_bit() {
        let uneven: Vec<f64> = uniform_grid(31)
            .iter()
            .map(|s| 0.5 * s * (1.0 + s))
            .collect();
        // 61 even points with 10 iterations and more start on a coarse grid.
        for t in [uniform_grid(31), uniform_grid(61), uneven] {
            let data = curves(8, &t);
            for (lambda, max_iter, tol) in [(0.0, 1, 1e-4), (0.0, 12, 1e-4), (0.5, 12, 0.5)] {
                let (km, template) =
                    try_karcher_mean_with_template(&data, &t, max_iter, tol, lambda).unwrap();
                let cfg = WarpOptimConfig::classic_dp(lambda);
                let (gammas, aligned) = template.align(&data, &t, &cfg);
                assert_eq!(gammas, km.gammas);
                assert_eq!(aligned, km.aligned_data);
            }
        }
    }

    #[test]
    fn a_template_of_another_length_or_with_nan_is_an_error() {
        let t = uniform_grid(21);
        let (_, template) =
            try_karcher_mean_with_template(&curves(5, &t), &t, 3, 1e-4, 0.0).unwrap();
        assert!(template.check(21).is_ok());
        assert!(template.check(20).is_err());
        let mut nan = template;
        nan.centering_warp[4] = f64::NAN;
        assert!(nan.check(21).is_err());
    }
}
