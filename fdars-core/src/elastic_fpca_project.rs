//! Scores of aligned curves on elastic FPCA components, computed as the FPCA computes those of the
//! training curves.

use crate::alignment::srsf_transform;
use crate::elastic_fpca::{
    augment_srsfs, shooting_vectors_from_psis, warps_to_normalized_psi, HorizFpcaResult,
    VertFpcaResult,
};
use crate::grid::{uneven_cell_widths, weighted_point_sum};
use crate::matrix::FdMatrix;
use crate::warp_grid::WarpGrid;

/// `Σ_j w_j (q̃_ij − mean_q_j) φ_kj` with the augmented SRSFs `q̃` of the aligned curves; the
/// level of the curve has weight 1.
pub(crate) fn vertical_scores(
    fpca: &VertFpcaResult,
    aligned: &FdMatrix,
    argvals: &[f64],
) -> FdMatrix {
    let (n, m) = aligned.shape();
    let ncomp = fpca.eigenfunctions_q.nrows();
    let q = augment_srsfs(&srsf_transform(aligned, argvals), aligned, argvals);
    let widths = uneven_cell_widths(argvals);
    let mut scores = FdMatrix::zeros(n, ncomp);
    for k in 0..ncomp {
        for i in 0..n {
            let term = |j: usize| (q[(i, j)] - fpca.mean_q[j]) * fpca.eigenfunctions_q[(k, j)];
            scores[(i, k)] = weighted_point_sum(m, widths.as_deref(), term) + term(m);
        }
    }
    scores
}

/// `Σ_j w_j (v_ij − v̄_j) φ_kj` with the shooting vectors `v` of the warps at the mean of the
/// training warps, and the mean `v̄` of the training shooting vectors.
pub(crate) fn horizontal_scores(
    fpca: &HorizFpcaResult,
    gammas: &FdMatrix,
    argvals: &[f64],
) -> FdMatrix {
    let (n, m) = gammas.shape();
    let ncomp = fpca.eigenfunctions_psi.nrows();
    let shooting = shooting_vectors(gammas, &fpca.mean_psi, argvals);
    let training = &fpca.shooting_vectors;
    let mean: Vec<f64> = (0..m)
        .map(|j| training.column(j).iter().sum::<f64>() / training.nrows() as f64)
        .collect();
    let widths = uneven_cell_widths(argvals);
    let mut scores = FdMatrix::zeros(n, ncomp);
    for k in 0..ncomp {
        for i in 0..n {
            scores[(i, k)] = weighted_point_sum(m, widths.as_deref(), |j| {
                (shooting[(i, j)] - mean[j]) * fpca.eigenfunctions_psi[(k, j)]
            });
        }
    }
    scores
}

/// Components of a joint FPCA and the means of its training curves.
pub(crate) struct JointBasis<'a> {
    /// Mean of the augmented SRSFs (length m + 1).
    pub(crate) mean_q: &'a [f64],
    /// Mean of the warps on the Hilbert sphere (length m).
    pub(crate) mean_psi: &'a [f64],
    pub(crate) balance_c: f64,
    /// Amplitude part of the components (ncomp x (m + 1)).
    pub(crate) vert_component: &'a FdMatrix,
    /// Phase part of the components (ncomp x m).
    pub(crate) horiz_component: &'a FdMatrix,
}

impl JointBasis<'_> {
    /// `<q̃_i − mean_q, vert_k> + C <v_i, horiz_k>` of aligned curves and their warps. The joint FPCA
    /// does not centre the shooting vectors.
    pub(crate) fn scores(
        &self,
        aligned: &FdMatrix,
        gammas: &FdMatrix,
        argvals: &[f64],
    ) -> FdMatrix {
        let (n, m) = aligned.shape();
        let ncomp = self.vert_component.nrows();
        let shooting = shooting_vectors(gammas, self.mean_psi, argvals);
        let q = augment_srsfs(&srsf_transform(aligned, argvals), aligned, argvals);
        // On an uneven grid each point counts with the width of its cell, as in the FPCA.
        let widths = uneven_cell_widths(argvals);
        let weighted = |j: usize, v: f64| widths.as_ref().map_or(v, |w| w[j] * v);
        let mut scores = FdMatrix::zeros(n, ncomp);
        for k in 0..ncomp {
            for i in 0..n {
                let amplitude =
                    |j: usize| (q[(i, j)] - self.mean_q[j]) * self.vert_component[(k, j)];
                let mut s = 0.0;
                for j in 0..m {
                    s += weighted(j, amplitude(j));
                }
                s += amplitude(m);
                for j in 0..m {
                    let v = self.balance_c * shooting[(i, j)] * self.horiz_component[(k, j)];
                    s += weighted(j, v);
                }
                scores[(i, k)] = s;
            }
        }
        scores
    }
}

/// Shooting vectors (n x m) of warps at `mean_psi`.
fn shooting_vectors(gammas: &FdMatrix, mean_psi: &[f64], argvals: &[f64]) -> FdMatrix {
    let psis = warps_to_normalized_psi(gammas, argvals);
    shooting_vectors_from_psis(&psis, mean_psi, &WarpGrid::new(argvals).time)
}
