//! Depth measures for functional data.
//!
//! This module provides various depth measures for assessing the centrality
//! of functional observations within a reference sample.

use crate::matrix::FdMatrix;
use crate::maybe_par_chunks_mut_enumerate;
use rand::prelude::*;
use rand_distr::StandardNormal;

pub mod band;
pub(crate) mod checks;
pub mod dispatch;
pub mod erl;
pub mod extremal;
pub mod fraiman_muniz;
pub mod half_region;
pub mod hypo_epi;
pub mod linf;
pub mod modal;
pub mod random_projection;
pub mod random_tukey;
pub mod rpd;
pub mod spatial;
pub mod tvd;

#[cfg(test)]
mod tests;

// Re-export all public functions
pub use band::{
    band, modified_band, modified_epigraph_index, try_band, try_modified_band,
    try_modified_epigraph_index,
};
pub use dispatch::{functional_boxplot, functional_depth, DepthMethod, FunctionalBoxplotResult};
pub use erl::{extreme_rank_length_depth, try_extreme_rank_length_depth};
pub use extremal::{extremal_depth, try_extremal_depth};
pub use fraiman_muniz::{fraiman_muniz, try_fraiman_muniz};
pub use half_region::{half_region_depth, modified_half_region_depth};
pub use hypo_epi::{epigraph_index, hypograph_index, modified_hypograph_index};
pub use linf::linfinity_depth;
pub use modal::{modal, modal_depth_generic, try_modal, try_modal_depth_generic};
pub use random_projection::{
    random_projection, random_projection_1d_seeded, try_random_projection,
    try_random_projection_1d_seeded,
};
pub use random_tukey::{
    random_tukey, random_tukey_1d_seeded, try_random_tukey, try_random_tukey_1d_seeded,
};
pub use rpd::{rpd_depth, rpd_depth_1d_seeded, try_rpd_depth, try_rpd_depth_1d_seeded};
pub use spatial::{
    functional_spatial, kernel_functional_spatial, try_functional_spatial,
    try_kernel_functional_spatial,
};
pub use tvd::{total_variation_depth, try_total_variation_depth, TvdMssResult};

// Crate-internal re-exports of the underlying `_1d` primitives. These remain
// callable within the crate (notably `dispatch.rs` and inter-depth callers)
// after the public surface consolidated onto the `Dim`-dispatched entry points.
pub(crate) use band::{band_1d, modified_band_1d, modified_epigraph_index_1d};
pub(crate) use erl::extreme_rank_length_depth_1d;
pub(crate) use extremal::extremal_depth_1d;
pub(crate) use fraiman_muniz::fraiman_muniz_1d;
pub(crate) use half_region::{half_region_depth_1d, modified_half_region_depth_1d};
pub(crate) use hypo_epi::{epigraph_index_1d, hypograph_index_1d, modified_hypograph_index_1d};
pub(crate) use linf::linfinity_depth_1d;
pub(crate) use tvd::total_variation_depth_1d;
// Test-only: the Cat 1 primitives whose sole in-crate caller (besides their own
// dispatcher) is the inline `#[cfg(test)]` bit-identity module.
#[cfg(test)]
pub(crate) use modal::modal_1d;
#[cfg(test)]
pub(crate) use random_projection::random_projection_1d;
#[cfg(test)]
pub(crate) use random_tukey::random_tukey_1d;
#[cfg(test)]
pub(crate) use rpd::rpd_depth_1d;

// ---------------------------------------------------------------------------
// Shared helpers
// ---------------------------------------------------------------------------

/// Generate `nproj` unit-norm random projection vectors of dimension `m`.
///
/// Returns a flat buffer of length `nproj * m` where projection `p` occupies
/// `[p*m .. (p+1)*m]`.
///
/// If `seed` is Some, uses a deterministic RNG seeded from the given value.
pub(super) fn generate_random_projections(nproj: usize, m: usize, seed: Option<u64>) -> Vec<f64> {
    let mut rng: Box<dyn RngCore> = match seed {
        Some(s) => Box::new(StdRng::seed_from_u64(s)),
        None => Box::new(rand::thread_rng()),
    };
    let mut projections = vec![0.0; nproj * m];
    for p_idx in 0..nproj {
        let base = p_idx * m;
        let mut norm_sq = 0.0;
        for t in 0..m {
            let v: f64 = rng.sample(StandardNormal);
            projections[base + t] = v;
            norm_sq += v * v;
        }
        let inv_norm = 1.0 / norm_sq.sqrt();
        for t in 0..m {
            projections[base + t] *= inv_norm;
        }
    }
    projections
}

/// Project each reference curve onto each projection direction and sort.
///
/// Returns a flat buffer of length `nproj * nori` where the sorted projections
/// for direction `p` occupy `[p*nori .. (p+1)*nori]`.
pub(super) fn project_and_sort_reference(
    data_ori: &FdMatrix,
    projections: &[f64],
    nproj: usize,
    nori: usize,
    m: usize,
) -> Vec<f64> {
    let mut sorted = vec![0.0; nproj * nori];
    maybe_par_chunks_mut_enumerate!(sorted, nori, |(p_idx, spo): (usize, &mut [f64])| {
        let proj = &projections[p_idx * m..(p_idx + 1) * m];
        for j in 0..nori {
            let mut dot = 0.0;
            for t in 0..m {
                dot += data_ori[(j, t)] * proj[t];
            }
            spo[j] = dot;
        }
        spo.sort_unstable_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    });
    sorted
}

/// Shared implementation for random projection-based depth measures.
///
/// Generates `nproj` random projections, projects both object and reference
/// curves to scalars, and computes univariate depth via binary-search ranking.
/// The `aggregate` and `finalize` closures control how per-projection depths
/// are combined (e.g. average for RP depth, minimum for Tukey depth).
pub(super) fn random_depth_core(
    data_obj: &FdMatrix,
    data_ori: &FdMatrix,
    nproj: usize,
    seed: Option<u64>,
    init: f64,
    aggregate: impl Fn(f64, f64) -> f64 + Sync,
    finalize: impl Fn(f64, usize) -> f64 + Sync,
) -> Vec<f64> {
    use crate::iter_maybe_parallel;
    #[cfg(feature = "parallel")]
    use rayon::iter::ParallelIterator;

    let nobj = data_obj.nrows();
    let nori = data_ori.nrows();
    let m = data_obj.ncols();

    if nobj == 0 || nori == 0 || m == 0 || nproj == 0 {
        return Vec::new();
    }

    let projections = generate_random_projections(nproj, m, seed);
    let sorted_proj_ori = project_and_sort_reference(data_ori, &projections, nproj, nori, m);
    let denom = nori as f64 + 1.0;

    iter_maybe_parallel!(0..nobj)
        .map(|i| {
            let mut acc = init;
            for p_idx in 0..nproj {
                let proj = &projections[p_idx * m..(p_idx + 1) * m];
                let sorted_ori = &sorted_proj_ori[p_idx * nori..(p_idx + 1) * nori];

                let mut proj_i = 0.0;
                for t in 0..m {
                    proj_i += data_obj[(i, t)] * proj[t];
                }

                let below = sorted_ori.partition_point(|&v| v < proj_i);
                let above = nori - sorted_ori.partition_point(|&v| v <= proj_i);
                let depth = (below.min(above) as f64 + 1.0) / denom;
                acc = aggregate(acc, depth);
            }
            finalize(acc, nproj)
        })
        .collect()
}
