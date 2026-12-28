//! Tolerance bands for functional data.
//!
//! This module provides methods for constructing regions expected to contain
//! a given fraction of individual curves in a population — the functional
//! analogue of classical tolerance intervals.
//!
//! # Methods
//!
//! - [`fpca_tolerance_band`] — FPCA + bootstrap tolerance band (pointwise or simultaneous)
//! - [`elastic_tolerance_band`] — Amplitude-only band after elastic alignment
//! - [`phase_tolerance_band`] — Phase band on warping functions via tangent-space FPCA
//! - [`elastic_tolerance_band_with_config`] — Joint amplitude + phase bands (single alignment)
//! - [`elastic_pca_tolerance_region`] — fdasrvf `pcaTB`-compatible ellipsoidal region on joint FPCA scores
//! - [`mvnorm_tolerance_factor`] — multivariate normal tolerance factor (R `tolerance::mvtol.region`)
//! - [`conformal_prediction_band`] — Distribution-free conformal prediction band
//! - [`scb_mean_degras`] — Simultaneous confidence band for the mean (Degras method)
//! - [`exponential_family_tolerance_band`] — Tolerance band for exponential family data
//! - [`band_exceedance_regions`] — Per-curve intervals outside a band (start, end, side, depth, area)

mod conformal;
mod conformal_anomaly;
mod degras;
mod elastic;
mod elastic_pca_region;
mod equivalence;
mod exceedance;
mod exponential;
pub(crate) mod fpca;
pub(crate) mod helpers;
mod mvtol;
mod types;
mod warp_envelope;

#[cfg(test)]
mod elastic_golden;
#[cfg(test)]
mod elastic_pca_region_tests;
#[cfg(test)]
mod exceedance_adapter_tests;
#[cfg(test)]
mod exceedance_tests;
#[cfg(test)]
mod phase_band_tests;
#[cfg(test)]
mod tests;

// Re-export all public items so lib.rs doesn't change
pub use conformal::{
    conformal_prediction_band, conformal_prediction_band_strict, try_conformal_prediction_band,
};
pub use conformal_anomaly::{
    elastic_conformal_anomaly, elastic_conformal_anomaly_full, elastic_nonconformity,
    ConformalAnomalyConfig, ConformalAnomalyResult, FullConformalAnomalyResult,
};
pub use degras::scb_mean_degras;
pub(crate) use degras::{scb_mean_degras_with_critical, scb_mean_difference_with_critical};
pub use elastic::{
    elastic_tolerance_band, elastic_tolerance_band_with_config, phase_tolerance_band,
};
pub use elastic_pca_region::{
    elastic_pca_tolerance_region, elastic_pca_tolerance_region_from_karcher,
    ElasticPcaToleranceConfig, ElasticPcaToleranceRegion,
};
pub use equivalence::{
    equivalence_test, equivalence_test_one_sample, try_equivalence_test,
    try_equivalence_test_one_sample,
};
pub use exceedance::{
    band_exceedance_regions, BandExceedanceResult, CurveExceedance, ExceedanceConfig,
    ExceedanceRegion, ExceedanceSide,
};
pub use exponential::{
    exponential_family_tolerance_band, exponential_family_tolerance_band_with_argvals,
};
pub use fpca::{fpca_tolerance_band, fpca_tolerance_band_with_argvals};
pub use mvtol::{mvnorm_tolerance_factor, MvTolMethod};
pub use types::{
    BandType, ElasticToleranceBandResult, ElasticToleranceConfig, EquivalenceBootstrap,
    EquivalenceTestResult, ExponentialFamily, MultiplierDistribution, NonConformityScore,
    PhaseToleranceBand, ToleranceBand,
};
