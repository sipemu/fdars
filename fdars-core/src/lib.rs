//! # fdars-core
//!
//! Core algorithms for Functional Data Analysis in Rust.
//!
//! This crate provides pure Rust implementations of various FDA methods including:
//! - Functional data operations (mean, derivatives, norms)
//! - Depth measures (Fraiman-Muniz, modal, band, random projection, etc.)
//! - Distance metrics (Lp, Hausdorff, DTW, Fourier, etc.)
//! - Basis representations (B-splines, P-splines, Fourier)
//! - Clustering (k-means, fuzzy c-means)
//! - Smoothing (Nadaraya-Watson, local linear/polynomial regression)
//! - Outlier detection
//! - Regression (PCA, PLS, ridge)
//! - Seasonal analysis (period estimation, peak detection, seasonal strength)
//! - Detrending and decomposition for non-stationary data
//!
//! ## Imports
//!
//! Items are organized into domain-specific submodules. Prefer importing from
//! the submodule for clarity:
//!
//! ```rust,no_run
//! use fdars_core::matrix::FdMatrix;
//! use fdars_core::alignment::{karcher_mean, elastic_align_pair, AlignmentOutput};
//! use fdars_core::spm::{spm_phase1, spm_monitor, SpmConfig};
//! use fdars_core::regression::fdata_to_pc;
//! use fdars_core::scalar_on_function::{fregre_lm, fregre_pls};
//! use fdars_core::cv::{cv_fdata_with_metrics, regression_metrics};
//! use fdars_core::distance::pairwise_distance_matrix;
//! ```
//!
//! All public items are also re-exported at the crate root for convenience:
//! ```rust,no_run
//! use fdars_core::{FdMatrix, karcher_mean, spm_phase1, fdata_to_pc};
//! ```
//!
//! The [`prelude`] module provides the most commonly used types:
//! ```rust,no_run
//! use fdars_core::prelude::*;
//! ```
//!
//! ## Feature Flags
//!
//! | Feature | Default | Description |
//! |---------|---------|-------------|
//! | `parallel` | **yes** | Enables rayon-based parallelism via `iter_maybe_parallel!` macro |
//! | `linalg` | no | Enables `faer` and `anofox-regression` dependencies (requires Rust 1.87+). Gates `ridge_regression_fit`. Not WASM-compatible. |
//! | `serde` | no | Adds `Serialize`/`Deserialize` to core types (`FdMatrix`, `FpcaResult`, `SpmChart`, etc.) and enables `serde_json::Value` in `ExplainLayer.extra`. |
//! | `js` | no | Enables `getrandom/js` for WASM builds. |
//!
//! ## Data Layout
//!
//! Functional data is represented using the [`FdMatrix`] type, a column-major matrix
//! wrapping a flat `Vec<f64>` with safe `(i, j)` indexing and dimension tracking:
//! - For n observations with m evaluation points: `data[(i, j)]` gives observation i at point j
//! - 2D surfaces (n observations, m1 x m2 grid): stored as n x (m1*m2) matrices
//! - Zero-copy column access via `data.column(j)`, row gather via `data.row(i)`
//! - nalgebra interop via `to_dmatrix()` / `from_dmatrix()` for SVD operations

#![allow(clippy::needless_range_loop)]
#![allow(clippy::too_many_arguments)]
#![allow(clippy::type_complexity)]

pub(crate) mod curvature_penalty;
pub mod error;
pub(crate) mod grid;
pub(crate) mod linalg;
pub mod matrix;
pub mod parallel;

pub use error::FdarError;

#[cfg(test)]
pub(crate) mod test_helpers;

pub mod alignment;
pub mod andrews;
pub mod autodiff;

// Shared utility modules
pub mod basis;
pub mod boosting_regression;
pub mod classification;
pub mod clustering;
pub mod clustering_advanced;
pub mod coclustering;
pub mod concurrent_regression;
pub mod cv;
pub mod density_fda;
pub mod depth;
pub mod detrend;
pub mod dim;
pub mod distance;
pub(crate) mod distributions;
pub mod dtw_kmeans;
pub mod famm;
pub mod fdata;
pub mod fem_smoothing;
pub mod fit_grid;
pub mod fof_regression;
pub mod fpca_variants;
pub mod frechet;
pub mod fts;
pub mod function_on_scalar;
pub mod function_on_scalar_2d;
pub mod gmm;
pub mod helpers;
pub mod inference;
pub mod irreg_fdata;
pub mod kernel_kmeans;
pub mod kshape;
pub mod landmark;
pub mod metric;
mod monotone_fit;
pub mod optimal_design;
pub mod outliers;
pub mod peer;
pub mod regions;
pub mod regression;
pub mod scalar_on_function;
pub mod seasonal;
pub mod shapelet;
pub mod simulation;
pub mod smoothing;
pub mod streaming_depth;
pub mod tolerance;
pub mod utility;
pub mod validation;
pub mod varimax;
pub(crate) mod warp_grid;
pub mod warping;
pub mod wavelet;
pub(crate) mod wire;

// Covariance kernels and Gaussian processes
pub mod covariance;

// Statistical Process Monitoring
pub mod spm;

// Elastic analysis modules
pub mod conformal;
pub mod elastic;
pub mod elastic_changepoint;
pub mod elastic_explain;
pub mod elastic_fpca;
mod elastic_fpca_project;
pub mod elastic_pfi;
pub mod elastic_regression;
pub mod explain;
pub mod explain_generic;
pub mod jfpca_model;
pub mod multi_fdata;
pub(crate) mod new_data;
pub mod pace_fpca;
pub mod pda;
pub(crate) mod permutation_test;
pub mod prelude;
pub mod scoring;
pub mod smooth_basis;

/// Hidden test-support surface used ONLY by the crate's integration
/// equivalence tests (`tests/equivalence_phase49.rs`). NOT part of the public
/// API — it exists solely so the behavior-preservation goldens can reach the
/// `pub(crate)` numerical primitives and the current `inference`/`spm` tail
/// functions from an external test crate. `#[doc(hidden)]` keeps it out of the
/// rendered docs; these are thin forwarding `fn`s (not `pub use` re-exports,
/// which cannot escape `pub(crate)`), so no existing signature is widened and
/// no stable guarantee is made about this module.
#[doc(hidden)]
pub mod __equivalence_test_support {
    /// Forwards to the CURRENT (pre-consolidation) `inference`/`spm` tail
    /// functions — the goldens assert these stay bit-identical across the
    /// call-site migration.
    pub mod current {
        #[inline]
        pub fn chi_square_sf(x: f64, k: usize) -> f64 {
            crate::inference::dist::chi_square_sf(x, k)
        }
        #[inline]
        pub fn chi_square_sf_df(x: f64, df: f64) -> f64 {
            crate::inference::dist::chi_square_sf_df(x, df)
        }
        #[inline]
        pub fn f_sf(f: f64, d1: f64, d2: f64) -> f64 {
            crate::inference::dist::f_sf(f, d1, d2)
        }
        #[inline]
        pub fn chi2_cdf(x: f64, k: usize) -> f64 {
            crate::spm::chi_squared::chi2_cdf(x, k)
        }
        #[inline]
        pub fn chi2_quantile(p: f64, k: usize) -> f64 {
            crate::spm::chi_squared::chi2_quantile(p, k)
        }
        #[inline]
        pub fn regularized_gamma_p(a: f64, x: f64) -> f64 {
            crate::spm::chi_squared::regularized_gamma_p(a, x)
        }
    }

    /// Forwards to the NEW consolidated `crate::distributions::*` surface — the goldens assert the
    /// shared module reproduces the pre-refactor bits directly.
    pub mod distributions {
        #[inline]
        pub fn chi2_sf(x: f64, df: f64) -> f64 {
            crate::distributions::chi2_sf(x, df)
        }
        #[inline]
        pub fn chi2_cdf(x: f64, k: usize) -> f64 {
            crate::distributions::chi2_cdf(x, k)
        }
        #[inline]
        pub fn chi2_quantile(p: f64, k: usize) -> f64 {
            crate::distributions::chi2_quantile(p, k)
        }
        #[inline]
        pub fn reg_gamma_p(a: f64, x: f64) -> f64 {
            crate::distributions::reg_gamma_p(a, x)
        }
        #[inline]
        pub fn reg_gamma_q(a: f64, x: f64) -> f64 {
            crate::distributions::reg_gamma_q(a, x)
        }
        #[inline]
        pub fn ln_gamma(x: f64) -> f64 {
            crate::distributions::ln_gamma(x)
        }
    }

    /// Forwards to the `pub(crate)` per-thread RNG-seeding helper (CONS-02) so
    /// the `rng_stream` golden can prove the consolidated
    /// `helpers::seed_for_thread` draws are bit-identical to the pre-refactor
    /// `StdRng::seed_from_u64(seed + k)` formula from an external test crate.
    pub mod helpers {
        /// Returns the first `n` `u64` draws produced by
        /// `crate::helpers::seed_for_thread(seed, k)`. Returning drawn `u64`s
        /// (rather than the `pub(crate)` `StdRng` itself) keeps the crate-private
        /// RNG type from escaping while still exercising the exact stream.
        #[inline]
        pub fn seed_for_thread_draws(seed: u64, k: usize, n: usize) -> Vec<u64> {
            use rand::RngCore;
            let mut rng = crate::helpers::seed_for_thread(seed, k);
            (0..n).map(|_| rng.next_u64()).collect()
        }
    }
}

// Re-export matrix types
pub use matrix::{FdCurveSet, FdMatrix};

// Re-export multi-domain functional data container
pub use multi_fdata::{FdComponent, MultiFunData};

// Re-export linear differential operator and principal differential analysis
pub use pda::{principal_differential_analysis, Lfd, PdaResult};

// Re-export density-valued FDA entry points
pub use density_fda::{
    inverse_lqd, lqd_fpca, lqd_transform, normalize_density, wasserstein_barycenter, LqdFpcaResult,
};

// Re-export Fréchet / object-data regression types (FRE-01 + FRE-02 object spaces)
pub use frechet::{
    frechet_anova, frechet_anova_space, frechet_global_reg, frechet_global_reg_space,
    frechet_local_reg, frechet_local_reg_space, frechet_mean, frechet_variance,
    wasserstein2_distance, CorrelationMatrixSpace, FrechetAnovaResult, FrechetGlobalRegResult,
    FrechetLocalRegResult, MetricSpace, NetworkSpace, PointProcessSpace, SpdMatrixSpace, SpdMetric,
    SphericalSpace, WassersteinDensitySpace,
};

// Re-export Andrews curves types
pub use andrews::{andrews_loadings, andrews_transform, AndrewsLoadings, AndrewsResult};

// Re-export covariance kernel types
pub use covariance::{
    covariance_matrix, generate_gaussian_process, CovKernel, GaussianProcessResult,
};

// Re-export alignment types and functions
pub use alignment::{
    ab_closure_residual, ab_elastic_distance_pl, ab_elastic_distance_pl_with, ab_elastic_match_pl,
    ab_elastic_match_pl_with, ab_project_closed, ab_transform, ab_transform_inverse,
    affine_registration, affine_warp_curves, align_to_target, alignment_quality,
    amplitude_boxplot_from_aligned, amplitude_distance, amplitude_distance_at_warp_generic,
    amplitude_phase_decomposition, amplitude_self_distance_matrix, bayesian_align_group,
    bayesian_align_pair, closure_residual, compose_warps, continuous_registration, curve_from_set,
    curve_geodesic, curve_geodesic_nd, curve_shape_align_pair, curve_shape_boxplot,
    curve_shape_boxplot_from_aligned, curve_shape_confidence_interval, curve_shape_depth,
    curve_shape_distance, curve_shape_karcher_covariance, curve_shape_karcher_mean,
    curve_shape_karcher_median, curve_shape_outlier_detection, curve_shape_pca,
    curve_shape_self_distance_matrix, curve_shape_tangent_to_curve, curve_shape_tsrvf, curve_srvf,
    curves_to_set, cut_dendrogram, diagnose_alignment, diagnose_pairwise, elastic_align_pair,
    elastic_align_pair_closed, elastic_align_pair_closed_with_config,
    elastic_align_pair_constrained, elastic_align_pair_multires, elastic_align_pair_nd,
    elastic_align_pair_penalized, elastic_align_pair_with_config,
    elastic_align_pair_with_landmarks, elastic_boxplots, elastic_cross_distance_matrix,
    elastic_cross_distance_matrix_banded, elastic_cross_distance_matrix_with_band,
    elastic_cross_distance_matrix_with_config, elastic_decomposition, elastic_depth,
    elastic_distance, elastic_distance_closed, elastic_distance_closed_with_config,
    elastic_distance_nd, elastic_distance_with_config, elastic_outlier_detection,
    elastic_partial_match, elastic_phase_boxplot, elastic_self_distance_matrix,
    elastic_self_distance_matrix_banded, elastic_self_distance_matrix_with_band,
    elastic_self_distance_matrix_with_config, gauss_model, hierarchical_from_distances, horiz_fpns,
    invert_warp, iterative_shift_registration, joint_gauss_model, karcher_covariance_nd,
    karcher_mean, karcher_mean_banded, karcher_mean_closed, karcher_mean_nd,
    karcher_mean_with_band, karcher_mean_with_config, karcher_median, kmedoids_from_distances,
    lambda_cv, landmark_shift_deltas, landmark_shift_deltas_multi, landmark_shift_registration,
    least_squares_score, least_squares_shift_registration, optimal_rotation, orbit_representative,
    pairwise_consistency, pairwise_correlation_score, pairwise_synchronization, pca_nd,
    peak_persistence, phase_boxplot, phase_distance_pair, phase_self_distance_matrix,
    project_closed_srvf, reparameterize_curve, robust_karcher_mean, shape_confidence_interval,
    shape_distance, shape_mean, shape_self_distance_matrix, shift_curves,
    sobolev_least_squares_score, sparse_curves_from_irreg, sparse_elastic_align_pair,
    sparse_elastic_mean, srsf_inverse, srsf_inverse_nd, srsf_presmooth, srsf_transform,
    srsf_transform_nd, srsf_transform_smoothed, srvf_to_curve, transfer_alignment,
    tsrvf_from_alignment, tsrvf_from_alignment_with_method, tsrvf_inverse, tsrvf_transform,
    tsrvf_transform_with_method, warp_complexity, warp_inverse_error, warp_smoothness,
    warp_statistics, AbPlConfig, AbPlMatching, AffineDomain, AffineMetric,
    AffineRegistrationConfig, AffineRegistrationResult, AffineWarps, AlignmentDiagnostic,
    AlignmentDiagnosticSummary, AlignmentQuality, AlignmentResult, AlignmentResultNd,
    AlignmentSetResult, AmplitudeBoxplot, AmplitudePhaseDecomposition, BayesianAlignConfig,
    BayesianAlignmentResult, BayesianGroupChain, BayesianGroupConfig, BayesianGroupResult,
    BayesianSampler, BoxplotClassification, BoxplotRegion, BoxplotSide, ClosedAlignmentResult,
    ClosedKarcherMeanResult, ConstrainedAlignmentResult, ContinuousRegistrationConfig,
    ContinuousRegistrationCriterion, ContinuousRegistrationResult,
    ContinuousRegistrationTermination, CurveShapeAlignment, CurveShapeBoxplot,
    CurveShapeBoxplotConfig, CurveShapeCentre, CurveShapeCiConfig, CurveShapeCiMethod,
    CurveShapeCiResult, CurveShapeConfig, CurveShapeDepthResult, CurveShapeKarcherResult,
    CurveShapeMetric, CurveShapeModelCi, CurveShapeOutlierConfig, CurveShapeOutlierResult,
    CurveShapePcaResult, CurveShapeTsrvfResult, DecompositionResult, Dendrogram, DiagnosticConfig,
    DpEdgeCost, ElasticBoxplotClassification, ElasticBoxplotConfig, ElasticBoxplots,
    ElasticDepthResult, ElasticOutlierConfig, ElasticOutlierResult, ElasticPhaseBoxplot,
    FpnsResult, GenerativeModelResult, GeodesicPath, GeodesicPathNd, IterativeShiftConfig,
    IterativeShiftResult, KMedoidsConfig, KMedoidsResult, KarcherMeanResult, KarcherMeanResultNd,
    KarcherTemplate, LambdaCvConfig, LambdaCvResult, LandmarkLocation, LandmarkShiftConfig,
    LandmarkShiftResult, LinearWarpClass, Linkage, MultiresConfig, OrbitRepresentative,
    OutlierThreshold, PartialMatchConfig, PartialMatchResult, PcaNdResult,
    PersistenceDiagramResult, PhaseBoxplot, RobustKarcherConfig, RobustKarcherResult,
    ShapeCiConfig, ShapeCiResult, ShapeDistanceResult, ShapeMeanResult, ShapeQuotient,
    ShiftExtrapolation, ShiftRegistrationResult, ShiftTemplate, ShiftedCurves, SparseAlignConfig,
    SparseAlignmentResult, SparseCurve, SparseElasticMeanConfig, SparseElasticMeanResult,
    SparseMeanType, SrsfSmoothing, TransferAlignConfig, TransferAlignResult, TransportMethod,
    TsrvfResult, WarpObjectivePenalty, WarpOptimConfig, WarpOptimMethod, WarpPenaltyType,
    WarpStatistics, WfdaChoice, WfdaConfig, WfdaCostMeasure, WfdaResult,
};
pub use alignment::{
    align_to_target_with_config, elastic_align_pair_constrained_with_config,
    elastic_align_pair_nd_with_config, elastic_distance_nd_with_config,
    karcher_mean_closed_with_config, karcher_mean_nd_with_config, karcher_median_with_config,
    robust_karcher_mean_with_config, try_elastic_align_pair, try_elastic_align_pair_constrained,
    try_elastic_align_pair_constrained_with_config, try_elastic_align_pair_penalized,
    try_elastic_align_pair_with_landmarks, WarpLambdaScale,
};
pub use alignment::{
    elastic_align_pair_closed_with_options, elastic_distance_closed_with_options,
    karcher_mean_closed_with_options, ClosedAlignConfig, ClosedEndPoint,
};
pub use alignment::{
    elastic_local_difference_test, elastic_phase_amplitude_test, AmplitudeMetric,
    LocalDifferenceConfig, LocalDifferenceResult, LocalDifferenceTest, LocalTestMethod,
    PhaseAmplitudeTestConfig, PhaseAmplitudeTestResult, PhaseRepresentation,
};
pub use alignment::{
    evaluate_inverse_warp, gfpca_two_step, gfpca_variational, register_expfam, register_fpca,
    register_fpca_regular, CurveIncompleteness, ExpFamRegistration, ExpFamily, FpcaType,
    GfpcaConfig, GfpcaResult, NpcCriterion, RegisterFpcaConfig, RegisterFpcaResult, WarpingType,
};
pub use alignment::{
    try_align_to_target, try_alignment_quality, try_amplitude_distance,
    try_amplitude_distance_at_warp_generic, try_amplitude_self_distance_matrix, try_compose_warps,
    try_diagnose_pairwise, try_elastic_align_pair_banded, try_elastic_align_pair_nd,
    try_elastic_cross_distance_matrix, try_elastic_cross_distance_matrix_banded,
    try_elastic_cross_distance_matrix_with_band, try_elastic_decomposition, try_elastic_distance,
    try_elastic_distance_banded, try_elastic_distance_nd, try_elastic_self_distance_matrix,
    try_elastic_self_distance_matrix_banded, try_elastic_self_distance_matrix_with_band,
    try_karcher_mean, try_karcher_mean_banded, try_karcher_mean_with_band,
    try_pairwise_consistency, try_phase_distance_pair, try_phase_self_distance_matrix,
    try_reparameterize_curve, try_srsf_inverse, try_srsf_inverse_nd, try_srsf_transform,
    try_srsf_transform_nd, try_tsrvf_from_alignment, try_tsrvf_from_alignment_with_method,
    try_tsrvf_inverse, try_tsrvf_transform, try_tsrvf_transform_with_method, try_warp_complexity,
    try_warp_inverse_error, try_warp_smoothness,
};
pub use regions::{difference_regions, DifferenceRegion};

// Re-export the functions for new curves on another grid than the fit
pub use fit_grid::{curves_on_fit_grid, FitGrid};

// Re-export commonly used items
pub use helpers::{
    aic, bandwidth_candidates_from_dists, bic, cumulative_trapz, extract_curves, fdata_interpolate,
    fdata_interpolate_with_policy, gaussian_kernel, gradient, gradient_nonuniform,
    gradient_uniform, impute_missing_values, l2_distance, linear_interp, quantile_sorted,
    r_squared, r_squared_adj, simpsons_weights, simpsons_weights_2d, spline_interpolate,
    spline_interpolate_with_policy, trapz, try_bandwidth_candidates_from_dists,
    try_cumulative_trapz, try_fdata_interpolate, try_gradient, try_gradient_nonuniform,
    try_l2_distance, try_linear_interp, try_r_squared, try_r_squared_adj, try_trapz,
    ExtrapolationPolicy, ImputationMethod, InterpolationMethod, DEFAULT_CONVERGENCE_TOL,
    NUMERICAL_EPS,
};

// Re-export warping utilities
pub use warping::{
    exp_map_sphere, gam_to_psi, gam_to_psi_smooth, inner_product_l2, inv_exp_map_sphere,
    invert_gamma, l2_norm_l2, normalize_warp, phase_distance, psi_to_gam, try_exp_map_sphere,
    try_gam_to_psi, try_gam_to_psi_smooth, try_inner_product_l2, try_inv_exp_map_sphere,
    try_invert_gamma, try_l2_norm_l2, try_normalize_warp, try_phase_distance, try_psi_to_gam,
};

// Re-export seasonal analysis types
pub use seasonal::{
    autoperiod, autoperiod_fdata, cfd_autoperiod, cfd_autoperiod_fdata, hilbert_transform, sazed,
    sazed_fdata, try_autoperiod, try_autoperiod_fdata, try_cfd_autoperiod,
    try_cfd_autoperiod_fdata, try_sazed, try_sazed_fdata, AutoperiodCandidate, AutoperiodResult,
    CfdAutoperiodResult, ChangeDetectionResult, ChangePoint, ChangeType, DetectedPeriod,
    InstantaneousPeriod, Peak, PeakDetectionResult, PeriodEstimate, SazedComponents, SazedResult,
    StrengthMethod,
};

// Re-export landmark registration types
pub use landmark::{
    detect_and_register, detect_landmarks, landmark_register, try_detect_and_register,
    try_detect_landmarks, try_landmark_register, Landmark, LandmarkKind, LandmarkResult,
};

// Re-export detrending types
pub use detrend::{DecomposeResult, StlConfig, StlResult, StlVariant, TrendResult};

// Re-export simulation types (incl. FTS-03-04/05 functional VAR/VMA + FARMA simulators, plan 41-02)
pub use simulation::{sim_farma, sim_fvarma, EFunType, EValType, FarmaResult, FvarmaResult};

// Re-export irregular fdata types
pub use irreg_fdata::{IrregFdata, KernelType};
// Re-export FACE sparse covariance (Phase 38)
pub use irreg_fdata::{face_covariance, face_trajectory, mface_covariance, MfaceCovResult};

// Re-export tolerance band types
pub use tolerance::{
    band_exceedance_regions, conformal_prediction_band, conformal_prediction_band_strict,
    elastic_conformal_anomaly, elastic_conformal_anomaly_full, elastic_nonconformity,
    elastic_pca_tolerance_region, elastic_pca_tolerance_region_from_karcher,
    elastic_tolerance_band, elastic_tolerance_band_with_config, equivalence_test,
    equivalence_test_one_sample, exponential_family_tolerance_band,
    exponential_family_tolerance_band_with_argvals, fpca_tolerance_band,
    fpca_tolerance_band_with_argvals, mvnorm_tolerance_factor, phase_tolerance_band,
    scb_mean_degras, try_conformal_prediction_band, try_equivalence_test,
    try_equivalence_test_one_sample, BandType, ConformalAnomalyConfig, ConformalAnomalyResult,
    ElasticPcaToleranceConfig, ElasticPcaToleranceRegion, ElasticToleranceBandResult,
    ElasticToleranceConfig, EquivalenceBootstrap, EquivalenceTestResult, ExponentialFamily,
    FullConformalAnomalyResult, MultiplierDistribution, MvTolMethod, NonConformityScore,
    PhaseToleranceBand, ToleranceBand,
};
pub use tolerance::{
    BandExceedanceResult, CurveExceedance, ExceedanceConfig, ExceedanceRegion, ExceedanceSide,
};

// Re-export functional inference types and two-sample tests
pub use inference::{
    energy_test, f_perm_test, flm_f_test, flm_gof_test, itp_flm, itp_one_pop,
    itp_pointwise_pvalues, itp_select_nbasis, itp_two_pop, itp_two_pop_regions,
    itp_two_pop_regions_ladder, mean_scb, oneway_anova_vstat, permanova, permanova_stratified,
    permdisp, permdisp_with, permdisp_with_config, scb_two_sample_band, scb_two_sample_test,
    t_perm_test, two_sample_mean_test, EnergyTestResult, ItpDomainMapping, ItpNbasisChoice,
    ItpNbasisSelection, ItpRegionConfig, ItpRegionsResult, ItpResult, PermanovaResult,
    PermdispConfig, PermdispResult, PermdispType, ScbTwoSampleBand, TestResult, DEFAULT_N_PERM,
    ITP_DEFAULT_NBASIS_CANDIDATES,
};

// Re-export functional time series serial-dependence types (FTS-02) and
// spectral / dynamic-FPCA types (FTS-03, plan 41-01)
pub use fts::{
    dpca, dpca_reconstruct, fplsr, ftsm, ftsm_forecast, ftsm_forecast_multistep, ftsm_update,
    functional_acf, functional_difference, functional_pacf, long_run_covariance, spectral_density,
    stationarity_test, ArModelResult, DpcaReconstruction, DpcaResult, FacfResult, FplsrResult,
    FtsmForecastResult, FtsmResult, LongRunCovResult, SpectralDensityResult, StationarityResult,
};

// Re-export FAMM types
pub use famm::{
    dense_flmm, dense_flmm_with_argvals, fast_fmm, fast_fmm_with_argvals, fmm, fmm_predict,
    fmm_test_fixed, fmm_test_fixed_with_argvals, fmm_with_argvals, multi_famm,
    multi_famm_with_argvals, try_fmm_predict, DenseFlmmConfig, DenseFlmmResult, FastFmmConfig,
    FastFmmResult, FmmResult, FmmTestResult, MultiFammConfig, MultiFammResult,
};

// Re-export concurrent (varying-coefficient) regression types
pub use concurrent_regression::{concurrent_regression, ConcurrentRegrResult};

// Re-export PACE sparse FPCA types
pub use pace_fpca::{pace_fpca, PaceFpcaConfig, PaceFpcaResult};

// Re-export function-on-function regression types
pub use fof_regression::{
    fof_cv, fof_re_regression, fof_regression, predict_fof, predict_fof_re, FofCvResult,
    FofReConfig, FofReResult, FofResult,
};

// Re-export function-on-scalar regression types.
pub use function_on_scalar::{
    fanova_seeded, fosr, fosr_fpc, fosr_fpc_with_argvals, fosr_with_argvals, predict_fosr,
    try_predict_fosr, FanovaResult, FosrFpcResult, FosrResult,
};
pub use function_on_scalar_2d::{
    fosr_2d, fosr_2d_argvals_penalty, predict_fosr_2d, Fosr2dResult, Grid2d,
};

// Re-export scalar-on-function regression types
pub use scalar_on_function::{
    bootstrap_ci_fregre_lm, bootstrap_ci_fregre_lm_with_argvals, bootstrap_ci_functional_logistic,
    bootstrap_ci_functional_logistic_with_argvals, fam, fregre_basis_cv, fregre_cox, fregre_cv,
    fregre_cv_with_argvals, fregre_gkam, fregre_gsam, fregre_huber, fregre_huber_with_argvals,
    fregre_l1, fregre_l1_with_argvals, fregre_lm, fregre_lm_multi, fregre_lm_multi_cv,
    fregre_lm_with_argvals, fregre_np_cv, fregre_np_from_distances, fregre_np_mixed, fregre_plm,
    fregre_pls, fregre_quantile, functional_glm, functional_glm_with_argvals, functional_logistic,
    functional_logistic_with_argvals, history_index, model_selection_ncomp,
    model_selection_ncomp_with_argvals, permutation_test_fam, predict_curve_generic,
    predict_fregre_cox, predict_fregre_cox_survival, predict_fregre_lm, predict_fregre_lm_multi,
    predict_fregre_np, predict_fregre_np_from_distances, predict_fregre_plm, predict_fregre_pls,
    predict_fregre_quantile, predict_fregre_robust, predict_functional_glm,
    predict_functional_logistic, try_predict_curve_generic, try_predict_fregre_lm,
    try_predict_fregre_np, try_predict_fregre_np_from_distances, try_predict_fregre_robust,
    try_predict_functional_logistic, variable_selection, BootstrapCiResult, CoxTest, CoxTies,
    CrossingQuantiles, FamConfig, FamResult, FregreBasisCvResult, FregreCoxResult, FregreCvResult,
    FregreLmResult, FregreNpCvResult, FregreNpResult, FregrePlmResult, FregreQuantileResult,
    FregreRobustResult, FunctionalGlmResult, FunctionalLogisticResult, GkamConfig, GkamResult,
    GlmFamily, GsamConfig, GsamResult, HistoryIndexConfig, HistoryIndexResult,
    ModelSelectionResult, MultiCvResult, MultiFregreLmResult, PermTestConfig, PermTestResult,
    PermTestStatistic, PlsRegressionResult, SelectionCriterion, VarSelectConfig, VarSelectPenalty,
    VarSelectResult,
};

// Re-export generic explainability types
pub use explain_generic::{
    generic_ale, generic_anchor, generic_conditional_permutation_importance,
    generic_counterfactual, generic_domain_selection, generic_exact_shap_values,
    generic_friedman_h, generic_lime, generic_pdp, generic_permutation_importance,
    generic_permutation_importance_with_covariates, generic_prototype_criticism, generic_saliency,
    generic_shap_values, generic_sobol_indices, generic_stability, generic_stability_with_argvals,
    generic_vif, ExactShapValues, FpcPredictor, TaskType,
};

// Re-export explainability types
pub use elastic_explain::{elastic_pcr_attribution, ElasticAttributionResult};
pub use explain::{
    anchor_explanation, anchor_explanation_logistic, beta_decomposition,
    beta_decomposition_logistic, calibration_diagnostics, conditional_permutation_importance,
    conditional_permutation_importance_logistic, conformal_prediction_residuals,
    conformal_prediction_residuals_strict, counterfactual_logistic, counterfactual_regression,
    dfbetas_dffits, domain_selection, domain_selection_logistic, expected_calibration_error,
    explanation_stability, explanation_stability_logistic,
    explanation_stability_logistic_with_argvals, explanation_stability_with_argvals, fpc_ale,
    fpc_ale_logistic, fpc_permutation_importance, fpc_permutation_importance_logistic,
    fpc_permutation_importance_logistic_with_covariates,
    fpc_permutation_importance_with_covariates, fpc_shap_values, fpc_shap_values_logistic, fpc_vif,
    fpc_vif_logistic, friedman_h_statistic, friedman_h_statistic_logistic, functional_pdp,
    functional_pdp_logistic, functional_saliency, functional_saliency_logistic,
    influence_diagnostics, lime_explanation, lime_explanation_logistic, loo_cv_press,
    pointwise_importance, pointwise_importance_logistic, prediction_intervals, prototype_criticism,
    regression_depth, regression_depth_logistic, significant_regions, significant_regions_from_se,
    sobol_indices, sobol_indices_logistic, AleResult, AnchorCondition, AnchorResult, AnchorRule,
    BetaDecomposition, CalibrationDiagnosticsResult, ConditionalPermutationImportanceResult,
    ConformalPredictionResult, CounterfactualResult, DepthType, DfbetasDffitsResult,
    DomainSelectionResult, EceResult, FpcPermutationImportance, FpcShapValues, FriedmanHResult,
    FunctionalPdpResult, FunctionalSaliencyResult, ImportantInterval, InfluenceDiagnostics,
    LimeResult, LooCvResult, PointwiseImportanceResult, PredictionIntervalResult,
    PrototypeCriticismResult, RegressionDepthResult, SignificanceDirection, SignificantRegion,
    SobolIndicesResult, StabilityAnalysisResult, VifResult,
};

// Re-export classification types
pub use classification::{
    fclassif_cv, fclassif_cv_with_config, fclassif_dd, fclassif_kernel, fclassif_knn,
    fclassif_knn_fit, fclassif_knn_fit_with_argvals, fclassif_knn_with_argvals, fclassif_lda,
    fclassif_lda_fit, fclassif_lda_fit_with_argvals, fclassif_lda_with_argvals,
    fclassif_naive_bayes, fclassif_naive_bayes_fit, fclassif_naive_bayes_fit_with_argvals,
    fclassif_naive_bayes_with_argvals, fclassif_qda, fclassif_qda_fit,
    fclassif_qda_fit_with_argvals, fclassif_qda_with_argvals, fclassif_svm, fclassif_svm_fit,
    fclassif_svm_fit_with_argvals, fclassif_svm_with_argvals, kernel_classify_from_distances,
    knn_classify_from_distances, ClassifCvConfig, ClassifCvResult, ClassifFit, ClassifMethod,
    ClassifResult, NaiveBayesDensity, NaiveBayesModel, SvmConfig, SvmKernel, SvmMachine, SvmModel,
    SvmScaling,
};

// Re-export shapelet transform & classification types (finalized public surface)
pub use shapelet::{
    discover_shapelets, shapelet_classifier_fit, shapelet_distance, shapelet_transform,
    shapelet_transform_fit, try_z_normalize_into, z_normalize_into, z_normalize_window,
    QualityMeasure, Shapelet, ShapeletClassifier, ShapeletClassifierConfig, ShapeletClassifierFit,
    ShapeletDiscoveryConfig, ShapeletSet, ShapeletTransformFit,
};

// Re-export conformal prediction types
pub use conformal::{
    conformal_classif, conformal_classif_with_argvals, conformal_elastic_logistic,
    conformal_elastic_pcr, conformal_elastic_pcr_with_config, conformal_elastic_regression,
    conformal_elastic_regression_with_config, conformal_fregre_lm,
    conformal_fregre_lm_with_argvals, conformal_fregre_np, conformal_generic_classification,
    conformal_generic_regression, conformal_logistic, conformal_logistic_with_argvals,
    conformal_rank, cv_conformal_classification, cv_conformal_regression,
    jackknife_plus_regression, jackknife_plus_regression_strict, partial_conformal_fit,
    partial_conformal_fit_with_template, partial_conformal_predict,
    partial_conformal_predict_observed, partial_conformal_select_bandwidth, ClassificationScore,
    ConformalClassificationResult, ConformalConfig, ConformalMethod, ConformalRegressionResult,
    PartialAmplitudeBand, PartialBandScale, PartialBandwidthSelection, PartialConformalConfig,
    PartialConformalModel, PartialConformalPrediction, PartialObservation,
    PartialPredictorDistance, PartialReferenceMissing,
};

// Re-export GMM clustering types
pub use gmm::{
    fun_hddc_cluster, gmm_cluster, gmm_cluster_with_config, gmm_em, gmm_on_grid, predict_gmm,
    CovType, FunHddcConfig, FunHddcResult, GmmClusterConfig, GmmClusterResult, GmmFitResult,
};

// Re-export streaming depth types
pub use streaming_depth::{
    FullReferenceState, RollingReference, SortedReferenceState, StreamingBd, StreamingDepth,
    StreamingFraimanMuniz, StreamingMbd,
};

// Re-export FEM smoothing types (wave-1 + wave-2: mesh assembly, basis evaluation, SR-PDE smoothing)
pub use fem_smoothing::{
    assemble_fem_matrices, fem_basis_eval, fem_predict, fem_smooth, fem_smooth_gcv, FemSmoothResult,
};

// Re-export smooth basis types
pub use smooth_basis::{
    basis_nbasis_cv, basis_nbasis_cv_with_config, bspline_penalty_matrix, fourier_penalty_matrix,
    penalty_value_generic, smooth_basis, smooth_basis_aic, smooth_basis_gcv,
    smooth_basis_gcv_with_config, smooth_monotone, smooth_positive, try_basis_nbasis_cv,
    try_bspline_penalty_matrix, try_penalty_value_generic, try_smooth_basis_aic,
    try_smooth_basis_gcv, BasisCriterion, BasisNbasisCvConfig, BasisNbasisCvResult, BasisType,
    FdPar, SmoothBasisGcvConfig, SmoothBasisResult, SmoothMonotoneResult, SmoothPositiveResult,
};

// Re-export elastic FPCA types
pub use elastic_fpca::{
    horiz_fpca, horiz_fpca_from_alignment, joint_fpca, joint_fpca_from_alignment, vert_fpca,
    vert_fpca_from_alignment, HorizFpcaResult, JointFpcaResult, VertFpcaResult,
};

// Re-export jfPCA fit/transform seam
pub use jfpca_model::{jfpca_fit, JfpcaModel, JfpcaTransform};

// Re-export VEESA explainability (Phase 73)
pub use elastic_pfi::{
    elastic_pfi, veesa_pipeline, ElasticPfiResult, PfiMetric, VeesaPipelineResult,
};
pub use jfpca_model::PrincipalDirections;

// Re-export elastic regression types
pub use elastic_regression::{
    elastic_logistic, elastic_logistic_with_config, elastic_multinomial, elastic_pcr,
    elastic_pcr_with_config, elastic_regression, elastic_regression_with_config,
    predict_elastic_logistic, predict_elastic_multinomial, predict_elastic_pcr,
    predict_elastic_regression, predict_scalar_on_shape, scalar_on_shape,
    try_predict_elastic_logistic, try_predict_elastic_multinomial, try_predict_elastic_pcr,
    try_predict_elastic_regression, ElasticConfig, ElasticLogisticResult, ElasticMultinomialResult,
    ElasticPcrConfig, ElasticPcrResult, ElasticRegressionResult, IndexMethod, PcaMethod,
    ScalarOnShapeConfig, ScalarOnShapeResult,
};

// Re-export SPM types
pub use spm::{
    arl0_ewma_t2, arl0_spe, arl0_t2, arl1_t2, elastic_spm_monitor, elastic_spm_phase1,
    evaluate_rules, ewma_scores, frcc_monitor, frcc_phase1, hotelling_t2, hotelling_t2_regularized,
    mf_spm_monitor, mf_spm_phase1, mfpca, mfpca_with_argvals, nelson_rules, profile_monitor,
    profile_phase1, profile_phase1_argvals_penalty, select_ncomp, spe_contributions,
    spe_control_limit, spe_limit_robust, spe_moment_match_diagnostic, spe_multivariate,
    spe_univariate, spm_amewma_monitor, spm_cusum_monitor, spm_cusum_monitor_with_restart,
    spm_ewma_monitor, spm_local_monitor, spm_local_phase1, spm_mewma_monitor, spm_monitor,
    spm_monitor_from_fields, spm_monitor_partial, spm_monitor_partial_batch, spm_phase1,
    spm_phase1_iterative, t2_contributions, t2_contributions_mfpca, t2_control_limit,
    t2_limit_robust, t2_pc_contributions, t2_pc_significance, western_electric_rules, AmewmaConfig,
    AmewmaMonitorResult, ArlConfig, ArlResult, ChartRule, ControlLimit, ControlLimitMethod,
    CusumConfig, CusumMonitorResult, DomainCompletion, ElasticSpmChart, ElasticSpmConfig,
    ElasticSpmMonitorResult, EwmaConfig, EwmaMonitorResult, FrccChart, FrccConfig,
    FrccMonitorResult, IterativePhase1Config, IterativePhase1Result, LocalResidualChart,
    LocalResidualConfig, LocalResidualMonitorResult, MewmaConfig, MewmaMonitorResult, MfSpmChart,
    MfpcaConfig, MfpcaResult, NcompMethod, PartialDomainConfig, PartialMonitorResult, ProfileChart,
    ProfileMonitorConfig, ProfileMonitorResult, RuleViolation, ScanDirection, SpmChart, SpmConfig,
    SpmMonitorResult,
};

// Re-export elastic changepoint types
pub use elastic_changepoint::{
    elastic_amp_changepoint, elastic_fpca_changepoint, elastic_ph_changepoint, ChangepointResult,
    ChangepointType, FpcaChangepointMethod,
};

// Re-export cross-validation utilities
pub use cv::{
    classification_metrics, create_folds, create_stratified_folds, cv_fdata, cv_fdata_with_metrics,
    fold_indices, metric_accuracy, metric_f1, metric_mae, metric_precision, metric_r_squared,
    metric_recall, metric_rmse, regression_metrics, subset_rows, subset_vec,
    try_create_stratified_folds, try_cv_fdata, try_cv_fdata_with_metrics, try_metric_accuracy,
    try_metric_f1, try_metric_mae, try_metric_precision, try_metric_r_squared, try_metric_recall,
    try_metric_rmse, CvFdataResult, CvMetrics, CvSelectionResult, CvType, MetricFn,
};

// Re-export distance utilities
pub use distance::{
    cross_distance_matrix, euclidean_distance_matrix, l2_distance_matrix, pairwise_distance_matrix,
    try_l2_distance_matrix,
};

// Re-export validation utilities
pub use validation::{
    validate_dist_mat, validate_fdata, validate_labels, validate_ncomp, validate_response,
};

// Re-export smoothing CV types
pub use smoothing::{
    aic_smoother, cv_smoother, gcv_smoother, knn_gcv, knn_lcv, optim_bandwidth, try_aic_smoother,
    try_cv_smoother, try_gcv_smoother, try_knn_gcv, try_knn_lcv, try_optim_bandwidth,
    BandwidthBoundary, CvCriterion, KnnCvResult, OptimBandwidthResult,
};

// Re-export regression types
pub use regression::{
    fdata_to_pc, fdata_to_pls, project_scores_generic, try_project_scores_generic, FpcaResult,
    PlsResult,
};
pub use varimax::{varimax_fpca, VarimaxResult};
// Re-export automatic-differentiation core — forward-mode (v0.39.0 DIF-04) and
// reverse-mode (v0.44.0 Phase 94).
pub use autodiff::{
    diff, directional_derivative, grad, jacobian, try_directional_derivative, vjp, Dual, Scalar,
    Var,
};
// Re-export specialized FPCA variants (Phase 37)
pub use fpca_variants::{
    cross_covariance, dynamical_correlation, fpca_der, fsvd, ssvd, FsvdResult,
};
#[cfg(feature = "linalg")]
pub use regression::{ridge_regression_fit, try_ridge_regression_fit, RidgeResult};

// Re-export co-clustering types (funLBM latent block model)
pub use coclustering::{
    co_cluster, co_cluster_select, BlockParams, CoClusterConfig, CoClusterResult,
    CoClusterSelectResult,
};

// Re-export clustering types
pub use clustering::{
    calinski_harabasz, calinski_harabasz_from_distances, fuzzy_cmeans_fd, kmeans_fd,
    silhouette_score, silhouette_score_from_distances, silhouette_score_from_distances_with,
    silhouette_score_with, try_calinski_harabasz, try_calinski_harabasz_from_distances,
    try_silhouette_score, try_silhouette_score_from_distances, FuzzyCmeansResult, KmeansResult,
    SingletonSilhouette,
};

// Re-export DTW k-means with DBA centroids (GH #45)
pub use dtw_kmeans::{
    dtw_kmeans, dtw_kmeans_multivariate, DtwKMeansConfig, DtwKMeansInit,
    DtwKMeansMultivariateResult, DtwKMeansResult,
};

// Re-export kernel-k-means clustering (GAK-backed, no centroid)
pub use kernel_kmeans::{kernel_kmeans_fd, KernelKmeansConfig, KernelKmeansResult};

// Re-export k-Shape clustering + SBD-backed k-medoids (v0.34.0 finalized surface)
pub use kshape::{kshape_fd, sbd_kmedoids, KShapeConfig, KShapeResult};

// Re-export optimal experimental design — full public surface (v0.35.0 FOptDes, Phase 65)
pub use optimal_design::{
    design_criterion, optimal_design, DesignCriterion, OptDesConfig, OptDesResult, OptimalityKind,
};

// Re-export PEER regression types (v0.36.0)
pub use peer::{
    lpeer, peer, LambdaChoice, LambdaMethod, LocalPeerResult, PeerConfig, PeerPenalty, PeerResult,
};

// Re-export wavelet DWT primitive + wavelet-domain regressors (v0.37.0 WAV, full surface)
pub use wavelet::regression::{
    wcr, wnet, WcrConfig, WcrMethod, WcrResult, WcrWeighting, WnetConfig, WnetResult,
};
pub use wavelet::{
    decompose, decompose_matrix, max_level, reconstruct, BoundaryMode, WaveletCoeffs, WaveletFamily,
};

// Re-export advanced clustering types (DBSCAN, kCFC, funFEM, align-cluster)
pub use clustering_advanced::{
    align_cluster_fd, dbscan_fd, funfem_cluster, kcfc_cluster, AlignClusterConfig,
    AlignClusterResult, AlignClusterWarp, DbscanConfig, DbscanResult, FunFemConfig, FunFemResult,
    KcfcConfig, KcfcResult,
};

// Re-export distance metric types and functions
pub use metric::{
    basis_coef_cross, basis_coef_self, deriv_cross, deriv_self, dtw_barycenter_averaging,
    dtw_barycenter_averaging_multivariate, dtw_cross, dtw_distance, dtw_distance_multivariate,
    dtw_distance_windowed, dtw_pairwise_distance_multivariate, dtw_path, dtw_path_multivariate,
    dtw_self, fourier_cross, fourier_self, gak, gak_gram_matrix, gak_gram_predict, gak_gram_train,
    gak_triangular, hausdorff_3d, hausdorff_cross, hausdorff_self, hshift_cross, hshift_self,
    kl_cross, kl_self, lp_cross, lp_self, pca_cross, pca_self, sbd, sbd_distance_matrix, sigma_gak,
    soft_dtw_alignment, soft_dtw_barycenter, soft_dtw_barycenter_with_config, soft_dtw_cross,
    soft_dtw_distance, soft_dtw_distance_generic, soft_dtw_distance_windowed, soft_dtw_div_cross,
    soft_dtw_div_self, soft_dtw_divergence, soft_dtw_self, try_basis_coef_cross,
    try_basis_coef_self, try_deriv_cross, try_deriv_self, try_dtw_cross, try_dtw_distance,
    try_dtw_self, try_fourier_cross, try_fourier_self, try_gak, try_hausdorff_3d,
    try_hausdorff_cross, try_hausdorff_self, try_hshift_cross, try_hshift_self, try_kl_cross,
    try_kl_self, try_lp_cross, try_lp_self, try_sigma_gak, try_soft_dtw_barycenter,
    try_soft_dtw_barycenter_with_config, try_soft_dtw_cross, try_soft_dtw_distance,
    try_soft_dtw_distance_generic, try_soft_dtw_div_cross, try_soft_dtw_div_self,
    try_soft_dtw_divergence, try_soft_dtw_self, DbaConfig, DbaInit, DbaMultivariateResult,
    DbaResult, DtwPath, DtwWindow, GakConfig, GakGramTrain, LpDomain, SbdResult, SoftDtwAlignment,
    SoftDtwBarycenterConfig, SoftDtwBarycenterResult,
};
// Re-export DTW lower bounds, EAPrunedDTW and exact 1-NN search (GH #58)
pub use metric::{
    dtw_distance_early_abandon, dtw_k_nearest_neighbors, dtw_nearest_neighbor, lb_enhanced,
    lb_envelope, lb_envelope_windowed, lb_improved, lb_keogh, lb_kim, lb_webb, DtwEnvelope,
    DtwKNearestNeighbors, DtwNearestNeighbors, DtwSearchStats,
};
// Re-export the aeon elastic-distance family (GH #57)
pub use metric::{
    adtw_alignment_path, adtw_alignment_path_multivariate, adtw_cost_matrix,
    adtw_cost_matrix_multivariate, adtw_distance, adtw_distance_multivariate,
    adtw_pairwise_distance, adtw_pairwise_distance_multivariate, ddtw_alignment_path,
    ddtw_alignment_path_multivariate, ddtw_cost_matrix, ddtw_cost_matrix_multivariate,
    ddtw_distance, ddtw_distance_multivariate, ddtw_pairwise_distance,
    ddtw_pairwise_distance_multivariate, edr_alignment_path, edr_alignment_path_multivariate,
    edr_cost_matrix, edr_cost_matrix_multivariate, edr_distance, edr_distance_multivariate,
    edr_pairwise_distance, edr_pairwise_distance_multivariate, erp_alignment_path,
    erp_alignment_path_multivariate, erp_cost_matrix, erp_cost_matrix_multivariate, erp_distance,
    erp_distance_multivariate, erp_pairwise_distance, erp_pairwise_distance_multivariate,
    lcss_alignment_path, lcss_alignment_path_multivariate, lcss_cost_matrix,
    lcss_cost_matrix_multivariate, lcss_distance, lcss_distance_multivariate,
    lcss_pairwise_distance, lcss_pairwise_distance_multivariate, msm_alignment_path,
    msm_alignment_path_multivariate, msm_cost_matrix, msm_cost_matrix_multivariate, msm_distance,
    msm_distance_multivariate, msm_pairwise_distance, msm_pairwise_distance_multivariate,
    shape_dtw_alignment_path, shape_dtw_alignment_path_multivariate, shape_dtw_cost_matrix,
    shape_dtw_cost_matrix_multivariate, shape_dtw_distance, shape_dtw_distance_multivariate,
    shape_dtw_pairwise_distance, shape_dtw_pairwise_distance_multivariate, twe_alignment_path,
    twe_alignment_path_multivariate, twe_cost_matrix, twe_cost_matrix_multivariate, twe_distance,
    twe_distance_multivariate, twe_pairwise_distance, twe_pairwise_distance_multivariate,
    wddtw_alignment_path, wddtw_alignment_path_multivariate, wddtw_cost_matrix,
    wddtw_cost_matrix_multivariate, wddtw_distance, wddtw_distance_multivariate,
    wddtw_pairwise_distance, wddtw_pairwise_distance_multivariate, wdtw_alignment_path,
    wdtw_alignment_path_multivariate, wdtw_cost_matrix, wdtw_cost_matrix_multivariate,
    wdtw_distance, wdtw_distance_multivariate, wdtw_pairwise_distance,
    wdtw_pairwise_distance_multivariate, ElasticDistancePath, ShapeDtwDescriptor,
};

// Re-export depth measure functions
// Re-export the shared dimensionality selector for the unified depth/fdata dispatchers.
pub use dim::Dim;

pub use depth::{
    band, epigraph_index, extremal_depth, extreme_rank_length_depth, fraiman_muniz,
    functional_boxplot, functional_depth, functional_spatial, half_region_depth, hypograph_index,
    kernel_functional_spatial, linfinity_depth, modal, modal_depth_generic, modified_band,
    modified_epigraph_index, modified_half_region_depth, modified_hypograph_index,
    random_projection, random_projection_1d_seeded, random_tukey, random_tukey_1d_seeded,
    rpd_depth, rpd_depth_1d_seeded, total_variation_depth, try_band, try_extremal_depth,
    try_extreme_rank_length_depth, try_fraiman_muniz, try_functional_spatial,
    try_kernel_functional_spatial, try_modal, try_modal_depth_generic, try_modified_band,
    try_modified_epigraph_index, try_random_projection, try_random_projection_1d_seeded,
    try_random_tukey, try_random_tukey_1d_seeded, try_rpd_depth, try_rpd_depth_1d_seeded,
    try_total_variation_depth, DepthMethod, FunctionalBoxplotResult, TvdMssResult,
};

// Re-export outlier detection functions
pub use outliers::{
    depthgram, detect_outliers_lrt, magnitude_shape_outlyingness, ms_outlyingness, muod,
    outliergram, outliers_threshold_lrt, outliers_threshold_lrt_with_dist,
    sequential_transform_outliers, try_detect_outliers_lrt, try_outliers_threshold_lrt,
    try_outliers_threshold_lrt_with_dist, tvdmss, DepthgramConfig, DepthgramResult,
    MagnitudeShapeResult, MsOutlyingnessConfig, MsOutlyingnessResult, MuodConfig, MuodResult,
    OutligramResult, SeqTransform, SeqTransformConfig, SeqTransformOutliers, TvdMssConfig,
    TvdMssOutliers,
};

// Re-export utility functions
pub use utility::{
    compute_adot, inner_product, inner_product_matrix, integrate_simpson, knn_loocv, knn_predict,
    pcvm_statistic, rp_stat, try_compute_adot, try_inner_product, try_inner_product_matrix,
    try_integrate_simpson, try_knn_loocv, try_knn_predict, try_pcvm_statistic, try_rp_stat,
    RpStatResult,
};

// Re-export functional data operation types and functions.
pub use fdata::{
    center, depth_based_median, deriv, functional_covariance, functional_std, functional_variance,
    geometric_median, mean, norm_lp, normalize, normalize_with_argvals, trim_mean, try_deriv,
    try_geometric_median, try_norm_lp, try_normalize_with_argvals, Deriv2DResult, DerivDomain,
    DerivResult, NormalizationMethod,
};

// Re-export basis representation types and functions
pub use basis::{
    basis_to_fdata, basis_to_fdata_1d, basis_to_fdata_with_range, bspline_basis,
    bspline_basis_from_knots, constant_basis, construct_bspline_knots, difference_matrix,
    exponential_basis, fdata_to_basis, fdata_to_basis_1d, fdata_to_basis_with_range, fourier_basis,
    fourier_basis_eval, fourier_basis_with_period, fourier_fit, monomial_basis, polygonal_basis,
    power_basis, pspline_evaluate, pspline_fit, pspline_fit_gcv, select_basis_auto,
    select_fourier_nbasis_gcv, try_basis_to_fdata, try_basis_to_fdata_1d,
    try_basis_to_fdata_with_range, try_bspline_basis, try_bspline_basis_from_knots,
    try_fdata_to_basis, try_fdata_to_basis_1d, try_fdata_to_basis_with_range, try_fourier_basis,
    try_fourier_basis_eval, try_fourier_basis_with_period, try_pspline_evaluate, try_pspline_fit,
    try_pspline_fit_gcv, try_select_basis_auto, try_select_fourier_nbasis_gcv,
    BasisAutoSelectionResult, BasisProjectionResult, BasisSystem, FourierFitResult,
    ProjectionBasisType, PsplineFitResult, SingleCurveSelection,
};

// Re-export functional scoring metrics
pub use scoring::{
    functional_explained_variance, functional_mae, functional_mape, functional_mse, functional_msle,
};

// Re-export boosting and Bayesian functional regression types (Phase 43 REG-06)
pub use boosting_regression::{
    bayesian_fosr, boost_fofr, boost_fosr, gamlss_fosr, stability_selection, BayesianConfig,
    BayesianFosrResult, BoostFofrResult, BoostFosrResult, BoostingConfig, GamlssResult,
    StabilityConfig, StabilityResult,
};
