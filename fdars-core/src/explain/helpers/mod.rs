//! Internal helper functions shared across explainability submodules.

mod ale_lime;
mod anchor;
mod kernel;
mod logistic;
mod permutation;
mod projection;
mod saliency;
mod shap_helpers;
pub(super) mod stability;
mod training;

// ===========================================================================
// Re-exports (preserve existing pub(crate) API)
// ===========================================================================

// --- projection.rs ---
pub(crate) use projection::{
    clone_scores_matrix, compute_column_means, compute_mean_scalar, ice_to_pdp, make_grid,
    project_scores, subsample_rows,
};

// Used by sibling explain submodules (importance.rs, sensitivity.rs)
pub(crate) use projection::compute_score_variance;

// --- shap_helpers.rs ---
pub(crate) use shap_helpers::{
    compute_h_squared, exact_shapley, sampled_shapley, MAX_EXACT_SHAP_COMPONENTS,
};

// --- permutation.rs ---
pub(crate) use permutation::{
    compute_conditioning_bins, compute_sobol_component, generate_sobol_matrices, permute_component,
    shuffle_global,
};

// --- kernel.rs ---
pub(crate) use kernel::{
    compute_kernel_mean, compute_witness, gaussian_kernel_matrix, greedy_prototype_selection,
    median_bandwidth,
};

// Used by sibling explain submodules (advanced.rs)
pub(crate) use kernel::{beta_depth_from_bootstrap, component_coefficients, compute_score_depths};

// --- saliency.rs ---
pub(crate) use saliency::{
    compute_domain_selection, compute_saliency_map, mean_absolute_column,
    reconstruct_delta_function,
};

// --- ale_lime.rs ---
pub(crate) use ale_lime::{compute_ale, compute_lime};

// --- anchor.rs ---
pub(crate) use anchor::{anchor_beam_search, check_scores_for_bins};

// --- training.rs ---
pub(crate) use training::{
    check_training_curves, check_training_curves_named, check_training_labels,
    check_training_response, score_variance_of_curves, LinearPredictions, LogisticPredictions,
};

// --- stability.rs ---
pub(crate) use stability::build_stability_result;

// --- logistic.rs ---
pub(crate) use logistic::{
    calibration_gap_weighted, check_binary_labels, check_logistic_input, check_logistic_labels,
    conformal_quantile_and_coverage, logistic_accuracy_from_scores, logistic_eta_base,
    logistic_pdp_mean, predict_from_scores, validate_conformal_inputs,
};
