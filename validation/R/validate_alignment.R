#!/usr/bin/env Rscript
# Validate elastic alignment against fdasrvf reference implementation.
# Requires: fdasrvf, jsonlite
#
# Usage: Rscript validation/R/validate_alignment.R

script_dir <- dirname(normalizePath(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))))
source(file.path(script_dir, "helpers.R"))

library(fdasrvf)

message("=== Alignment validation ===")

d <- load_data("alignment_30x51")
mat <- to_matrix(d$data, d$n, d$m)
argvals <- d$argvals

result <- list()

# ---------------------------------------------------------------------------
# Conventions (fdasrvf 2.6.0)
#
# Since fdasrvf 2.5.1, f_to_srvf() differentiates with a cubic-spline
# derivative and optimum.reparam() defaults to the DPQ2 dynamic program with
# nbhd_dim = 10 on unit-normalised SRSFs. fdars computes SRSFs with the
# central-difference stencil of fdasrvf:::gradient() (the pre-2.5.1
# f_to_srvf definition, still shipped in 2.6.0) and integrates with
# Simpson's 1/3 weights. To isolate the alignment algorithm from the
# derivative estimator, the primary fields below use:
#   q = fdasrvf:::gradient(f) / sqrt(|.| + eps)      (fdars' SRSF convention)
#   gamma = fdasrvf 2.6.0 optimum.reparam(q1, t, q2, t)   (default DP)
#   f2~ = warp_f_gamma(f2, t, gamma)                 (fdasrvf, linear interp.)
#   d = sqrt(sum(w_simpson * (q1 - srsf(f2~))^2))    (fdars' distance formula)
# The `fdasrvf_api` block records the plain public-API values
# (f_to_srvf / pair_align_functions / elastic.distance) for reference.
# ---------------------------------------------------------------------------

# Simpson's 1/3 weights (matches fdars' simpsons_weights on a uniform grid
# with an even number of intervals)
simpson_weights <- function(t) {
  n <- length(t)
  h <- (t[n] - t[1]) / (n - 1)
  w <- rep(2, n)
  w[seq(2, n - 1, by = 2)] <- 4
  w[1] <- 1
  w[n] <- 1
  w * h / 3
}
stopifnot((length(argvals) - 1) %% 2 == 0)
w <- simpson_weights(argvals)

# SRSF via central differences (fdasrvf:::gradient)
srsf_grad <- function(f, t) {
  g <- fdasrvf:::gradient(f, mean(diff(t)))
  g / sqrt(abs(g) + .Machine$double.eps)
}

# Pairwise alignment of f2 to f1 with fdasrvf 2.6.0's DP on gradient SRSFs
align_pair <- function(f1, f2, t) {
  q1 <- srsf_grad(f1, t)
  q2 <- srsf_grad(f2, t)
  gam <- optimum.reparam(q1, t, q2, t, lambda = 0, method = "DP",
                         f1o = f1[1], f2o = f2[1])
  f2tilde <- warp_f_gamma(f2, t, gam)
  q2tilde <- srsf_grad(f2tilde, t)
  list(gam = gam, f2tilde = f2tilde,
       dist = sqrt(sum(w * (q1 - q2tilde)^2)))
}

# Fisher-Rao phase distance, same formula as fdasrvf::elastic.distance()$Dx
phase_dist_fr <- function(gam) {
  time1 <- seq(0, 1, length.out = length(gam))
  psi <- gam_to_psi(gam, smooth = FALSE)
  ip <- fdasrvf:::trapz(time1, psi)
  atan2(sqrt(fdasrvf:::trapz(time1, (psi - ip)^2)), ip)
}

# ---------------------------------------------------------------------------
# 1. SRSF transform for rows 0 and 1 (R uses 1-based indexing)
# ---------------------------------------------------------------------------
message("  Computing SRSF transforms...")
q0 <- srsf_grad(mat[1, ], argvals)
q1 <- srsf_grad(mat[2, ], argvals)
result$srsf_row0 <- as.vector(q0)
result$srsf_row1 <- as.vector(q1)

# ---------------------------------------------------------------------------
# 2. SRSF round-trip (SRSF -> inverse -> back), fdasrvf 2.6.0 srvf_to_f
# ---------------------------------------------------------------------------
message("  Computing SRSF round-trip...")
f0_reconstructed <- srvf_to_f(q0, argvals, mat[1, 1])
result$srsf_roundtrip_row0 <- as.vector(f0_reconstructed)

# ---------------------------------------------------------------------------
# 3./4. Pairwise alignment of curve 2 to curve 1 + elastic distance
# ---------------------------------------------------------------------------
message("  Computing pairwise alignment + elastic distance...")
pa_01 <- align_pair(mat[1, ], mat[2, ], argvals)
result$elastic_distance_01 <- pa_01$dist
result$pair_align_gamma <- as.vector(pa_01$gam)
result$pair_align_f_aligned <- as.vector(pa_01$f2tilde)

# ---------------------------------------------------------------------------
# 5. Karcher mean (max_iter=20)
# ---------------------------------------------------------------------------
message("  Computing Karcher mean (this may take a moment)...")
# time_warping expects: m x n matrix (columns are curves), time vector
mat_t <- t(mat)  # m x n
tw <- time_warping(mat_t, argvals, max_iter = 20L)
result$karcher_mean <- as.vector(tw$fmean)
result$karcher_mean_srsf <- as.vector(tw$mqn)

# ---------------------------------------------------------------------------
# 6. Distance matrix for first 5 curves (L2 SRSF distance)
# ---------------------------------------------------------------------------
message("  Computing 5x5 distance matrix...")
k <- 5
dist_mat <- matrix(0, nrow = k, ncol = k)
for (i in 1:k) {
  for (j in 1:k) {
    if (i < j) {
      d_ij <- align_pair(mat[i, ], mat[j, ], argvals)$dist
      dist_mat[i, j] <- d_ij
      dist_mat[j, i] <- d_ij
    }
  }
}
result$distance_matrix_5x5 <- list(
  n = k,
  data = as.vector(dist_mat)  # column-major
)

# ---------------------------------------------------------------------------
# 7. Elastic decomposition: amplitude and phase distances
# ---------------------------------------------------------------------------
message("  Computing elastic decomposition (amplitude + phase)...")
result$elastic_decomposition <- tryCatch({
  # Amplitude distance: same as the elastic distance above
  amplitude_dist <- pa_01$dist

  # Phase distance (legacy, not compared): ||gamma - identity||_{L2}
  phase_dist <- sqrt(sum(w * (pa_01$gam - argvals)^2))

  # Fisher-Rao phase distance (fdasrvf elastic.distance()$Dx formula),
  # comparable to fdars' warping::phase_distance
  phase_fr <- phase_dist_fr(pa_01$gam)

  message(sprintf("    Amplitude dist: %.6f, Phase dist: %.6f, FR phase: %.6f",
                  amplitude_dist, phase_dist, phase_fr))

  list(
    amplitude_distance = amplitude_dist,
    phase_distance = phase_dist,
    phase_distance_fr = phase_fr
  )
}, error = function(e) {
  warning(sprintf("Elastic decomposition failed: %s", conditionMessage(e)))
  NULL
})

# ---------------------------------------------------------------------------
# 8. Cross distance matrix: first 3 vs next 3 curves
# ---------------------------------------------------------------------------
message("  Computing 3x3 cross distance matrix...")
result$cross_distance_3x3 <- tryCatch({
  n1 <- 3
  n2 <- 3
  cross_mat <- matrix(0, nrow = n1, ncol = n2)
  for (i in 1:n1) {
    for (j in 1:n2) {
      cross_mat[i, j] <- align_pair(mat[i, ], mat[n1 + j, ], argvals)$dist
    }
  }

  list(
    n1 = n1,
    n2 = n2,
    data = as.vector(cross_mat)  # column-major
  )
}, error = function(e) {
  warning(sprintf("Cross distance matrix failed: %s", conditionMessage(e)))
  NULL
})

# ---------------------------------------------------------------------------
# 9. Plain fdasrvf 2.6.0 public-API values (reference only, see header)
# ---------------------------------------------------------------------------
message("  Recording fdasrvf public-API values...")
pa_api <- pair_align_functions(mat[1, ], mat[2, ], argvals)
ed_api <- elastic.distance(mat[1, ], mat[2, ], argvals)
result$fdasrvf_api <- list(
  f_to_srvf_row0 = as.vector(f_to_srvf(mat[1, ], argvals)),
  f_to_srvf_row1 = as.vector(f_to_srvf(mat[2, ], argvals)),
  pair_align_gamma = as.vector(pa_api$gam),
  elastic_distance_dy_01 = ed_api$Dy,
  elastic_distance_dx_01 = ed_api$Dx
)

result$`_meta` <- pkg_versions(c("fdasrvf", "jsonlite"))
save_expected(result, "alignment_expected")
message("=== Alignment validation complete ===")
