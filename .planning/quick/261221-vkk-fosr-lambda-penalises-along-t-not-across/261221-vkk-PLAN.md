# Quick 261221-vkk: fosr λ penalises along t (GH #108)

## Goal
`fosr(data, predictors, lambda)` must smooth each coefficient function β_j(t) along t.
Today `penalty_matrix(p_total)` penalises across the coefficient index and one
factorisation is reused at every t (λ is a no-op for p = 1).

## Estimator (joint penalized least squares)
minimise  Σ_i Σ_t (y_i(t) − μ(t) − Σ_j z_ij β_j(t))²  +  λ Σ_j Σ_t (Δ² β_j)(t)²
- μ(t) unpenalised → profiles out as centering: μ(t) = ȳ(t) − z̄'β(t); keeps the fit
  equivariant to shifts of the predictors.
- Normal equations for centred data: (Zc'Zc) B + λ B K = Zc'Yc, K = D'D = penalty_matrix(m).
- Solve via eigen Zc'Zc = U Λ U': each rotated row b̃_k solves the pentadiagonal SPD
  system (Λ_k I + λK) b̃_k = (U'Zc'Yc)_k → O(p m) per λ.
- tr(H) (per t) = 1 + (1/m) Σ_k Λ_k tr((Λ_k I + λK)^{-1}) via banded selected inversion.
- SE: sandwich Var β_j(t) = Σ_k U_jk² Λ_k Σ_s [M_k^{-1}]_{ts}² σ²(s).
- λ = 0: legacy pointwise OLS path kept verbatim (bit-identical).
- λ < 0: GCV over a data-relative log grid (scaled by mean eigenvalue of Zc'Zc).
- Clearer error for a constant/intercept predictor column.

## Validation
- λ=0 bit-identical to the old code (old solver kept as reference in tests).
- Roughness monotone decreasing in λ for p=1,2; λ→∞ → β_j linear; moderate λ improves error vs smooth truth.
- Dense Kronecker solve in R (independent implementation) for a small case.
- Callers: fosr_2d / peer use penalty_matrix along the grid (correct, untouched); spm frcc/profile call fosr (behaviour change by design).
