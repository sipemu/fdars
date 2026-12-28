---
quick_id: 261228-czj
issues: [175, 131, 129]
---

# Plan: findings of #175, partially linear functional regression (#131), functional quantile regression (#129)

Baseline de7fe69b. Each finding is measured first; a failing test comes before each fix. The decisions of #175 stay open.

1. #175
   - Rotation search of closed curves: wrap around the start. Results may change only where the distance gets smaller.
   - Absolute limits in `silhouette_score`, `calinski_harabasz_from_distances`, `seasonal_strength_variance`, `seasonal_strength_wavelet`, ALE bin edges.
   - `scb_two_sample_*` uses min(n_a, n_b) curves: coverage, power and dependence on the order by simulation, then decide.
   - Memory for the largest label in `frechet/anova.rs` and `validation.rs`.
2. #131: y = z'beta + m(X) + error, kernel estimator of Aneiros-Perez and Vieu (2006), bandwidth by leave-one-out
   cross-validation or given, prediction, standard errors of beta if a simulation supports them. Reference: `fda.usc::fregre.plm`.
3. #129: quantile regression on FPC scores, exact minimum of the check loss, several levels, coefficient functions,
   prediction, rearrangement of crossing quantiles as an option. References: `quantreg::rq` and the subgradient conditions.
4. Bit identity against the baseline, CHANGELOGs, documentation, all gates.
