---
quick_id: 261228-uoh
issues: [172, 174, 175, 177]
---

# Plan: changed defaults before 0.52.0, batch 2 (#172, #174, #175, #177)

Baseline cb873b93. Approved: decisions 1, 2 and 3 of #172, decision 5 of #174, the ranks of #177, the limit in `residual_sigma`.

One commit per item, test first, entry in both changelogs:

1. `detect_peaks` with `min_distance`: from the highest peak to the lowest, each removes the ones that are closer.
2. `conformal_prediction_band` and `explain::conformal_prediction_residuals`: the k-th score itself. Other users of
   `percentile_sorted` are checked.
3. `residual_sigma` in `tolerance/degras.rs`: limit relative to the data.
4. `smooth_monotone`: damped steps for every fit that does not converge. Fits that converge keep their bits.
5. `peer` and `lpeer`: REML with the null space of the penalty as fixed effects, compared with R and simulations. GCV unchanged.
6. `scalar_on_shape` with the identity index function: without the norm of beta. Scale of fdasrvf first.

Existing tests change only where they pin old values of these items. The library at cb873b93 and the changed one are linked
into one program outside the repository, which compares the bits of the results on many inputs. All gates at the end.
