---
quick_id: 261221-w5k
issue: 112
status: complete
---
# SUMMARY: knn_gcv LOO self-leak (#112)

## Commits
- 465369a0 fix(quick-261221-w5k): knn_gcv computes an honest leave-one-out error (refs #112)
- ed12cd16 fix(quick-261221-w5k): NW LOO/CV never predicts a held-out response with itself (closes #112)

## Fix
- `smoothing::knn_gcv`: bandwidth = midpoint between d_k and first distance strictly > d_k
  (2 d_k if none) so all k neighbours get positive weight on ties; ties ordered by ascending
  index (documented); vanishing weights -> unweighted neighbour mean (never y[i]); n < 2 ->
  `cv_errors = [NaN]`. Docs now state it is exact LOO, not the GCV trace approximation (so
  no trace/df term exists to correct). Tie-free designs bit-identical (helpers
  `sorted_loo_neighbors`, `knn_epan_predict`; `knn_lcv` shares the neighbour sort, same order).
- Same-pattern siblings fixed: `scalar_on_function/nonparametric.rs` `nw_loo_predict`,
  `loo_cv_error` (fregre_np_mixed, fregre_np_from_distances, additive bandwidth selection) and
  `scalar_on_function/cv.rs` `compute_nw_prediction` (fregre_np_cv passed held-out y[ti] as
  fallback; parameter removed). Underflow now handled by `nw_stable_mean` (max-shifted
  log-weights = exact NW value). Non-underflow paths unchanged.
- Checked, not buggy: `knn_lcv`, `utility::knn_loocv`, `cv_smoother`, `gcv_smoother`
  (trace formula correct for NW), classification kernel LOO, `gkam_nw_from_dists`
  (includes self). Noted but out of scope: `cv_smoother` predicts 0 when a row has no
  in-bandwidth neighbour; `predict_fregre_np*` returns 0.0 on underflow (not a self-leak).

## Tests (all pass)
smoothing: hand-computed 5-point LOO (CV(1)=3.8, CV(2)=2.63; old code gave CV(1)=1.0),
prediction independent of held-out y, pure noise on grid (all cv > 0.5 var, k>1),
signal on grid: k_sel=11 vs oracle k=12 (oracle = true error vs noiseless signal; asserted
|diff|<=3, risk within 10%), tie-free jittered design reproduces issue's pre-fix values,
deterministic ties + duplicate x, n<2. nonparametric: nw_stable_mean, isolated point LOO,
fregre_np_cv tiny-h no leak. Reference: fda.usc 2.2.0 is installed but its S.KNN uses a
uniform kernel with tie-inclusion, not comparable; invariants + hand computation + Python
port used instead.

## Gates
fmt clean; lib tests (knn/np/scalar_on_function 111) + validate_against_r + validate_new_modules
pass; doctest knn_gcv pass; clippy --all-targets linalg,parallel -D warnings clean.
