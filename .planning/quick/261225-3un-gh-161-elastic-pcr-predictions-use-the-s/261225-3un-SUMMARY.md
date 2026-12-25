---
quick_id: 261225-3un
issue: 161
status: complete
commits: [b83ac53b, 872f2665, 45c2dffb]
---

# Summary: GH #161, elastic PCR predictions

## Cause

The last Karcher iteration aligns the curves to the mean of the iteration before. After that the mean is updated once more, and
mean and warps are centred with one common warp. Aligning a curve to the final mean, as fdasrvf 2.6.0 and fdasrsf 2.7.5
do, therefore does not give the warp of the fit. RMSE of prediction minus fitted value for the training curves (30 curves, 41 points): 0.31
vertical, 0.28 horizontal, 0.05 joint in fdasrvf; 0.33, 0.28, 0.05 in fdasrsf. `conformal_elastic_pcr` had further errors: no
`lambda`, another mean, no level term, warps not mapped to shooting vectors, no phase part in the joint method.

## What changed

- `KarcherTemplate` keeps the target of the last iteration and the centring warp. It is in `ElasticPcrResult`, `JfpcaModel` and
  `ElasticPcaToleranceRegion`. `KarcherMeanResult` could not get a field: an existing test builds it with all fields.
- `elastic_fpca_project.rs`: scores per method, with the formulas and grid weights of the fit.
- `predict_elastic_pcr`, `try_predict_elastic_pcr`, `predict`, `try_predict`; `conformal_elastic_pcr` uses them.
- `JfpcaModel::transform` and `project` / `contains_curves` of the tolerance region use the template.
- `elastic_pcr`: components whose scores are rounding errors (rms below 1e-10 of the decomposed vectors) get the
  coefficient 0. They had coefficients of 1e15 to 1e32.

## Evidence

- Predictions for training curves equal the fitted values up to 3e-15, on even and uneven grids.
- For new curves the template is as good as alignment to the centred mean, or slightly better (30 random data sets per case,
  RMSE differences from -0.013 to +0.0014).
- Bit comparison with 8ccedaaf, 504 results: Karcher means, TSRVF, FPCA scores, jfPCA and region fits identical. Of 96 PCR fits, 2 change
  (horizontal, `lambda` 1, empty components), and their attribution.
- Conformal intervals, nominal 0.9, 100 repetitions, 19 calibration curves; coverage and median width before and after:

| method | lambda | before | after |
|---|---|---|---|
| vertical | 0 | 0.901, 2.63 | 0.895, 2.71 |
| vertical | 1 | 0.909, 3.38 | 0.914, 2.11 |
| horizontal | 0 | 0.905, 3.02 | 0.911, 2.95 |
| horizontal | 1 | 0.896, 15.35 | 0.900, 4.22 |
| joint | 0 | 0.909, 2.69 | 0.911, 0.89 |
| joint | 1 | 0.908, 3.39 | 0.913, 2.11 |

## Not changed

- Regions from `elastic_pca_tolerance_region_from_karcher` and models saved by older versions have no template and align to the
  mean as before.
- `conformal_anomaly` without a template uses the Karcher mean of the calibration curves, so calibration and test
  scores are not exactly exchangeable (read, not measured).

## Gates on 45c2dffb

fmt, clippy, all lib and integration tests (`linalg` 4731, default 4716, no failures), doc tests (default 556, `linalg` 557), rustdoc,
serde check and serde test, Rust 1.81 check: passed. pmat reports nothing in `fdars-core`; its 36 findings are
in directories that the runbook ignores.
