---
quick_id: 261225-dyv
issues: [126]
status: complete
commits: [141925ec]
---

# Summary: GH #126, new curves on another grid than the fit

## Which functions take new curves

| functions | grid in the fit | takes argvals | compares them | now |
|---|---|---|---|---|
| `predict_fregre_lm`, `predict_functional_logistic`, `ClassifFit` scores | yes | no | - | `*_with_argvals` |
| `predict_fregre_robust`, `predict_functional_glm`, `predict_fregre_pls`, `predict_fregre_lm_multi`, `predict_fof`, `predict_fof_re`, `FpcaResult::project`, `PlsResult::project` | new | no | - | `*_with_argvals` |
| `JfpcaModel::transform` | yes | no | - | `transform_with_argvals` |
| `ElasticPcaToleranceRegion::project`, `contains_curves` | yes | no | - | `FitGrid` |
| `predict_elastic_pcr` | yes | yes | yes, error | `FitGrid` |
| elastic regression, logistic, multinomial, `predict_scalar_on_shape`, k-means, fuzzy c-means, `peer`, `lpeer`, `ftsm_update` | new | yes | length only | `FitGrid` |
| `spm_monitor`, `spm_local_monitor`, `elastic_spm_monitor`, `frcc_monitor`, partial, EWMA and CUSUM monitors | new (FPCA) | yes | length only | `FitGrid` |
| `profile_monitor`; `mf_spm_monitor` | new | yes | not at all; length only | `FitGrid`; `MfSpmChart::curves_on_fit_grids` |
| `explain`, `explain_generic`, `prediction_intervals`, `conformal_generic_*` | that of the model | no | - | `FitGrid` of the model |
| `conformal_*` that fit, `predict_fregre_np`, box plot `classify`, `exceedance_regions` | no fit, or none that is kept | mostly | length only | `curves_on_fit_grid` with the grid of the training curves |
| `Wcr`, `Wnet`, shapelets, k-Shape, DTW and kernel k-means, `gak_gram_predict` | no: the fit takes no `argvals` | no | - | `curves_on_fit_grid`, same |
| `MfpcaResult::project` | no: `mfpca` takes no `argvals` | no | - | same, or through `MfSpmChart` |
| `predict_gmm` | no | yes | no; another range is wrong | documented |
| `partial_conformal_predict` | yes | no | - | `PartialObservation::Sparse` already takes the times of the new curve |

## Decisions

- The preferred rule was kept, with one exception: a fit on exactly the unit grid refuses new grids of another range, even if they cover
  [0, 1]. A true grid from 0 to 10 would otherwise be cut to its first tenth without a sign.
- Not detectable: a fit without `argvals` whose true grid is uneven on [0, 1]. A flag in the fit would break
  `unit_grid_reproduces_functions_without_argvals`, which requires equal `Debug` output.
- Non-finite curves are an error in the new functions, also on the same grid.

## Measured

- 519 results of existing functions, both feature sets: same bits as bdfec0ce (new fields left out).
- SPM chart, 51 points, noise sd 0.2, limits 5 %, 4000 in-control curves:

| new curves | T² alarms | SPE alarms | mean SPE |
|---|---|---|---|
| grid of the chart | 5.8 % | 4.4 % | 0.387 |
| 51 uneven points, `spm_monitor` directly | 1.1 % | 93 % | 4.63 |
| the same, moved to the grid | 5.4 % | 0 % | 0.244 |
| midpoints, moved | 5.3 % | 0 % | 0.188 |
| 501 points, moved | 5.7 % | 4.1 % | 0.384 |

- Peaks on 51 uneven points, largest change of a prediction (responses 1 to 3): elastic regression 4.85 directly, 0.048 moved;
  `fregre_lm` 0.21 and 0.0007; elastic PCR 0.006 moved.
- `predict_gmm` with the first half of the range: 46 of 200 curves in another cluster.

## Gates

- Full tests: linalg 4770 passed, default 4755 passed, 0 failed (53 binaries each); `new_curves_grid` 15 tests, 16 with `serde`.
- Doc tests: 572 passed (default), 573 (linalg). fmt, clippy, rustdoc with `-D warnings`, serde check, Rust 1.81 check: clean.
- pmat: no findings in `fdars-core`; 36 in `benchmarks/`, `validation/` and `scripts/`.
