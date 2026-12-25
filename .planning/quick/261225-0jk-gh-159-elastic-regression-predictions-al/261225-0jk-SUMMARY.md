---
quick_id: 261225-0jk
issue: 159
status: complete
---
# Summary: GH #159, elastic regression, logistic and multinomial predictions

## Items

| Item | Real | Before | Now |
|---|---|---|---|
| Predictions of the three models | yes | curves not aligned | warp of the training curve with the closest SRSF |
| Fit of `elastic_regression` | yes | warps centred without `beta` in each iteration | not centred |
| Fits of `elastic_logistic`, `elastic_multinomial` | no | no centring, warps belong to `beta` | same bits |
| `conformal_elastic_regression`, `_logistic` | yes | calibration and test curves aligned to `beta` | predictions of the models |
| Elastic PCR inside conformal prediction | yes | scores are not those of the fit | **unchanged, see "Not fixed"** |

New: `training_srsfs: Option<FdMatrix>` in `ElasticRegressionResult` and `ElasticLogisticResult` (serde default `None`).
A fit without it gives an error, NaN or no label.

## Decisions

- **Nearest training curve** (`elastic.prediction` of fdasrvf 2.6.0). It is the simplest tested rule that gives back the fitted values. Error
  for 200 new curves, 40 training curves, 24 samples, final fit (no alignment, nearest, 5 neighbours weighted by inverse
  distance): height responses with random phase 1.33, 1.02, 0.97; without phase 0.96, 0.41, 0.66; with an extra component 1.31, 1.36, 1.14;
  phase as response 0.28, 0.68, 0.66 (sd(y) 1.26, 0.81 for the last). Alignment to `beta`: 3.6 to 31.
  Wrong classes, logistic, 100 training curves (no alignment, nearest): 0.44, 0.19; 0.38, 0.05; 0.42, 0.33.
- **No alignment is better if the response is the phase itself**, and slightly better in the third case. The model removes phase, so it is the wrong model there.
- **The centring was an error of the fit.** RMSE on the training curves 0.4 to 0.7 with it, below 0.01 without, 0.06 to 0.30 for fdasrvf
  on the same data. The iteration never reached the tolerance with it. fdasrvf centres once, after the loop, and moves `beta` along; on 51 points that
  costs 0.2 to 0.4 of training RMSE here, so there is no centring now, as in #151.
- **The corrected fit is not always better for new curves** (nearest rule, before and after): 1.03, 1.02; 0.85, 0.41; 1.25, 1.36; 0.52, 0.68. It is a separate
  commit and can be dropped on its own.

## Evidence

- Failed on 8d787765: all 6 first tests in `tests/elastic_regression_prediction.rs` and `conformal_elastic_functions_use_the_predictions_of_the_model`.
  The tests for a fit without the new field cannot compile there. `final_warps_belong_to_the_final_beta` in its final form failed on aec3bafa.
- Bit comparison with 8d787765, 552 results on 4 data sets. After the first commit 480 are the same; the 72 others are the predictions and the
  two conformal functions. On the final code 404 are the same; the others are in addition the fits of `elastic_regression`.
  All logistic and multinomial fits, elastic PCR, its conformal intervals and attribution have the same bits.
- Coverage for a nominal 0.9 (80 repetitions, 19 calibration curves), before and after: regression 0.90 and 0.90, 0.91 and 0.90, mean width 12.8 and 3.7, 21.7 and
  1.6; logistic LAC 0.91 and 0.91, 0.90 and 0.89.
- Time for 100 new and 100 training curves on 101 points: 0.03 ms before, 0.4 to 0.5 ms now. The old conformal rule took about 5 to 9 ms per curve.
- Other callers: jackknife+ and CV+ take closures, so they change only if a closure predicts with these models. No cross-validation,
  explanation, SPM or attribution function uses these predictions.

## Not fixed

- **Elastic PCR in `conformal_elastic_pcr`** (measured; the task said "read only"). RMSE between fitted values and predictions for the same training curves, sd(y)
  1.5: vertical 0.04 to 0.29, horizontal 0.27 to 0.32, joint 0.55 to 0.71 with `lambda = 0`; 1.0 to 1.3 with `lambda = 1`, and above 1e15 for horizontal.
  Causes (read): the alignment ignores `lambda`; vertical scores use the Karcher mean instead of `mean_q` and drop the element
  for the starting value; horizontal scores use differences of psi instead of centred shooting vectors; joint scores have no phase part.

## Commits and gates

aec3bafa (predictions), d8c7808a (centring).

On the final code: fmt, clippy (all targets, `linalg,parallel`), doc tests (555 default, 556 `linalg`), rustdoc with `-D warnings`, `serde`
check and the new tests with `serde`, Rust 1.81 check, pmat (no finding in `fdars-core`; the 36 others are outside, as before).

**One existing test fails** in the full suites (`linalg`: 4717 passed, 1 failed; default: 4702 passed, 1 failed):
`uneven_grid_alignment::elastic_regression_and_pcr_agree_with_a_fine_even_grid`. It requires that the difference of the fitted
values to a fine grid halves from 31 to 121 points. After the centring fix it is 1.5e-4 and 1.4e-4 (limit for the first: 0.25), because the
fitted values are the responses on both grids. The test is not changed; the ratio has no meaning at this level.

**Resolved in review:** the centring fix stays. The test now compares `beta` with the fine grid (relative L2 error below 0.14 and halved
from 31 to 121 points; measured 0.03 to 0.12, and 0.13 to 0.23 on three grids if they are taken for even ones) and the fitted values within
1e-3. All 12 tests of the file pass with default features and `linalg`. Elastic PCR is tracked in #161.
