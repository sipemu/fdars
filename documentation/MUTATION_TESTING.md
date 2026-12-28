# Mutation Testing

Mutation testing changes the code on purpose, for example `<` to `<=` or `a - b` to `a + b`, and checks whether a test
fails. A change that no test notices is a gap in the tests, an error in the code, or a change without any effect.

This page has the results for `conformal`, `alignment` and the code behind the functional principal components (GH #134),
December 2026, version 0.51.0 and later.

## Scope

[cargo-mutants](https://mutants.rs) 27.1.0 lists 19807 changes ("mutants") for

| files in `fdars-core/src` | mutants |
|---|---|
| `conformal/` | 1283 |
| `linalg.rs`, `linalg/decomp.rs`, `regression.rs` | 852 |
| `alignment/` | 17672 |

All of them were tried except 12 in constant expressions and 2 in `Debug` output.

## Method

One mutant with cargo-mutants means building the crate and running its tests, one to several minutes. That is too much for
20000 mutants. So all mutants of its list were built together into one copy of the crate outside the repository, and an
environment variable chose the active one for each run. Each mutant then ran against the library and integration tests that
reach its place, with the feature `linalg`, the shortest tests first and until the first failure. No documentation examples.

- *caught*: a test fails or panics.
- *timeout*: a test takes much longer than usual, mostly an endless loop. Counts as noticed.
- *missed*: all tests that reach the place pass.
- *not reached*: no test runs the line.
- *open*: the faster tests that reach the place pass (at least 20 seconds of tests), and the slower ones were not run.
- *unviable*: the change does not compile.

As a check 33 mutants, 26 of them drawn at random, were repeated with cargo-mutants itself and the library tests of the
module (`conformal` 13, `alignment` 20). All had the same result: 22 caught, 8 missed, 3 unviable.

For a few files the normal way is enough:

```bash
cargo install cargo-mutants --version 27.1.0 --locked
# one file, only the tests of its module
cargo mutants --file 'fdars-core/src/conformal/cv.rs' --jobs 1 -- conformal
```

`.cargo/mutants.toml` sets the feature and leaves out the documentation examples and `Debug` output. The workflow
`mutation-testing.yml` does the same on GitHub. It only starts by hand (Actions, "Mutation testing", "Run workflow"), with a
file or pattern, optionally a part such as `0/8` and a filter for the tests, and stops after 5.5 hours. A mutant took 1 to 6 minutes on a
computer with 20 cores and takes longer on GitHub, so choose parts of not more than about 30 mutants.

## Results

Before the new tests (83.1 % of the viable mutants noticed):

| files | caught | timeout | missed | not reached | open | unviable |
|---|---|---|---|---|---|---|
| `conformal` | 1027 | 1 | 102 | 5 | 96 | 52 |
| `linalg.rs` | 274 | 0 | 8 | 0 | 8 | 5 |
| `linalg/decomp.rs` | 221 | 1 | 0 | 4 | 34 | 26 |
| `regression.rs` | 239 | 0 | 8 | 0 | 2 | 22 |
| `alignment`, files directly in it | 7219 | 57 | 1105 | 263 | 258 | 442 |
| `alignment/curve_shape` | 1969 | 14 | 169 | 8 | 180 | 164 |
| `alignment/expfam` | 1796 | 84 | 46 | 36 | 420 | 1869 |
| `alignment/sparse` | 1244 | 60 | 63 | 13 | 63 | 116 |
| **all** | 13989 | 217 | 1501 | 329 | 1061 | 2696 |

Afterwards (91.6 %; the corrections add 118 mutants and remove 58):

| files | caught | timeout | missed | not reached | open | unviable |
|---|---|---|---|---|---|---|
| `conformal` | 1191 | 1 | 22 | 3 | 18 | 52 |
| `linalg.rs` | 289 | 0 | 1 | 0 | 0 | 5 |
| `linalg/decomp.rs` | 229 | 1 | 8 | 4 | 18 | 26 |
| `regression.rs` | 244 | 0 | 3 | 0 | 2 | 22 |
| `alignment`, files directly in it | 8121 | 57 | 629 | 19 | 130 | 444 |
| `alignment/curve_shape` | 2130 | 14 | 78 | 8 | 110 | 164 |
| `alignment/expfam` | 2033 | 89 | 255 | 5 | 0 | 1869 |
| `alignment/sparse` | 1252 | 60 | 127 | 4 | 0 | 116 |
| **all** | 15489 | 222 | 1123 | 43 | 278 | 2698 |

Mutants that were caught before were not run again. The others and those of the changed lines ran with the new tests.

## Errors found

- The rank `ceil((1 - alpha) (n + 1))` of conformal methods was one too large for some levels because of rounding errors.
- `geodesic_distances` of `warp_statistics` had the distances from the identity instead of the mean warp.
- `amplitude_distance_at_warp_generic` used the mean step for the slopes on uneven points.

All three are fixed, see the changelog.

## Mutants without an effect

No input can tell these from the original, up to rounding errors:

| place | reason |
|---|---|
| `is_empty() \|\| is_empty()` to `&&` in the folds of `conformal/cv.rs`, `lambda_cv.rs` | folds and their complements always have curves |
| the test for an empty set in `aps_prediction_set` | the set has at least one class |
| `hi_k > n` to `==` in `jackknife_plus_regression` | the rank is at most n + 1 |
| `i + 1` to `i * 1` in pairwise distances (`conformal/partial.rs`) | adds the distance 0 of a curve to itself, which is overwritten or left out |
| `j + 1` to `j * 1` in both Cholesky functions | writes the diagonal element again with the same value |
| time and warps not scaled to [0, 1] in `phase_state`, `phase_set_contains` | only slopes are used, and they are scaled to length 1 afterwards |
| candidate points and padding in `affine_conformal_interval` | any point between two breakpoints, or outside of all, gives the same decision |
| centring of the response in `fdata_to_pls` | the centred curves are orthogonal to constants; only the limit for the rank uses it |
| `(a - m) * (a - m)` to `(a - m) * (a + m)` where `m` is the mean (`quality.rs`, `amp_phase_decomposition.rs`, `generative.rs`, `wfda.rs`) | both sums are `sum(a^2) - n m^2` |
| random draws with the other sign (`generative.rs`, `model_ci.rs`, `bayesian.rs`) | the same distribution |
| scaling to the domain in `elastic_phase_boxplot`, `bayesian_align_pair` | the warp has the ends 0 and 1, or its ends are set afterwards |
| `n == 0 \|\| m == 0` to `&&`, `while i < n && j < m` to `\|\|` with the same limits in the dynamic programme | the loop below does not run, or both limits are reached together |
| `big1 > 0 && big2 > 0` in `lambda_factor` | follows from `den > 0` |
| guards `lambda > 0` before a penalty with the weight `lambda` | the penalty is 0 anyway |
| the branch for a slope of the penalty of 1 in `rbfgs.rs` | multiplies by 1 |
| `p < 0.5` in `normal_quantile` of `warp_stats.rs` | called with at least 0.5 |
| fields set to their default in `ContinuousRegistrationConfig::r_defaults` | the default has the same values |
| constants in the REML, Poisson and UBRE criteria (`expfam/glmm.rs`, `expfam/mgcv.rs`) | the same minimum |
| the sign in `MStep::solve`, `p` to `1 - p` in `cov_hall` | it is 1 or -1; `p (1 - p)` is symmetric |
| `ld_random` of normal data, `ld_full` of other families, `sigma2` in `expfam/glmm.rs` | not read afterwards |
| most of `<` to `<=` and similar (339 of the missed ones) | differ only for exactly equal numbers, where both branches give the same or an equally good result |

Only the time or the number of steps changes:

| place | reason |
|---|---|
| `dp_linear_fast`, `coprime_nbhd`, `prune` in the dynamic programme | the fast and the plain form give the same bits |
| `iteration_limit` in `linalg/decomp.rs` | the iterations end long before |
| the shift in `ql_step` | the iterations converge with other shifts too |
| other probe vectors in `probes`, factors of the tolerances of the checks after it | the checks of a decomposition accept the same results |
| `clear_history`, `failed` and restarts in `rbfgs.rs` | another way to the same minimum |
| starting simplex, order of trials and stopping rules of the searches in `affine.rs`, `wfda.rs`, `closed_mean.rs`, damping in `continuous.rs`; the same and the Jacobian in `expfam/pl2.rs`, starting values and stopping rules in `expfam` | the same minimum within the tolerance of the search |

The second table is a judgement for the curves of the tests: a search that starts elsewhere can end in another local minimum
for other curves.

## Not covered

- The 278 open mutants: slower tests may notice them.
- The missed ones of `conformal`, `linalg` and `regression` were read one by one: all have no effect or change only the
  number of steps. Those of `alignment` were read in groups by place, and in `expfam` and `sparse` only in part. There some
  that matter may be left.
- Known gaps in `alignment`: exact limits of input checks, conditions that choose between two errors, the stopping rule of
  `elastic_dpmeans`, the choice of the persistent peaks in `peak_persistence`.
- Code that only exists without the feature `linalg`.
- Mutants of the other modules, and pairs of changes.
