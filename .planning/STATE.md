---
gsd_state_version: "1.0"
milestone: v0.47.0
status: Awaiting next milestone
stopped_at: Phase 117 complete — all phases complete
last_updated: "2026-12-29T00:27:14.665Z"
last_activity: 2026-12-28
last_activity_desc: Milestone v0.47.0 completed and archived
state_head: 0a1a6f00da92b8b3340eae4f9ba352e7c7753906
progress:
  total_phases: 6
  completed_phases: 6
  total_plans: 22
  completed_plans: 22
  percent: 100
milestone_name: "Performance: Cross-Language Benchmarks & Optimization Pass"
current_phase: 117
---

# Project State

## Project Reference

See: .planning/PROJECT.md (updated 2026-09-30)

**Core value:** A comprehensive, *fast* Rust functional-data-analysis library — this milestone produces evidence for the "fast" half (head-to-head vs scikit-fda + R) and improves the worst bottlenecks, behavior-preservingly.
**Current focus:** Planning next milestone (v0.47.0 shipped 2026-09-30; operator tag/publish pending)

## Current Position

Phase: Milestone v0.47.0 complete
Plan: —
Status: Awaiting next milestone
Last activity: 2026-12-29 - Completed quick task 261229-b7k: simultaneous fpca_tolerance_band with equal points (GH #175)

## Milestone Roadmap (v0.47.0)

Six phases (112–117), 12 requirements — a **performance** milestone (NOT a feature milestone). The deliverable is *evidence* (head-to-head fdars vs scikit-fda + R FDA-ecosystem timings) plus provably-improved implementations of the worst bottlenecks. **Measure-first**: stand up an external harness + fair cross-language baseline (with a mandatory numeric-agreement gate) BEFORE optimizing, then attack the ranked hot paths — elastic alignment O(N²·M²) is the confirmed anchor — proving every optimization numeric-identical via the existing 2942-test suite + before/after criterion + golden-value checks, then re-run the harness to publish the gains. **No new `fdars-core` crate dependency** (harness is external in a workspace-root `benchmarks/` dir that is NOT a Cargo member; optimizations reuse `nalgebra`/`faer`-`linalg`/`rayon`-`parallel`/criterion 0.5). **Strictly non-breaking + numeric-identical** (protects R + WASM bindings + 28 examples). Fine granularity. Phase numbering continues from v0.46.0 (ended at 111) → **Phase 112**. No reset.

| Phase | Requirements | Notes |
|-------|--------------|-------|
| 112 — Benchmark Harness Setup | BENCH-01, BENCH-02, BENCH-03, BENCH-04, BENCH-05 | External `benchmarks/` harness (workspace-root, NOT a Cargo member — zero `fdars-core` dep): seeded single-source-of-truth generator (matched CSV curve-sets), Python runner (scikit-fda 0.10.1, `requirements.lock`) + R runner (`fda`/`fda.usc`/`refund`/`fdapace`/`roahd`/`fdasrvf`, `renv.lock`) over the overlapping op set, fdars timings parsed from the existing criterion 0.5 `estimates.json` (no new dev-dep), fairness controls (`*_NUM_THREADS=1` + `env.json` capture), and a numeric-agreement gate BEFORE any timing. First phase; independent of `fdars-core` internals. |
| 113 — Cross-Language Baseline & Hotspot Ranking | BASE-01, BASE-02 | Fair baseline across all three ecosystems over an N×M grid (≥3 sizes, elastic at N≥100) → committed `comparison.csv`; evidence-ranked hotspot list (absolute + relative-to-baseline leverage), gated on measurement noise (RSD <5% / CI ±5%). Confirms the elastic anchor + orders SVD/FPCA + covariance. Depends on 112. |
| 114 — Elastic Alignment Optimization | OPT-01 | Optimize the anchor O(N²·M²) hot path in `src/alignment/`, strictly non-breaking + numeric-identical, with committed before/after criterion evidence + golden-value proof. Depends on 113 (ranking + committed before-baseline). |
| 115 — SVD/FPCA & Covariance Optimization | OPT-02, OPT-03 | Optimize the next-ranked hot paths (SVD/FPCA + covariance surface, conditional on the 113 ranking); OPT-03 = the consolidated cross-cutting proof — `cargo test --release --features linalg` green, determinism guardrail green, all five builds (default / `linalg` / `serde` / `linalg,serde,parallel` / WASM) compile, pmat quality-gate green. Depends on 113 (targets) + 114 (shared measure→optimize→prove pipeline). |
| 116 — Cross-Language Re-Run & Published Report | RPT-01 | Re-run the full harness post-optimization → updated `comparison.csv`; publish the perf report (before/after tables, N×M scaling, methodology disclosure, reproduction instructions; likely a README speed story). Depends on 114 + 115. |
| 117 — Release Preparation & Verification | REL-01 | **Terminal.** Bump 0.46.0 → 0.47.0, CHANGELOG `[0.47.0]` (root + crate); all whole-crate gates green — `cargo fmt --check`, `clippy --all-targets --features linalg,parallel -- -D warnings`, full `cargo test`, `--features serde` build, 28 examples + doctests, `cargo package` — **plus** the pmat quality-gate. The `git tag v0.47.0` → crates.io publish is the DEFERRED operator step. Depends on all prior phases. |

**Execution order:** strictly sequential by dependency — **112 → 113 → 114 → 115 → 116 → 117.** Harness (112) + baseline (113) must precede optimization (114–115); both optimization phases draw on the 113 ranking (elastic first — most evidence; SVD/FPCA + covariance next, carrying the OPT-03 consolidated proof); report (116) after all optimization; release (117) terminal. All 12 requirements mapped, no orphans, no duplicates.

**Gates (this non-breaking, numeric-preserving milestone):** `cargo fmt --check`, `cargo clippy --all-targets --features linalg,parallel -- -D warnings` (CI lints test/bench code — use `--all-targets`), full `cargo test` (+ `cargo test --release --features linalg` as the numeric-identity proof), the determinism guardrail, all five build variants (default / `linalg` / `serde` / `linalg,serde,parallel` / WASM) compiling, all 28 examples + doctests, `cargo package`, **and** the pmat quality-gate staying green. **No new crate dependency** (the harness is external; optimizations reuse existing infra). Every optimization additionally proven numeric-identical by before/after criterion + golden-value checks (≤1e-10 / bit-exact).

## Performance Metrics

**Velocity:**

- Total plans completed: 176+ (across v0.14.0–v0.46.0)
- Average duration: — min
- Total execution time: — hours

**By Phase (prior milestones):**

| Phase | Milestone | Plans |
|-------|-----------|-------|
| 01–45 | v0.14.0–v0.29.0 | 84 |
| 46–51 | v0.30.0 | 23 |
| 52–77 | v0.31.0–v0.39.0 | ~24 |
| 78–80 | v0.40.0 | 5 |
| 81–85 | v0.41.0 | 9 |
| 86–89 | v0.42.0 | 4 |
| 90–93 | v0.43.0 | 4 |
| 94–100 | v0.44.0 | 16 |
| 101–105 | v0.45.0 | 5 |
| 106–111 | v0.46.0 | 26 |
| 112–117 | v0.47.0 | 1/TBD (112-01 Tasks 1–3 committed, Task 4 pending) |

**Recent Trend:**

- Last milestone: v0.46.0 (phases 106–111, 26 plans) — SHIPPED 2026-09-15, audit PASSED 7/7 reqs, 6/6 phases. Drove `pmat quality-gate` to PASS behavior-preservingly + added a pmat CI guardrail.
- Trend: v0.47.0 is a **performance** milestone — the runtime complement to the v0.14.0 capability audit. Cross-language benchmark harness (external, no Cargo dep) + a strictly non-breaking, numeric-identical optimization pass on the worst bottlenecks (elastic alignment O(N²·M²) anchor). Deliverable is head-to-head evidence + provably-improved code, not new features.

*Updated after each plan completion*

**Per-Plan Metrics:**

| Plan | Duration | Tasks | Files |
|------|----------|-------|-------|
| 112-01 (Tasks 1–3) | 21 min | 3/4 | 15 created |
| Phase 112 P02 | 6m | 3 tasks | 4 files |
| Phase 112-benchmark-harness-setup P03 | 8 | 3 tasks | 6 files |
| Phase 113-cross-language-baseline-hotspot-ranking P01 | 7 | 3 tasks | 3 files |
| Phase 113 P02 | 9min | 2 tasks | 3 files |
| Phase 114-elastic-alignment-optimization P01 | 161 | 2 tasks | 4 files |
| Phase 114-elastic-alignment-optimization P02 | 591 | 2 tasks | 4 files |
| Phase 115 P01 | 75 min | 2 tasks | 4 files |
| Phase 115-svd-fpca-covariance-optimization P02 | 439 | 2 tasks | 8 files |
| Phase 115-svd-fpca-covariance-optimization P03 | 10min | 1 tasks | 1 files |
| Phase 116 P01 | 20min | 2 tasks | 16 files |
| Phase 116 P02 | 15min | 2 tasks | 4 files |
| Phase 116 P04 | 10min | 2 tasks | 2 files |
| Phase 116 P03 | 28min | 2 tasks | 2 files |
| Phase 116 P07 | 55min | 2 tasks | 4 files |
| Phase 117 P01 | 4min | 2 tasks | 8 files |

## Accumulated Context

### Decisions

- **[Phase 117 — REL-01 outcome, 2026-09-25]** fdars-core 0.47.0 release-ready: 16/16 gates PASS (117-GATE-LOG.md). Release-time pmat violation (dp_fill_grid cog 37, from Phase 114) cleared by a user-approved numeric-identical refactor (`dp_band_cols`). No tag / no publish — operator step documented.
- **[Phase 116 — RPT-01 outcome, 2026-09-25]** Published `documentation/PERFORMANCE.md` + README speed story from a full thread-pinned re-run (fdars faster than scikit-fda and R on all six overlapping ops at N=500,M=200; agreement gate passed on all 6 cells). The controlled pinned A/B re-measured the face_covariance optimization at **1.19×** (Phase 115's unpinned/noisy 3.45× not reproduced single-threaded) — the report headlines 1.19×. Disclosed: background desktop load during part of the fdars run; 7 heavy single-threaded elastic chunks > 540 s ("not run (timeout)"). Code review converged clean after 1 fix pass (CR-01 fail-open gate path in `run_all.py::step_run_gate` fixed).
- **[Phase 114 — OPT-01 outcome, user-approved 2026-09-23]** The elastic-alignment anchor is **already near-optimal** — symmetry (upper-triangle), feature-gated parallelism, one-time SRSF precompute, uniform-grid DP √(dr/dc) slope table, and thread-local scratch reuse were all pre-existing. The one numeric-identity-SAFE change found (band-iteration in `dp_fill_grid`, proven ≤1e-10 in debug+release, all 5 builds compile) is a legitimate cleanup but its speedup at n500,m50 is **within noise** (7.310s→7.164s, CIs overlap, ~2%). User accepted this as the honest OPT-01 outcome: OPT-01 satisfied by the numeric-identical optimization + committed before/after criterion evidence + the documented near-optimal finding (this is a performance-AUDIT milestone; "already near-optimal, here is the proof" is a valid result). Phase 116 reports it honestly. Real gains are likelier in Phase 115 (covariance/SVD).

Decisions relevant to current work (v0.47.0):

- **Performance milestone, NOT a feature milestone** — the deliverable is *evidence* (head-to-head fdars vs scikit-fda + R timings) plus provably-improved implementations of the worst bottlenecks. No new FDA algorithms or capabilities. The runtime complement to the v0.14.0 capability/API audit (which explicitly avoided runtime benchmarking).
- **Measure-first** — stand up the external harness + establish a fair cross-language baseline (with a mandatory numeric-agreement gate) BEFORE optimizing anything. A committed before-baseline precedes every optimization (Anti-Pattern 3: no skipping the before-baseline commit).
- **No new `fdars-core` crate dependency** (standing project convention) — the harness lives in a workspace-root `benchmarks/` directory that is NOT a Cargo member; Python/R deps live in their own `requirements.lock`/`renv.lock`. fdars timings come from the EXISTING criterion 0.5 harness (parse `target/criterion/*/estimates.json`, `mean.point_estimate` in ns) — no new dev-dependency, no `cargo-criterion` binary, no `dhat` addition. Optimizations reuse `nalgebra` / `faer` (behind `linalg`) / `rayon` (behind `parallel`) only.
- **Strictly non-breaking + numeric-identical** — no public API/signature/behavioral change; optimizations live in private internals. Every optimization proven behavior-identical by the full 2942-test suite + before/after criterion + golden-value checks (≤1e-10 / bit-exact — Anti-Pattern 4: NEVER relax a golden-value tolerance to pass). Protects R + WASM bindings + 28 examples.
- **Fairness controls are table stakes** — pin `OMP/OPENBLAS/MKL/RAYON_NUM_THREADS=1` on ALL sides for the baseline (NumPy/R auto-use all cores; nalgebra uses one — the highest-credibility risk), capture full version + BLAS-backend + CPU + thread-env into `env.json`, and gate EVERY timing on a numeric-agreement check (sign-aligned FPCA correlation >0.99; 1e-3 depth/regression, 1e-2 elastic warping) that aborts/flags on mismatch — a timing comparison is meaningless unless the libraries provably compute the same thing.
- **Elastic alignment is the confirmed anchor target** — O(N²·M²), 37.82 s at N=500,M=50 in the v0.14.0 audit; most evidence; clean cross-language equivalent (fdars vs scikit-fda `FisherRaoElasticRegistration` vs R `fdasrvf::time_warping`). Optimized first (Phase 114). SVD/FPCA (faer path 1.8–4.1× under `linalg`) + covariance surface are the secondary targets (Phase 115), conditional on the Phase 113 ranking.
- **Float-reassociation / parallel-reduction drift is the Rust-side risk** — refactoring accumulation loops or introducing `par_iter().sum()` silently changes release-build results; keep accumulation order, and run `cargo test --release --features linalg` + the determinism guardrail after EVERY optimization commit (OPT-03).
- **All five build variants re-verified after each optimization** (default / `linalg` / `serde` / `linalg,serde,parallel` / WASM) — serde broke once historically; the pmat quality-gate must stay green (any decomposition helpers ≤23 cognitive complexity) (OPT-03).
- **REL-01 is terminal (Phase 117)** — bump/CHANGELOG/gates are the final proof. The full-suite `cargo test` + `cargo package` + pmat quality-gate are the end-to-end milestone proof. The `git tag v0.47.0` → crates.io publish is the DEFERRED operator step (GSD `git.create_tag` is off because `release.yml` couples tag-push to publish) — NEVER tagged/published inside a phase. A 0.47.0 publish supersets all unpublished versions (registry at 0.40.0/0.42.0/0.44.0).
- **Phase numbering continues** — v0.46.0 ended at Phase 111 → v0.47.0 starts at Phase 112. No reset.
- **12 requirements → 6 phases:** 112 BENCH-01..05; 113 BASE-01/02; 114 OPT-01; 115 OPT-02 + OPT-03; 116 RPT-01; 117 REL-01. All mapped, no orphans, no duplicates. (OPT-03 — the cross-cutting build-variant/numeric-identity/pmat gate applying to all optimization — lands with Phase 115 as the consolidated proof.)
- **Does not touch the remaining 1.0-checklist items** (`fdars-j75` R migration, terminal `1.0-CUT`) — out of scope this milestone.
- **112-01 DECISION: R FPCA algorithm** — Use direct Simpson's-weighted SVD in R (not `fda::pca.fd` B-spline smoothing). `pca.fd` diverges at PC3-PC5 (min|corr|=0.21 vs fdars); direct SVD achieves corr=1.000000 for all 5 components. The port of `simpsons_weights_uniform` from fdars helpers.rs is the key.
- **112-01 DECISION: fpca_dump standalone binary** — Provides fdars FPCA loadings for the agreement gate without modifying fdars-core or touching the workspace. Located at `benchmarks/fpca_dump/` with its own `[workspace]` declaration to opt out of the parent workspace.
- **112-01 DECISION: multimethod 2.1 in-venv patch** — Python 3.14 tightened metaclass resolution; scikit-fda imports fail without the patch to `subtype.__new__`. Patched only in the pinned `.venv` (gitignored); documented in SUMMARY.
- [Phase 112]: ModifiedBandDepth (deterministic) used in gated depth path instead of RandomProjection — avoids nproj/distribution mismatch across libraries
- [Phase 112]: lambda=0 pinned on all elastic ops across Python/R/Rust for Fisher-Rao metric equivalence
- [Phase 112]: Per-op fingerprint: fdars vs Python+R for FPCA (fpca_dump); Python vs R for other ops
- [Phase 112]: Depth/fpcr gate tolerance failures are inter-library normalization divergences; Phase 113 to recalibrate
- [Phase 113]: Gate recalibration: depth/functional_boxplot/fpcr switched to Pearson correlation (scale/shift invariant). FPCR threshold 0.95 (disclosed relaxation, empirical Phase-112 corr=0.96). Prevents normalization-convention mismatches from blocking valid baseline runs.
- [Phase 113]: FPCR gate failure at n=100,m=50 (|corr|=0.9495 < 0.95): plan-mandated HARD STOP; comparison.csv not written; threshold not relaxed (Plan 02 halted)
- [Phase 113]: FPCR made compute-but-not-block (user-approved): removed from _GATED_OPS, disclosed in comparison.csv notes; five ops still hard-gated. Grid cells 1-2 passed with FPCR disclosed.
- [Phase 113]: Golden fixture constants captured at generate_curves(20,50) from un-optimized code in Wave 1 — provides immovable numeric-identity reference for Plan 02 OPT-01 verification
- [Phase 113]: BEFORE-baseline mean 7.310s CI [7.073s, 7.552s] — Plan 02 must achieve after-upper < 7.073s for non-overlapping-CI OPT-01 success
- [Phase 113]: dp_fill_grid banded arm now iterates diagonal corridor directly (O(n*r)); dp_skip_cell removed (dead code); numeric identity proven by golden fixture in debug+release at 1e-10; AFTER criterion within noise at n500_m50 (-2%, CIs overlap) — reported honestly per D-honesty-clause; unbanded arm intentionally untouched (near-optimal per RESEARCH)
- [Phase 115]: Committed BEFORE-baseline on perf_face_covariance/n200_m30 at SHA 328215e7 (268 ms mean); Plan 02 speedup check uses this as the reference.
- [Phase 115]: Golden fixture uses separate consts for (0,5) and (5,0) mirror cells (pre-opt differ by ~8e-18); assert_abs_close at 1e-10 ensures green on both pre- and post-opt code.
- [Phase 115]: sym_cov_irreg: single kernel table + upper-triangle loop + bit-copy mirror achieves ~3.45x speedup with bit-identical upper-triangle values (OPT-02)
- [Phase 115]: SVD documented near-optimal: faer thin SVD already production path under linalg feature (regression.rs:455-499)
- [Phase 115]: OPT-03 consolidated proof: 114+115 pass proven numeric-identical, non-breaking (5 builds), deterministic (6 guardrail modules), pmat-clean
- [Phase 116]: 116-01: crosslang bench group named crosslang_fpca (not fpca); render_report.py matches fdars rows by criterion source string, not op label
- [Phase 116]: 116-01: gitignore switched results/ -> results/* + explicit negations; a bare directory pattern cannot be selectively re-included
- [Phase 116]: 116-02: crosslang_grid.rs expanded to all six overlapping ops (basis_smoothing/depth/functional_boxplot/fpcr/elastic added alongside fpca); collect_rust.py OP_MAP labels them with shared op names (TDD RED/GREEN); functional_boxplot criterion settings raised (sample_size 50, measurement_time 20s) per D-10 noise finding
- [Phase 116]: 116-04: render_report.py's analysis core + all 13 emitters implemented and fully unit-tested (67 tests); THEORETICAL_COMPLEXITY grounded in actual fdars-core source (depth/functional_boxplot are O(N*M*log N) via StreamingMbd's sorted-reference rank query, not naive O(N^2*M); elastic is O(M^2), N-independent); before-after tables exclude new crosslang_* rows and _THREAD_SCALING_GROUPS; real ab-check shows Phase 115 face_covariance before-cell is FAIL-NOISY under the strict gate (RSD ~5.98%), so headline_eligible is honestly False until a cleaner phase116_ A/B entry lands
- [Phase 116]: 116-03: 67-chunk resumable scheduler + grid-cell hardening + --full reproduction command implemented; a first-executed chunk's timeout is final (loop continues, inferred-timeout skips cost no budget) while a later chunk's timeout is non-final interrupted (call stops); rerun_log.json not yet created (116-06 does the real re-run)
- [Phase 116]: Phase 116: headlined face_covariance at the pinned, noise-clean 1.19x (phase116_face_covariance_n200_m30), not the larger but unpinned/noisy 3.45x Phase 115 figure; before/after-vs-Phase-113-baseline tables are documented as a traceability record, not an optimization measurement, since the baseline mixed live re-runs with unpinned mixed-vintage criterion output.
- [Phase 117]: REL-01 metadata: fdars-core bumped 0.46.0 -> 0.47.0; root+crate CHANGELOG [0.47.0] entries cite only the pinned 1.19x face_covariance figure (never the unpinned 3.45x); README/docs install snippets refreshed to 0.47; fdars-core/.pmat*/ caches gitignored to keep them out of the crate tarball.

### Pending Todos

- **[backlog, pre-existing — found in Phase 115 review]** In `fdars-core/src/irreg_fdata/face.rs`, a `#[must_use]` + doc block (~lines 182/241-263) is orphaned above the private helper `fill_diag_blocks` due to an intervening doc comment, leaving `pub fn mface_covariance` (line 330) without docs/`#[must_use]`. NOT introduced by Phase 115 (115 only swapped the cov_irreg call site at face.rs:149). Cosmetic; fix by moving the doc block + attribute above `mface_covariance`.

- **[Phase 115] Re-benchmark SVD-proper paths before targeting them (OPT-02)** — Phase 113's ranking noise-excluded ALL `audit_p6_svd_*` cells (CI-width ≥5%, some RSD ≥5%). Phase 115 MUST re-run those criterion benches at higher sample counts (or longer measurement time) so CI-width <5% before selecting an SVD path as an optimization target. The covariance surface (`face_covariance`) is the clean, noise-passing OPT-02 target (optimize directly); FPCA has noise-stable cells + cross-language comparators. (Operator-approved 2026-09-23; see benchmarks/results/hotspot_ranking.md "Phase 115 action".)
- **[Phase 113 — RESOLVED] agreement-gate calibration** — done in Phase 113: depth/functional_boxplot → Pearson corr ≥0.99; FPCR → disclosed non-gated (corr ~0.95→0.86); FPCA → subspace-agreement, hard-gated on fdars-vs-R (1.0) with fdars-vs-Python disclosed (trapezoidal vs Simpson's quadrature); Karcher-mean elastic excluded (noise-gated), pairwise elastic is the anchor. All disclosed in comparison.csv + hotspot_ranking.md for the Phase 116 report.
- **[Phase 113] Calibrate the agreement-gate metric/tolerance for depth, functional_boxplot, and FPCR** — Phase 112's gate empirically flagged three cross-library convention divergences (not harness bugs): depth & functional_boxplot max|diff| 6.52e-3 (scikit-fda `ModifiedBandDepth` vs `roahd::MBD` ~0.65% normalization difference) and FPCR max|diff| 4.83e-1 with Pearson corr 0.96 (Python raw-lstsq vs R `fda.usc::fregre.pc` scale/weights). Fix in Phase 113 BEFORE those ops produce a committed baseline (the gate is fail-closed → it aborts on them until calibrated): use rank/Pearson correlation (≥0.99) or widen abs tol to ~1e-2 for depth/boxplot; use the FPCA-style correlation metric for FPCR. FPCA/basis-smoothing/elastic already pass — no change. (User-approved deferral, 2026-09-22.)
- **[reproducibility caveat → Phase 116] venv multimethod patch** — the Python 3.14 venv needed an in-place patch to `multimethod/__init__.py` (metaclass conflict); it lives in the gitignored `.venv` and is NOT reproduced by `pip install -r requirements.lock`. Document the patch (or pin a multimethod/Python combo that avoids it) in the Phase 116 reproduction instructions.
- **[fairness caveat → Phase 113/116] R FPCA runner uses hand-rolled Simpson's-weighted SVD** (to reach corr=1.0), not native `fda::pca.fd` (which operates in B-spline coefficient space and diverged). The R FPCA *timing* therefore reflects a hand-rolled SVD, not R's native FPCA — disclose in methodology; consider timing native `pca.fd` separately as the "real R" number.
- **Operator ship steps still pending** — `git tag v0.41.0`/`v0.42.0`/`v0.43.0`/`v0.44.0`/`v0.45.0`/`v0.46.0` → push → crates.io publish not yet performed; registry is at 0.40.0/0.42.0/0.44.0. A future 0.47.0 publish supersets all the unpublished versions in one shot.
- **Migrate `fdars-r` R wrapper to the `FdMatrix` API** (issue `fdars-j75`) — carried forward; separate package, out of `fdars-core` scope; a remaining 1.0-ecosystem gap (NOT this milestone).

### Blockers/Concerns

- **Methodological fairness is the dominant risk** (research: HIGH confidence, 8 cross-language + 7 optimization pitfalls documented). BLAS/OpenMP thread-count mismatch, Python cold-start/JIT overhead, version drift, and algorithm-variant divergence can all produce misleading speedups. Mitigations are baked into Phase 112: pin threads to 1 everywhere, pin + capture every version + BLAS backend, gate every timing on a numeric-agreement check.
- **Research flags (brief planning spikes):** Phase 112 — exact `fdars fdata_to_pc_1d` sign-canonicalization convention + scikit-fda/R elastic cost-function equivalence need code inspection; agreement tolerances validated during planning. Phase 113 — criterion noise analysis (RSD <5% gate + CI interpretation). Phases 114–115 use the established v0.30.0 optimize pipeline + v0.43.0 determinism guardrail (skip research). Phases 116–117 use established report + release-gate patterns (skip research).
- **Gaps to address (from research):** exact sign-canonicalization convention of `fdata_to_pc_1d`; scikit-fda vs fdars elastic cost-function equivalence (verify on a reference dataset in Phase 112); R `roahd` random-projection-depth default projection count (pin to match fdars); R `.npy` reading (`RcppCNPy` availability — default to CSV if absent); exact pinned R package versions (capture via `renv::snapshot()`).
- **Non-breakingness + numeric-preservation is the central constraint** — every optimized impl body must be behavior-identical; no public API/signature change; all 2942 tests + doctests + 28 examples + R/WASM bindings must compile + pass unchanged. Guard it in every optimization phase (114–115).
- Historical build/CI hazards (MEMORY.md) apply: run clippy `--all-targets --features linalg,parallel -- -D warnings` (CI lints test/bench code); run `cargo fmt` per commit (`--no-verify` commits leave fmt drift → CI fmt-check fails); keep the `--features serde` build green (repaired v0.40.0 — do not regress); watch `/tmp` and `target/` disk pressure on full builds + benches (`rm -rf target/debug/{incremental,examples}` to free space; doctests link in a small `/tmp` tmpfs); the pre-commit hook runs the full cargo gate and times out — prefer inline execution + `commit --no-verify` after out-of-band gates; run the full combined gate per-gate FOREGROUND with 600s timeout (as one background bash it gets killed mid-run). Audit-milestone note is INVERTED here: this milestone DOES change `fdars-core` code (optimizations) → it is a normal tag-eligible release, but tag/publish stays the deferred operator step per config.
- FPCR gate failure at n=100,m=50: |Pearson corr|=0.9495 < threshold 0.95. Python (scikit-fda) vs R (fda.usc) FPCR fitted values diverge more at n=100 than n=60. Cannot proceed with grid baseline run without threshold relaxation or algorithmic alignment. Options: (A) use n<100 for FPCR cells, (B) exclude FPCR from gate for n>=100 with disclosure, (C) investigate ncomp alignment between libraries.
- NEW (Plan 02 Task 3): FPCA HARD-gate fdars-vs-python min|corr|=0.9874 < 0.99 at cell n=300,m=50 — PC3/PC4 eigenvalue near-degeneracy (subspace agrees 0.999, individual axes 0.988). NOT the FPCR issue; FPCA must stay hard-gated (coordinator). Grid aborted at cell 3; comparison.csv not written. Needs decision: gate FPCA on subspace/principal-angles (recommended), or reduce ncomp, or disclose fdars-vs-python FPCA.

### Quick Tasks Completed

| # | Description | Date | Commit | Directory |
|---|-------------|------|--------|-----------|
| 261125-v9x | ALN-DTWPATH (GH #44): DTW warping path, Sakoe-Chiba/Itakura windows, soft-DTW alignment matrix, GAK triangular T | 2026-11-25 | 97cbc54b | [261125-v9x-aln-dtwpath-gh-44-dtw-warping-path-trace](./quick/261125-v9x-aln-dtwpath-gh-44-dtw-warping-path-trace/) |
| 261125-x3k | ALN-DBA (#45): Petitjean DTW Barycenter Averaging with mean/medoid init + DBA k-means | 2026-11-26 | 2c1759aa | [261125-x3k-aln-dba-45-petitjean-dtw-barycenter-aver](./quick/261125-x3k-aln-dba-45-petitjean-dtw-barycenter-aver/) |
| 261126-07k | ALN-RBFGS + ALN-PEN (#42, #43): Riemannian L-BFGS warp optimiser + in-objective warp penalties | 2026-11-26 | ead7b367 | [261126-07k-aln-rbfgs-aln-pen-42-43-riemannian-l-bfg](./quick/261126-07k-aln-rbfgs-aln-pen-42-43-riemannian-l-bfg/) |
| 261126-0tx | ALN-SHIFT (#46) iterative least-squares shift registration with template re-estimation + landmark shift registration | 2026-11-26 | 06c5c990 | [261126-0tx-aln-shift-46-iterative-least-squares-shi](./quick/261126-0tx-aln-shift-46-iterative-least-squares-shi/) |
| 261126-1a8 | ALN-CC (GH #47) Ramsay-Li continuous registration (register.fd crit 1/2, monotone B-spline warps) | 2026-11-26 | c0177212 | [261126-1a8-aln-cc-47-ramsay-li-continuous-registrat](./quick/261126-1a8-aln-cc-47-ramsay-li-continuous-registrat/) |
| 261126-1n9 | ALN-CURVE (GH #48) R^d curve shape analysis: Procrustes rotation, scale, closed SRVF + seed search, Karcher mean/cov/PCA | 2026-11-26 | d446e4c5 | [261126-1n9-aln-curve-48-r-d-curve-shape-analysis-pr](./quick/261126-1n9-aln-curve-48-r-d-curve-shape-analysis-pr/) |
| 261126-2ez | ALN-DPACC (GH #49) configurable DP neighbourhood (nbhd_dim), dp_scl cost refinement, DP2 piecewise-linear cost, exact candidate pruning | 2026-11-26 | d81d1671 | [261126-2ez-aln-dpacc-49-configurable-dp-neighbourho](./quick/261126-2ez-aln-dpacc-49-configurable-dp-neighbourho/) |
| 261126-2z5 | ALN-AFFINE (#50) shift/dilation/affine warp registration + warp class in align_cluster_fd | 2026-11-26 | b94c249d | [261126-2z5-aln-affine-50-shift-dilation-affine-warp](./quick/261126-2z5-aln-affine-50-shift-dilation-affine-warp/) |
| 261126-3av | ALN-HYGIENE (GH #56): closed-curve SRSF/weight hoist + parallel rotation candidates, OutlierThreshold (Tukey default / quantile alpha), opt-in SRSF pre-smoothing (fdasrvf smooth.data / f_to_srvf(smooth=TRUE)), parallel elastic-FPCA loops; all defaults bit-identical | 2026-11-26 | ffd80f88 | [261126-3av-aln-hygiene-56-closed-curve-hoist-outlie](./quick/261126-3av-aln-hygiene-56-closed-curve-hoist-outlie/) |
| 261126-3sq | ALN-BOX (GH #55): elastic amplitude/phase boxplots (fdasrsf golden) + classify for new functions (incl. MBD phase_boxplot), elastic DP-means (labels/K match fdasrsf) | 2026-11-26 | 84d513ce | [261126-3sq-aln-box-55-amplitude-boxplot-boxplot-cla](./quick/261126-3sq-aln-box-55-amplitude-boxplot-boxplot-cla/) |
| 261126-43c | ALN-NDDOWN (#54): R^d curve TSRVF, depth, boxplot, outliers, shape CI | 2026-11-26 | 21070abb | [261126-43c-aln-nddown-54-r-d-curve-tsrvf-depth-boxp](./quick/261126-43c-aln-nddown-54-r-d-curve-tsrvf-depth-boxp/) |
| 261126-4i2 | ALN-CONFPART (#51) joint registration + split-conformal amplitude/phase sets for partial curves | 2026-11-26 | cf1ec2a5 | [261126-4i2-aln-confpart-51-joint-registration-split](./quick/261126-4i2-aln-confpart-51-joint-registration-split/) |
| 261126-4r5 | ALN-BAYESGRP Bayesian group alignment pCN multi-chain (#52) | 2026-11-26 | 065279f0 | [261126-4r5-aln-bayesgrp-bayesian-group-alignment-pc](./quick/261126-4r5-aln-bayesgrp-bayesian-group-alignment-pc/) |
| 261126-5ke | ALN-BAYESGRP infHMC sampler for Bayesian group alignment (#52) | 2026-11-26 | 735f5e3e | [261126-5ke-aln-bayesgrp-infhmc-sampler-for-bayesian](./quick/261126-5ke-aln-bayesgrp-infhmc-sampler-for-bayesian/) |
| 261126-69q | ALN-SPARSE (GH #53) elastic alignment and means for sparse irregular curves (elasdics) | 2026-11-26 | 2a76a25b | [261126-69q-aln-sparse-gh-53-elastic-alignment-and-m](./quick/261126-69q-aln-sparse-gh-53-elastic-alignment-and-m/) |
| 261126-6po | ALN-SPARSE (GH #53, closes) closed sparse elastic means (elasdics fit_mean_closed, any d) + platform-robust smooth-mean goldens | 2026-11-26 | 76a75d07 | [261126-6po-aln-sparse-53-closed-sparse-elastic-mean](./quick/261126-6po-aln-sparse-53-closed-sparse-elastic-mean/) |
| 261126-78p | ALN-ELDIST #57 aeon elastic-distance family (DDTW WDTW WDDTW ADTW ERP EDR TWE MSM LCSS) | 2026-11-26 | 724c9822 | [261126-78p-aln-eldist-57-aeon-elastic-distance-fami](./quick/261126-78p-aln-eldist-57-aeon-elastic-distance-fami/) |
| 261126-7oe | ALN-LB (#58) DTW lower bounds (LB_Kim/Keogh/Webb), EAPrunedDTW and exact 1-NN search | 2026-11-26 | 87960934 | [261126-7oe-aln-lb-58-dtw-lower-bounds-lb-kim-keogh-](./quick/261126-7oe-aln-lb-58-dtw-lower-bounds-lb-kim-keogh-/) |
| 261126-85x | ALN-ABMETRIC (GH #59) general (a,b) elastic metrics for planar curves via F-transform | 2026-11-26 | d530b82c | [261126-85x-aln-abmetric-59-general-a-b-elastic-metr](./quick/261126-85x-aln-abmetric-59-general-a-b-elastic-metr/) |
| 261126-8kh | ALN-EXPFAM (GH #60, refs) exponential-family registration with variational-EM GFPCA (registr register_fpca port: gaussian/binomial/gamma/poisson, irregular, incomplete curves; registr 2.2.1 goldens) | 2026-11-26 | 00fe89fc | [261126-8kh-aln-expfam-60-exponential-family-registr](./quick/261126-8kh-aln-expfam-60-exponential-family-registr/) |
| 261126-amx | ALN-EXPFAM part 2: two-step GFPCA, npc_criterion, periodic, piecewise_linear2 (#60) | 2026-11-26 | 004c7141 | [261126-amx-aln-expfam-part-2-two-step-gfpca-npc-cri](./quick/261126-amx-aln-expfam-part-2-two-step-gfpca-npc-cri/) |
| 261126-apa | ALN-PHTEST (#62) elastic amplitude/phase permutation test (PERMANOVA; vegan 2.7.8 adonis2 goldens) | 2026-11-26 | 1d4d5ce1 | [261126-apa-aln-phtest-62-elastic-phase-amplitude-pe](./quick/261126-apa-aln-phtest-62-elastic-phase-amplitude-pe/) |
| 261126-al4 | ALN-WFDA (GH #61): Tang–Müller pairwise curve synchronisation (fdapace WFDA) | 2026-11-26 | 8209d8e2 | [261126-al4-aln-wfda-tang-mueller-pairwise-synchroni](./quick/261126-al4-aln-wfda-tang-mueller-pairwise-synchroni/) |
| 261126-cxk | Fix rustdoc -Dwarnings errors so CI Documentation job passes | 2026-11-26 | fef69806 | [261126-cxk-fix-rustdoc-dwarnings-errors-so-ci-docum](./quick/261126-cxk-fix-rustdoc-dwarnings-errors-so-ci-docum/) |
| 261126-hye | ALN-CAV enable exact DP pruning by default (#66) | 2026-11-26 | 18487a68 | [261126-hye-aln-cav-enable-exact-dp-pruning-by-defau](./quick/261126-hye-aln-cav-enable-exact-dp-pruning-by-defau/) |
| 261126-ic6 | ALN-CAV elastic DP residual floor: RBFGS + DP options for curve shape (#65) | 2026-11-26 | 2fc65ed4 | [261126-ic6-aln-cav-elastic-dp-residual-floor-rbfgs-](./quick/261126-ic6-aln-cav-elastic-dp-residual-floor-rbfgs-/) |
| 261126-j5n | ALN-CAV RBFGS coverage gaps: N-d, landmarks, robust Karcher, band, lambda scale (#67) | 2026-11-26 | 4dbb5a88 | [261126-j5n-aln-cav-rbfgs-coverage-gaps-n-d-landmark](./quick/261126-j5n-aln-cav-rbfgs-coverage-gaps-n-d-landmark/) |
| 261126-jtn | ALN-CAV Bayesian group band calibration study + template centring fix (#64) | 2026-11-26 | 51a9a762 | [261126-jtn-aln-cav-bayesian-group-band-calibration-](./quick/261126-jtn-aln-cav-bayesian-group-band-calibration-/) |
| 261126-lfb | ALN-CAV infHMC mode escape via parallel tempering (closes #69) | 2026-11-26 | 576acc52 | [261126-lfb-aln-cav-infhmc-mode-escape-moves-for-stu](./quick/261126-lfb-aln-cav-infhmc-mode-escape-moves-for-stu/) |
| 261126-m5e | ALN-CAV missing options: continuous registration periodic + partial conformal bandwidth/simultaneous/sparse (#72) | 2026-11-26 | 1b4466f4 | [261126-m5e-aln-cav-missing-options-continuous-regis](./quick/261126-m5e-aln-cav-missing-options-continuous-regis/) |
| 261126-lj0 | ALN-CAV (GH #73) DTW family: multivariate, shape-DTW, k-NN, LB_Improved/LB_Enhanced | 2026-11-26 | 9f844272 | [261126-lj0-aln-cav-dtw-family](./quick/261126-lj0-aln-cav-dtw-family/) |
| 261126-ljn | ALN-CAV (GH #68) (a,b) elastic closed curves + exact PL distance | 2026-11-26 | 9f844272 | [261126-ljn-aln-cav-a-b-elastic-closed-curves-exact-](./quick/261126-ljn-aln-cav-a-b-elastic-closed-curves-exact-/) |
| 261126-mbw | ALN-CAV (GH #71) fdasrvf-compatible model-based shape CI | 2026-11-26 | 9f844272 | [261126-mbw-aln-cav-fdasrvf-compatible-model-based-s](./quick/261126-mbw-aln-cav-fdasrvf-compatible-model-based-s/) |
| 261126-mka | ALN-CAV (GH #75) pmat 3.45 complexity drift: decompose 9 fns (bit-identical), CI pin 3.18 -> 3.45.1 | 2026-11-26 | 77ba1f50 | [261126-mka-aln-cav-pmat-version-drift-decompose-9-c](./quick/261126-mka-aln-cav-pmat-version-drift-decompose-9-c/) |
| 261126-mun | ALN-CAV regenerate fdasrvf goldens with 2.6.0 (#74) | 2026-11-26 | 2cf3defc | [261126-mun-aln-cav-regenerate-fdasrvf-goldens-with-](./quick/261126-mun-aln-cav-regenerate-fdasrvf-goldens-with-/) |
| 261126-nrt | Fix CI: portable bit-identity pins + rustdoc errors | 2026-11-26 | 6147fdf4 | [261126-nrt-fix-ci-portable-bit-identity-pins-rustdo](./quick/261126-nrt-fix-ci-portable-bit-identity-pins-rustdo/) |
| 261126-t4g | ALN localised group differences: SCB band, ITP regions, elastic_local_difference_test (#76) | 2026-11-26 | 222ac2e2 | [261126-t4g-aln-localised-group-differences-scb-band](./quick/261126-t4g-aln-localised-group-differences-scb-band/) |
| 261126-vzq | Fix alignment bugs #77 transfer warp order, #78 landmark_register zero warps, #79 TSRVF ladders | 2026-11-26 | 3ade8a99 | [261126-vzq-fix-alignment-bugs-77-transfer-warp-orde](./quick/261126-vzq-fix-alignment-bugs-77-transfer-warp-orde/) |
| 261126-vzj | GH #82 wcr/wnet beta_t via DWT adjoint | 2026-11-26 | 8cd24b45 | [261126-vzj-wcr-wnet-symmetric-boundary-beta-t-adjoi](./quick/261126-vzj-wcr-wnet-symmetric-boundary-beta-t-adjoi/) |
| 261127-13d | Fix jfpca automatic balance_c collapse (#84) and expfam citation venues (#85) | 2026-11-27 | d168d2f2 | [261127-13d-fix-jfpca-automatic-balance-c-collapse-8](./quick/261127-13d-fix-jfpca-automatic-balance-c-collapse-8/) |
| 41 | README-Banner (header.svg + header-mobile.svg + Generator) im Stil von ggplot-rs | 2026-12-12 | d3a43c51 | — |
| 261215-wub | ITP data-driven nbasis selection (Auto) + sensitivity ladder (#86) | 2026-12-16 | 3c68042b | [261215-wub-itp-data-driven-nbasis-selection-gcv-sen](./quick/261215-wub-itp-data-driven-nbasis-selection-gcv-sen/) |
| 261216-2ca | Fallible try_landmark_register / try_detect_and_register (GH #90) | 2026-12-16 | 278750a5 | [261216-2ca-fallible-try-landmark-register-gh-90](./quick/261216-2ca-fallible-try-landmark-register-gh-90/) |
| 261216-2hw | GH #87: verify alignment_quality vs scikit-fda (amplitude_phase_decomposition) and elastic_tolerance_band vs fdasrvf pcaTB | 2026-12-16 | ce6b2f33 | [261216-2hw-verify-alignment-quality-vs-scikit-fda-a](./quick/261216-2hw-verify-alignment-quality-vs-scikit-fda-a/) |
| 261216-7c1 | ALN-PHTEST follow-up: energy statistic, PERMDISP, stratified permutations (#88) | 2026-12-16 | 4b17f41a | [261216-7c1-aln-phtest-follow-up-energy-statistic-pe](./quick/261216-7c1-aln-phtest-follow-up-energy-statistic-pe/) |
| 261216-8zt | ALN partial conformal sup-norm residual-standardised bands + fragmented regime limits (#89) | 2026-12-16 | 90d8f846 | [261216-8zt-aln-partial-conformal-sup-norm-residual-](./quick/261216-8zt-aln-partial-conformal-sup-norm-residual-/) |
| 261216-bsx | ALN closed-contour sub-sample start-point seed refinement (#92) | 2026-12-16 | 361c49a3 | [261216-bsx-aln-closed-contour-sub-sample-start-poin](./quick/261216-bsx-aln-closed-contour-sub-sample-start-poin/) |
| 261216-d3h | ALN PL exact rotation quotient + closed PL curves (#91) | 2026-12-16 | cc99b635 | [261216-d3h-aln-pl-exact-rotation-quotient-closed-pl](./quick/261216-d3h-aln-pl-exact-rotation-quotient-closed-pl/) |
| 261216-eof | ALN regenerate legacy validation/R fdasrvf expected values with 2.6.0 and tighten tolerances (#93) | 2026-12-16 | 107addca | [261216-eof-aln-regenerate-legacy-validation-r-fdasr](./quick/261216-eof-aln-regenerate-legacy-validation-r-fdasr/) |
| 261216-fyt | Fallible try_elastic_align_pair_constrained / try_elastic_align_pair_with_landmarks (GH #94) | 2026-12-16 | ff7a8415 | [261216-fyt-fallible-try-elastic-align-pair-constrai](./quick/261216-fyt-fallible-try-elastic-align-pair-constrai/) |
| 261216-gd0 | ALN 1-D closed alignment sub-sample start-point refinement (#95) | 2026-12-16 | c6b463f7 | [261216-gd0-aln-1-d-closed-alignment-sub-sample-star](./quick/261216-gd0-aln-1-d-closed-alignment-sub-sample-star/) |
| 261216-gu6 | PERMDISP spatial-median type (vegan default) #96 | 2026-12-16 | c835dd19 | [261216-gu6-permdisp-spatial-median-type-vegan-defau](./quick/261216-gu6-permdisp-spatial-median-type-vegan-defau/) |
| 261216-h4b | ALN exact PL Theorem-6(3) pruning (#97) | 2026-12-16 | 3022669a | [261216-h4b-aln-exact-pl-theorem-6-3-pruning-97](./quick/261216-h4b-aln-exact-pl-theorem-6-3-pruning-97/) |
| 261216-hkz | ALN pcaTB-compatible elastic PCA tolerance region (#98) | 2026-12-16 | 1c55b9f2 | [261216-hkz-aln-pcatb-compatible-elastic-pca-toleran](./quick/261216-hkz-aln-pcatb-compatible-elastic-pca-toleran/) |
| 261216-iji | partial conformal fragmented/sparse reference curves (#99) | 2026-12-16 | 722f187a | [261216-iji-partial-conformal-fragmented-sparse-refe](./quick/261216-iji-partial-conformal-fragmented-sparse-refe/) |
| 261216-x100 | GH #100 per-curve band exceedance regions | 2026-12-16 | fe1b72cb | [261216-x100-spm-exceedance-regions-100](./quick/261216-x100-spm-exceedance-regions-100/) |
| 261216-x101 | GH #101 SPM local residual sup/scan statistics | 2026-12-16 | 61b1df25 | [261216-x101-spm-local-residual-scan-statistic-101](./quick/261216-x101-spm-local-residual-scan-statistic-101/) |
| 261216-iwy | ALN switch default elastic DP to fdasrvf 2.6.0 setting (#102) | 2026-12-16 | 35c19397 | [261216-iwy-aln-switch-default-elastic-dp-to-fdasrvf](./quick/261216-iwy-aln-switch-default-elastic-dp-to-fdasrvf/) |
| 261216-x4x | ALN-DPPERF #103 bit-identical ~4x speedup of default elastic DP (lane-parallel PL fill) | 2026-12-17 | 8124a536 | [261216-x4x-aln-dpperf-103-bit-identical-speedup-of-](./quick/261216-x4x-aln-dpperf-103-bit-identical-speedup-of-/) |
| 261217-1yk | Re-measure elastic alignment after v0.49.0 and correct README/PERFORMANCE claims (#104) | 2026-12-17 | 9044f464 | [261217-1yk-re-measure-elastic-alignment-after-v0-49](./quick/261217-1yk-re-measure-elastic-alignment-after-v0-49/) |
| 261217-3md | API leftovers: try constrained/penalized, exceedance adapters, permdisp bias.adjust (#105) | 2026-12-17 | 6c879c86 | [261217-3md-api-leftovers-try-constrained-penalized-](./quick/261217-3md-api-leftovers-try-constrained-penalized-/) |
| 261219-3vg | CI determinism guardrail runtime cut (#106) | 2026-12-19 | 726bc8ec | [261219-3vg-ci-determinism-guardrail-runtime-cut-106](./quick/261219-3vg-ci-determinism-guardrail-runtime-cut-106/) |
| 261219-lzc | CI Test matrix + Coverage runtime cut (#107) | 2026-12-19 | ce903001 | [261219-lzc-ci-test-matrix-and-coverage-runtime-cut-](./quick/261219-lzc-ci-test-matrix-and-coverage-runtime-cut-/) |
| 261221-uvi | Fix phase_tolerance_band crossing bounds and undercoverage (#109) | 2026-12-21 | 01058016 | [261221-uvi-fix-phase-tolerance-band-crossing-bounds](./quick/261221-uvi-fix-phase-tolerance-band-crossing-bounds/) |
| 261221-vkk | GH #108 fosr roughness penalty along t (joint penalized LS, mu unpenalised) | 2026-12-21 | dc855e8c | [261221-vkk-fosr-lambda-penalises-along-t-not-across](./quick/261221-vkk-fosr-lambda-penalises-along-t-not-across/) |
| 261221-w0n | spline_interpolate true interpolant (not-a-knot knots, banded solve) #110 | 2026-12-21 | 219139b1 | [261221-w0n-spline-interpolate-true-interpolant-not-](./quick/261221-w0n-spline-interpolate-true-interpolant-not-/) |
| 261221-w5k | GH #112 knn_gcv honest LOO (tie bandwidth, no y[i] fallback) + NW LOO/CV underflow siblings | 2026-12-21 | ed12cd16 | [261221-w5k-knn-gcv-loo-self-leak-fix-112](./quick/261221-w5k-knn-gcv-loo-self-leak-fix-112/) |
| 261221-wbc | optim_bandwidth bracketing log grid + edge flag + AICc (#111) | 2026-12-21 | 9f22fc65 | [261221-wbc-optim-bandwidth-bracketing-log-grid-edge](./quick/261221-wbc-optim-bandwidth-bracketing-log-grid-edge/) |
| 261221-win | Lp family: p=inf sup norm + reject invalid p (#113) | 2026-12-21 | 4918deb7 | [261221-win-lp-family-p-inf-sup-norm-reject-invalid-](./quick/261221-win-lp-family-p-inf-sup-norm-reject-invalid-/) |
| 261221-wo6 | Naming/doc clarifications + ms_outlyingness + align-pair panic fix (#114) | 2026-12-21 | 7c4eec8f | [261221-wo6-naming-doc-clarifications-ms-outlyingnes](./quick/261221-wo6-naming-doc-clarifications-ms-outlyingnes/) |
| 261223-f9v | GH #115: guard SVD / eigendecomposition call sites against non-finite values | 2026-12-23 | b1762ef3 | [261223-f9v-guard-svd-eigen-call-sites-against-non-f](./quick/261223-f9v-guard-svd-eigen-call-sites-against-non-f/) |
| 261223-gn2 | GH #116 pass argvals to FPC-based fits instead of a hidden unit grid | 2026-12-23 | 5aaea9d0 | [261223-gn2-pass-argvals-to-fpc-based-fits-instead-o](./quick/261223-gn2-pass-argvals-to-fpc-based-fits-instead-o/) |
| 261223-iaf | GH #120 correct SVD and symmetric eigendecomposition for rank-deficient matrices | 2026-12-23 | 8f556305 | [261223-iaf-correct-svd-and-symmetric-eigendecomposi](./quick/261223-iaf-correct-svd-and-symmetric-eigendecomposi/) |
| 261223-jqr | GH #117 grid and covariate checks for new data in predict/project functions, try_* versions | 2026-12-23 | 32955eea | [261223-jqr-grid-and-covariate-checks-in-predict-and](./quick/261223-jqr-grid-and-covariate-checks-in-predict-and/) |
| 261223-l4x | GH #118 part 1: bad-input checks in depth, metric, clustering, outliers, utility; covariates in explain functions; triage table | 2026-12-23 | e20755b7 | [261223-l4x-gh-118-part-1-bad-input-checks-in-depth-](./quick/261223-l4x-gh-118-part-1-bad-input-checks-in-depth-/) |
| 261223-naq | GH #118 part 2: bad-input checks in seasonal, detrend, basis, smoothing, cv, helpers, fdata, irregular, simulation, streaming depth and tolerance functions | 2026-12-23 | 951645e0 | [261223-naq-gh-118-part-2-bad-input-checks-in-season](./quick/261223-naq-gh-118-part-2-bad-input-checks-in-season/) |
| 261223-qhd | GH #118 part 3: bad-input checks in alignment, warping, DTW-family, landmark and remaining functions | 2026-12-23 | 14b37320 | [261223-qhd-gh-118-part-3-bad-input-checks-in-alignm](./quick/261223-qhd-gh-118-part-3-bad-input-checks-in-alignm/) |
| 261223-wvz | Uneven grids in Karcher mean, TSRVF, phase distance and elastic FPCA (GH #139) | 2026-12-24 | 3cec32e9 | [261223-wvz-uneven-grids-in-karcher-mean-tsrvf-phase](./quick/261223-wvz-uneven-grids-in-karcher-mean-tsrvf-phase/) |
| 261224-5td | Landmarks on grid points, registration without landmarks, decreasing warps (GH #140) | 2026-12-24 | ee0d19d9 | [261224-5td-gh-140-landmark-detection-and-warp-fixes](./quick/261224-5td-gh-140-landmark-detection-and-warp-fixes/) |
| 261224-9bm | horiz_fpns removes a component before it computes the next one (GH #141) | 2026-12-24 | 58a2597e | [261224-9bm-gh-141-horiz-fpns-removes-components](./quick/261224-9bm-gh-141-horiz-fpns-removes-components/) |
| 261224-9zq | Positive integration weights for norms, distances and densities (GH #142) | 2026-12-24 | 88a17396 | [261224-9zq-gh-142-positive-integration-weights](./quick/261224-9zq-gh-142-positive-integration-weights/) |
| 261224-dqs | PLS for the L2 inner product, components removed, beta(t) from the rotation (GH #145) | 2026-12-24 | e3a2800e | [261224-dqs-gh-145-pls-removes-its-components-and-be](./quick/261224-dqs-gh-145-pls-removes-its-components-and-be/) |
| 261224-gsq | GH #127: remaining input checks, no plausible results or panics for bad input | 2026-12-24 | 9064c604 | [261224-gsq-gh-127-remaining-input-checks](./quick/261224-gsq-gh-127-remaining-input-checks/) |
| 261224-jd1 | GH #121: classifiers no longer fall back to an arbitrary class | 2026-12-24 | 47581b92 | [261224-jd1-classifiers-no-longer-fall-back-to-an-ar](./quick/261224-jd1-classifiers-no-longer-fall-back-to-an-ar/) |
| 261224-ln4 | GH #122: smoothers return no made-up value where there are no data | 2026-12-24 | 5a28f4c5 | [261224-ln4-gh-122-smoothers-return-no-made-up-value](./quick/261224-ln4-gh-122-smoothers-return-no-made-up-value/) |
| 261224-orr | GH #123: decompositions use trend_method, STL uses l_window | 2026-12-24 | 88f6c653 | [261224-orr-gh-123-decompositions-use-trend-method-s](./quick/261224-orr-gh-123-decompositions-use-trend-method-s/) |
| 261224-pvs | GH #124: explanations use the scalar covariates of the model | 2026-12-24 | 5bdd9d24 | [261224-pvs-gh-124-explanations-with-scalar-covariat](./quick/261224-pvs-gh-124-explanations-with-scalar-covariat/) |
| 261224-rfp | GH #153, #147: lomb_scargle searches long series completely, sinusoids removed at their own period | 2026-12-24 | eda11ae6 | [261224-rfp-gh-153-147-long-series-and-periods-betwe](./quick/261224-rfp-gh-153-147-long-series-and-periods-betwe/) |
| 261224-sb0 | GH #155: explanations use the given curves, diagnostics refuse other data | 2026-12-24 | 6acba59a | [261224-sb0-gh-155-explanations-for-other-curves-tha](./quick/261224-sb0-gh-155-explanations-for-other-curves-tha/) |
| 261224-u0o | GH #156: SHAP values add up, VIF centred, signed saliency, checks for the data of the fit | 2026-12-24 | 1c1e177d | [261224-u0o-gh-156-sampled-shap-values-vif-and-gener](./quick/261224-u0o-gh-156-sampled-shap-values-vif-and-gener/) |
| 261224-wvn | GH #151 and #152: scalar_on_shape predictions, unit-dependent limits | 2026-12-25 | 8890d63f | [261224-wvn-gh-151-and-152-scalar-on-shape-predictio](./quick/261224-wvn-gh-151-and-152-scalar-on-shape-predictio/) |
| 261225-0jk | GH #159: elastic regression, logistic and multinomial predictions align new curves | 2026-12-25 | d8c7808a | [261225-0jk-gh-159-elastic-regression-predictions-al](./quick/261225-0jk-gh-159-elastic-regression-predictions-al/) |
| 261225-3un | GH #161: elastic PCR predictions and elastic FPCA scores of new curves are those of the fit | 2026-12-25 | 45c2dffb | [261225-3un-gh-161-elastic-pcr-predictions-use-the-s](./quick/261225-3un-gh-161-elastic-pcr-predictions-use-the-s/) |
| 261225-6od | GH #158 and #162: explanation stability for the same components, class labels checked, conformal anomaly without a template at the nominal rate | 2026-12-25 | 25e065a6 | [261225-6od-gh-158-and-162-explanation-stability-cla](./quick/261225-6od-gh-158-and-162-explanation-stability-cla/) |
| 261225-9u1 | GH #160: results no longer depend on the units through hidden constants | 2026-12-25 | d69fb924 | [261225-9u1-gh-160-results-no-longer-depend-on-the-u](./quick/261225-9u1-gh-160-results-no-longer-depend-on-the-u/) |
| 261225-dyv | GH #126: predictions and projections for new curves on another grid than the fit | 2026-12-25 | 141925ec | [261225-dyv-gh-126-new-curves-on-another-grid-than-t](./quick/261225-dyv-gh-126-new-curves-on-another-grid-than-t/) |
| 261225-g3x | GH #157: period detectors return the true period | 2026-12-25 | 240a88e4 | [261225-g3x-gh-157-period-detectors-return-the-true-](./quick/261225-g3x-gh-157-period-detectors-return-the-true-/) |
| 261225-ucu | GH #163: selected penalties and limits no longer depend on the units; smooth_monotone uses its penalty | 2026-12-27 | 5ab23f4d | [261225-ucu-gh-163-penalties-and-limits-no-longer-de](./quick/261225-ucu-gh-163-penalties-and-limits-no-longer-de/) |
| 261227-02x | GH #168: elastic regression no longer depends on the units of y; NaN stays visible | 2026-12-27 | bd883fde | [261227-02x-gh-168-units-of-y-in-elastic-regression](./quick/261227-02x-gh-168-units-of-y-in-elastic-regression/) |
| 261227-5zj | GH #165: predict_gmm, profile_monitor and MFPCA use the grids of the curves | 2026-12-27 | 66f38757 | [261227-5zj-gh-165-predict-gmm-profile-monitor-and-m](./quick/261227-5zj-gh-165-predict-gmm-profile-monitor-and-m/) |
| 261227-951 | GH #166: period detectors: trends, periods of two steps, false alarm probability, limits documented | 2026-12-27 | 978d03a0 | [261227-951-gh-166-period-detectors-harmonics-white-](./quick/261227-951-gh-166-period-detectors-harmonics-white-/) |
| 261227-bk9 | GH #169, #170: smooth_monotone with large penalties, NaN in sorts, predict_gmm for NaN and coarse grids, SPE with repeated points | 2026-12-27 | ea756b4e | [261227-bk9-gh-169-and-170-smooth-monotone-with-a-la](./quick/261227-bk9-gh-169-and-170-smooth-monotone-with-a-la/) |
| 261227-e6j | GH #125: variance components, FPC coefficients and roughness penalties that do not depend on the grid | 2026-12-27 | 17b10432 | [261227-e6j-gh-125-grid-free-variance-components-and](./quick/261227-e6j-gh-125-grid-free-variance-components-and/) |
| 261227-gj2 | GH #143 and #173: derivatives on uneven grids, elastic methods in any unit of time, penalty axes and GCV of fosr_2d | 2026-12-27 | 4611c5b6 | [261227-gj2-gh-143-elastic-accuracy-and-gh-173-fosr-](./quick/261227-gj2-gh-143-elastic-accuracy-and-gh-173-fosr-/) |
| 261227-tlq | GH #144 and two items of #174: flat-topped peaks, false inflections, place and prominence of peaks in detect_peaks, warps from small psi, lambda that is not finite | 2026-12-27 | 17c7f2e2 | [261227-tlq-gh-144-flat-topped-peaks-and-false-infle](./quick/261227-tlq-gh-144-flat-topped-peaks-and-false-infle/) |
| 261227-vkm | GH #174: elastic_logistic reaches its minimum on any grid and unit, small curves keep their beta, lambda that is not finite is an error, prominences below a range of 1e-15 | 2026-12-27 | 512c9174 | [261227-vkm-gh-174-elastic-logistic-criterion-small-](./quick/261227-vkm-gh-174-elastic-logistic-criterion-small-/) |
| 261227-wzj | GH #146, #148, #149: steep densities come back from the lqd transform, equal weights as an option in wcr, checks of grids, weights and distances; quantile functions reach the end of the grid; limits independent of the unit of time; decreasing warps in partial conformal prediction open | 2026-12-28 | 268eec1f | [261227-wzj-gh-146-148-149-steep-densities-equal-wei](./quick/261227-wzj-gh-146-148-149-steep-densities-equal-wei/) |
| 261228-3yl | GH #150 and corrections for #146, #149: classes missing from a fold are never predicted, reported ncomp, errors for NaN and negative distances; white noise limit back, warps in partial conformal prediction never decrease; ties of depths in fclassif_dd open | 2026-12-28 | 3eea7767 | [261228-3yl-gh-150-classifier-leftovers-and-two-corr](./quick/261228-3yl-gh-150-classifier-leftovers-and-two-corr/) |
| 261228-5tm | ties of #150 and GH #154: nearest class for equal depths, errors for NaN in Gaussian mixtures; STL as in R as an option, trend of second differences; default of STL and peak timing of several curves open | 2026-12-28 | 5d904b43 | [261228-5tm-dd-ties-and-gh-154-stl-as-in-r](./quick/261228-5tm-dd-ties-and-gh-154-stl-as-in-r/) |
| 261228-72h | open items of GH #171 to #174: periods with a linear trend, clusters on coarse grids, curvature penalty for peer and lpeer, exact straight lines in fosr, smoother width for fast_fmm, beta of scalar_on_shape; alignment penalty of elastic_regression and REML of peer open | 2026-12-28 | 37af6674 | [261228-72h-open-items-of-gh-171-to-174](./quick/261228-72h-open-items-of-gh-171-to-174/) |
| 261228-8y7 | conventions of other packages (GH #128): strict conformal variants, silhouette option, self-depth checks, unused labels in calinski_harabasz; small units and NaN in two functions; 87 doc examples (GH #119) and the scale in the shape quotient | 2026-12-28 | 8930d97f | [261228-8y7-conventions-of-other-packages-and-doc-ex](./quick/261228-8y7-conventions-of-other-packages-and-doc-ex/) |
| 261228-9zc | bugs of GH #175: Hotelling's two-sample test with the variance within the groups and the F distribution, relative limits for small units, large labels, option for closed curves with a repeated point; jackknife standard errors for fast_fmm (GH #173); varimax_fpca (GH #132); ALE positions and the default for closed curves held back | 2026-12-28 | 8cc49636 | [261228-9zc-bugs-of-gh-175-ses-of-fast-fmm-gh-173-va](./quick/261228-9zc-bugs-of-gh-175-ses-of-fast-fmm-gh-173-va/) |
| 261228-czj | limits relative to the data in cluster scores, seasonal strength and ALE bins (GH #175); fregre_plm, partially linear regression (GH #131); fregre_quantile, quantile regression with the exact minimum (GH #129); rotation of closed curves across the start and two-sample bands with all curves held back | 2026-12-28 | 7880c1b8 | [261228-czj-closed-rotation-absolute-limits-scb-two-](./quick/261228-czj-closed-rotation-absolute-limits-scb-two-/) |
| 261228-elw | rotation of closed curves across the start, three pinned means recorded again (GH #175); fregre_cox, functional Cox regression with survival curves (GH #130); penalised form left out, beta_se of fregre_lm and functional_logistic open | 2026-12-28 | a954b186 | [261228-elw-closed-rotation-across-the-start-gh-175-](./quick/261228-elw-closed-rotation-across-the-start-gh-175-/) |
| 261228-gdn | beta_se of fregre_lm, functional_logistic and functional_glm with the covariances of the coefficients (GH #176); fclassif_naive_bayes and fclassif_svm with an SMO solver in the crate (GH #133) | 2026-12-28 | 0f2a67e4 | [261228-gdn-standard-errors-of-beta-t-with-the-full-](./quick/261228-gdn-standard-errors-of-beta-t-with-the-full-/) |
| 261228-jh2 | mutation testing on conformal, alignment and the FPCA path (GH #134): tests with values from definitions and hand calculations, workflow started by hand; ranks of conformal scores, distances of warp_statistics, slopes on uneven points in the differentiable distance fixed; prominence of peaks in peak_persistence held back | 2026-12-28 | 9c0e71b8 | [261228-jh2-mutation-testing-on-conformal-alignment-](./quick/261228-jh2-mutation-testing-on-conformal-alignment-/) |
| 261228-sk9 | changed defaults before 0.52.0, batch 1 (GH #174, #175, #134): closed curves with a repeated point, two-sample bands with all curves, naive Bayes in conformal_classif, prominence in peak_persistence, limits in alignment scores; detect_peaks with min_distance held back | 2026-12-28 | 8b9feebf | [261228-sk9-changed-defaults-before-0-52-0-closed-cu](./quick/261228-sk9-changed-defaults-before-0-52-0-closed-cu/) |
| 261228-uoh | changed defaults before 0.52.0, batch 2 (GH #172, #174, #175, #177): highest peaks first in detect_peaks, ranks of conformal scores, bands for means in small units, damped steps in smooth_monotone, REML with difference penalties in peer and lpeer, size of beta in scalar_on_shape with the identity link | 2026-12-28 | b2ed397b | [261228-uoh-changed-defaults-before-0-52-0-batch-2-1](./quick/261228-uoh-changed-defaults-before-0-52-0-batch-2-1/) |
| 261229-000 | changed defaults before 0.52.0, batch 3 (GH #171, #175): significance test for the flags of ssa_seasonality and matrix_profile_seasonality without a threshold, fpca_tolerance_band in very small units; simultaneous band with points where all curves are equal open | 2026-12-29 | 0a1a6f00 | [261229-000-seasonality-flags-for-noise-and-toleranc](./quick/261229-000-seasonality-flags-for-noise-and-toleranc/) |
| 261229-b7k | simultaneous fpca_tolerance_band if all curves are equal at a point (GH #175) | 2026-12-29 | ce8ccb89 | [261229-b7k-simultaneous-fpca-band-with-equal-points](./quick/261229-b7k-simultaneous-fpca-band-with-equal-points/) |

## Deferred Items

Items acknowledged and deferred, most recent first:

| Category | Item | Status | Deferred At | Milestone |
|----------|------|--------|-------------|-----------|
| perf-ci | PERF-CI-01 — asv/airspeed-velocity-style continuous perf tracking + CI perf-regression gating across machines (a single-milestone head-to-head does not need it) | Deferred | v0.47.0 | future milestone |
| pmat | PVLINT-01 — pmat PV Lint / composite-score tuning to a target grade | Deferred | v0.46.0 | future milestone |
| 1.0-cut | 1.0-CUT — bump to 1.0.0 and declare the public API stable, once every ROADMAP-TO-1.0.md item clears | Deferred | v0.41.0 | future (deliberate 1.0 cut) |
| fdars-r | `fdars-r` FdMatrix migration (issue `fdars-j75`) — migrate the external R wrapper to the `FdMatrix` API; separate package, out of `fdars-core` scope | Deferred | v0.41.0 | future milestone |

## Session Continuity

Last session: 2026-09-25T20:52:35.703Z
Stopped at: Phase 117 complete — all phases complete
Resume file: None

## Operator Next Steps

- Start the next milestone with /gsd-new-milestone
