---
status: complete
quick_id: 261216-h4b
issue: 97
---
# Summary — exact PL (a,b) distance: Theorem-6(3) pruning (GH #97)

## Theorem (read from the source)
Lahiri, Robinson & Klassen (arXiv:1501.00577) Theorem 6(3); Bauer et al. 2024
(arXiv:2209.09862) §4.1 / Thm 4.1 state that the proof "goes through verbatim"
for the rectangular weight f_{a,b} (= our κ ≥ 0). Statement: if a P-segment ends
at vertex (i1, j1) with final slope H_A in cell A and the next P-segment starts
(directly or after an N-segment) at (i2, j2) with initial slope H_B in cell B,
then H_B = µ² H_A with µ ∈ [D²/(AB), AB/C²] (C = W_{i1,j2+1}, D = W_{i2+1,j1};
no lower bound if D ≤ 0, no upper bound if C ≤ 0; empty if CD > AB).

## Applicability / exactness argument
The proof is a strict local improvement (bend the corner through D resp. C;
horizontal/vertical pieces contribute 0 regardless of weights, so any edge
staircase between the two P-segments can be replaced by H-then-V / V-then-H).
Hence *every* optimal P/N matching satisfies the window. In the DP, the window
is evaluated w.r.t. the last P-segment of the *stored* best path into a vertex:
along any optimal γ, stored prefix + γ-suffix is again optimal, so its next
P-segment is inside the window and still relaxed (induction; edge moves never
pruned). So the theorem applies to fdars' formulation.

## Floating point
- Window widened by relative 1e-6 (superset ⇒ still exact).
- The sweep is started at h_lo and stopped after the first event > h_hi; between
  events the ray's cell sequence is h-independent, so surviving events
  (corner, ratio, value, Hit-mode retrace) are bit-identical.
- Found during testing: a closed square built by `turtle` has a ~1e-16 closing
  segment; there the theorem's strict improvement is below one ulp of S, the
  full sweep kept a float-tied (exactly suboptimal) representative and the
  pruned path differed by 2 ulps (distance identical). Stress test: tiny
  segment 10^-e, e ∈ {0,3,…,18}, 250 problems each — only e = 16 produced a
  mismatch (1 ulp distance, 1 path). Safeguard: grids with a segment shorter
  than 1e-10 × polygon length are solved unpruned (`PRUNE_MIN_REL_LENGTH`).
  After that: 0 mismatches at all e.

## Commits
- `3022669a` feat(quick-261216-h4b): Theorem-6(3) slope-window pruning for the exact PL (a,b) distance (body `closes #97`)
- docs commit (PLAN + SUMMARY + STATE)

## Public API
- `AbPlConfig::prune: bool` (default `true`, serde default via struct-level `serde(default)`).
- `ab_elastic_match_pl` / `_distance_pl` and the `_with` variants are pruned by default; outputs unchanged.
- Internals (`pl_exact.rs`): `Corner::slope` (final physical slope `ratio·α/β`), `LastP` + `VertexDp::last_p`
  (propagated on edge relax, set on P relax), `slope_window`, `WINDOW_SLACK = 1e-6`,
  `PRUNE_MIN_REL_LENGTH = 1e-10`, `PlGrid::with_prune`, `match_pl_open(.., prune)`. Module docs explain theorem,
  exactness argument and safeguards.

## Validation (`pl_prune_tests.rs`, 6 tests + 1 ignored timing)
Every output (distance, similarity bits, path bits, rotation bits, cut; full struct equality) of pruned vs
`prune = false` compared bit-for-bit on: all fixtures of `pl_exact_tests` / `pl_exact_quotient_tests`
(8 polygons², 5 (a,b), open / rotation / closed); degenerate polygons (collinear subdivisions, scaled copies,
right-angle square ⇒ zero cells, zig-zag, straight line; open / closed / closed+rotation); short segments 1e-3…1e-16
(collinear and not, open and closed, both argument orders); 60 random open planar pairs × 5 (a,b) (N ≤ 12, three
turning spreads); 16 random closed / rotation pairs; 24 random R³ pairs (open × 5 (a,b), closed, rotation).
All existing tests unchanged and passing (ValuePins at 1e-12 included).

## Speed-up (release, `pl_prune_timing`, random planar polygons, (a,b) = (1,½), N segments each)
| case | full | pruned | speed-up |
|---|---|---|---|
| open N = 10 | 0.011 ms | 0.009 ms | 1.3× |
| open N = 20 | 5.31 ms | 1.42 ms | 3.7× |
| open N = 40 | 350 ms | 62.3 ms | 5.6× |
| open N = 80 | 608 ms | 79.2 ms | 7.7× |
| open N = 160 (run once, removed from the test) | 214.8 s | 19.3 s | 11.1× |
| closed N = 8 | 1.68 ms | 0.52 ms | 3.3× |
| closed N = 16 | 221 ms | 112 ms | 2.0× |
Timings vary strongly with shape (number of positive cells); the gain grows with N because the window removes most of
the O(N) sweep events per vertex. Closed curves gain less (many small cut problems).

## Gates
- `cargo fmt --all` clean.
- `cargo test -p fdars-core --lib curve_shape`: 131 passed, 3 ignored (pre-existing optim diagnostic, #91 slow DP, new timing).
- `cargo test -p fdars-core --doc ab_elastic` 4 passed, `--doc AbPl` 1 passed.
- `cargo clippy -p fdars-core --all-targets --features linalg,parallel -- -D warnings` clean.
- `cargo check -p fdars-core --features serde` clean; `RUSTDOCFLAGS=-D warnings cargo doc -p fdars-core --no-deps` clean.
- pmat: max cognitive in `pl_exact.rs` = 17.

## Deviations / notes
- Rounding-level safeguard (`PRUNE_MIN_REL_LENGTH`) is an engineering guard found empirically (only 1e-16 segments
  broke bit-identity); exactness in exact arithmetic does not need it.
- A release build of the lib test binary was made for the timing run (`target/release`).
- Default is pruned because bit-identity held on every tested case after the safeguard.
