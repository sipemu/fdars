---
quick_id: 261223-iaf
issue: 120
---
# Plan: GH #120 (wrong SVD for rank-deficient matrices)

**Goal:** every SVD and symmetric eigendecomposition of the crate is accurate for any rank;
results that were accurate stay bit-identical. No public API, no new dependency.

**Algorithm** (`fdars-core/src/linalg/decomp.rs`)
1. Run nalgebra with an iteration limit.
2. Estimate `‖A − U S Vᵀ‖ / ‖A‖` and the orthogonality errors with 4 fixed pseudo-random
   vectors, O(size) instead of a matrix product. Tolerance `16 eps max(dim, 16)`.
3. If it fails: SVD by column-pivoted QR + one-sided Jacobi, eigenproblem by tridiagonal
   QL. Check again; error if that fails too.

**Validation:** two-sided Jacobi written in the tests as the independent method; rank, shape,
scale, duplicated rows/columns, decaying and graded matrices; issue configurations for
`fdata_to_pc`; bit identity with nalgebra.

**Tasks**
1. Find the cause in nalgebra; test its symmetric eigendecomposition and faer as well.
2. Helper + fallbacks, move the remaining direct call sites.
3. Confirm the cause of the three `argvals_grid` failures one by one.
4. Tests, gates, CHANGELOG, upstream draft.
