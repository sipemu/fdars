---
quick_id: 261224-9bm
issue: 141
status: complete
---
# Summary: GH #141, `horiz_fpns` did not remove its components

The finding holds. Component 2 and later repeated component 1 (absolute cosine 1.000 in a numpy copy of the old code).
Each component is now removed before the next one is computed.

## One inner product

| Option | First component | Decision |
|---|---|---|
| Sum over grid points, divided by relative cell widths on uneven grids (as `horiz_fpca`) | same bits | **chosen** |
| L2 integral | other scale, and turned by 5e-3 (21 points) to 2e-4 (401 points) | no |
| Keep both scales and divide by ⟨e, e⟩ | same | not one inner product; score times component is not the shooting vector |

**What changes in scale:** scores are now in the units of `horiz_fpca`: about (m − 1) times larger, variances
about (m − 1)² times. Directions of the first component and the first mean keep their bits (10 cases: 5 grids,
2 data sets, default features).

## What is exact

- The issue text expects a small effect from the change of subsphere mean between levels. There is none:
  at the Karcher mean the shooting vectors sum to 0, and still do after a component is removed. The mean
  therefore does not move, and orthogonality, zero remaining variance and decreasing variances are exact up to
  rounding and the tolerance of the power iteration.
- **It follows that `horiz_fpns` now gives the same result as `horiz_fpca`**, up to sign.
- **Principal Nested Spheres** (reference: `pns.py` in fdasrsf 2.7.5) works differently: it removes the direction with the least
  variance first, may fit small spheres, and projects along geodesics. The code here goes forward from the largest
  variance in the tangent space, with great spheres. Documented in the module and in
  `documentation/alignment_references.md`; the method was not rewritten.

## Second defect fixed

The power iteration started from the first curve. If this curve was at the mean, or had no part in the main
direction, a lesser direction came first, or zeros. A second run now starts from the longest row
orthogonal to the first result, and is used only if its variance is larger by more than 1e-6 relative.

## Tests

`tests/horiz_fpns_components.rs`, 6 tests: 5 failed on the old code. `variances_do_not_increase` passed there,
because the same component again has the same variance. No existing test was edited, none conflicts.

Gates: see the summary of 261224-9zq, run once for both issues.
