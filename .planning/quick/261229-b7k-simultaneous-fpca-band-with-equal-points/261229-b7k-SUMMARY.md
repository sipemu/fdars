---
quick_id: 261229-b7k
issues: [175]
status: complete
commits: [ce8ccb89]
---

# Summary: simultaneous FPCA band if all curves are equal at a point (#175)

Points whose standard deviation is at most 1e-12 times the largest one, or 1e-14 times the mean there, no longer count for the critical value.

Width in the middle for 200 sets of 15 curves that are 0 at both ends, divided by that without the two points (median, largest):

| unit | old | new |
|---|---|---|
| 1e-6 | 1.000, 1.015 | 1.000, 1.015 |
| 1 | 1.000, 2.105 | 1.000, 1.015 |
| 1e3 | 479, 1786 | 1.000, 1.015 |
| 1e6 | 476648, 2053170 | 1.000, 1.015 |

4000 random data sets: different bits only among the 1000 with equal ends (546).
Tests: 5257 passed with linalg, 5240 with default features. After that only the new test was made simpler; the tolerance tests, clippy, fmt and pmat were run again.
