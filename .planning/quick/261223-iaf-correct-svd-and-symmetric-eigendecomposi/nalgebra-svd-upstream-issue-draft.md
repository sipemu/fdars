> DRAFT, not posted. For dimforge/nalgebra. Attach `nalgebra-svd-repro.rs`.

**Title:** `SVD` returns wrong `U` and singular values for rank-deficient matrices (cancellation in `compute_2x2_uptrig_svd`)

`SVD::new` on dynamically sized matrices can return factors that do not reproduce the matrix. There is no error and `U`, `V` are orthonormal. Rank-deficient matrices can be off by the size of the matrix; ill-conditioned full-rank ones lose accuracy in proportion to their condition number.

```rust
use nalgebra::{DMatrix, SVD};

let a = DMatrix::from_row_slice(5, 5, &[
    -9., -9., -3., -9., -9.,
    -9., -9., -3., -9., -9.,
     0.,  0.,  0.,  0.,  0.,
     9.,  9.,  3.,  9.,  9.,
    -3., -3., -1., -3., -3.,
]); // rank 1, so the singular value is |A| = 32.187
let svd = SVD::new(a.clone(), true, true);
println!("{}", svd.singular_values[0]);                            // 41.300
println!("{}", (svd.recompose().unwrap() - &a).norm() / a.norm()); // 0.80
```

| matrix | relative reconstruction error |
|---|---|
| rank 1, 5x5 (above) | 8.0e-1 |
| rank 2, 3x3 `[-4 -4 5; -4 4 6; 2 6 -2]` | 1.9e-1 |
| 2x2 `[1 2; 0 1e-8]` | 4.0e-9 |

Same numbers with 0.33.2, 0.33.3 and 0.35.0 (x86_64 Linux).

**Cause.** The bidiagonalization and the QR steps are accurate; the error appears when `compute_2x2_uptrig_svd` solves the last 2x2 block. It computes the left vector from the *smaller* singular value `v1`:

```rust
let cu = (m11.scale(csv.c()) + m12 * csv.s()) / v1.clone();
let su = (m22 * csv.s()) / v1.clone();
```

The numerator of `cu` is the difference of two nearly equal numbers when `v1` is small. Its rounding error, about `eps * |m12|`, is divided by `v1`, so `U` is rotated by an angle of about `eps * |m12| / v1`. For a singular block `v1` is at rounding level and the angle is of order 1.

The singular values suffer too. `GivensRotation::new` returns the norm, not only the sign, so `v1` and `v2` are multiplied by the norm of the first rotation and then by the norm of `(cu, su)`. These cancel only if `cu` is accurate. This explains 41.3 instead of 32.2.

**Possible fix.** Compute the left vector from the larger singular value. With `(c, s)` the right vector for `v1`, the one for `v2` is `(-s, c)`:

```rust
let x = m12 * c - m11 * s;
let y = m22 * c;
let v2 = x.hypot(y);          // B * (-s, c) = v2 * (-su, cu)
let (cu, su) = (y / v2, -x / v2);
// v1 keeps its absolute value and takes the sign of m11 * m22
```

I tried this in a copy of the f64 code, on about 3000 random matrices of 10 kinds (low rank, duplicated rows or columns, centred, decaying spectra; up to 200x150). The number with a relative error above 1e-11 fell from 55 to 0. The largest remaining error was 9e-12, so there is at least one further, much smaller, source of error.
