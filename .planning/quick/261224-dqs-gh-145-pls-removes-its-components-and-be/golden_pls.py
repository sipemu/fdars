"""Reference values for fdars-core/tests/pls_components.rs (GH #145).

PLS for the L2 inner product is standard PLS on X * sqrt(D), D = integration weights:
weights, loadings and beta are mapped back by dividing by sqrt(D).

Run: ~/.cache/fdars-golden-venv/bin/python golden_pls.py
"""
import platform

import numpy as np
import sklearn
from sklearn.cross_decomposition import PLSRegression


def rnd(n, seed):
    out, s = [], seed
    for _ in range(n):
        s = (s * 6364136223846793005 + 1442695040888963407) % 2**64
        out.append((s >> 33) / 2**31 - 0.5)
    return np.array(out)


def simpson_weights(t):
    """Generalized Simpson weights, trapezoidal for a last single interval."""
    w = np.zeros(len(t))
    for i in range(0, len(t) - 2, 2):
        h1, h2 = t[i + 1] - t[i], t[i + 2] - t[i + 1]
        s = h1 + h2
        w[i] += (2 * h1 - h2) * s / (6 * h1)
        w[i + 1] += s**3 / (6 * h1 * h2)
        w[i + 2] += (2 * h2 - h1) * s / (6 * h2)
    if len(t) % 2 == 0:
        h = t[-1] - t[-2]
        w[-2] += h / 2
        w[-1] += h / 2
    assert (w > 0).all()
    return w


def show(name, a):
    print(f"const {name}: [f64; {len(a)}] = [" + ", ".join(f"{float(format(v, ".14g"))!r}" for v in a) + "];")


print(f"// scikit-learn {sklearn.__version__}, numpy {np.__version__}, Python {platform.python_version()}")
n, ncomp = 14, 3
for name, t in [
    ("UNEVEN", np.array([2.0, 2.4, 3.0, 3.5, 4.2, 4.7, 5.5, 6.3, 7.0])),
    ("EVEN", np.arange(8) / 7),
]:
    m = len(t)
    d = simpson_weights(t)
    x = rnd(n * m, 11).reshape(n, m)  # row by row
    y = rnd(n, 12)
    pls = PLSRegression(n_components=ncomp, scale=False, tol=1e-15, max_iter=10000)
    pls.fit(x * np.sqrt(d), y)
    # the sign of a component is free: make cov(score, y) positive, as X'y does
    sign = np.sign(pls.x_scores_.T @ (y - y.mean()))
    back = sign / np.sqrt(d)[:, None]
    show(f"{name}_WEIGHTS", (pls.x_weights_ * back).T.ravel())
    show(f"{name}_LOADINGS", (pls.x_loadings_ * back).T.ravel())
    show(f"{name}_SCORES", (pls.x_scores_ * sign).T.ravel())
    show(f"{name}_BETA", np.ravel(pls.coef_) / np.sqrt(d))
    show(f"{name}_FITTED", np.ravel(pls.predict(x * np.sqrt(d))))
