#!/usr/bin/env python3
"""Generate the README header banners (header.svg, header-mobile.svg).

Text is set with Typst (Lato) and embedded as outlined glyphs, so the SVGs
render identically on GitHub without web fonts. Requires `typst` on PATH and
the Lato font (pass its directory via LATO_DIR, default ~/.local/share/fonts).

    python3 assets/readme/make_header.py  (from the repo root)
"""
import math
import os
import random
import re
import subprocess
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
FONT_DIR = os.environ.get("LATO_DIR", os.path.expanduser("~/.local/share/fonts"))

NAVY = "#14293A"
WHITE = "#F4F7F8"
TEAL = "#4FB8A3"
ORANGE = "#E8874A"
GREY = "#A9B6BF"
PANEL = "#1C3549"

TITLE = "fdars · Functional Data Analysis in Rust"
DESC = (
    "The fdars wordmark on navy with the line 'Functional Data Analysis, in "
    "Rust.' Beside it, a grid of eight small panels, one method each: a "
    "sample of curves, a functional boxplot with an outlier, elastic "
    "alignment to a Karcher mean, FPCA eigenfunctions, a coefficient "
    "function with its band, a functional surface, peak detection and a "
    "control chart."
)


# ---------------------------------------------------------------- text ----
def typst_svg(markup, size, color, weight="regular"):
    """Render one line of text with Typst; return (inner_svg, width, height) in pt."""
    src = (
        '#set page(width: auto, height: auto, margin: 0pt, fill: none)\n'
        f'#set text(font: "Lato", size: {size}pt, fill: rgb("{color}"), '
        f'weight: "{weight}", top-edge: "cap-height", bottom-edge: "descender")\n'
        f"{markup}\n"
    )
    with tempfile.TemporaryDirectory() as d:
        typ, out = os.path.join(d, "t.typ"), os.path.join(d, "t.svg")
        open(typ, "w").write(src)
        subprocess.run(
            ["typst", "compile", "--font-path", FONT_DIR, typ, out], check=True
        )
        svg = open(out).read()
    m = re.search(r'viewBox="0 0 ([\d.]+) ([\d.]+)"', svg)
    w, h = float(m.group(1)), float(m.group(2))
    svg = re.sub(r"<\?xml[^>]*\?>", "", svg).strip()
    return svg, w, h


def place(svg, w, h, x, y):
    """Position a Typst SVG with its top-left corner at (x, y)."""
    return re.sub(
        r"<svg ",
        f'<svg x="{x:.1f}" y="{y:.1f}" ',
        re.sub(r' (width|height)="[^"]*pt"', "", svg, count=2),
        count=1,
    ).replace("<svg ", f'<svg width="{w:.1f}" height="{h:.1f}" ', 1)


def text_block(x, y, mobile):
    s = 0.82 if mobile else 1.0
    word, ww, wh = typst_svg(
        f'fdars#text(fill: rgb("{ORANGE}"))[.]', 64 * s, WHITE, "bold"
    )
    tag, tw, th = typst_svg(
        "Functional Data Analysis, in Rust.", 23 * s, TEAL
    )
    parts = [place(word, ww, wh, x, y), place(tag, tw, th, x, y + wh + 12 * s)]
    if not mobile:
        sub, sw, sh = typst_svg(
            "Regression · Depth · Elastic alignment · SPM · WASM · R · Python", 16, GREY
        )
        parts.append(place(sub, sw, sh, x, y + wh + 12 + th + 12))
    return "".join(parts)


# ------------------------------------------------------------- graphic ----
def smooth_path(pts):
    """Catmull-Rom through pts as cubic Béziers."""
    d = f"M{pts[0][0]:.1f},{pts[0][1]:.1f}"
    for i in range(len(pts) - 1):
        p0 = pts[max(i - 1, 0)]
        p1, p2 = pts[i], pts[i + 1]
        p3 = pts[min(i + 2, len(pts) - 1)]
        c1 = (p1[0] + (p2[0] - p0[0]) / 6, p1[1] + (p2[1] - p0[1]) / 6)
        c2 = (p2[0] - (p3[0] - p1[0]) / 6, p2[1] - (p3[1] - p1[1]) / 6)
        d += f" C{c1[0]:.1f},{c1[1]:.1f} {c2[0]:.1f},{c2[1]:.1f} {p2[0]:.1f},{p2[1]:.1f}"
    return d


def ribbon(upper, lower):
    d = smooth_path(upper)
    d += f" L{lower[-1][0]:.1f},{lower[-1][1]:.1f}"
    d += smooth_path(lower[::-1])[len(f"M{lower[-1][0]:.1f},{lower[-1][1]:.1f}"):]
    return d + " Z"


def graphic(x0, x1, y0, y1, cols=4, rows=2, seed=7):
    """A grid of small panels, one FDA method per panel (a mini gallery)."""
    rnd = random.Random(seed)
    gap = 12
    pw = (x1 - x0 - gap * (cols - 1)) / cols
    ph = (y1 - y0 - gap * (rows - 1)) / rows
    panels = [p_curves, p_fboxplot, p_align, p_fpca, p_beta, p_surface, p_peaks, p_spm]
    out = []
    for k, draw in enumerate(panels[: cols * rows]):
        px = x0 + (k % cols) * (pw + gap)
        py = y0 + (k // cols) * (ph + gap)
        out.append(f'<rect x="{px:.1f}" y="{py:.1f}" width="{pw:.1f}" height="{ph:.1f}" rx="3" fill="{PANEL}"/>')
        for i in range(1, 4):
            gx = px + pw * i / 4
            gy = py + ph * i / 4
            out.append(f'<line x1="{gx:.1f}" y1="{py:.1f}" x2="{gx:.1f}" y2="{py + ph:.1f}" stroke="{WHITE}" stroke-opacity="0.06"/>')
            out.append(f'<line x1="{px:.1f}" y1="{gy:.1f}" x2="{px + pw:.1f}" y2="{gy:.1f}" stroke="{WHITE}" stroke-opacity="0.06"/>')
        m = 8  # inner margin
        X = lambda t, px=px: px + m + t * (pw - 2 * m)
        Y = lambda v, py=py: py + ph - m - v * (ph - 2 * m)
        out.append(draw(X, Y, rnd))
    return "".join(out)


def curve(X, Y, f, n=30):
    return smooth_path([(X(k / n), Y(f(k / n))) for k in range(n + 1)])


def stroke(d, c, w=1.6, op=1.0):
    return f'<path d="{d}" fill="none" stroke="{c}" stroke-width="{w}" stroke-opacity="{op}" stroke-linejoin="round"/>'


def p_curves(X, Y, rnd):
    """A sample of functional observations; one curve picked out."""
    o = []
    for k in range(9):
        a, b, s = rnd.uniform(0.1, 0.2), rnd.uniform(-0.08, 0.08), rnd.uniform(-0.6, 0.6)
        f = lambda t, a=a, b=b, s=s: 0.5 + b + a * math.sin(2 * math.pi * t + s) + 0.08 * math.sin(6 * math.pi * t + 2 * s)
        o.append(stroke(curve(X, Y, f), ORANGE if k == 4 else TEAL, 2.0 if k == 4 else 1.2, 1.0 if k == 4 else 0.6))
    return "".join(o)


def p_fboxplot(X, Y, rnd):
    """Functional boxplot: envelope, 50% central region, median, one outlier."""
    base = lambda t: 0.45 + 0.15 * math.sin(2 * math.pi * t)
    ts = [k / 24 for k in range(25)]
    band = lambda w: ribbon([(X(t), Y(base(t) + w)) for t in ts], [(X(t), Y(base(t) - w)) for t in ts])
    return (
        f'<path d="{band(0.24)}" fill="{TEAL}" fill-opacity="0.15"/>'
        f'<path d="{band(0.11)}" fill="{TEAL}" fill-opacity="0.45"/>'
        + stroke(curve(X, Y, base), WHITE, 1.8)
        + stroke(curve(X, Y, lambda t: base(t) + 0.12 + 0.3 * math.exp(-((t - 0.7) ** 2) / 0.006)), ORANGE, 1.8)
    )


def p_align(X, Y, rnd):
    """Elastic alignment: phase-shifted bumps and their Karcher mean."""
    bump = lambda t, c: 0.1 + 0.75 * math.exp(-((t - c) ** 2) / 0.008) + 0.4 * math.exp(-((t - c - 0.28) ** 2) / 0.006)
    o = [stroke(curve(X, Y, lambda t, c=c: bump(t, c), 40), TEAL, 1.2, 0.55) for c in (0.2, 0.27, 0.33, 0.38, 0.45)]
    o.append(stroke(curve(X, Y, lambda t: bump(t, 0.33), 40), ORANGE, 2.2))
    return "".join(o)


def p_fpca(X, Y, rnd):
    """First three FPCA eigenfunctions."""
    fs = [
        (TEAL, lambda t: 0.5 + 0.28 * math.sin(math.pi * t)),
        (ORANGE, lambda t: 0.5 + 0.3 * math.sin(2 * math.pi * t)),
        (WHITE, lambda t: 0.5 + 0.25 * math.sin(3 * math.pi * t)),
    ]
    return "".join(stroke(curve(X, Y, f), c, 1.8, 0.8 if c == WHITE else 1.0) for c, f in fs)


def p_beta(X, Y, rnd):
    """Scalar-on-function regression: beta(t) with a confidence band."""
    beta = lambda t: 0.45 + 0.3 * math.sin(2.5 * math.pi * t) * math.exp(-1.2 * t)
    ts = [k / 24 for k in range(25)]
    w = lambda t: 0.06 + 0.1 * t
    return (
        f'<line x1="{X(0):.1f}" y1="{Y(0.45):.1f}" x2="{X(1):.1f}" y2="{Y(0.45):.1f}" stroke="{GREY}" stroke-opacity="0.5" stroke-dasharray="3 3"/>'
        f'<path d="{ribbon([(X(t), Y(beta(t) + w(t))) for t in ts], [(X(t), Y(beta(t) - w(t))) for t in ts])}" fill="{ORANGE}" fill-opacity="0.22"/>'
        + stroke(curve(X, Y, beta), ORANGE, 2.0)
    )


def p_surface(X, Y, rnd):
    """A functional surface on a 2D grid."""
    o, n, m = [], 16, 8
    for i in range(n):
        for j in range(m):
            v = 0.5 + 0.5 * math.sin(i / n * 2 * math.pi) * math.cos((j / m - 0.4) * math.pi)
            c = ORANGE if v > 0.7 else TEAL
            op = 0.15 + 0.85 * (v if v <= 0.7 else (v - 0.4) / 0.6)
            x, y = X(i / n), Y((j + 1) / m)
            o.append(f'<rect x="{x + 0.5:.1f}" y="{y + 0.5:.1f}" width="{X(1 / n) - X(0) - 1:.1f}" height="{Y(0) - Y(1 / m) - 1:.1f}" fill="{c}" fill-opacity="{min(op, 1):.2f}"/>')
    return "".join(o)


def p_peaks(X, Y, rnd):
    """Seasonal series with detected peaks."""
    f = lambda t: 0.42 + 0.12 * t + 0.28 * math.sin(2 * math.pi * 3.5 * t - 1.2)
    pts = [(k / 60, f(k / 60) + rnd.gauss(0, 0.02)) for k in range(61)]
    o = [f'<path d="M' + " L".join(f"{X(t):.1f},{Y(v):.1f}" for t, v in pts) + f'" fill="none" stroke="{TEAL}" stroke-width="1.5" stroke-linejoin="round"/>']
    for k in range(4):
        tp = (k + (1.2 / (2 * math.pi)) + 0.25) / 3.5
        if tp <= 1:
            o.append(f'<circle cx="{X(tp):.1f}" cy="{Y(f(tp)) - 6:.1f}" r="2.6" fill="{ORANGE}"/>')
    return "".join(o)


def p_spm(X, Y, rnd):
    """Statistical process monitoring: T² chart with control limit and one alarm."""
    o = [f'<line x1="{X(0):.1f}" y1="{Y(0.72):.1f}" x2="{X(1):.1f}" y2="{Y(0.72):.1f}" stroke="{ORANGE}" stroke-width="1.2" stroke-dasharray="4 3"/>']
    n = 18
    vals = [min(0.62, abs(rnd.gauss(0.25, 0.15))) for _ in range(n)]
    vals[13] = 0.92
    pts = [(X(k / (n - 1)), Y(v)) for k, v in enumerate(vals)]
    o.append(f'<path d="M' + " L".join(f"{x:.1f},{y:.1f}" for x, y in pts) + f'" fill="none" stroke="{WHITE}" stroke-opacity="0.35" stroke-width="1"/>')
    for k, (x, y) in enumerate(pts):
        o.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{3.2 if k == 13 else 2.2}" fill="{ORANGE if k == 13 else TEAL}"/>')
    return "".join(o)



# ---------------------------------------------------------------- page ----
def banner(width, height, mobile):
    if mobile:
        gx0, gx1, gy0, gy1 = 34, 566, 132, 298
        text = text_block(34, 34, True)
    else:
        gx0, gx1, gy0, gy1 = 570, 1166, 28, 228
        text = text_block(66, 66, False)
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
        f'width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" '
        f'aria-labelledby="title description"><title id="title">{TITLE}</title>'
        f'<desc id="description">{DESC}</desc>'
        f'<rect width="{width}" height="{height}" fill="{NAVY}"/>'
        f'{graphic(gx0, gx1, gy0, gy1)}{text}</svg>\n'
    )


if __name__ == "__main__":
    for name, (w, h, mobile) in {
        "header.svg": (1200, 256, False),
        "header-mobile.svg": (600, 318, True),
    }.items():
        with open(os.path.join(HERE, name), "w") as fh:
            fh.write(banner(w, h, mobile))
        print("wrote", name)
