"""U-landscape figure for any dataset: designs, Pareto front, level sets of a utility U.

numpy only (the AFS env has no matplotlib).  Runs where the data lives; writes
<out>/u-landscape.svg and <out>/u-landscape.json.  Point coordinates are rounded
to 0.1 px: the SVG is a rendered figure, not a data table.

    python u_landscape.py --spec specs/<dataset>.py --data <path on AFS> --out <dir on AFS>

A spec module defines (see specs/redoxmers.py):
    NAME, ATTRS, LABELS, DIRECTIONS ("min"/"max" per attribute)
    load(data_path) -> Y, float array (n, k)
    utility(Y) -> U, float array (n,), vectorised, U in [0, 1]
    PANEL_A = (i, j)            attribute indices for the x and y axes of panel a
    SLICE = {m: value}          fixed values of the other attributes for the level sets
    SLICE_NOTE = "d <= 25 nm"   shown in the panel-a title
    LEVELS = [0.3, 0.5, ...]    level sets to draw
"""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np

RED = (139, 26, 26)
GREY = "#9a9a9a"
GOLD = "#f2c200"


def load_spec(path):
    s = importlib.util.spec_from_file_location("ulspec", path)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def pareto_mask(Y, directions):
    """Non-dominated designs; O(n^2), fine up to ~2e4 designs."""
    Z = Y * np.array([1.0 if d == "min" else -1.0 for d in directions])
    keep = np.ones(len(Z), bool)
    for i in range(len(Z)):
        keep[i] = not (np.all(Z <= Z[i], 1) & np.any(Z < Z[i], 1)).any()
    return keep


def nice_ticks(lo, hi, n=5):
    span = hi - lo
    mag = 10 ** np.floor(np.log10(span / n))
    for m in (1, 2, 2.5, 5, 10):
        step = m * mag
        if span / step <= n:
            break
    ticks = np.arange(np.ceil(lo / step) * step, hi + 1e-9 * span, step)
    dec = max(0, int(-np.floor(np.log10(step))) + (1 if m == 2.5 else 0))
    return [float(t) for t in ticks], "{:.%df}" % dec


def contour_segments(xs, ys, Z, c):
    """Marching squares: list of 2-point segments where Z crosses level c."""
    segs = []
    for j in range(len(ys) - 1):
        for i in range(len(xs) - 1):
            z = (Z[j, i], Z[j, i + 1], Z[j + 1, i + 1], Z[j + 1, i])
            if not np.all(np.isfinite(z)):
                continue
            p = ((xs[i], ys[j]), (xs[i + 1], ys[j]), (xs[i + 1], ys[j + 1]), (xs[i], ys[j + 1]))
            pts = []
            for a, b in ((0, 1), (1, 2), (2, 3), (3, 0)):
                if (z[a] - c) * (z[b] - c) < 0:
                    t = (c - z[a]) / (z[b] - z[a])
                    pts.append((p[a][0] + t * (p[b][0] - p[a][0]), p[a][1] + t * (p[b][1] - p[a][1])))
            if len(pts) == 2:
                segs.append(pts)
            elif len(pts) == 4:
                segs += [pts[:2], pts[2:]]
    return segs


def cmap(v):
    v = float(np.clip(v, 0, 1))
    c = [round(255 + (r - 255) * v) for r in RED]
    return f"rgb({c[0]},{c[1]},{c[2]})"


def f(x):
    return f"{x:.1f}"


def esc(t):
    return t.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def star(cx, cy, r=9):
    p = []
    for k in range(10):
        a = -np.pi / 2 + k * np.pi / 5
        rr = r if k % 2 == 0 else r * 0.45
        p.append(f"{f(cx + rr * np.cos(a))},{f(cy + rr * np.sin(a))}")
    return f'<polygon points="{" ".join(p)}" fill="{GOLD}" stroke="black" stroke-width="0.8"/>'


def render(spec, Y, u, pf, top):
    S = []
    W, H = 1120, 470
    S.append(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
             'font-family="Helvetica, Arial, sans-serif" font-size="13">')
    S.append(f'<rect width="{W}" height="{H}" fill="white"/>')

    def axes(x0, y0, w, h, xlim, ylim, xt, yt, xlabel, ylabel, title):
        X = lambda v: x0 + (v - xlim[0]) / (xlim[1] - xlim[0]) * w
        Yp = lambda v: y0 + h - (v - ylim[0]) / (ylim[1] - ylim[0]) * h

        def frame():
            S.append(f'<line x1="{f(x0)}" y1="{f(y0+h)}" x2="{f(x0+w)}" y2="{f(y0+h)}" stroke="black"/>')
            S.append(f'<line x1="{f(x0)}" y1="{f(y0)}" x2="{f(x0)}" y2="{f(y0+h)}" stroke="black"/>')
            for t in xt[0]:
                S.append(f'<line x1="{f(X(t))}" y1="{f(y0+h)}" x2="{f(X(t))}" y2="{f(y0+h+5)}" stroke="black"/>')
                S.append(f'<text x="{f(X(t))}" y="{f(y0+h+19)}" text-anchor="middle" font-size="12">{xt[1].format(t)}</text>')
            for t in yt[0]:
                S.append(f'<line x1="{f(x0-5)}" y1="{f(Yp(t))}" x2="{f(x0)}" y2="{f(Yp(t))}" stroke="black"/>')
                S.append(f'<text x="{f(x0-8)}" y="{f(Yp(t)+4)}" text-anchor="end" font-size="12">{yt[1].format(t)}</text>')
            S.append(f'<text x="{f(x0+w/2)}" y="{f(y0+h+40)}" text-anchor="middle">{esc(xlabel)}</text>')
            S.append(f'<text transform="translate({f(x0-52)},{f(y0+h/2)}) rotate(-90)" text-anchor="middle">{esc(ylabel)}</text>')
            S.append(f'<text x="{f(x0-52)}" y="{f(y0-44)}" font-weight="bold" font-size="15">{esc(title)}</text>')
        return X, Yp, frame

    # ---- panel a: two attributes, level sets of U on a slice --------------------------------
    i, j = spec.PANEL_A
    pad = lambda v: (v.min() - 0.03 * np.ptp(v), v.max() + 0.03 * np.ptp(v))
    xlim, ylim = pad(Y[:, i]), pad(Y[:, j])
    X, Yp, frame = axes(90, 85, 520, 300, xlim, ylim, nice_ticks(*xlim), nice_ticks(*ylim),
                        spec.LABELS[i], spec.LABELS[j],
                        f"a  Designs and level sets of U (dashed, for {spec.SLICE_NOTE})")
    xs, ys = np.linspace(*xlim, 240), np.linspace(*ylim, 240)
    gx, gy = np.meshgrid(xs, ys)
    G = np.zeros((gx.size, Y.shape[1]))
    for m, v in spec.SLICE.items():
        G[:, m] = v
    G[:, i], G[:, j] = gx.ravel(), gy.ravel()
    Zg = np.asarray(spec.utility(G), float).reshape(gx.shape)
    for c in spec.LEVELS:
        segs = contour_segments(xs, ys, Zg, c)
        for a, b in segs:
            S.append(f'<line x1="{f(X(a[0]))}" y1="{f(Yp(a[1]))}" x2="{f(X(b[0]))}" y2="{f(Yp(b[1]))}" '
                     f'stroke="rgb{RED}" stroke-width="1.3" stroke-dasharray="5,3"/>')
        if segs:
            a = min((s[0] for s in segs), key=lambda q: (X(q[0]) - 0) ** 2 + (Yp(q[1]) - 85) ** 2 * 0.2)
            S.append(f'<text x="{f(X(a[0])+4)}" y="{f(Yp(a[1])-4)}" font-size="11" fill="rgb{RED}">U={c:g}</text>')
    for n in np.where(~pf)[0]:
        S.append(f'<circle cx="{f(X(Y[n,i]))}" cy="{f(Yp(Y[n,j]))}" r="1.7" fill="{GREY}" fill-opacity="0.55"/>')
    for n in np.where(pf)[0]:
        S.append(f'<circle cx="{f(X(Y[n,i]))}" cy="{f(Yp(Y[n,j]))}" r="3.6" fill="{cmap(u[n])}" stroke="black" stroke-width="0.8"/>')
    for n in top:
        S.append(star(X(Y[n, i]), Yp(Y[n, j])))
    frame()
    lx, ly = 100, 64
    S.append(f'<circle cx="{lx}" cy="{ly}" r="2" fill="{GREY}"/><text x="{lx+10}" y="{ly+4}" font-size="12">dominated</text>')
    S.append(f'<circle cx="{lx+105}" cy="{ly}" r="3.6" fill="{cmap(0.6)}" stroke="black" stroke-width="0.8"/>'
             f'<text x="{lx+115}" y="{ly+4}" font-size="12">Pareto-optimal (fill = U)</text>')
    S.append(star(lx + 305, ly, 7) + f'<text x="{lx+317}" y="{ly+4}" font-size="12">top 3 by U</text>')
    cbx, cby, cbh = 625, 85, 300
    for k in range(100):
        S.append(f'<rect x="{cbx}" y="{f(cby + cbh*(1-(k+1)/100))}" width="12" height="{f(cbh/100+0.5)}" fill="{cmap((k+0.5)/100)}"/>')
    S.append(f'<rect x="{cbx}" y="{cby}" width="12" height="{cbh}" fill="none" stroke="black" stroke-width="0.6"/>')
    for t in (0, 0.5, 1):
        S.append(f'<text x="{cbx+17}" y="{f(cby + cbh*(1-t) + 4)}" font-size="12">{t:g}</text>')
    S.append(f'<text x="{cbx}" y="{cby-8}" font-size="12">U</text>')

    # ---- panel b: U on the Pareto front, ranked ---------------------------------------------
    up = np.sort(u[pf])[::-1]
    m = len(up)
    step = max(1, int(np.ceil(m / 6 / 5)) * 5)
    xt = sorted(set([1] + list(range(step, m + 1, step)) + [m]))
    X2, Y2, frame2 = axes(745, 85, 340, 300, (0, m + 1), (0, 1.0), (xt, "{:.0f}"),
                          ([0, 0.25, 0.5, 0.75, 1.0], "{:.2f}"),
                          "Pareto-optimal designs, ranked by U", "U", f"b  U on the Pareto front (n = {m})")
    bw = 340 / (m + 1) * 0.75
    for k, v in enumerate(up, 1):
        S.append(f'<rect x="{f(X2(k)-bw/2)}" y="{f(Y2(v))}" width="{f(bw)}" height="{f(Y2(0)-Y2(v))}" fill="rgb{RED}"/>')
    umax = float(u.max())
    S.append(f'<line x1="{f(X2(0))}" y1="{f(Y2(umax))}" x2="{f(X2(m+1))}" y2="{f(Y2(umax))}" stroke="black" stroke-dasharray="3,3"/>')
    S.append(f'<text x="{f(X2(m+1)-2)}" y="{f(Y2(umax)-5)}" text-anchor="end" font-size="11">max U = {umax:.3f}</text>')
    frame2()
    S.append("</svg>")
    return "\n".join(S)


def summary(spec, Y, u, pf, top):
    umax = u.max()
    q = lambda a: {k: float(np.quantile(a, p)) for k, p in
                   [("min", 0), ("q25", .25), ("median", .5), ("q75", .75), ("max", 1)]}
    deltas = (0.01, 0.02, 0.05, 0.1, 0.2)
    return {"dataset": spec.NAME, "n": int(len(Y)), "k": int(Y.shape[1]), "attributes": list(spec.ATTRS),
            "directions": list(spec.DIRECTIONS), "n_pareto": int(pf.sum()), "u_max": float(umax),
            "u_pareto": q(u[pf]), "u_all": q(u), "top3_on_pareto": [bool(pf[n]) for n in top],
            "pareto_within": {str(d): int((u[pf] >= umax - d).sum()) for d in deltas},
            "all_within": {str(d): int((u >= umax - d).sum()) for d in deltas},
            "pareto_frac_below_half_max": float((u[pf] < umax / 2).mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    spec = load_spec(a.spec)
    Y = np.asarray(spec.load(a.data), float)
    u = np.asarray(spec.utility(Y), float)
    assert Y.ndim == 2 and len(u) == len(Y) and np.all(np.isfinite(u)), "spec.load / spec.utility shape or NaN"
    pf = pareto_mask(Y, spec.DIRECTIONS)
    top = np.argsort(-u, kind="stable")[:3]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "u-landscape.svg").write_text(render(spec, Y, u, pf, top), encoding="utf-8")
    res = summary(spec, Y, u, pf, top)
    (out / "u-landscape.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
