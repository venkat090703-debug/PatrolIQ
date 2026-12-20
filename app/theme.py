"""SPD (States Patrol Delta) visual system: one colour theme per page, generated SVG background art and the CSS that ties them together.

Every page gets its own hue (Home blue, Hotspots red, Temporal yellow, Patrol green, Pattern Explorer pink,
Model Performance grey) on a deep, near-black base, so the chart colours (validated against each page's card
surface) stay readable everywhere. Background art is drawn as SVG at very low opacity; where it shows data it is
the app's real data (hexbin of crime locations, the weekday x hour grid, real t-SNE points, the real silhouette).
"""
from __future__ import annotations

import math
from urllib.parse import quote

import numpy as np

GOLD, RED = "#f2c14e", "#ff6b6b"

THEMES: dict[str, dict] = {
    "blue": dict(acc="#4f9dff", acc2="#9dc8f7", glow="#1f5fd6", deep="#0a1a44", base="#030817", surface="#0c1a38",
                 on="#ffffff", ramp=["#0f2a5c", "#1757ac", "#2370cd", "#338ced", "#6aabf1", "#9dc8f7", "#cce3fd"]),
    "red": dict(acc="#ff5d5d", acc2="#ffa3a3", glow="#c81e2d", deep="#3a0a10", base="#0c0204", surface="#1e0a0d",
                on="#ffffff", ramp=["#3d0b10", "#6e111a", "#a31822", "#d42c31", "#f2595a", "#fb8f8d", "#fdc8c5"]),
    "yellow": dict(acc="#ffc83d", acc2="#ffe28a", glow="#d6960a", deep="#3a2a06", base="#0c0802", surface="#1d1607",
                   on="#1f1400", ramp=["#3a2a05", "#6b4c06", "#9b6d07", "#c99108", "#eeb21b", "#f8cf5f", "#fde8a8"]),
    "green": dict(acc="#34d399", acc2="#8ef0c4", glow="#059669", deep="#06301f", base="#020b06", surface="#0a1c14",
                  on="#03200f", ramp=["#06301f", "#0a5236", "#0e7a4f", "#14a06a", "#34c98a", "#7fe3b5", "#c4f5dd"]),
    "pink": dict(acc="#ff6eb4", acc2="#ffb3d9", glow="#db2777", deep="#3a0824", base="#0d0208", surface="#1f0a16",
                 on="#2a0619", ramp=["#3d0a26", "#6e1043", "#a3175f", "#d42a7e", "#f25a9f", "#fb93c2", "#fdc9e1"]),
    "grey": dict(acc="#c3ccd9", acc2="#e6ebf2", glow="#64748b", deep="#23272f", base="#08090c", surface="#16181d",
                 on="#111317", ramp=["#1f242c", "#353c48", "#4f5868", "#6b7587", "#8d97a8", "#b4bcc9", "#dde2ea"]),
}


def rgb(h: str) -> str:
    return ",".join(str(int(h[i:i + 2], 16)) for i in (1, 3, 5))


def data_uri(svg: str) -> str:
    return "data:image/svg+xml;charset=utf-8," + quote(svg, safe="")


def _svg(w: int, h: int, body: str, fade: bool = True) -> str:
    """SVG document; `fade` softens the edges with a radial mask so the art melts into the page."""
    if fade:
        body = (f'<defs><radialGradient id="f" cx=".5" cy=".5" r=".5"><stop offset=".55" stop-color="#fff"/>'
                f'<stop offset="1" stop-color="#fff" stop-opacity="0"/></radialGradient>'
                f'<mask id="m"><rect width="{w}" height="{h}" fill="url(#f)"/></mask></defs><g mask="url(#m)">{body}</g>')
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" fill="none">{body}</svg>'


def _pt(cx, cy, r, deg):
    a = math.radians(deg - 90)
    return cx + r * math.cos(a), cy + r * math.sin(a)


MONO = "font-family=\"JetBrains Mono,monospace\""


# --------------------------------------------------------------------------------- blue: radar + city grid
def art_radar(c: str, c2: str) -> str:
    b = []
    for r in (90, 160, 230, 300, 370):
        b.append(f'<circle cx="400" cy="400" r="{r}" stroke="{c}" stroke-opacity="{.26 if r == 370 else .14}" '
                 f'stroke-width="{1.6 if r == 370 else 1.1}"/>')
    b.append(f'<path d="M30 400H770M400 30V770" stroke="{c}" stroke-opacity=".16"/>')
    b.append(f'<path d="M138 138 662 662M662 138 138 662" stroke="{c}" stroke-opacity=".08" stroke-dasharray="4 8"/>')
    for deg in range(0, 360, 5):
        ln = 18 if deg % 30 == 0 else 8
        x1, y1 = _pt(400, 400, 370, deg)
        x2, y2 = _pt(400, 400, 370 - ln, deg)
        b.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{c}" stroke-opacity=".3"/>')
    for deg in (0, 90, 180):  # 270 would sit behind the Home title
        x, y = _pt(400, 400, 392, deg)
        b.append(f'<text x="{x:.0f}" y="{y + 5:.0f}" text-anchor="middle" font-size="13" {MONO} fill="{c2}" '
                 f'fill-opacity=".45">{deg:03d}</text>')
    for r, deg, col in ((150, 40, RED), (262, 118, GOLD), (210, 215, c2), (322, 300, RED), (112, 282, GOLD)):
        x, y = _pt(400, 400, r, deg)
        b.append(f'<circle cx="{x:.0f}" cy="{y:.0f}" r="5" fill="{col}" fill-opacity=".8"/>'
                 f'<circle cx="{x:.0f}" cy="{y:.0f}" r="15" stroke="{col}" stroke-opacity=".35"/>')
    return _svg(800, 800, "".join(b), fade=False)


def art_city(c: str, c2: str) -> str:
    rng = np.random.default_rng(7)
    w, h = 760, 560
    xs = np.cumsum(rng.integers(30, 70, 20))
    ys = np.cumsum(rng.integers(30, 64, 14))
    b = []
    for i, x in enumerate(xs[xs < w]):
        major = i % 4 == 0
        b.append(f'<path d="M{x} 0V{h}" stroke="{c}" stroke-opacity="{.22 if major else .1}" '
                 f'stroke-width="{2 if major else 1}"/>')
    for i, y in enumerate(ys[ys < h]):
        major = i % 4 == 1
        b.append(f'<path d="M0 {y}H{w}" stroke="{c}" stroke-opacity="{.22 if major else .1}" '
                 f'stroke-width="{2 if major else 1}"/>')
    b.append(f'<path d="M0 520 L700 40M120 560 L760 160" stroke="{c}" stroke-opacity=".22" stroke-width="2.5"/>')
    b.append(f'<path d="M0 300C150 280 210 360 330 330S520 250 760 290" stroke="{c2}" stroke-opacity=".22" '
             f'stroke-width="7" stroke-linecap="round"/>')
    for _ in range(14):
        x, y = rng.choice(xs[xs < w]), rng.choice(ys[ys < h])
        col = RED if rng.random() < .35 else GOLD if rng.random() < .5 else c2
        b.append(f'<circle cx="{x}" cy="{y}" r="4" fill="{col}" fill-opacity=".7"/>'
                 f'<circle cx="{x}" cy="{y}" r="11" stroke="{col}" stroke-opacity=".3"/>')
    return _svg(w, h, "".join(b))


# ------------------------------------------------------------------------------ red: heat contours + hexbin
def art_contours(c: str, c2: str) -> str:
    rng = np.random.default_rng(3)
    b = []
    for cx, cy, s in ((330, 370, 1.0), (575, 520, .7), (540, 215, .55)):
        ph = rng.uniform(0, 6.28, 3)
        for k in range(8):
            R = 250 * s * (1 - k / 9)
            th = np.linspace(0, 2 * np.pi, 140)
            r = R * (1 + .10 * np.sin(3 * th + ph[0]) + .06 * np.sin(5 * th + ph[1]) + .04 * np.sin(2 * th + ph[2]))
            pts = " ".join(f"{cx + a:.1f},{cy + bb:.1f}" for a, bb in zip(r * np.cos(th), r * np.sin(th)))
            fill = f'fill="{c}" fill-opacity=".10"' if k == 7 else ""
            b.append(f'<polygon points="{pts}" stroke="{c}" stroke-opacity="{.10 + .045 * k:.2f}" '
                     f'stroke-width="1.3" {fill}/>')
        b.append(f'<g transform="translate({cx},{cy - 6})"><path d="M0-30C-13-30-20-21-20-11C-20 3 0 20 0 20S20 3 20-11'
                 f'C20-21 13-30 0-30Z" fill="{c}" fill-opacity=".35" stroke="{c2}" stroke-opacity=".6"/>'
                 f'<circle cy="-12" r="6" fill="{c2}" fill-opacity=".7"/></g>')
    return _svg(800, 760, "".join(b))


def art_hexbin(lat, lon, c: str, c2: str) -> str:
    """Hexbin of real crime locations (north up)."""
    w, h, s = 600, 680, 13.0
    x = (np.asarray(lon) + 87.95) / .45 * (w - 40) + 20
    y = (42.03 - np.asarray(lat)) / .43 * (h - 40) + 20
    dx, dy = s * math.sqrt(3), s * 1.5
    row = np.round(y / dy).astype(int)
    col = np.round((x - (row % 2) * dx / 2) / dx).astype(int)
    keys, counts = np.unique(np.stack([row, col], 1), axis=0, return_counts=True)
    v = np.log1p(counts) / np.log1p(counts.max())
    hexagon = " ".join(f"{s * math.cos(math.radians(a + 30)):.1f},{s * math.sin(math.radians(a + 30)):.1f}"
                       for a in range(0, 360, 60))
    b = [f'<defs><polygon id="h" points="{hexagon}"/></defs>']
    for (r, q), val in zip(keys, v):
        cx, cy = q * dx + (r % 2) * dx / 2, r * dy
        b.append(f'<use href="#h" x="{cx:.1f}" y="{cy:.1f}" fill="{c}" fill-opacity="{.03 + .42 * val:.2f}" '
                 f'stroke="{c2}" stroke-opacity=".10"/>')
    return _svg(w, h, "".join(b), fade=False)


# --------------------------------------------------------------------------------- yellow: clock + week grid
def art_clock(c: str, c2: str, peak: tuple[int, int] = (18, 23)) -> str:
    C, b = 450, []
    b.append(f'<circle cx="{C}" cy="{C}" r="380" stroke="{c}" stroke-opacity=".3" stroke-width="2"/>')
    b.append(f'<circle cx="{C}" cy="{C}" r="300" stroke="{c}" stroke-opacity=".12"/>')
    b.append(f'<circle cx="{C}" cy="{C}" r="200" stroke="{c}" stroke-opacity=".08" stroke-dasharray="3 9"/>')
    for i in range(96):
        deg = i * 3.75
        ln = 34 if i % 24 == 0 else 20 if i % 4 == 0 else 8
        x1, y1 = _pt(C, C, 380, deg)
        x2, y2 = _pt(C, C, 380 - ln, deg)
        b.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{c}" '
                 f'stroke-opacity="{.45 if i % 4 == 0 else .2}" stroke-width="{2 if i % 24 == 0 else 1}"/>')
    for hr in range(0, 24, 3):
        x, y = _pt(C, C, 320, hr * 15)
        b.append(f'<text x="{x:.0f}" y="{y + 6:.0f}" text-anchor="middle" font-size="{20 if hr % 6 == 0 else 13}" '
                 f'{MONO} fill="{c2}" fill-opacity="{.5 if hr % 6 == 0 else .3}">{hr:02d}</text>')
    a0, a1 = peak[0] * 15, (peak[1] + 1) * 15
    (x0, y0), (x1, y1) = _pt(C, C, 410, a0), _pt(C, C, 410, a1)
    b.append(f'<path d="M{x0:.1f} {y0:.1f}A410 410 0 0 1 {x1:.1f} {y1:.1f}" stroke="{c}" stroke-opacity=".5" '
             f'stroke-width="12" stroke-linecap="round"/>')
    for deg, ln, wd in ((peak[0] * 15 + 30, 190, 7), (300, 270, 3)):
        x, y = _pt(C, C, ln, deg)
        b.append(f'<line x1="{C}" y1="{C}" x2="{x:.0f}" y2="{y:.0f}" stroke="{c2}" stroke-opacity=".35" '
                 f'stroke-width="{wd}" stroke-linecap="round"/>')
    b.append(f'<circle cx="{C}" cy="{C}" r="9" fill="{c}" fill-opacity=".6"/>')
    for i in range(36):  # sun rays
        x1, y1 = _pt(C, C, 425, i * 10)
        x2, y2 = _pt(C, C, 440 if i % 3 else 448, i * 10)
        b.append(f'<line x1="{x1:.0f}" y1="{y1:.0f}" x2="{x2:.0f}" y2="{y2:.0f}" stroke="{c}" stroke-opacity=".25"/>')
    return _svg(900, 900, "".join(b), fade=False)


def art_week_grid(values, c: str, c2: str) -> str:
    """Real weekday x hour crime counts as a faint tile grid."""
    v = np.asarray(values, dtype=float)
    v = (v - np.nanmin(v)) / max(np.nanmax(v) - np.nanmin(v), 1e-9)
    cell, gap, ox, oy = 22, 5, 58, 30
    b = []
    for d, lab in enumerate(["MON", "TUE", "WED", "THU", "FRI", "SAT", "SUN"]):
        b.append(f'<text x="{ox - 10}" y="{oy + d * (cell + gap) + 16}" text-anchor="end" font-size="11" {MONO} '
                 f'fill="{c2}" fill-opacity=".4">{lab}</text>')
        for hr in range(v.shape[1]):
            val = 0 if np.isnan(v[d, hr]) else v[d, hr]
            b.append(f'<rect x="{ox + hr * (cell + gap)}" y="{oy + d * (cell + gap)}" width="{cell}" height="{cell}" '
                     f'rx="5" fill="{c}" fill-opacity="{.04 + .5 * val:.2f}"/>')
    for hr in range(0, 24, 6):
        b.append(f'<text x="{ox + hr * (cell + gap) + 11}" y="{oy + 7 * (cell + gap) + 14}" text-anchor="middle" '
                 f'font-size="11" {MONO} fill="{c2}" fill-opacity=".4">{hr:02d}</text>')
    return _svg(ox + 24 * (cell + gap) + 10, oy + 7 * (cell + gap) + 30, "".join(b), fade=False)


# ---------------------------------------------------------------------------- green: patrol route + compass
def art_route(c: str, c2: str) -> str:
    w, h, g = 800, 700, 70
    b = []
    for x in range(0, w + 1, g):
        b.append(f'<path d="M{x} 0V{h}" stroke="{c}" stroke-opacity="{.18 if x % (g * 3) == 0 else .08}"/>')
    for y in range(0, h + 1, g):
        b.append(f'<path d="M0 {y}H{w}" stroke="{c}" stroke-opacity="{.18 if y % (g * 3) == 0 else .08}"/>')
    route = [(140, 560), (140, 350), (350, 350), (350, 140), (630, 140), (630, 420), (490, 420), (490, 560), (140, 560)]
    d = "M" + " L".join(f"{x} {y}" for x, y in route)
    b.append(f'<path d="{d}" stroke="{c}" stroke-opacity=".18" stroke-width="16" stroke-linejoin="round"/>')
    b.append(f'<path d="{d}" stroke="{c2}" stroke-opacity=".6" stroke-width="3.5" stroke-dasharray="14 12" '
             f'stroke-linejoin="round"/>')
    for i, (x, y) in enumerate(route[:-1]):
        b.append(f'<circle cx="{x}" cy="{y}" r="11" fill="#020b06" stroke="{c}" stroke-opacity=".75" stroke-width="3"/>'
                 f'<text x="{x + 18}" y="{y - 14}" font-size="13" {MONO} fill="{c2}" fill-opacity=".55">P{i + 1}</text>')
    b.append(f'<path d="M630 270l-16 30h32z" fill="{GOLD}" fill-opacity=".7"/>')
    return _svg(w, h, "".join(b))


def art_compass(c: str, c2: str) -> str:
    C, b = 260, []
    for r, o in ((240, .3), (200, .14), (120, .1)):
        b.append(f'<circle cx="{C}" cy="{C}" r="{r}" stroke="{c}" stroke-opacity="{o}" stroke-width="1.4"/>')
    for deg in range(0, 360, 10):
        x1, y1 = _pt(C, C, 240, deg)
        x2, y2 = _pt(C, C, 240 - (16 if deg % 90 == 0 else 7), deg)
        b.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{c}" stroke-opacity=".4"/>')
    star = []
    for i in range(16):
        r = 190 if i % 4 == 0 else 70 if i % 2 == 0 else 34
        star.append("%.1f,%.1f" % _pt(C, C, r, i * 22.5))
    b.append(f'<polygon points="{" ".join(star)}" fill="{c}" fill-opacity=".10" stroke="{c2}" stroke-opacity=".45"/>')
    for lab, deg in (("N", 0), ("E", 90), ("S", 180), ("W", 270)):
        x, y = _pt(C, C, 222, deg)
        b.append(f'<text x="{x:.0f}" y="{y + 6:.0f}" text-anchor="middle" font-size="18" {MONO} fill="{c2}" '
                 f'fill-opacity=".6">{lab}</text>')
    return _svg(520, 520, "".join(b), fade=False)


# --------------------------------------------------------------------------- pink: constellation + PCA axes
def art_constellation(xy, c: str, c2: str) -> str:
    """Real t-SNE coordinates drawn as a star map with nearest-neighbour links."""
    p = np.asarray(xy, dtype=float)
    p = (p - p.min(0)) / np.ptp(p, 0).clip(1e-9) * 700 + 50
    b = []
    sub = p[:140]
    dist = ((sub[:, None] - sub[None]) ** 2).sum(-1)
    np.fill_diagonal(dist, np.inf)
    for i, j in enumerate(dist.argmin(1)):
        if dist[i, j] < 60 ** 2:
            b.append(f'<line x1="{sub[i, 0]:.0f}" y1="{sub[i, 1]:.0f}" x2="{sub[j, 0]:.0f}" y2="{sub[j, 1]:.0f}" '
                     f'stroke="{c2}" stroke-opacity=".22"/>')
    for k, (x, y) in enumerate(p):
        big = k % 37 == 0
        b.append(f'<circle cx="{x:.0f}" cy="{y:.0f}" r="{3.6 if big else 1.8}" fill="{c2 if big else c}" '
                 f'fill-opacity="{.75 if big else .4}"/>')
        if big:
            b.append(f'<circle cx="{x:.0f}" cy="{y:.0f}" r="11" stroke="{c}" stroke-opacity=".3"/>')
    return _svg(800, 800, "".join(b))


def art_axes(c: str, c2: str) -> str:
    b = [f'<defs><marker id="a" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" '
         f'orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" fill="{c2}" fill-opacity=".6"/></marker></defs>']
    o = (220, 380)
    for (x, y), lab in (((560, 380), "PC1"), ((220, 50), "PC2"), ((50, 550), "PC3")):
        b.append(f'<line x1="{o[0]}" y1="{o[1]}" x2="{x}" y2="{y}" stroke="{c2}" stroke-opacity=".45" '
                 f'stroke-width="2" marker-end="url(#a)"/>'
                 f'<text x="{x + (12 if x > 300 else -8)}" y="{y + (-10 if y < 100 else 22)}" font-size="16" {MONO} '
                 f'fill="{c2}" fill-opacity=".55">{lab}</text>')
    for rx, ry, rot, op in ((150, 60, -20, .35), (105, 42, -20, .22), (60, 24, -20, .15), (90, 50, 35, .2)):
        b.append(f'<ellipse cx="360" cy="250" rx="{rx}" ry="{ry}" transform="rotate({rot} 360 250)" stroke="{c}" '
                 f'stroke-opacity="{op}" stroke-width="1.5" stroke-dasharray="{"" if op > .2 else "4 6"}"/>')
    return _svg(620, 620, "".join(b), fade=False)


# ------------------------------------------------------------------------------- grey: circuit + gauge
def art_circuit(c: str, c2: str) -> str:
    rng = np.random.default_rng(11)
    w, h, g = 800, 700, 20
    b = [f'<rect x="300" y="270" width="200" height="140" rx="10" stroke="{c}" stroke-opacity=".35" stroke-width="2"/>',
         f'<rect x="330" y="300" width="140" height="80" rx="6" stroke="{c}" stroke-opacity=".2"/>',
         f'<text x="400" y="346" text-anchor="middle" font-size="16" {MONO} fill="{c2}" fill-opacity=".45">ML-CORE</text>']
    for i in range(9):  # pins
        x = 312 + i * 22
        b.append(f'<path d="M{x} 270v-14M{x} 410v14" stroke="{c}" stroke-opacity=".3" stroke-width="2"/>')
    for _ in range(26):
        x, y = rng.integers(1, w // g) * g, rng.integers(1, h // g) * g
        pts = [(x, y)]
        for k in range(rng.integers(2, 5)):
            x, y = pts[-1]
            if k % 2 == 0:
                x = int(np.clip(x + rng.integers(-8, 9) * g, g, w - g))
            else:
                y = int(np.clip(y + rng.integers(-8, 9) * g, g, h - g))
            pts.append((x, y))
        d = "M" + " L".join(f"{a} {bb}" for a, bb in pts)
        b.append(f'<path d="{d}" stroke="{c}" stroke-opacity=".2" stroke-width="2" stroke-linejoin="round"/>')
        for a, bb in (pts[0], pts[-1]):
            b.append(f'<circle cx="{a}" cy="{bb}" r="5" stroke="{c2}" stroke-opacity=".4" stroke-width="2"/>')
    return _svg(w, h, "".join(b))


def art_gauge(value: float, c: str, c2: str, label: str = "SILHOUETTE") -> str:
    C, R, b = (300, 300), 230, []

    def arc(v0, v1, r):
        (x0, y0), (x1, y1) = _pt(*C, r, -90 + 180 * v0), _pt(*C, r, -90 + 180 * v1)
        return f"M{x0:.1f} {y0:.1f}A{r} {r} 0 0 1 {x1:.1f} {y1:.1f}"

    b.append(f'<path d="{arc(0, 1, R)}" stroke="{c}" stroke-opacity=".12" stroke-width="22" stroke-linecap="round"/>')
    b.append(f'<path d="{arc(0, value, R)}" stroke="{c}" stroke-opacity=".4" stroke-width="22" stroke-linecap="round"/>')
    for i in range(11):
        v = i / 10
        x1, y1 = _pt(*C, R - 26, -90 + 180 * v)
        x2, y2 = _pt(*C, R - 40, -90 + 180 * v)
        tx, ty = _pt(*C, R - 62, -90 + 180 * v)
        b.append(f'<line x1="{x1:.0f}" y1="{y1:.0f}" x2="{x2:.0f}" y2="{y2:.0f}" stroke="{c}" stroke-opacity=".4"/>')
        if i % 2 == 0:
            b.append(f'<text x="{tx:.0f}" y="{ty + 5:.0f}" text-anchor="middle" font-size="13" {MONO} fill="{c2}" '
                     f'fill-opacity=".45">{v:.1f}</text>')
    nx, ny = _pt(*C, R - 50, -90 + 180 * value)
    b.append(f'<line x1="{C[0]}" y1="{C[1]}" x2="{nx:.0f}" y2="{ny:.0f}" stroke="{c2}" stroke-opacity=".55" '
             f'stroke-width="4" stroke-linecap="round"/><circle cx="{C[0]}" cy="{C[1]}" r="10" fill="{c}" '
             f'fill-opacity=".5"/>')
    b.append(f'<text x="{C[0]}" y="{C[1] + 48}" text-anchor="middle" font-size="16" {MONO} fill="{c2}" '
             f'fill-opacity=".5">{label} {value:.3f}</text>')
    return _svg(600, 380, "".join(b), fade=False)


# ------------------------------------------------------------------------------------------------- CSS
FONTS = ("@import url('https://fonts.googleapis.com/css2?family=Chakra+Petch:wght@500;600;700"
         "&family=JetBrains+Mono:wght@400;600&family=Space+Grotesk:wght@400;500;600;700&display=swap');")

BASE_CSS = """
:root { --ink:#e8eef9; --ink-2:#a9b6c8; --gold:#f2c14e; --red:#ff6b6b; --gap:18px; --radius:16px;
  --display:'Chakra Petch','Segoe UI',sans-serif; --body:'Space Grotesk','Segoe UI',sans-serif;
  --mono:'JetBrains Mono',Consolas,monospace; }
.stApp { background-attachment: fixed !important; }
.stApp, .stMarkdown, .stMarkdown p, li, label, input, textarea { font-family: var(--body); }
[data-testid="stIconMaterial"] { font-family: 'Material Symbols Rounded' !important; }
h1, h2, h3, h4 { font-family: var(--display) !important; letter-spacing:.01em; }
::selection { background: rgba(var(--acc-rgb),.35); }
a { color: var(--acc-2); }

[data-testid="stHeader"] { background: rgba(var(--base-rgb),.72); backdrop-filter: blur(16px);
  border-bottom: 1px solid rgba(var(--acc-rgb),.22); }
[data-testid="stTopNavLink"] { border-radius:10px; transition: background .15s ease; }
[data-testid="stTopNavLink"] span { font-family: var(--display); font-weight:600; letter-spacing:.05em;
  text-transform: uppercase; font-size:.84rem; }
[data-testid="stTopNavLink"]:hover { background: rgba(var(--acc-rgb),.10); }
[data-testid="stTopNavLink"][aria-current="page"] { background: rgba(var(--acc-rgb),.16);
  box-shadow: inset 0 -2px 0 var(--acc); }
[data-testid="stTopNavLink"][aria-current="page"] span { color: var(--acc-2) !important; }

.block-container { padding-top: 5.2rem; padding-bottom: 3rem; max-width: 1320px; position: relative; z-index: 1;
  counter-reset: sec; }
[data-testid="stVerticalBlock"] { gap: var(--gap); }
/* Streamlit pulls every markdown block up by 16px; the app's own HTML blocks use the regular gap instead */
[data-testid="stMarkdownContainer"]:has(> .piq-hero, > .piq-sec, > .piq-stats, > .piq-grid, > .piq-note, > .piq-home,
  > .piq-foot, > .piq-result, > .piq-nav, > .piq-sweep, > .piq-about) { margin-bottom: 0 !important; }
[data-testid="stHorizontalBlock"] { gap: var(--gap) !important; }

/* ---------- page transition ---------- */
/* 1. a curtain in the page's colour wipes downward behind a scanning line (plays once per page: it is part of the
      page's style block, which is only re-created when the page changes) */
.piq-curtain { position:fixed; inset:0; z-index:999990; pointer-events:none;
  background: radial-gradient(900px 520px at 50% 42%, rgba(var(--glow-rgb),.55), transparent 70%), rgb(var(--base-rgb));
  animation: piq-curtain .75s cubic-bezier(.65,0,.35,1) .05s both; }
.piq-curtain i { position:absolute; left:0; right:0; top:0; height:2px;
  background: linear-gradient(90deg, transparent, var(--acc-2), var(--acc), var(--acc-2), transparent);
  box-shadow: 0 0 22px 5px rgba(var(--acc-rgb),.65); animation: piq-scan .75s cubic-bezier(.65,0,.35,1) .05s both; }
@keyframes piq-curtain { 0% { clip-path: inset(0 0 0 0); } 100% { clip-path: inset(100% 0 0 0); visibility: hidden; } }
@keyframes piq-scan { 0% { top: 0; opacity: 1; } 90% { opacity: 1; } 100% { top: 100%; opacity: 0; } }
/* 2. the page's blocks rise in one after another (the first block holds the curtain: it must not move) */
@keyframes piq-rise { from { opacity: 0; transform: translateY(18px); } to { opacity: 1; transform: none; } }
[data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"] > * {
  animation: piq-rise .6s cubic-bezier(.2,.75,.25,1) both; animation-delay: .62s; }
[data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"] > :first-child { animation: none; }
[data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"] > :nth-child(2) { animation-delay: 0.18s; }
[data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"] > :nth-child(3) { animation-delay: 0.23s; }
[data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"] > :nth-child(4) { animation-delay: 0.28s; }
[data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"] > :nth-child(5) { animation-delay: 0.33s; }
[data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"] > :nth-child(6) { animation-delay: 0.38s; }
[data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"] > :nth-child(7) { animation-delay: 0.43s; }
[data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"] > :nth-child(8) { animation-delay: 0.48s; }
[data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"] > :nth-child(9) { animation-delay: 0.53s; }
[data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"] > :nth-child(10) { animation-delay: 0.58s; }
[data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"] > :nth-child(11) { animation-delay: 0.63s; }
@media (prefers-reduced-motion: reduce) {
  .piq-curtain { display: none; }
  [data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"] > * { animation: none !important; } }

/* ---------- app name: a larger logo in the top bar ---------- */
[data-testid="stHeaderLogo"] { height: 46px !important; max-height: none !important; }
[data-testid="stLogoLink"] { height: auto !important; }

/* ---------- surfaces: every chart, table, image and panel is the same card ---------- */
[data-testid="stPlotlyChart"], [data-testid="stDataFrame"], [data-testid="stImage"], [class*="st-key-panel"],
[data-testid="stExpander"] details, .piq-stat, .piq-card {
  background: rgba(var(--surface-rgb),.88); border: 1px solid rgba(var(--acc-rgb),.18);
  border-radius: var(--radius); box-shadow: 0 18px 40px -26px rgba(0,0,0,.95); }
[data-testid="stPlotlyChart"] { padding: 0; overflow: hidden; }  /* Streamlit fixes the box height to the chart: no padding, or the chart bottom is clipped */
[data-testid="stImage"] { padding: 12px; }
[class*="st-key-panel"] { padding: 18px 20px; }
[data-testid="stExpander"] details summary p { font-family: var(--display); font-weight:600; letter-spacing:.02em; }
[data-testid="stWidgetLabel"] p { font-family: var(--mono); font-size:.72rem !important; text-transform:uppercase;
  letter-spacing:.1em; color: var(--ink-2) !important; }

/* ---------- hero ---------- */
.piq-hero { position:relative; overflow:hidden; display:grid; grid-template-columns: minmax(0,1fr) auto; gap:28px;
  align-items:center; padding: 30px 36px; border-radius: calc(var(--radius) + 6px); min-height: 168px;
  border: 1px solid rgba(var(--acc-rgb),.35);
  background: linear-gradient(115deg, rgba(var(--glow-rgb),.62) 0%, rgba(var(--deep-rgb),.92) 52%,
              rgba(var(--base-rgb),.96) 100%);
  box-shadow: 0 26px 60px -30px rgba(var(--glow-rgb),.75), inset 0 1px 0 rgba(255,255,255,.08); }
.piq-hero::after { content:""; position:absolute; inset:0; pointer-events:none;
  background-image: linear-gradient(rgba(255,255,255,.035) 1px, transparent 1px),
                    linear-gradient(90deg, rgba(255,255,255,.035) 1px, transparent 1px);
  background-size: 30px 30px; mask-image: linear-gradient(90deg, transparent 20%, #000 75%); }
.piq-hero .txt { position:relative; z-index:1; }
.piq-hero .eyebrow { display:inline-flex; align-items:center; gap:10px; font-family: var(--mono); font-size:.72rem;
  font-weight:600; letter-spacing:.2em; text-transform:uppercase; color: var(--acc-2); }
.piq-hero h1 { margin:.45rem 0 .35rem; padding:0; font-size:2.5rem; font-weight:700; color:#fff; line-height:1.08; }
.piq-hero h1 .acc { background: linear-gradient(90deg, var(--acc-2), var(--acc)); -webkit-background-clip:text;
  background-clip:text; color:transparent; }
.piq-hero p { margin:0; color:#d7deea; max-width: 760px; font-size:1rem; line-height:1.55; }
.piq-hero .chips { display:flex; flex-wrap:wrap; gap:10px; margin-top:16px; }
.piq-chip { display:inline-flex; align-items:center; gap:7px; padding:6px 12px; border-radius:999px;
  font-family: var(--mono); font-size:.72rem; font-weight:600; letter-spacing:.04em; color: var(--ink);
  background: rgba(255,255,255,.07); border:1px solid rgba(var(--acc-rgb),.35); }
.piq-chip svg { color: var(--acc-2); }
.piq-hero .badge { position:relative; z-index:1; width:132px; height:132px; display:flex; align-items:center;
  justify-content:center; }
.piq-hero .badge .ring { position:absolute; inset:0; border-radius:50%; border:2px dashed rgba(var(--acc-rgb),.55);
  animation: piq-spin 26s linear infinite; }
.piq-hero .badge .ring2 { position:absolute; inset:16px; border-radius:50%; border:1px solid rgba(var(--acc-rgb),.35); }
.piq-hero .badge .core { width:72px; height:72px; border-radius:22px; display:flex; align-items:center;
  justify-content:center; color: var(--on);
  background: linear-gradient(135deg, var(--acc-2), var(--acc) 45%, var(--glow));
  box-shadow: 0 14px 34px -10px rgba(var(--acc-rgb),.9); }
.piq-hero .c { display:none; }
.piq-hero .bar { display:none; }
.piq-dot { width:8px; height:8px; border-radius:50%; background: var(--red); display:inline-block;
  animation: piq-pulse 1.8s infinite; }
@keyframes piq-pulse { 0% { box-shadow:0 0 0 0 rgba(255,107,107,.7);} 70% { box-shadow:0 0 0 9px rgba(255,107,107,0);}
  100% { box-shadow:0 0 0 0 rgba(255,107,107,0);} }
@keyframes piq-spin { to { transform: rotate(360deg); } }

/* ---------- section header ---------- */
.piq-sec { display:flex; align-items:center; gap:14px; margin-top: 14px; counter-increment: sec; }
.piq-sec .ico { flex:none; width:42px; height:42px; border-radius:12px; display:flex; align-items:center;
  justify-content:center; color: var(--on); background: linear-gradient(135deg, var(--acc), var(--glow));
  box-shadow: 0 10px 22px -10px rgba(var(--acc-rgb),.9); }
.piq-sec .t { flex: none; max-width: 70%; }
.piq-sec h3 { margin:0 !important; padding:0 !important; font-size:1.3rem; font-weight:700; color:#fff !important; }
.piq-sec h3::before { content: counter(sec, decimal-leading-zero) " "; font-family: var(--mono); font-size:.8rem;
  color: var(--acc); margin-right:8px; vertical-align: middle; }
.piq-sec p { margin:2px 0 0; font-size:.85rem; color: var(--ink-2); }
.piq-sec .rule { flex:1; height:1px; background: linear-gradient(90deg, rgba(var(--acc-rgb),.55), transparent); }
.piq-sec .rule.lead { display:none; }

/* ---------- stat grid: equal columns, equal heights ---------- */
.piq-stats { display:grid; grid-template-columns: repeat(var(--n), minmax(0,1fr)); gap: var(--gap); }
.piq-stat { position:relative; overflow:hidden; padding:16px 18px; min-height:118px; display:flex; flex-direction:column; }
.piq-stat .hd { display:flex; align-items:center; justify-content:space-between; gap:10px; }
.piq-stat .lbl { font-family: var(--mono); font-size:.68rem; letter-spacing:.12em; text-transform:uppercase;
  color: var(--ink-2); font-weight:600; }
.piq-stat .ico { flex:none; width:32px; height:32px; border-radius:10px; display:flex; align-items:center;
  justify-content:center; color: var(--acc-2); background: rgba(var(--acc-rgb),.14);
  border:1px solid rgba(var(--acc-rgb),.3); }
.piq-stat .val { font-family: var(--display); font-size:1.75rem; font-weight:700; color:#fff; margin-top:auto;
  padding-top:8px; line-height:1.1; font-variant-numeric: tabular-nums; overflow-wrap:anywhere; }
.piq-stat .val.sm { font-size:1.05rem; }
.piq-stat .sub { font-size:.8rem; color: var(--ink-2); margin-top:4px; }
.piq-stat.gold .val { color: var(--gold); } .piq-stat.red .val { color: var(--red); }
.piq-stat.acc .val { color: var(--acc-2); }

/* ---------- small pieces ---------- */
.piq-note { font-size:.84rem; color: var(--ink-2); margin:0; }
.piq-note b { color: var(--acc-2); }
.piq-risk { display:inline-block; padding:2px 10px; border-radius:999px; font-size:.76rem; font-weight:700; }
.piq-grid { display:grid; grid-template-columns: repeat(var(--n), minmax(0,1fr)); gap: var(--gap); }
.piq-about { padding:18px 22px; border-radius:14px; border:1px solid rgba(var(--acc-rgb),.28);
  background: linear-gradient(135deg, rgba(var(--acc-rgb),.10), rgba(var(--acc-rgb),.02)); }
.piq-about p { margin:0; font-size:.95rem; line-height:1.65; color: var(--ink-2); }
.piq-about b { color:#fff; }
.piq-card { padding:16px 18px; }
.piq-card .k { font-family: var(--mono); font-size:.68rem; letter-spacing:.12em; text-transform:uppercase;
  color: var(--acc-2); font-weight:600; display:flex; align-items:center; gap:8px; }
.piq-card .k i { width:10px; height:10px; border-radius:3px; display:inline-block; }
.piq-card .v { font-family: var(--display); font-size:1.08rem; font-weight:700; color:#fff; margin:8px 0 4px; }
.piq-card .d { font-size:.82rem; color: var(--ink-2); line-height:1.5; }
.piq-result { display:flex; flex-direction:column; justify-content:center; gap:6px; height:100%; }
.piq-result .z { font-family: var(--display); font-size:1.6rem; font-weight:700; color:#fff; }
.piq-result ul { margin:0; padding-left:18px; color: var(--ink-2); font-size:.86rem; }
.piq-foot { margin-top:30px; padding:18px 4px 4px; border-top:1px solid rgba(var(--acc-rgb),.22); color: var(--ink-2);
  font-size:.78rem; display:flex; justify-content:space-between; flex-wrap:wrap; gap:8px; font-family: var(--mono); }
.piq-foot b { color: var(--acc-2); }

@media (max-width: 1000px) { .piq-stats, .piq-grid { grid-template-columns: repeat(2, minmax(0,1fr)); }
  .piq-hero .badge { display:none; } .piq-hero { grid-template-columns: 1fr; } }
@media (max-width: 600px) { .piq-stats, .piq-grid { grid-template-columns: 1fr; } .piq-hero h1 { font-size:1.8rem; }
  .piq-hero { padding: 22px 20px; } }
/* ---------- phones ---------- */
@media (max-width: 640px) {
  :root { --gap: 12px; }
  [data-testid="stHeaderLogo"] { height: 38px !important; }
  .block-container { padding: 4.2rem .8rem 2rem; }
  .piq-hero { padding: 22px 18px; gap: 14px; min-height: 0; border-radius: calc(var(--radius) + 2px); }
  .piq-hero h1 { font-size: 1.75rem; }
  .piq-hero p { font-size: .9rem; }
  .piq-hero .eyebrow { font-size: .62rem; letter-spacing: .14em; }
  .piq-hero .chips { gap: 6px; margin-top: 12px; }
  .piq-chip { font-size: .64rem; padding: 4px 9px; }
  .piq-stats { grid-template-columns: repeat(2, minmax(0,1fr)); }
  .piq-stats > .piq-stat:last-child:nth-child(odd) { grid-column: 1 / -1; }
  .piq-grid { grid-template-columns: 1fr; }
  .piq-stat { min-height: 0; padding: 12px 13px; }
  .piq-stat .lbl { font-size: .58rem; letter-spacing: .08em; }
  .piq-stat .ico { width: 26px; height: 26px; border-radius: 8px; }
  .piq-stat .val { font-size: 1.3rem; } .piq-stat .val.sm { font-size: .95rem; }
  .piq-stat .sub { font-size: .7rem; }
  .piq-sec { gap: 10px; margin-top: 6px; }
  .piq-sec .ico { width: 34px; height: 34px; border-radius: 10px; }
  .piq-sec .t { flex: 1; min-width: 0; max-width: 100%; }
  /* filter panels: two controls per row instead of one long column */
  [class*="st-key-panel"] [data-testid="stHorizontalBlock"] { flex-wrap: wrap; row-gap: 10px; }
  [class*="st-key-panel"] [data-testid="stColumn"] { flex: 1 1 calc(50% - 6px) !important;
    min-width: calc(50% - 6px) !important; width: calc(50% - 6px) !important; }
  .piq-sec h3 { font-size: 1.05rem; }
  .piq-sec p { font-size: .76rem; }
  .piq-sec .rule, .piq-sec .rule.lead { display: none !important; }
  .piq-sec { justify-content: flex-start !important; text-align: left !important; }
  [class*="st-key-panel"] { padding: 14px; }
  .piq-card { padding: 13px 14px; }
  .piq-note { font-size: .78rem; }
  .piq-foot { flex-direction: column; font-size: .68rem; }
  .stApp { background-size: 420px auto, 320px auto, auto, auto, auto, auto !important; }
}
"""

# Each page's own interface: shapes, borders and hero treatment.
THEME_CSS = {
    # Threat map: hard edges, a hazard stripe, cut corners, left accent rails.
    "red": """
:root { --radius: 8px; }
.piq-hero { border:none; clip-path: polygon(0 0, calc(100% - 30px) 0, 100% 30px, 100% 100%, 30px 100%, 0 calc(100% - 30px)); }
.piq-hero::before { content:""; position:absolute; left:0; right:0; top:0; height:6px; z-index:2;
  background: repeating-linear-gradient(-45deg, var(--acc) 0 12px, transparent 12px 24px); opacity:.9; }
.piq-hero h1 { text-transform: uppercase; letter-spacing:.04em; }
.piq-hero .badge .ring { border-radius: 14px; transform: rotate(45deg); animation: none; inset: 12px; border-style: solid; }
.piq-hero .badge .ring2 { border-radius: 50%; border-style: dashed; inset: 0; animation: piq-spin 18s linear infinite; }
.piq-hero .badge .core { border-radius: 12px; }
[data-testid="stPlotlyChart"], [data-testid="stDataFrame"], [data-testid="stImage"], [class*="st-key-panel"],
.piq-stat, .piq-card { border-left: 3px solid var(--acc); }
.piq-sec h3 { text-transform: uppercase; letter-spacing:.05em; }
.piq-sec .ico { border-radius: 8px; transform: rotate(45deg); } .piq-sec .ico svg { transform: rotate(-45deg); }
""",
    # Clock: soft round cards, a sun-gold top rail, the hero badge is a clock face.
    "yellow": """
:root { --radius: 24px; }
.piq-hero { border-radius: 32px; }
[data-testid="stPlotlyChart"], [data-testid="stDataFrame"], [data-testid="stImage"], [class*="st-key-panel"],
.piq-stat, .piq-card { border-top: 3px solid var(--acc); }
.piq-hero .badge .ring { border-style: solid; border-width: 0;
  background: repeating-conic-gradient(rgba(var(--acc-rgb),.75) 0 1.2deg, transparent 1.2deg 15deg);
  -webkit-mask: radial-gradient(circle, transparent 56px, #000 57px); mask: radial-gradient(circle, transparent 56px, #000 57px);
  animation: piq-spin 60s linear infinite; }
.piq-hero .badge .core { border-radius: 50%; }
.piq-sec .ico { border-radius: 50%; }
.piq-stat .val { color: var(--acc-2); }
""",
    # Mission briefing: HUD corner brackets, dashed tactical borders, monospace eyebrow.
    "green": """
:root { --radius: 12px; }
.piq-hero { border: 1px dashed rgba(var(--acc-rgb),.55); }
.piq-hero .c { display:block; position:absolute; width:26px; height:26px; border: 3px solid var(--acc); z-index:2; }
.piq-hero .c.tl { top:10px; left:10px; border-right:none; border-bottom:none; }
.piq-hero .c.tr { top:10px; right:10px; border-left:none; border-bottom:none; }
.piq-hero .c.bl { bottom:10px; left:10px; border-right:none; border-top:none; }
.piq-hero .c.br { bottom:10px; right:10px; border-left:none; border-top:none; }
.piq-hero .eyebrow::before { content: "MISSION //"; color: var(--acc); }
.piq-hero .badge .core { clip-path: polygon(50% 0, 100% 25%, 100% 75%, 50% 100%, 0 75%, 0 25%); border-radius:0;
  width:80px; height:88px; }
[data-testid="stPlotlyChart"], [data-testid="stDataFrame"], [data-testid="stImage"], [class*="st-key-panel"],
.piq-stat, .piq-card { border: 1px dashed rgba(var(--acc-rgb),.42); }
.piq-sec .ico { clip-path: polygon(50% 0, 100% 25%, 100% 75%, 50% 100%, 0 75%, 0 25%); border-radius:0; }
.piq-sec h3::before { content: "▸ " counter(sec, decimal-leading-zero); }
""",
    # Constellation: frosted glass, pill radii, soft pink glow, centred hero.
    "pink": """
:root { --radius: 28px; }
.piq-hero { grid-template-columns: 1fr; text-align:center; justify-items:center; border-radius: 40px; padding: 38px 40px; }
.piq-hero p { margin: 0 auto; }
.piq-hero .chips { justify-content:center; }
.piq-hero .badge { position:absolute; inset:auto; right:-20px; top:-20px; width:220px; height:220px; opacity:.55; }
.piq-hero .badge .core { display:none; }
[data-testid="stPlotlyChart"], [data-testid="stDataFrame"], [data-testid="stImage"], [class*="st-key-panel"],
.piq-stat, .piq-card, [data-testid="stExpander"] details {
  background: rgba(var(--surface-rgb),.62); backdrop-filter: blur(14px);
  border: 1px solid rgba(var(--acc-rgb),.30);
  box-shadow: 0 0 0 1px rgba(255,255,255,.03), 0 22px 50px -30px rgba(var(--acc-rgb),.6); }
.piq-sec { justify-content:center; text-align:center; }
.piq-sec .rule { max-width: 160px; }
.piq-sec .rule.lead { display:block; background: linear-gradient(270deg, rgba(var(--acc-rgb),.55), transparent); }
.piq-sec .ico { border-radius: 50%; }
.piq-stat { align-items:center; text-align:center; } .piq-stat .hd { flex-direction: column-reverse; gap:8px; }
.piq-stat .val { margin-top: 8px; color: var(--acc-2); }
""",
    # Console: terminal window chrome, square edges, monospace numbers.
    "grey": """
:root { --radius: 8px; }
.piq-hero { padding-top: 54px; border-radius: 12px; }
.piq-hero .bar { display:flex; align-items:center; gap:8px; position:absolute; left:0; right:0; top:0; height:34px;
  padding: 0 14px; background: rgba(255,255,255,.06); border-bottom:1px solid rgba(var(--acc-rgb),.2); z-index:2; }
.piq-hero .bar i { width:11px; height:11px; border-radius:50%; display:inline-block; }
.piq-hero .bar i:nth-child(1) { background:#ff5f57; } .piq-hero .bar i:nth-child(2) { background:#febc2e; }
.piq-hero .bar i:nth-child(3) { background:#28c840; }
.piq-hero .bar span { margin-left:10px; font-family: var(--mono); font-size:.74rem; color: var(--ink-2); }
.piq-hero .eyebrow::before { content: "$"; color: #28c840; }
.piq-hero h1 { font-family: var(--mono) !important; font-weight:600; letter-spacing:-.01em; }
.piq-hero h1::after { content: "_"; color: var(--acc); animation: piq-blink 1.1s steps(1) infinite; }
@keyframes piq-blink { 50% { opacity: 0; } }
.piq-hero .badge .ring { border-radius: 16px; border-style: solid; animation: none; }
.piq-hero .badge .ring2 { border-radius: 10px; }
.piq-hero .badge .core { border-radius: 10px; }
[class*="st-key-panel"] { padding-top: 34px; } [data-testid="stPlotlyChart"], [class*="st-key-panel"] { position: relative; }
[data-testid="stPlotlyChart"]::before, [class*="st-key-panel"]::before { content:""; position:absolute; left:0; right:0;
  top:0; height:24px; z-index:2; pointer-events:none; border-bottom:1px solid rgba(var(--acc-rgb),.15); background:
  radial-gradient(circle at 14px 12px, #ff5f57 4px, transparent 4.5px),
  radial-gradient(circle at 30px 12px, #febc2e 4px, transparent 4.5px),
  radial-gradient(circle at 46px 12px, #28c840 4px, transparent 4.5px), rgba(255,255,255,.04); }
.piq-stat .val { font-family: var(--mono); font-weight:600; }
.piq-sec h3 { font-family: var(--mono) !important; font-weight:600; }
.piq-sec h3::before { content: "// " counter(sec, decimal-leading-zero); }
.piq-sec .ico { border-radius: 8px; }
""",
    "blue": "",
}

# background art placement per theme: (layer A position/size, layer B position/size)
BG_POS = {
    "blue": ("right -120px top 40px / 760px auto", "left -160px bottom -120px / 760px auto"),
    "red": ("right -150px top 30px / 640px auto", "left -180px bottom -140px / 760px auto"),
    "yellow": ("right -260px top -60px / 860px auto", "left 24px bottom 24px / 560px auto"),
    "green": ("right -160px top 60px / 760px auto", "left -120px bottom -120px / 480px auto"),
    "pink": ("right -180px top 20px / 820px auto", "left -200px bottom -160px / 520px auto"),
    "grey": ("right -160px top 40px / 780px auto", "left -40px bottom -10px / 520px auto"),
}


def build_css(key: str, art_a: str, art_b: str) -> str:
    t = THEMES[key]
    pa, pb = BG_POS[key]
    vars_ = (f":root {{ --acc:{t['acc']}; --acc-2:{t['acc2']}; --glow:{t['glow']}; --on:{t['on']};"
             f" --acc-rgb:{rgb(t['acc'])}; --glow-rgb:{rgb(t['glow'])}; --deep-rgb:{rgb(t['deep'])};"
             f" --base-rgb:{rgb(t['base'])}; --surface-rgb:{rgb(t['surface'])}; }}")
    bg = (f'.stApp {{ background: url("{data_uri(art_a)}") {pa} no-repeat, url("{data_uri(art_b)}") {pb} no-repeat,'
          f" radial-gradient(1100px 620px at 6% -12%, rgba({rgb(t['glow'])},.45), transparent 60%),"
          f" radial-gradient(900px 560px at 100% 0%, rgba({rgb(t['acc'])},.14), transparent 55%),"
          f" radial-gradient(900px 620px at 50% 118%, rgba({rgb(t['glow'])},.22), transparent 62%),"
          f" linear-gradient(180deg, {t['deep']} 0%, {t['base']} 70%); }}")
    return f"<style>{FONTS}{vars_}{BASE_CSS}{bg}{THEME_CSS[key]}</style>"


HOME_CSS = """
<style>
.piq-sweep { position:fixed; z-index:-1; pointer-events:none; width:722px; height:722px; right:-101px; top:59px;
  border-radius:50%; background: conic-gradient(from 0deg, rgba(79,157,255,.30), rgba(79,157,255,0) 55deg, transparent 360deg);
  animation: piq-spin 7s linear infinite; }
.piq-home { position:relative; text-align:center; padding: 18px 0 6px; }
.piq-emblem { width:156px; height:156px; margin:0 auto 6px; position:relative; }
.piq-emblem svg { width:100%; height:100%; overflow:visible; }
.piq-emblem .sweep { transform-origin: 78px 78px; animation: piq-spin 4s linear infinite; }
.piq-emblem .blip { animation: piq-blip 2.4s ease-in-out infinite; }
.piq-emblem .blip.b2 { animation-delay: 1.2s; }
@keyframes piq-blip { 0%,100% { opacity:.25; } 50% { opacity:1; } }
.piq-home .eyebrow { display:inline-flex; align-items:center; gap:10px; padding:7px 16px; border-radius:999px;
  font-family: var(--mono); font-size:.72rem; font-weight:600; letter-spacing:.22em; text-transform:uppercase;
  color: var(--acc-2); background: rgba(79,157,255,.10); border:1px solid rgba(79,157,255,.35); }
.piq-home h1 { font-family: var(--display) !important; font-size: clamp(3.8rem, 9vw, 6.6rem); font-weight:700;
  letter-spacing:.16em; line-height:1; margin:.8rem 0 .2rem; padding:0 0 0 .16em;
  background: linear-gradient(180deg, #ffffff 10%, #9dc8f7 70%, #4f9dff); -webkit-background-clip:text;
  background-clip:text; color:transparent; filter: drop-shadow(0 10px 30px rgba(31,95,214,.55)); }
.piq-home h1 span { background: none; -webkit-text-fill-color: inherit; }
.piq-home h1 span.iq { -webkit-text-fill-color: transparent; background: linear-gradient(180deg, #ffe7a3, #f2c14e 60%, #c9921a); -webkit-background-clip:text;
  background-clip:text; color:transparent; }
.piq-home .expand { font-family: var(--mono); font-size:.95rem; letter-spacing:.34em; text-transform:uppercase;
  color: var(--acc-2); margin: 0 0 .9rem; }
.piq-home .expand b { color: var(--gold); font-weight:700; } .piq-home .expand i { font-style:normal; color: var(--acc); opacity:.7; }
.piq-home p.tag { font-size:1.05rem; color:#c9d7ee; margin:0 auto; max-width:640px; }
.piq-home p.tag b { color: var(--gold); font-weight:600; }
.piq-divider { display:flex; align-items:center; gap:18px; margin: 30px auto 4px; max-width: 980px; }
.piq-divider::before, .piq-divider::after { content:""; flex:1; height:1px;
  background: linear-gradient(90deg, transparent, rgba(79,157,255,.6)); }
.piq-divider::after { background: linear-gradient(270deg, transparent, rgba(79,157,255,.6)); }
.piq-divider span { font-family: var(--mono); font-size:.74rem; letter-spacing:.28em; text-transform:uppercase;
  color: var(--acc-2); }

/* navigation cards: the whole card is the link */
[class*="st-key-nav_"] { position:relative; height:100%; }
[class*="st-key-nav_"] [data-testid="stElementContainer"]:has([data-testid="stPageLink"]) {
  position:absolute !important; inset:0; z-index:5; margin:0; width:auto !important; }
[class*="st-key-nav_"] [data-testid="stPageLink"], [class*="st-key-nav_"] [data-testid="stPageLink"] > div,
[class*="st-key-nav_"] [data-testid="stPageLink"] div:has(> a), [class*="st-key-nav_"] a[data-testid="stPageLink-NavLink"] {
  width:100% !important; height:100% !important; }
[class*="st-key-nav_"] a[data-testid="stPageLink-NavLink"] { opacity:0; border-radius:24px; }
.piq-nav { position:relative; overflow:hidden; height:100%; min-height: 360px; display:flex; flex-direction:column;
  padding: 22px 22px 20px; border-radius:24px; border:1px solid rgba(var(--c-rgb),.40);
  background: linear-gradient(165deg, rgba(var(--c-rgb),.30) 0%, rgba(var(--d-rgb),.88) 42%, rgba(3,8,23,.94) 100%);
  box-shadow: 0 24px 50px -30px rgba(var(--c-rgb),.75), inset 0 1px 0 rgba(255,255,255,.08);
  transition: transform .22s ease, box-shadow .22s ease, border-color .22s ease; text-align:left; }
.piq-nav::before { content:""; position:absolute; inset:0; pointer-events:none;
  background-image: radial-gradient(rgba(255,255,255,.07) 1px, transparent 1px); background-size: 16px 16px;
  mask-image: linear-gradient(180deg, #000, transparent 55%); }
.piq-nav .ghost { position:absolute; right:-26px; bottom:-26px; opacity:.10; color: var(--c); }
.piq-nav .top { display:flex; align-items:flex-start; justify-content:space-between; }
.piq-nav .tile { width:62px; height:62px; border-radius:18px; display:flex; align-items:center; justify-content:center;
  color: var(--on); background: linear-gradient(135deg, var(--c2), var(--c) 50%, var(--d));
  box-shadow: 0 14px 30px -12px rgba(var(--c-rgb),.95); }
.piq-nav .num { font-family: var(--mono); font-size:.8rem; color: var(--c2); letter-spacing:.12em; opacity:.85; }
.piq-nav .kicker { white-space:nowrap; overflow:hidden; text-overflow:ellipsis; margin-top:22px; font-family: var(--mono); font-size:.66rem; letter-spacing:.18em;
  text-transform:uppercase; color: var(--c2); }
.piq-nav h3 { font-family: var(--display) !important; font-size:1.42rem; font-weight:700; color:#fff !important;
  margin:.35rem 0 .5rem; padding:0 !important; line-height:1.15; min-height:2.3em; }
.piq-nav p { font-size:.88rem; color:#cdd6e4; line-height:1.55; margin:0 0 18px; min-height:6.2em; }
.piq-nav .go { margin-top:auto; display:flex; align-items:center; justify-content:space-between; padding:10px 14px;
  border-radius:14px; font-family: var(--display); font-weight:600; letter-spacing:.06em; text-transform:uppercase;
  font-size:.8rem; color: var(--on); background: linear-gradient(90deg, var(--c), var(--c2)); }
.piq-nav .go svg { transition: transform .22s ease; }
[class*="st-key-nav_"]:hover .piq-nav { transform: translateY(-8px); border-color: rgba(var(--c-rgb),.85);
  box-shadow: 0 34px 60px -26px rgba(var(--c-rgb),.95), inset 0 1px 0 rgba(255,255,255,.12); }
[class*="st-key-nav_"]:hover .piq-nav .go svg { transform: translateX(5px); }
[class*="st-key-nav_"]:has(a:focus-visible) .piq-nav { outline: 3px solid var(--gold); outline-offset: 3px; }
@media (max-width: 1000px) { .piq-sweep { display:none; } .piq-nav { min-height: 0; } }
@media (max-width: 640px) {
  .piq-home { padding-top: 4px; }
  .piq-emblem { width: 112px; height: 112px; }
  .piq-emblem .sweep { transform-origin: 78px 78px; }
  .piq-home .eyebrow { font-size: .6rem; letter-spacing: .14em; padding: 6px 12px; }
  .piq-home h1 { font-size: 3.6rem; margin: .7rem 0 .15rem; }
  .piq-home .expand { font-size: .72rem; letter-spacing: .22em; margin-bottom: .7rem; }
  .piq-home p.tag { font-size: .92rem; }
  .piq-divider { margin-top: 18px; }
  .piq-nav { padding: 18px; border-radius: 20px; }
  .piq-nav .tile { width: 50px; height: 50px; border-radius: 14px; }
  .piq-nav .kicker { margin-top: 14px; }
  .piq-nav h3 { min-height: 0; font-size: 1.3rem; }
  .piq-nav p { min-height: 0; font-size: .85rem; margin-bottom: 14px; }
  .piq-nav .ghost svg { width: 120px; height: 120px; }
  [class*="st-key-nav_"]:hover .piq-nav { transform: none; }
}
</style>
"""
