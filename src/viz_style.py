"""One colour system for every chart (matplotlib reports and the Plotly / Streamlit app).

Categorical hues are assigned in a FIXED order (never cycled); risk levels use the reserved
status colours and are always shown with a text label, never colour alone.
"""
from __future__ import annotations

# Validated categorical order (light surface).  Slots 9+ fold into "Other".
CATEGORICAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
OTHER_GREY = "#7a7a7a"   # folded categories ("Other", zones 9+)
NOISE_GREY = "#d4d4d4"   # DBSCAN noise / background - lighter than any real group

# Single-hue sequential ramp (blue, light -> dark) for magnitude: heatmaps, density.
SEQUENTIAL = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]

# Status colours - reserved for risk levels only.
RISK_COLORS = {"High": "#dc3c3d", "Medium": "#fbb315", "Low": "#0aac23"}
RISK_ORDER = ["High", "Medium", "Low"]

INK = "#191919"
INK_2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
SURFACE = "#ffffff"
FONT = "Segoe UI, system-ui, -apple-system, sans-serif"
APP_FONT = "Space Grotesk, Segoe UI, sans-serif"   # Streamlit app (loaded from Google Fonts)
APP_DISPLAY = "Chakra Petch, Segoe UI, sans-serif"


def color_for(i: int) -> str:
    """Fixed-order categorical slot; anything past slot 8 is 'Other' grey."""
    return CATEGORICAL[i] if 0 <= i < len(CATEGORICAL) else OTHER_GREY


def cluster_color_map(labels) -> dict:
    """Stable colour per cluster id (noise = -1 is grey). Colour follows the entity, not its rank."""
    out = {}
    for lab in sorted({int(x) for x in labels}):
        out[lab] = NOISE_GREY if lab < 0 else color_for(lab)
    return out


def apply_matplotlib_style() -> None:
    import matplotlib as mpl

    mpl.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": AXIS, "axes.labelcolor": INK_2, "axes.titlecolor": INK,
        "axes.titlesize": 13, "axes.titleweight": "bold", "axes.labelsize": 10,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.prop_cycle": mpl.cycler(color=CATEGORICAL),
        "xtick.color": INK_2, "ytick.color": INK_2, "xtick.labelsize": 9, "ytick.labelsize": 9,
        "legend.frameon": False, "legend.fontsize": 9, "lines.linewidth": 2,
        "font.family": ["Segoe UI", "DejaVu Sans", "sans-serif"], "figure.dpi": 110,
    })


def sequential_cmap():
    from matplotlib.colors import LinearSegmentedColormap

    return LinearSegmentedColormap.from_list("patroliq_blue", ["#ffffff"] + SEQUENTIAL)


def plotly_template():
    import plotly.graph_objects as go

    axis = dict(gridcolor=GRID, linecolor=AXIS, zerolinecolor=GRID, tickcolor=AXIS,
                tickfont=dict(color=INK_2, size=11), title=dict(font=dict(color=INK_2, size=12)))
    return go.layout.Template(layout=dict(
        font=dict(family=FONT, color=INK, size=12),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor=SURFACE,
        colorway=CATEGORICAL, xaxis=axis, yaxis=axis,
        legend=dict(font=dict(color=INK_2, size=11), bgcolor="rgba(0,0,0,0)"),
        hoverlabel=dict(bgcolor=SURFACE, bordercolor=AXIS, font=dict(color=INK, family=FONT)),
        margin=dict(l=10, r=10, t=40, b=10),
        colorscale=dict(sequential=[[i / (len(SEQUENTIAL) - 1), c] for i, c in enumerate(SEQUENTIAL)]),
    ))


# ================================ dark "command centre" theme (Streamlit app) ================================
# Same eight hues stepped for a dark navy surface (validated: contrast >= 4.4:1 on #0e1d3d, adjacent CVD dE >= 10).
DARK = {
    "categorical": ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263"],
    # sequential blue, dark (near-zero, recedes into the navy surface) -> light (high)
    "sequential": ["#0f2a5c", "#1757ac", "#2370cd", "#338ced", "#6aabf1", "#9dc8f7", "#cce3fd"],
    "surface": "#0e1d3d",
    "page": "#060e22",
    "ink": "#e8eef9",
    "ink_2": "#9fb3d1",
    "grid": "rgba(159,179,209,0.12)",
    "axis": "rgba(159,179,209,0.30)",
    "gold": "#f2c14e",
    "red": "#ff6b6b",
    "blue": "#4f9dff",
    "noise": "#3a4a6b",   # DBSCAN noise / background: recedes on navy
    "other": "#8a94a6",   # folded categories
}


def plotly_template_dark():
    import plotly.graph_objects as go

    d = DARK
    axis = dict(gridcolor=d["grid"], linecolor=d["axis"], zerolinecolor=d["grid"], tickcolor=d["axis"],
                tickfont=dict(color=d["ink_2"], size=11), title=dict(font=dict(color=d["ink_2"], size=12)))
    flat = dict(axis, automargin=True)  # make room for tick labels instead of clipping them
    return go.layout.Template(layout=dict(
        font=dict(family=APP_FONT, color=d["ink"], size=12),
        title=dict(font=dict(color=d["ink"], size=16, family=APP_DISPLAY), x=0, xanchor="left", xref="container",
                   y=1, yanchor="top", yref="container", pad=dict(l=20, t=22)),  # same spot in every card
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        colorway=d["categorical"], xaxis=flat, yaxis=flat,
        polar=dict(bgcolor="rgba(0,0,0,0)", angularaxis=dict(gridcolor=d["grid"], linecolor=d["axis"],
                                                             tickfont=dict(color=d["ink_2"])),
                   radialaxis=dict(gridcolor=d["grid"], linecolor=d["axis"], tickfont=dict(color=d["ink_2"]))),
        scene=dict(xaxis=dict(**axis, backgroundcolor="rgba(0,0,0,0)", showbackground=False),
                   yaxis=dict(**axis, backgroundcolor="rgba(0,0,0,0)", showbackground=False),
                   zaxis=dict(**axis, backgroundcolor="rgba(0,0,0,0)", showbackground=False)),
        legend=dict(font=dict(color=d["ink_2"], size=11), bgcolor="rgba(0,0,0,0)", orientation="h",
                    x=0, xanchor="left", y=1.02, yanchor="bottom"),  # one row under the title, never clipped
        hoverlabel=dict(bgcolor="#0d1016", bordercolor="rgba(232,238,249,.35)", font=dict(color=d["ink"], family=APP_FONT)),
        margin=dict(l=20, r=24, t=86, b=20),
        coloraxis=dict(colorbar=dict(tickfont=dict(color=d["ink_2"]), outlinewidth=0)),
        colorscale=dict(sequential=[[i / (len(d["sequential"]) - 1), c] for i, c in enumerate(d["sequential"])]),
    ))
