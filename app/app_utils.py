"""Shared helpers for the SPD (States Patrol Delta) Streamlit app: cached data loaders, model helpers, an inline SVG icon set,
the page registry and the UI components. Colours, background art and CSS live in theme.py."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, Path(__file__).resolve().parent):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from src.viz_style import DARK, RISK_COLORS, RISK_ORDER, plotly_template_dark  # noqa: E402

import theme as th  # noqa: E402  (app/theme.py)
from theme import THEMES  # noqa: E402

APP_DATA = ROOT / "data" / "app"
MODELS = ROOT / "models"
FIGURES = ROOT / "reports" / "figures"
ASSETS = Path(__file__).resolve().parent / "assets"

# ---- design tokens (dark theme) ----------------------------------------------------------------------
CATEGORICAL = DARK["categorical"]
SEQUENTIAL = DARK["sequential"]
INK, INK_2 = DARK["ink"], DARK["ink_2"]
GOLD, RED, BLUE = DARK["gold"], DARK["red"], DARK["blue"]
NOISE_GREY, OTHER_GREY = DARK["noise"], DARK["other"]

DAY_ORDER = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
ZONE_COLS = {"KMeans": "geo_kmeans", "DBSCAN": "geo_dbscan", "Hierarchical": "geo_hierarchical", "GMM": "geo_gmm"}
RISK_ICON = {"High": "▲", "Medium": "■", "Low": "●"}
CHICAGO_CENTER = {"lat": 41.84, "lon": -87.68}
MAP_STYLE = "carto-darkmatter"

pio.templates["patroliq_dark"] = plotly_template_dark()
pio.templates.default = "patroliq_dark"


def cluster_color_map(labels) -> dict:
    """Fixed-order colour per zone id (never cycled); zones 8+ fold to grey, noise (-1) recedes."""
    return {int(z): (NOISE_GREY if z < 0 else CATEGORICAL[z] if z < len(CATEGORICAL) else OTHER_GREY)
            for z in sorted({int(x) for x in labels})}


# ------------------------------------------------------------------------------------------ loaders
def _need(path: Path) -> Path:
    if not path.exists():
        st.error(f"Missing data file `{path.relative_to(ROOT)}`. Run the pipeline first "
                 "(see README: `python -m src.run_pipeline`).")
        st.stop()
    return path


@st.cache_data(show_spinner="Loading crime sample ...")
def load_sample() -> pd.DataFrame:
    return pd.read_parquet(_need(APP_DATA / "app_sample.parquet"))


@st.cache_data
def load_temporal_agg() -> pd.DataFrame:
    return pd.read_parquet(_need(APP_DATA / "temporal_agg.parquet"))


@st.cache_data
def load_daily() -> pd.DataFrame:
    return pd.read_parquet(_need(APP_DATA / "daily_counts.parquet"))


@st.cache_data
def load_zone_hour() -> pd.DataFrame:
    return pd.read_parquet(_need(APP_DATA / "zone_hour.parquet"))


@st.cache_data
def load_embeddings() -> pd.DataFrame:
    return pd.read_parquet(_need(APP_DATA / "embeddings.parquet"))


@st.cache_data
def load_summary() -> dict:
    return json.loads(_need(APP_DATA / "summary.json").read_text(encoding="utf-8"))


@st.cache_data
def load_clustering() -> dict:
    return json.loads(_need(MODELS / "clustering_results.json").read_text(encoding="utf-8"))


@st.cache_data
def load_dimred() -> dict:
    return json.loads(_need(MODELS / "dimred_results.json").read_text(encoding="utf-8"))


@st.cache_data
def load_profiles() -> pd.DataFrame:
    return pd.read_csv(_need(MODELS / "zone_profiles.csv"))


@st.cache_data
def load_mlflow_runs() -> pd.DataFrame:
    return pd.read_csv(_need(APP_DATA / "mlflow_runs.csv"))


@st.cache_data
def load_registry() -> list:
    return json.loads(_need(APP_DATA / "mlflow_registry.json").read_text(encoding="utf-8"))


@st.cache_resource
def load_geo_model() -> dict:
    return joblib.load(_need(MODELS / "geo_hotspot_model.joblib"))


# --------------------------------------------------------------------------------------- functions
def latlon_to_km(lat, lon, model: dict) -> np.ndarray:
    (lat0, lon0), (k_lat, k_lon) = model["downtown"], model["km_per_deg"]
    return np.column_stack([(np.asarray(lon) - lon0) * k_lon, (np.asarray(lat) - lat0) * k_lat])


def predict_zone(lat: float, lon: float) -> int:
    """Zone of the deployed geographic model for one location (-1 = outside every DBSCAN hotspot)."""
    m = load_geo_model()
    X = latlon_to_km([lat], [lon], m)
    zone = int(m["model"].predict(X)[0])
    if m["algorithm"] == "DBSCAN":  # farther than eps from every core point = not in a hotspot
        if m["model"].kneighbors(X, n_neighbors=1)[0][0, 0] > m["dbscan_eps_km"]:
            zone = -1
    return zone


def expected_by_zone(day_idx: int, start: int, length: int, metric: str = "crimes") -> pd.Series:
    """Expected crimes per zone for a shift: historical count in those weekday-hour slots / weeks of data."""
    zh = load_zone_hour()
    weeks = load_summary()["n_days"] / 7
    slots = pd.DataFrame([((day_idx + (start + i) // 24) % 7, (start + i) % 24) for i in range(length)],
                         columns=["day_of_week_num", "hour"])
    sel = zh.merge(slots, on=["day_of_week_num", "hour"])
    return sel[sel["zone"] >= 0].groupby("zone")[metric].sum() / weeks


def risk_label(level: str) -> str:
    return f"{RISK_ICON.get(level, '')} {level}"


# --------------------------------------------------------------------------------------------- icons
# Stroke icons on a 24x24 grid (Lucide-style line icons, drawn for this app).
_ICONS = {
    "shield": '<path d="M12 2.5 20 5.5v6c0 5-3.4 8.6-8 10-4.6-1.4-8-5-8-10v-6z"/><path d="m9 12 2 2 4-4"/>',
    "map": '<path d="M20 10c0 5-5.5 10.2-7.4 11.8a1 1 0 0 1-1.2 0C9.5 20.2 4 15 4 10a8 8 0 0 1 16 0"/>'
           '<circle cx="12" cy="10" r="3"/>',
    "clock": '<circle cx="12" cy="12" r="9.5"/><path d="M12 6.5V12l3.5 2"/>',
    "radar": '<circle cx="12" cy="12" r="9.5"/><circle cx="12" cy="12" r="5.5"/><circle cx="12" cy="12" r="1.5"/>'
             '<path d="M12 12 18.7 5.3"/>',
    "route": '<circle cx="6" cy="19" r="2.5"/><circle cx="18" cy="5" r="2.5"/>'
             '<path d="M8.5 19H17a3.5 3.5 0 0 0 0-7H7a3.5 3.5 0 0 1 0-7h8.5"/>',
    "layers": '<path d="m12 2.5 9.5 5-9.5 5-9.5-5z"/><path d="m2.5 12 9.5 5 9.5-5"/><path d="m2.5 16.5 9.5 5 9.5-5"/>',
    "chart": '<path d="M3 3v18h18"/><path d="M7.5 16v-5"/><path d="M12 16V7"/><path d="M16.5 16v-3"/>',
    "gauge": '<path d="M3.3 18.5a10 10 0 1 1 17.4 0"/><path d="m12 14 4.5-4.5"/><circle cx="12" cy="14" r="1.2"/>',
    "alert": '<path d="M10.3 3.9 1.8 18a2 2 0 0 0 1.7 3h17a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0z"/>'
             '<path d="M12 9v4.5"/><path d="M12 17.2h.01"/>',
    "flame": '<path d="M8.5 14.5A2.5 2.5 0 0 0 11 12c0-1.4-.5-2-1-3-1.1-2.1-.2-4 2-6 .5 2.5 2 4.9 4 6.5s3 3.5 3 5.5'
             'a7 7 0 1 1-14 0c0-1.2.4-2.3 1-3a2.5 2.5 0 0 0 2.5 2.5z"/>',
    "moon": '<path d="M20.5 14.5A8.5 8.5 0 1 1 9.5 3.5a6.5 6.5 0 0 0 11 11z"/>',
    "users": '<path d="M16 21v-2a4 4 0 0 0-4-4H6a4 4 0 0 0-4 4v2"/><circle cx="9" cy="7" r="4"/>'
             '<path d="M22 21v-2a4 4 0 0 0-3-3.9"/><path d="M16 3.1a4 4 0 0 1 0 7.8"/>',
    "database": '<ellipse cx="12" cy="5" rx="8.5" ry="3"/><path d="M3.5 5v14c0 1.7 3.8 3 8.5 3s8.5-1.3 8.5-3V5"/>'
                '<path d="M3.5 12c0 1.7 3.8 3 8.5 3s8.5-1.3 8.5-3"/>',
    "filter": '<path d="M3 4h18l-7 8.5V19l-4 2v-8.5z"/>',
    "sparkles": '<path d="M12 3 13.8 8.2 19 10l-5.2 1.8L12 17l-1.8-5.2L5 10l5.2-1.8z"/><path d="M19 15.5v4"/>'
                '<path d="M17 17.5h4"/>',
    "scatter": '<circle cx="7" cy="15" r="1.6"/><circle cx="11" cy="9" r="1.6"/><circle cx="16" cy="13" r="1.6"/>'
               '<circle cx="18" cy="6" r="1.6"/><circle cx="8" cy="7" r="1.6"/><path d="M3 3v18h18"/>',
    "cpu": '<rect x="5" y="5" width="14" height="14" rx="2"/><rect x="9" y="9" width="6" height="6" rx="1"/>'
           '<path d="M9 2v3M15 2v3M9 19v3M15 19v3M2 9h3M2 15h3M19 9h3M19 15h3"/>',
    "rocket": '<path d="M4.5 16.5c-1.5 1.3-2 5-2 5s3.7-.5 5-2c.7-.8.7-2.1-.1-2.9a2.2 2.2 0 0 0-2.9-.1z"/>'
              '<path d="m12 15-3-3a22 22 0 0 1 2-4A12.9 12.9 0 0 1 22 2c0 2.7-.8 7.5-6 11a22.4 22.4 0 0 1-4 2z"/>'
              '<path d="M9 12H4s.6-3 2-4c1.6-1.1 5 0 5 0"/><path d="M12 15v5s3-.6 4-2c1.1-1.6 0-5 0-5"/>',
    "arrow": '<path d="M5 12h14"/><path d="m13 6 6 6-6 6"/>',
    "calendar": '<rect x="3" y="4.5" width="18" height="17" rx="2"/><path d="M16 2.5v4M8 2.5v4M3 10h18"/>',
    "target": '<circle cx="12" cy="12" r="9.5"/><circle cx="12" cy="12" r="5.5"/><circle cx="12" cy="12" r="1.5"/>',
    "check": '<circle cx="12" cy="12" r="9.5"/><path d="m8.5 12 2.5 2.5 4.5-5"/>',
}


def icon(name: str, size: int = 20, color: str = "currentColor", stroke: float = 1.8) -> str:
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 24 24" '
            f'fill="none" stroke="{color}" stroke-width="{stroke}" stroke-linecap="round" stroke-linejoin="round" '
            f'aria-hidden="true">{_ICONS[name]}</svg>')


def sparkline(values, width: int = 140, height: int = 36, color: str = BLUE) -> str:
    v = np.asarray(values, dtype=float)
    if v.size < 2 or np.ptp(v) == 0:
        return ""
    x = np.linspace(2, width - 2, v.size)
    y = height - 3 - (v - v.min()) / np.ptp(v) * (height - 6)
    pts = " ".join(f"{a:.1f},{b:.1f}" for a, b in zip(x, y))
    area = f"2,{height} {pts} {width - 2},{height}"
    return (f'<svg width="{width}" height="{height}" viewBox="0 0 {width} {height}" aria-hidden="true">'
            f'<defs><linearGradient id="sg" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="{color}" '
            f'stop-opacity=".35"/><stop offset="1" stop-color="{color}" stop-opacity="0"/></linearGradient></defs>'
            f'<polygon points="{area}" fill="url(#sg)"/><polyline points="{pts}" fill="none" stroke="{color}" '
            f'stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>'
            f'<circle cx="{x[-1]:.1f}" cy="{y[-1]:.1f}" r="3" fill="{GOLD}"/></svg>')


# ------------------------------------------------------------------------------------------ pages
# One entry per page: navigation, the Home cards and each page's colour theme all come from here.
PAGES = [
    dict(path="views/hotspots.py", title="Crime Hotspots", theme="red", icon="flame", nav_icon=":material/map:",
         kicker="Geo clustering", desc="A live threat map. Compare four clustering models and spot the "
         "highest-risk zones."),
    dict(path="views/temporal.py", title="Temporal Patterns", theme="yellow", icon="clock",
         nav_icon=":material/schedule:", kicker="Time intelligence", desc="When crime happens: by hour, weekday "
         "and season, and the five time patterns."),
    dict(path="views/patrol.py", title="Patrol Planner", theme="green", icon="route",
         nav_icon=":material/local_police:", kicker="Shift deployment", desc="Pick a shift. Zones are ranked by "
         "expected crime and patrol units are allocated."),
    dict(path="views/dimred.py", title="Pattern Explorer", theme="pink", icon="scatter",
         nav_icon=":material/scatter_plot:", kicker="PCA · t-SNE · UMAP", desc="See what drives crime patterns and "
         "explore every crime in 2&#8209;D and 3&#8209;D."),
    dict(path="views/performance.py", title="Model Performance", theme="grey", icon="gauge",
         nav_icon=":material/monitoring:", kicker="MLflow console", desc="Silhouette scores, parameter searches, "
         "MLflow runs and the model registry."),
]


# ------------------------------------------------------------------------------------------- theme
@st.cache_data(show_spinner=False)
def _theme_css(key: str) -> str:
    """Page CSS with its background art (cached: built once per theme)."""
    t = THEMES[key]
    c, c2 = t["acc"], t["acc2"]
    if key == "red":
        s = load_sample()
        a, b = th.art_contours(c, c2), th.art_hexbin(s["latitude"].to_numpy(), s["longitude"].to_numpy(), c, c2)
    elif key == "yellow":
        agg = load_temporal_agg()
        hm = agg.pivot_table(index="day_of_week_num", columns="hour", values="crimes", aggfunc="sum")
        hm = hm.reindex(index=range(7), columns=range(24))
        hm = hm.astype("float64")
        hm.loc[:, 0] = np.nan  # 00:00 holds date-only records
        a, b = th.art_clock(c, c2), th.art_week_grid(hm.to_numpy(dtype=float, na_value=np.nan), c, c2)
    elif key == "green":
        a, b = th.art_route(c, c2), th.art_compass(c, c2)
    elif key == "pink":
        e = load_embeddings()
        e = e[e["method"] == "t-SNE"].sample(900, random_state=1)
        a, b = th.art_constellation(e[["dim1", "dim2"]].to_numpy(), c, c2), th.art_axes(c, c2)
    elif key == "grey":
        sil = next(r["silhouette"] for r in load_clustering()["comparison"] if r["selected"])
        a, b = th.art_circuit(c, c2), th.art_gauge(sil, c, c2)
    else:
        a, b = th.art_radar(c, c2), th.art_city(c, c2)
    return th.build_css(key, a, b)


@st.cache_resource(show_spinner=False)
def warm_up() -> bool:
    """Load every data file and build every page theme once per server, in a background thread.

    Called from the entry point, so the first visit to any page does not wait for its data. Runs once per server
    process (cache_resource); the page scripts share the same caches, so they find everything already loaded.
    """
    import logging
    import threading

    def work():
        # no browser session belongs to this thread: silence Streamlit's "missing ScriptRunContext" notice
        logging.getLogger("streamlit.runtime.scriptrunner_utils.script_run_context").setLevel(logging.ERROR)
        for f in (load_summary, load_clustering, load_profiles, load_sample, load_embeddings, load_dimred,
                  load_temporal_agg, load_daily, load_zone_hour, load_mlflow_runs, load_registry, load_geo_model):
            try:
                f()
            except Exception:  # a missing file is reported by the page that needs it
                pass
        for key in THEMES:
            try:
                _theme_css(key)
            except Exception:
                pass

    threading.Thread(target=work, name="spd-warm-up", daemon=True).start()
    return True


def is_mobile() -> bool:
    """True for phones and tablets (from the browser's user agent), so maps and tall charts can fit the screen."""
    try:
        ua = st.context.headers.get("User-Agent", "") or ""
    except Exception:  # no browser (tests, bare mode)
        return False
    return any(k in ua for k in ("Mobi", "Android", "iPhone", "iPad"))


def page_theme(key: str) -> dict:
    """Apply a page's colour theme and background art. Returns the theme tokens for charts."""
    st.session_state["_piq_theme"] = key
    # the curtain div rides in the page's style block, so the transition plays once each time the page changes
    st.markdown(_theme_css(key) + '<div class="piq-curtain"><i></i></div>', unsafe_allow_html=True)
    t = THEMES[key]
    mobile = is_mobile()
    layout = dict(hoverlabel=dict(bordercolor=t["acc"]), legend=dict(bgcolor=f"rgba({th.rgb(t['surface'])},.85)"))
    if mobile:
        layout["legend"].update(font=dict(size=10))
    pio.templates["patroliq_page"] = go.layout.Template(layout=layout)
    pio.templates.default = "patroliq_dark+patroliq_page"
    return dict(t, key=key, mobile=mobile, colorscale=[[i / (len(t["ramp"]) - 1), x] for i, x in enumerate(t["ramp"])])


def chart(fig, key: str | None = None) -> None:
    """Show a Plotly figure in a card. On phones, a chart whose legend wraps gets extra room under its title."""
    named = [t for t in fig.data if t.showlegend is not False and t.name]
    if is_mobile() and len(named) > 1 and fig.layout.showlegend is not False:
        fig.update_layout(margin=dict(t=118))
    st.plotly_chart(fig, width="stretch", theme=None, key=key)


def setup_page() -> None:
    """Kept for compatibility: the blue theme."""
    page_theme("blue")


def _theme() -> dict:
    return THEMES[st.session_state.get("_piq_theme", "blue")]


# --------------------------------------------------------------------------------------- components
def hero(title: str, subtitle: str, eyebrow: str = "SPD · Chicago crime intelligence",
         icon_name: str = "shield", chips: list[tuple[str, str]] | None = None, bar: str = "") -> None:
    """Page banner. Its shape comes from the page theme. `title` may contain <span class="acc">...</span>."""
    t = _theme()
    chip_html = "".join(f'<span class="piq-chip">{icon(i, 14)}{x}</span>' for i, x in (chips or []))
    st.markdown(
        f'<div class="piq-hero"><span class="c tl"></span><span class="c tr"></span><span class="c bl"></span>'
        f'<span class="c br"></span><div class="bar"><i></i><i></i><i></i><span>{bar}</span></div>'
        f'<div class="txt"><div class="eyebrow"><span class="piq-dot"></span>{eyebrow}</div><h1>{title}</h1>'
        f'<p>{subtitle}</p><div class="chips">{chip_html}</div></div>'
        f'<div class="badge"><span class="ring"></span><span class="ring2"></span>'
        f'<span class="core">{icon(icon_name, 34, t["on"], 2)}</span></div></div>', unsafe_allow_html=True)


def section(title: str, subtitle: str = "", icon_name: str = "sparkles") -> None:
    st.markdown(f'<div class="piq-sec"><span class="rule lead"></span><div class="ico">{icon(icon_name, 20)}</div>'
                f'<div class="t"><h3>{title}</h3><p>{subtitle}</p></div><span class="rule"></span></div>',
                unsafe_allow_html=True)


def stats(items: list[tuple]) -> None:
    """Equal-width, equal-height stat cards: (label, value, sub, icon[, tone]) per item."""
    cards = []
    for it in items:
        label, value, sub, icon_name = it[:4]
        tone = it[4] if len(it) > 4 else ""
        small = " sm" if len(str(value)) > 14 else ""
        cards.append(f'<div class="piq-stat {tone}"><div class="hd"><span class="lbl">{label}</span>'
                     f'<span class="ico">{icon(icon_name, 17)}</span></div><div class="val{small}">{value}</div>'
                     f'<div class="sub">{sub}</div></div>')
    st.markdown(f'<div class="piq-stats" style="--n:{len(items)}">{"".join(cards)}</div>', unsafe_allow_html=True)


def card_grid(cards: list[str], n: int | None = None) -> None:
    """A row of equal cards from HTML snippets (each wrapped in .piq-card)."""
    body = "".join(f'<div class="piq-card">{c}</div>' for c in cards)
    st.markdown(f'<div class="piq-grid" style="--n:{n or len(cards)}">{body}</div>', unsafe_allow_html=True)


def nav_card(i: int, page: dict) -> None:
    """Home navigation card in the colour of the page it opens. The whole card is the link."""
    t = THEMES[page["theme"]]
    with st.container(key=f"nav_{Path(page['path']).stem}"):
        st.markdown(
            f'<div class="piq-nav" style="--c:{t["acc"]};--c2:{t["acc2"]};--d:{t["glow"]};--on:{t["on"]};'
            f'--c-rgb:{th.rgb(t["acc"])};--d-rgb:{th.rgb(t["deep"])}">'
            f'<span class="ghost">{icon(page["icon"], 170, "currentColor", 1.2)}</span>'
            f'<div class="top"><span class="tile">{icon(page["icon"], 30, t["on"], 2)}</span>'
            f'<span class="num">{i:02d}</span></div><div class="kicker">{page["kicker"]}</div>'
            f'<h3>{page["title"]}</h3><p>{page["desc"]}</p>'
            f'<div class="go">Open module {icon("arrow", 18, t["on"], 2.2)}</div></div>', unsafe_allow_html=True)
        st.page_link(page["path"], label=f"Open {page['title']}")


def risk_badge(level: str) -> str:
    fg = "#0b0b0b" if level == "Medium" else "#ffffff"
    return (f'<span class="piq-risk" style="background:{RISK_COLORS[level]};color:{fg}">'
            f'{risk_label(level)}</span>')


def note(text: str) -> None:
    st.markdown(f'<p class="piq-note">{text}</p>', unsafe_allow_html=True)


def footer() -> None:
    s = load_summary()
    st.markdown(
        f'<div class="piq-foot"><span>{icon("shield", 14)} <b>SPD</b> · States Patrol Delta · '
        f'{s["total_crimes"]:,} Chicago crimes</span>'
        f'<span>Chicago Data Portal · {pd.Timestamp(s["date_min"]):%b %Y} - '
        f'{pd.Timestamp(s["date_max"]):%b %Y} · MLflow tracked</span></div>', unsafe_allow_html=True)


__all__ = ["CATEGORICAL", "INK", "INK_2", "NOISE_GREY", "OTHER_GREY", "RISK_COLORS", "RISK_ORDER", "SEQUENTIAL",
           "GOLD", "RED", "BLUE", "PAGES", "cluster_color_map"]
