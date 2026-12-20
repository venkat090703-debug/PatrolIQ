"""Crime Hotspots (red theme): geographic clusters on the Chicago map with boundaries, risk levels and zone profiles."""
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from app_utils import (chart, CHICAGO_CENTER, FIGURES, MAP_STYLE, NOISE_GREY, RISK_COLORS, RISK_ORDER, ZONE_COLS,
                       cluster_color_map, footer, hero, load_clustering, load_profiles, load_sample, load_summary,
                       note, page_theme, risk_label, section, stats)

T = page_theme("red")
clu = load_clustering()
prof_all = load_profiles()
df = load_sample()
algos = list(ZONE_COLS)
deployed = clu["selected_algorithm"]
n_dep = next(r["n_clusters"] for r in clu["comparison"] if r["algorithm"] == deployed)

hero('Crime <span class="acc">Hotspots</span>',
     "Where crime concentrates. Switch between four clustering algorithms and read each zone's risk on the map.",
     eyebrow="Threat map · geographic clustering", icon_name="flame",
     chips=[("layers", "4 algorithms"), ("target", f"{n_dep} zones deployed ({deployed})"),
            ("alert", "risk = density × severity")])

# ---- controls: one row, four equal columns -------------------------------------------------------------
with st.container(key="panel_ctl"):
    f1, f2, f3, f4 = st.columns(4)
    algo = f1.selectbox("Algorithm", algos, index=algos.index(deployed),
                        format_func=lambda a: f"{a} (deployed)" if a == deployed else a)
    view = f2.selectbox("Colour by", ["Risk level", "Zone", "Density heatmap"])
    types = f3.multiselect("Crime types", sorted(df["primary_type"].cat.categories), placeholder="All crime types")
    periods = f4.multiselect("Time of day", ["Late Night (0-5)", "Morning (6-11)", "Afternoon (12-17)",
                                             "Evening (18-23)"], placeholder="All day")

zcol = ZONE_COLS[algo]
prof = prof_all[prof_all["algorithm"] == algo].copy()
risk_of = dict(zip(prof["zone"], prof["risk_level"]))
d = df
if types:
    d = d[d["primary_type"].isin(types)]
if periods:
    d = d[d["time_period"].isin(periods)]
if d.empty:
    st.warning("No crimes match these filters.")
    st.stop()

# ---- map ---------------------------------------------------------------------------------------------
section("Live threat map", f"{algo} zones · outlines show each zone's boundary, coloured by risk", "map")
# The map is the heaviest thing in the app: fewer points (still dense at this zoom) and short hover text keep the
# chart small, so the page switches without lag. Traces are built directly, one per colour group.
n_pts = 7_000 if T["mobile"] else 12_000
pts = d.sample(min(len(d), n_pts), random_state=0)
zone_txt = pts[zcol].map(lambda z: "Noise" if z < 0 else f"Zone {z}")
risk_txt = pts[zcol].map({z: risk_label(r) for z, r in risk_of.items()}).fillna("Not in a hotspot")
hover_txt = (pts["primary_type"].astype(str).str.title() + "<br>" + zone_txt + " · " + risk_txt + "<br>"
             + pts["date"].dt.strftime("%d %b %Y %H:%M"))

common = dict(zoom=8.9 if T["mobile"] else 9.6, center=CHICAGO_CENTER, map_style=MAP_STYLE,
              height=470 if T["mobile"] else 620)
if view == "Density heatmap":
    fig = px.density_map(d.sample(min(len(d), 50_000), random_state=0), lat="latitude", lon="longitude", radius=6,
                         color_continuous_scale=T["ramp"], **common)
    fig.update_layout(coloraxis_colorbar=dict(title="Density"))
else:
    if view == "Risk level":
        groups = risk_txt
        cmap = {risk_label(r): RISK_COLORS[r] for r in RISK_ORDER} | {"Not in a hotspot": NOISE_GREY}
    else:
        groups = zone_txt
        zc = cluster_color_map(prof["zone"].tolist() + ([-1] if (pts[zcol] < 0).any() else []))
        cmap = {("Noise" if z < 0 else f"Zone {z}"): c for z, c in zc.items()}
    fig = go.Figure()
    for name, colour in cmap.items():
        m = (groups == name).to_numpy()
        if not m.any():
            continue
        fig.add_trace(go.Scattermap(lat=pts["latitude"].to_numpy()[m].round(5), lon=pts["longitude"].to_numpy()[m].round(5),
                                    mode="markers", name=name, marker=dict(size=5, color=colour, opacity=0.5),
                                    text=hover_txt.to_numpy()[m], hovertemplate="%{text}<extra></extra>"))
    fig.update_layout(map=dict(style=MAP_STYLE, center=CHICAGO_CENTER, zoom=common["zoom"]), height=common["height"])

# cluster boundaries (convex hull of each zone's core 95% of crimes) + centre labels
for z, poly in clu["hulls"][algo].items():
    lat, lon = zip(*(poly + poly[:1]))
    lvl = risk_of.get(int(z), "Low")
    fig.add_trace(go.Scattermap(lat=lat, lon=lon, mode="lines", line=dict(width=2, color=RISK_COLORS[lvl]),
                                hoverinfo="skip", showlegend=False))
fig.add_trace(go.Scattermap(
    lat=prof["centroid_lat"], lon=prof["centroid_lon"], mode="markers+text",
    marker=dict(size=13, color="#ffffff"), text=[f"Z{z}" for z in prof["zone"]],
    textfont=dict(size=12, color="#191919"), showlegend=False,
    customdata=prof[["zone", "crimes", "risk_level", "top_crime_types"]],
    hovertemplate="<b>Zone %{customdata[0]}</b> - %{customdata[2]} risk<br>%{customdata[1]:,} crimes<br>"
                  "%{customdata[3]}<extra></extra>"))
fig.update_layout(margin=dict(l=0, r=0, t=0, b=0), legend=dict(y=0.98, x=0.01, font=dict(color="#e8eef9")))
chart(fig)
note(f"Showing {len(pts):,} of {len(d):,} matching crimes from the map sample. Outlines: convex hull around each "
     "zone's core 95% of crimes. Risk = crimes per km² × average severity, split into thirds.")

# ---- model scorecard: five equal tiles -----------------------------------------------------------------
m = next(r for r in clu["comparison"] if r["algorithm"] == algo)
stats([("Zones", int(m["n_clusters"]), algo, "layers", "acc"),
       ("Silhouette", f"{m['silhouette']:.3f}", "higher = tighter zones", "target"),
       ("Davies-Bouldin", f"{m['davies_bouldin']:.3f}", "lower = better separated", "chart"),
       ("Crimes in a zone", f"{100 * m['coverage']:.1f}%", "coverage of the city", "shield"),
       ("Parameters", m["parameters"], "chosen by search", "cpu")])

# ---- zone profiles: two equal columns ------------------------------------------------------------------
section(f"Zone profiles · {algo}", f"computed on all {load_summary()['total_crimes']:,} crimes, sorted by density",
        "layers")
H = 480  # chart card and table share one height
left, right = st.columns(2)
with left:
    pb = prof.sort_values("crimes_per_km2")
    fig = go.Figure(go.Bar(
        x=pb["crimes_per_km2"], y=[f"Zone {z} · {risk_label(r)}" for z, r in zip(pb["zone"], pb["risk_level"])],
        orientation="h", marker_color=[RISK_COLORS[r] for r in pb["risk_level"]],
        customdata=pb[["risk_level", "crimes"]],
        hovertemplate="%{y}: %{x:,.0f} crimes/km²<br>%{customdata[1]:,} crimes<extra></extra>"))
    fig.update_layout(title="Crime density by zone (crimes / km²)", height=H)
    chart(fig)
with right:
    table = prof.sort_values("crimes_per_km2", ascending=False).assign(Risk=prof["risk_level"].map(risk_label))[
        ["zone", "Risk", "crimes", "area_km2", "crimes_per_km2", "top_crime_types", "arrest_rate_pct",
         "violent_pct", "main_districts"]]
    st.dataframe(
        table, hide_index=True, width="stretch", height=H - 2, row_height=(H - 5) // (len(table) + 1),
        column_config={
            "zone": st.column_config.NumberColumn("Zone", width="small"),
            "crimes": st.column_config.NumberColumn("Crimes", format="%d"),
            "area_km2": st.column_config.NumberColumn("Area km²", format="%.1f"),
            "crimes_per_km2": st.column_config.NumberColumn("Crimes/km²", format="%.0f"),
            "top_crime_types": "Dominant crime types",
            "arrest_rate_pct": st.column_config.NumberColumn("Arrest %", format="%.1f"),
            "violent_pct": st.column_config.NumberColumn("Violent %", format="%.1f"),
            "main_districts": "Main districts",
        })

if algo == "Hierarchical":
    section("How zones nest", "Ward dendrogram and how the 3 broad regions split into zones (10K linkage sample)",
            "route")
    left, right = st.columns(2)
    left.image(str(FIGURES / "21_dendrogram.png"), width="stretch")
    right.dataframe(pd.DataFrame(clu["hierarchy_nesting"]), width="stretch")

footer()
