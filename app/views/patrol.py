"""Patrol Planner (green theme): rank hotspot zones for a chosen shift and split patrol units between them."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app_utils import (chart, CHICAGO_CENTER, DAY_ORDER, MAP_STYLE, RISK_COLORS, footer, hero, load_clustering,
                       load_profiles, load_summary, load_zone_hour, note, page_theme, predict_zone, risk_badge,
                       risk_label, section, stats)

T = page_theme("green")
clu = load_clustering()
s = load_summary()
algo = clu["selected_algorithm"]
prof = load_profiles().query("algorithm == @algo").set_index("zone")
zh = load_zone_hour()
weeks = s["n_days"] / 7

hero('Patrol <span class="acc">Planner</span>',
     f"Pick a shift. Zones of the deployed {algo} model are ranked by how much crime happened there at that "
     "time, and your patrol units are split between them.",
     eyebrow="Shift deployment", icon_name="route",
     chips=[("map", f"{len(prof)} patrol zones"), ("calendar", f"{weeks:.0f} weeks of history"),
            ("users", "units ∝ expected crimes × severity")])

# ---- shift controls: five equal columns ----------------------------------------------------------------
with st.container(key="panel_ctl"):
    c1, c2, c3, c4, c5 = st.columns(5)
    day = c1.selectbox("Day", DAY_ORDER, index=4)
    start = c2.selectbox("Shift starts", list(range(24)), index=20, format_func=lambda h: f"{h:02d}:00")
    length = c3.selectbox("Shift length", [2, 4, 6, 8, 10, 12], index=3, format_func=lambda h: f"{h} hours")
    focus = c4.selectbox("Focus", ["All crimes", "Violent crimes only"])
    units = c5.number_input("Patrol units", 1, 200, 20)

# (weekday, hour) slots in the shift - wraps past midnight into the next day
d0 = DAY_ORDER.index(day)
slots = [((d0 + (start + i) // 24) % 7, (start + i) % 24) for i in range(length)]
sel = zh.merge(pd.DataFrame(slots, columns=["day_of_week_num", "hour"]), on=["day_of_week_num", "hour"])
sel = sel[sel["zone"] >= 0]
metric = "violent" if focus.startswith("Violent") else "crimes"
exp = (sel.groupby("zone")[metric].sum() / weeks).reindex(prof.index, fill_value=0)
top_types = (sel.groupby(["zone", "primary_type"])["crimes"].sum().reset_index()
               .sort_values("crimes", ascending=False).groupby("zone").head(3)
               .groupby("zone")["primary_type"].agg(lambda t: ", ".join(x.title() for x in t)))

# allocate units proportionally to expected crimes x zone severity (largest-remainder rounding)
weight = exp * prof["avg_severity"]
share = weight / weight.sum() if weight.sum() > 0 else weight
raw = share * units
alloc = np.floor(raw).astype(int)
alloc[(raw - alloc).sort_values(ascending=False).index[: units - alloc.sum()]] += 1

plan = pd.DataFrame({"zone": prof.index, "risk_level": prof["risk_level"], "expected": exp.values,
                     "units": alloc.values, "top": top_types.reindex(prof.index).fillna("-").values,
                     "lat": prof["centroid_lat"], "lon": prof["centroid_lon"],
                     "districts": prof["main_districts"]}).sort_values("expected", ascending=False)
end = (start + length) % 24
label = "violent crimes" if metric == "violent" else "crimes"
top = plan.iloc[0]

stats([(f"Expected {label}", f"{plan['expected'].sum():.0f}", f"average over {weeks:.0f} weeks", "target", "acc"),
       ("Busiest zone", f"Zone {top['zone']}", f"{top['expected']:.1f} expected · {risk_label(top['risk_level'])}",
        "flame"),
       ("Shift window", f"{day[:3]} {start:02d}–{end:02d}h", f"{length} hours", "clock"),
       ("Units to busiest zone", f"{int(top['units'])} of {units}", "largest single allocation", "users")])

# ---- deployment: map and plan, two equal columns -------------------------------------------------------
section("Deployment plan", f"{units} units across {len(plan)} zones for {day} {start:02d}:00 – {end:02d}:00", "route")
H = 450 if T["mobile"] else 560
left, right = st.columns(2)
with left:
    fig = go.Figure()
    for z, poly in clu["hulls"][algo].items():
        lat, lon = zip(*(poly + poly[:1]))
        fig.add_trace(go.Scattermap(lat=lat, lon=lon, mode="lines", fill="toself", hoverinfo="skip",
                                    line=dict(width=1.5, color=RISK_COLORS[prof.loc[int(z), "risk_level"]]),
                                    fillcolor="rgba(52,211,153,0.05)", showlegend=False))
    size = 14 + 36 * np.sqrt(plan["expected"] / max(plan["expected"].max(), 1e-9))
    fig.add_trace(go.Scattermap(
        lat=plan["lat"], lon=plan["lon"], mode="markers+text", text=[f"Z{z}" for z in plan["zone"]],
        marker=dict(size=size, color=[RISK_COLORS[r] for r in plan["risk_level"]], opacity=0.85),
        textfont=dict(color="#191919", size=12), showlegend=False,
        customdata=plan[["zone", "expected", "units", "risk_level"]],
        hovertemplate="<b>Zone %{customdata[0]}</b> (%{customdata[3]} risk)<br>%{customdata[1]:.1f} expected "
                      f"{label}<br>" + "%{customdata[2]} units<extra></extra>"))
    fig.update_layout(map=dict(style=MAP_STYLE, center=CHICAGO_CENTER, zoom=8.9 if T["mobile"] else 9.3), height=H,
                      margin=dict(l=0, r=0, t=0, b=0))
    chart(fig)
with right:
    st.dataframe(
        plan.assign(Risk=plan["risk_level"].map(risk_label))[["zone", "Risk", "expected", "units", "top", "districts"]],
        hide_index=True, width="stretch", height=H - 2, row_height=(H - 5) // (len(plan) + 1),
        column_config={"zone": st.column_config.NumberColumn("Zone", width="small"),
                       "expected": st.column_config.ProgressColumn(f"Expected {label}", format="%.1f",
                                                                   min_value=0, max_value=float(plan["expected"].max())),
                       "units": st.column_config.NumberColumn("Units", format="%d"),
                       "top": "Most likely crimes", "districts": "Police districts"})
note("Circle size = expected crimes in the shift; colour = the zone's overall risk level "
     "(▲ High, ■ Medium, ● Low). Units are split in proportion to expected crimes × the zone's average severity.")

# ---- check a location: three equal columns -------------------------------------------------------------
section("Check a location", "which patrol zone covers a point, and what to expect there this shift", "target")
with st.container(key="panel_loc"):
    l1, l2, l3 = st.columns(3, vertical_alignment="center")
    lat = l1.number_input("Latitude", 41.60, 42.03, 41.8781, format="%.4f")
    lon = l2.number_input("Longitude", -87.95, -87.50, -87.6298, format="%.4f")
    zone = predict_zone(lat, lon)
    with l3:
        if zone < 0 or zone not in prof.index:
            st.info("This location is outside every hotspot zone found by the model.")
        else:
            p = prof.loc[zone]
            z_exp = plan.set_index("zone").loc[zone, "expected"]
            st.markdown(
                f'<div class="piq-result"><div class="z">Zone {zone} {risk_badge(p["risk_level"])}</div><ul>'
                f'<li>{int(p["crimes"]):,} crimes ({p["crimes_per_km2"]:.0f} per km²), arrest rate '
                f'{p["arrest_rate_pct"]:.1f}%</li><li>Dominant: {p["top_crime_types"]}</li>'
                f'<li>Expected {label} this shift: <b>{z_exp:.1f}</b></li></ul></div>', unsafe_allow_html=True)

footer()
