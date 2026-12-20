"""Temporal Patterns (yellow theme): weekday x hour heatmap, daily rhythm, seasonality, temporal clusters, peak danger."""
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from app_utils import (chart, CATEGORICAL, DAY_ORDER, MONTHS, card_grid, footer, hero, load_clustering, load_daily,
                       load_summary, load_temporal_agg, note, page_theme, section, stats)

T = page_theme("yellow")
agg = load_temporal_agg()
clu = load_clustering()
ACC = T["acc"]

hero('Temporal <span class="acc">Patterns</span>',
     f"When crime happens, by hour, weekday, month and season, across all {load_summary()['total_crimes']:,} crimes.",
     eyebrow="Time intelligence · temporal clustering", icon_name="clock",
     chips=[("clock", "24 h × 7 days"), ("layers", f"{len(clu['temporal_profiles'])} temporal patterns"),
            ("calendar", "seasonality per day")])

# ---- controls: two equal columns -----------------------------------------------------------------------
with st.container(key="panel_ctl"):
    f1, f2 = st.columns(2, vertical_alignment="bottom")
    types = f1.multiselect("Crime types", sorted(agg["primary_type"].unique()), placeholder="All crime types")
    drop_midnight = f2.toggle("Hide 00:00 date-only records", value=True,
                              help="Many reports have a date but no time; they are stamped 00:00 and inflate midnight.")
a = agg[agg["primary_type"].isin(types)] if types else agg
if drop_midnight:
    a = a[a["hour"] != 0]
if a.empty:
    st.warning("No crimes match these filters.")
    st.stop()

hm = a.pivot_table(index="day_of_week_num", columns="hour", values="crimes", aggfunc="sum").reindex(range(7))
peak = hm.stack().idxmax()
by_hour = a.groupby("hour")["crimes"].sum()
wkend = a[a["day_of_week_num"] >= 5]["crimes"].sum() / a["crimes"].sum()
v = a.groupby("hour")[["crimes", "violent"]].sum()
v["violent_pct"] = 100 * v["violent"] / v["crimes"]
stats([("Peak slot", f"{DAY_ORDER[peak[0]][:3]} {peak[1]:02d}:00", f"{int(hm.stack().max()):,} crimes", "flame"),
       ("Busiest hour", f"{by_hour.idxmax():02d}:00", f"{by_hour.max() / by_hour.sum():.1%} of the day", "clock"),
       ("Weekend share", f"{wkend:.1%}", "Sat + Sun (2 of 7 days = 28.6%)", "calendar"),
       ("Most violent hour", f"{v['violent_pct'].idxmax():02d}:00", f"{v['violent_pct'].max():.1f}% violent", "alert")])

# ---- weekday x hour ------------------------------------------------------------------------------------
section("Weekday × hour", "darker = fewer crimes, brighter = more", "calendar")
fig = px.imshow(hm.values, x=[f"{h:02d}" for h in hm.columns], y=DAY_ORDER, color_continuous_scale=T["ramp"],
                aspect="auto", labels=dict(x="Hour", y="", color="Crimes"))
fig.update_traces(hovertemplate="%{y} %{x}:00 - %{z:,} crimes<extra></extra>", xgap=3, ygap=3)
fig.update_layout(title="When crimes happen: weekday × hour", height=380)
chart(fig)

# ---- daily rhythm: two equal columns -------------------------------------------------------------------
section("Daily rhythm", "how the 24 hours differ between weekdays and weekends", "clock")
left, right = st.columns(2)
with left:
    wk = a.assign(part=a["day_of_week_num"].ge(5).map({True: "Weekend", False: "Weekday"}))
    wk = wk.groupby(["part", "hour"])["crimes"].sum().reset_index()
    wk["pct"] = 100 * wk["crimes"] / wk.groupby("part")["crimes"].transform("sum")
    fig = px.line(wk, x="hour", y="pct", color="part", markers=True,
                  color_discrete_map={"Weekday": CATEGORICAL[0], "Weekend": CATEGORICAL[1]},
                  labels={"pct": "% of that group's crimes", "hour": "Hour", "part": ""},
                  title="Weekday vs weekend hourly profile")
    fig.update_traces(hovertemplate="%{x}:00 - %{y:.1f}%<extra></extra>", line=dict(width=2), marker=dict(size=8))
    fig.update_layout(height=360, hovermode="x unified")
    fig.update_xaxes(dtick=2)
    chart(fig)
with right:
    fig = go.Figure(go.Bar(x=v.index, y=v["violent_pct"], marker_color=ACC,
                           hovertemplate="%{x}:00 - %{y:.1f}% violent<extra></extra>"))
    fig.update_layout(title="Share of crimes that are violent, by hour", height=360, xaxis_title="Hour",
                      yaxis_title="% violent", xaxis=dict(dtick=2))
    chart(fig)

# ---- seasonality: two equal columns --------------------------------------------------------------------
section("Seasonality", "average crimes per day (the data does not cover every month equally)", "sparkles")
daily = load_daily()
if types:
    daily = daily[daily["primary_type"].isin(types)]
d = daily.groupby("date_only")["crimes"].sum().reset_index()
d["month"] = d["date_only"].dt.month
d["season"] = d["month"].map({12: "Winter", 1: "Winter", 2: "Winter", 3: "Spring", 4: "Spring", 5: "Spring",
                              6: "Summer", 7: "Summer", 8: "Summer", 9: "Fall", 10: "Fall", 11: "Fall"})
left, right = st.columns(2)
with left:
    m = d.groupby("month")["crimes"].mean().reindex(range(1, 13))
    fig = go.Figure(go.Bar(x=MONTHS, y=m.values, marker_color=ACC,
                           hovertemplate="%{x}: %{y:.0f} crimes/day<extra></extra>"))
    fig.update_layout(title="Average crimes per day, by month", height=340, yaxis_title="Crimes per day")
    chart(fig)
with right:
    s = d.groupby("season")["crimes"].mean().reindex(["Winter", "Spring", "Summer", "Fall"])
    fig = go.Figure(go.Bar(x=s.index, y=s.values, marker_color=ACC,
                           hovertemplate="%{x}: %{y:.0f} crimes/day<extra></extra>"))
    fig.update_layout(title="Average crimes per day, by season", height=340, yaxis_title="Crimes per day")
    chart(fig)

# ---- temporal clusters ----------------------------------------------------------------------------------
tp = pd.DataFrame(clu["temporal_profiles"])
best = next(r for r in clu["temporal_search"] if r["k"] == len(tp))
section("Temporal crime patterns", f"K-Means on hour / weekday / month · {len(tp)} patterns · silhouette "
        f"{best['silhouette']:.3f}", "layers")
card_grid([f'<div class="k"><i style="background:{CATEGORICAL[i]}"></i>{r["share_pct"]:.1f}% of crimes</div>'
           f'<div class="v">{r["pattern"]}</div><div class="d">Peak {r["peak_hours"]} · weekend {r["weekend_pct"]:.0f}%'
           f'<br>{r["top_crime_types"]}</div>' for i, r in tp.iterrows()])
st.dataframe(tp[["pattern", "crimes", "share_pct", "peak_hours", "weekend_pct", "top_months", "top_crime_types",
                 "violent_pct", "arrest_rate_pct"]], hide_index=True, width="stretch",
             column_config={"pattern": "Pattern", "crimes": st.column_config.NumberColumn("Crimes", format="%d"),
                            "share_pct": st.column_config.NumberColumn("Share %", format="%.1f"),
                            "peak_hours": "Peak hours",
                            "weekend_pct": st.column_config.NumberColumn("Weekend %", format="%.0f"),
                            "top_months": "Top months", "top_crime_types": "Top crime types",
                            "violent_pct": st.column_config.NumberColumn("Violent %", format="%.1f"),
                            "arrest_rate_pct": st.column_config.NumberColumn("Arrest %", format="%.1f")})

# ---- crime-type profiles + peak danger: two equal columns ------------------------------------------------
ct = pd.DataFrame(clu["crime_type_profiles"])
meta = clu["crime_type_profile_meta"]
section("Crime-type rhythms & peak danger", f"crime types grouped by their 24-hour curve (k={meta['k']}, "
        f"silhouette {meta['silhouette']:.3f}) and the riskiest slots for violent crime", "alert")
left, right = st.columns(2)
with left:
    fig = go.Figure()
    for i, r in ct.iterrows():
        fig.add_scatter(x=list(range(1, 24)) if len(r["hourly_shape"]) == 23 else list(range(24)),
                        y=[100 * x for x in r["hourly_shape"]], mode="lines", name=r["label"],
                        line=dict(color=CATEGORICAL[i], width=2),
                        hovertemplate="%{x}:00 - %{y:.1f}%<extra>" + r["label"] + "</extra>")
    fig.update_layout(title="24-hour shape of each crime-type profile", height=420, xaxis_title="Hour",
                      yaxis_title="% of the profile's crimes", xaxis=dict(dtick=3),
                      legend=dict(y=-0.3, yanchor="top"), margin=dict(b=110))
    chart(fig)
with right:
    pk = pd.DataFrame(clu["peak_danger"]["violent_top_slots"])
    pk["slot"] = pk["day"].str[:3] + " " + pk["hour"].map(lambda h: f"{h:02d}:00")
    fig = go.Figure(go.Bar(x=pk["crimes"][::-1], y=pk["slot"][::-1], orientation="h", marker_color=ACC,
                           hovertemplate="%{y}: %{x:,} violent crimes<extra></extra>"))
    fig.update_layout(height=420, title="Top 10 weekday-hour slots for violent crime", xaxis_title="Violent crimes")
    chart(fig)
card_grid([f'<div class="k"><i style="background:{CATEGORICAL[i]}"></i>Profile {i + 1}</div>'
           f'<div class="v">{r["label"]}</div><div class="d">{r["crime_types"]}</div>' for i, r in ct.iterrows()])

footer()
