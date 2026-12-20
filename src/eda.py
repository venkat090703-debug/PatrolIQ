"""STEP 2 - Exploratory Data Analysis.

Charts go to reports/figures/, written findings (with the actual numbers) to reports/eda_report.md.
Reads the feature table so season / time-period / severity are available.

Run:  python -m src.eda
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import DAY_ORDER, FEATURES_PARQUET, FIGURES_DIR, REPORTS_DIR, SEASON_ORDER, ensure_dirs
from src.feature_engineering import FEATURE_GROUPS, MODEL_FEATURES
from src.viz_style import CATEGORICAL, INK_2, apply_matplotlib_style, sequential_cmap

BLUE, ORANGE = CATEGORICAL[0], CATEGORICAL[1]


def save(fig, name: str) -> str:
    path = FIGURES_DIR / f"{name}.png"
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return f"figures/{name}.png"


def main() -> None:
    ensure_dirs()
    apply_matplotlib_style()
    df = pd.read_parquet(FEATURES_PARQUET)
    n = len(df)
    figs, notes = [], []

    # 1. crime type distribution ------------------------------------------------------------------
    types = df["primary_type"].value_counts()
    fig, ax = plt.subplots(figsize=(9, 9))
    ax.barh(types.index[::-1], types.values[::-1], color=BLUE, height=0.7)
    ax.set_xscale("log")
    ax.set_title(f"Crimes by type ({types.size} types, log scale)")
    ax.set_xlabel("Number of crimes")
    ax.grid(axis="y", visible=False)
    figs.append(("Crime type distribution", save(fig, "01_crime_types")))
    top5 = types.head(5)
    notes.append(f"**{types.size} crime types.** The top 5 ({', '.join(top5.index.str.title())}) account for "
                 f"{100 * top5.sum() / n:.1f}% of all crimes; THEFT alone is {100 * types.iloc[0] / n:.1f}%.")

    # 2. hourly ---------------------------------------------------------------------------------------
    hourly = df["hour"].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(hourly.index, hourly.values, color=BLUE, width=0.75)
    ax.set_xticks(range(24))
    ax.set_title("Crimes by hour of day")
    ax.set_xlabel("Hour")
    ax.set_ylabel("Crimes")
    ax.grid(axis="x", visible=False)
    figs.append(("Hourly pattern", save(fig, "02_hourly")))
    no_midnight = hourly.drop(0)
    midnight_share = 100 * hourly.loc[0] / n
    exact_midnight = 100 * (df["date"].dt.hour.eq(0) & df["date"].dt.minute.eq(0)).mean()
    notes.append(f"**Time of day.** The 00:00-00:59 hour holds {midnight_share:.1f}% of records, but "
                 f"{exact_midnight:.1f}% are stamped exactly 00:00 - reports with a date and no time. Ignoring that "
                 f"hour, crime peaks at "
                 f"{no_midnight.idxmax()}:00 and is lowest at {hourly.idxmin()}:00. The afternoon/evening block "
                 f"12:00-20:59 holds {100 * df['hour'].between(12, 20).mean():.1f}% of crimes.")

    # 3. hour x day heatmap ---------------------------------------------------------------------------
    hd = pd.crosstab(df["day_of_week"], df["hour"]).reindex(DAY_ORDER)
    fig, ax = plt.subplots(figsize=(12, 3.8))
    im = ax.imshow(hd.values, aspect="auto", cmap=sequential_cmap())
    ax.set_yticks(range(7), [d[:3] for d in DAY_ORDER])
    ax.set_xticks(range(24))
    ax.set_xlabel("Hour")
    ax.set_title("When crimes happen: day of week x hour")
    ax.grid(False)
    fig.colorbar(im, ax=ax, label="Crimes", shrink=0.8)
    figs.append(("Day x hour heatmap", save(fig, "03_day_hour_heatmap")))
    dow = df["day_of_week"].value_counts().reindex(DAY_ORDER)
    notes.append(f"**Day of week.** Busiest day: {dow.idxmax()} ({dow.max():,}); quietest: {dow.idxmin()} "
                 f"({dow.min():,}). Weekend share is {100 * df['is_weekend'].mean():.1f}% (2 of 7 days = 28.6%).")

    # 4. daily trend ----------------------------------------------------------------------------------
    daily = df.groupby("date_only").size()
    daily = daily[daily.index < daily.index.max()]  # last day is partial
    weekly = daily.rolling(7, center=True).mean()
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(daily.index, daily.values, color="#9dc8f7", linewidth=1, label="Daily")
    ax.plot(weekly.index, weekly.values, color=BLUE, linewidth=2, label="7-day average")
    ax.set_title("Daily crime count over the sample period")
    ax.set_ylabel("Crimes per day")
    ax.legend()
    figs.append(("Daily trend", save(fig, "04_daily_trend")))
    notes.append(f"**Trend.** The sample covers {daily.index.min():%d %b %Y} to {df['date'].max():%d %b %Y} "
                 f"({daily.size} full days), averaging {daily.mean():.0f} crimes/day (min {daily.min()}, "
                 f"max {daily.max()}).")

    # 5. month & season -------------------------------------------------------------------------------
    per_day_month = df.groupby("month").size() / df.groupby("month")["date_only"].nunique()
    season = df.groupby("season").size() / df.groupby("season")["date_only"].nunique()
    season = season.reindex(SEASON_ORDER)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].bar(per_day_month.index, per_day_month.values, color=BLUE, width=0.7)
    axes[0].set_xticks(range(1, 13), ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct",
                                      "Nov", "Dec"])
    axes[0].set_title("Average crimes per day, by month")
    axes[1].bar(season.index, season.values, color=BLUE, width=0.6)
    axes[1].set_title("Average crimes per day, by season")
    for a in axes:
        a.grid(axis="x", visible=False)
    figs.append(("Monthly and seasonal pattern", save(fig, "05_month_season")))
    notes.append(f"**Seasonality** (normalised per day, because the sample does not cover every month equally): "
                 f"{season.idxmax()} is the busiest season ({season.max():.0f}/day) and {season.idxmin()} the "
                 f"quietest ({season.min():.0f}/day); peak month is "
                 f"{pd.Timestamp(2000, int(per_day_month.idxmax()), 1):%B}.")

    # 6. arrest rate by type --------------------------------------------------------------------------
    common = types[types >= 500].index
    arrest = df[df["primary_type"].isin(common)].groupby("primary_type")["arrest"].mean().sort_values()
    fig, ax = plt.subplots(figsize=(9, 7))
    ax.barh(arrest.index.str.title(), 100 * arrest.values, color=BLUE, height=0.7)
    ax.axvline(100 * df["arrest"].mean(), color=INK_2, linestyle="--", linewidth=1)
    ax.text(100 * df["arrest"].mean() + 1, 0, f"overall {100 * df['arrest'].mean():.1f}%", color=INK_2, fontsize=9)
    ax.set_xlabel("Arrest rate (%)")
    ax.set_title("Arrest rate by crime type (types with 500+ crimes)")
    ax.grid(axis="y", visible=False)
    figs.append(("Arrest rate by type", save(fig, "06_arrest_rate")))
    notes.append(f"**Arrests.** Overall arrest rate is {100 * df['arrest'].mean():.1f}%. Highest: "
                 f"{arrest.index[-1].title()} ({100 * arrest.iloc[-1]:.0f}%), {arrest.index[-2].title()} "
                 f"({100 * arrest.iloc[-2]:.0f}%) - offences discovered *by* police. Lowest: "
                 f"{arrest.index[0].title()} ({100 * arrest.iloc[0]:.1f}%).")

    # 7. domestic -------------------------------------------------------------------------------------
    dom = df[df["primary_type"].isin(common)].groupby("primary_type")["domestic"].mean().sort_values().tail(10)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.barh(dom.index.str.title(), 100 * dom.values, color=ORANGE, height=0.7)
    ax.set_xlabel("Share flagged domestic (%)")
    ax.set_title("Crime types most often domestic")
    ax.grid(axis="y", visible=False)
    figs.append(("Domestic incidents", save(fig, "07_domestic")))
    corr = df[["arrest", "domestic"]].corr().iloc[0, 1]
    arr_dom = df.groupby("domestic")["arrest"].mean()
    notes.append(f"**Domestic incidents** are {100 * df['domestic'].mean():.1f}% of crimes. Arrest rate is "
                 f"{100 * arr_dom.get(1, 0):.1f}% for domestic vs {100 * arr_dom.get(0, 0):.1f}% for non-domestic "
                 f"(phi correlation arrest-domestic = {corr:.3f}).")

    # 8. geography ------------------------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(7, 9))
    hb = ax.hexbin(df["longitude"], df["latitude"], gridsize=90, cmap=sequential_cmap(), bins="log", mincnt=1)
    ax.set_aspect(1 / np.cos(np.radians(41.85)))
    ax.set_title("Crime density across Chicago (log scale)")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.grid(False)
    fig.colorbar(hb, ax=ax, label="Crimes per hexagon (log scale)", shrink=0.6)
    figs.append(("Geographic density", save(fig, "08_geo_density")))
    district = df["district"].value_counts()
    district = district[district >= 1000]  # drop special codes (e.g. 31) with a handful of records
    top_ca = df["community_area"].value_counts().head(3)
    cells = df["grid_cell"].value_counts()
    top_cells_share = 100 * cells.head(int(0.05 * cells.size)).sum() / n
    notes.append(f"**Geography.** Crime is concentrated: the busiest 5% of ~1 km grid cells hold "
                 f"{top_cells_share:.1f}% of crimes. The busiest police district is {district.idxmax()} "
                 f"({district.max():,} crimes), the quietest {district.idxmin()} ({district.min():,}). Busiest community "
                 f"areas (CPD numbering): " + ", ".join(f"#{a} ({c:,})" for a, c in top_ca.items()) + ".")

    # 9. district bars --------------------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.bar(district.index.astype(str), district.values, color=BLUE, width=0.7)
    ax.set_title("Crimes by police district (sorted)")
    ax.set_xlabel("District")
    ax.grid(axis="x", visible=False)
    figs.append(("Crimes by district", save(fig, "09_districts")))

    # 10. location types ------------------------------------------------------------------------------
    loc = df["location_description"].value_counts().head(15)
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.barh(loc.index[::-1].str.title(), loc.values[::-1], color=BLUE, height=0.7)
    ax.set_title("Top 15 location types")
    ax.grid(axis="y", visible=False)
    figs.append(("Location types", save(fig, "10_locations")))
    notes.append(f"**Where.** {loc.index[0].title()} ({100 * loc.iloc[0] / n:.1f}%), {loc.index[1].title()} "
                 f"({100 * loc.iloc[1] / n:.1f}%) and {loc.index[2].title()} ({100 * loc.iloc[2] / n:.1f}%) are the "
                 f"most common locations.")

    # 11. violent vs all, by hour ---------------------------------------------------------------------
    share_all = df["hour"].value_counts(normalize=True).sort_index() * 100
    share_violent = df.loc[df["is_violent"] == 1, "hour"].value_counts(normalize=True).sort_index() * 100
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(share_all.index, share_all.values, color=BLUE, label="All crimes", marker="o", markersize=4)
    ax.plot(share_violent.index, share_violent.values, color=ORANGE, label="Violent crimes", marker="o",
            markersize=4)
    ax.set_xticks(range(24))
    ax.set_ylabel("% of crimes in that group")
    ax.set_title("Hourly profile: violent vs all crimes")
    ax.legend()
    figs.append(("Violent crime timing", save(fig, "11_violent_hourly")))
    late = df["hour"].isin([22, 23, 0, 1, 2])
    violent_late = 100 * df.loc[late & (df["hour"] != 0), "is_violent"].mean()
    notes.append(f"**Violent crime timing.** Between 22:00 and 02:59 (excluding the 00:00 date-only spike) "
                 f"{violent_late:.1f}% of crimes are violent, vs {100 * df['is_violent'].mean():.1f}% over the "
                 f"whole day - late night is when violent crime makes up the largest share.")

    # 12. weekday vs weekend --------------------------------------------------------------------------
    wk = df.groupby(["is_weekend", "hour"]).size().unstack(0)
    wk = wk / wk.sum() * 100
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(wk.index, wk[0], color=BLUE, label="Weekday", marker="o", markersize=4)
    ax.plot(wk.index, wk[1], color=ORANGE, label="Weekend", marker="o", markersize=4)
    ax.set_xticks(range(24))
    ax.set_ylabel("% of that group's crimes")
    ax.set_title("Weekday vs weekend hourly profile")
    ax.legend()
    figs.append(("Weekday vs weekend", save(fig, "12_weekday_weekend")))
    wk_night = wk.loc[[1, 2, 3, 4]].sum()
    notes.append(f"**Weekday vs weekend.** 01:00-04:59 holds {wk_night[1]:.1f}% of weekend crimes vs "
                 f"{wk_night[0]:.1f}% of weekday crimes - weekends shift crime into the early hours.")

    # 13. feature correlation -------------------------------------------------------------------------
    corrm = df[MODEL_FEATURES].sample(min(n, 100_000), random_state=0).corr()
    fig, ax = plt.subplots(figsize=(11, 9))
    im = ax.imshow(corrm.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corrm)), corrm.columns, rotation=90, fontsize=8)
    ax.set_yticks(range(len(corrm)), corrm.columns, fontsize=8)
    ax.set_title("Correlation between engineered features")
    ax.grid(False)
    fig.colorbar(im, ax=ax, shrink=0.7)
    figs.append(("Feature correlation", save(fig, "13_feature_correlation")))

    # statistical summary -----------------------------------------------------------------------------
    summary = df[["hour", "month", "crime_severity_score", "dist_downtown_km", "cell_crime_count",
                  "arrest", "domestic", "is_weekend", "is_violent"]].describe().T.round(3)

    lines = ["# PatrolIQ - Exploratory Data Analysis", "",
             f"Dataset after cleaning: **{n:,} crimes**, {df['date'].min():%d %b %Y} - {df['date'].max():%d %b %Y}.",
             "", "## Key insights", "", *[f"{i}. {t}" for i, t in enumerate(notes, 1)], "",
             "## Statistical summary", "", summary.to_markdown(), "",
             "## Engineered feature groups", "",
             *[f"- **{g}**: {', '.join(f)}" for g, f in FEATURE_GROUPS.items()], "", "## Figures", ""]
    lines += [f"### {title}\n\n![{title}]({path})\n" for title, path in figs]
    (REPORTS_DIR / "eda_report.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"EDA: {len(figs)} figures, report -> {REPORTS_DIR / 'eda_report.md'}")
    for t in notes:
        print(" -", t)


if __name__ == "__main__":
    main()
