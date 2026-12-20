"""Model Performance (grey theme): algorithm comparison, parameter searches, MLflow runs and the model registry."""
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from app_utils import (card_grid, chart, CATEGORICAL, INK_2, footer, hero, load_clustering, load_mlflow_runs,
                       load_registry, load_summary, note, page_theme, section, stats)

T = page_theme("grey")
clu = load_clustering()
runs = load_mlflow_runs()
reg = pd.DataFrame(load_registry())
comp = pd.DataFrame(clu["comparison"])
sel = clu["selected_algorithm"]
best_sil = comp["silhouette"].max()

hero("model_performance",
     "How the clustering models compare, how their parameters were chosen, and every experiment tracked in MLflow.",
     eyebrow="mlflow runs list --all", icon_name="gauge", bar="spd@mlflow: ~/experiments",
     chips=[("cpu", f"{len(comp)} algorithms"), ("database", f"{len(runs)} tracked runs"),
            ("check", f"{len(reg)} registered models")])

# ---- geographic comparison -----------------------------------------------------------------------------
section("Algorithm comparison", "every algorithm scored on the same 20,000-crime sample", "cpu")
stats([("Deployed model", sel, "highest silhouette with ≥ 80% coverage", "rocket", "acc"),
       ("Best silhouette", f"{best_sil:.3f}", "target > 0.5 " + ("met ✔" if best_sil > 0.5 else "not met"), "target",
        "gold" if best_sil > 0.5 else "red"),
       ("Algorithms compared", len(comp), "K-Means · DBSCAN · Ward · GMM", "layers"),
       ("Hotspot zones", int(comp.loc[comp["algorithm"] == sel, "n_clusters"].iloc[0]), f"from {sel}", "map")])

show = comp.assign(Status=comp.apply(lambda r: "✔ deployed" if r["selected"] else
                                     ("deployable" if r["deployable"] else "covers too few crimes"), axis=1))
st.dataframe(show[["algorithm", "parameters", "n_clusters", "silhouette", "davies_bouldin", "calinski_harabasz",
                   "coverage", "Status"]], hide_index=True, width="stretch",
             column_config={"algorithm": "Algorithm", "parameters": "Parameters", "n_clusters": "Zones",
                            "silhouette": st.column_config.NumberColumn("Silhouette ↑", format="%.3f"),
                            "davies_bouldin": st.column_config.NumberColumn("Davies-Bouldin ↓", format="%.3f"),
                            "calinski_harabasz": st.column_config.NumberColumn("Calinski-Harabasz ↑", format="%.0f"),
                            "coverage": st.column_config.NumberColumn("Crimes in a zone", format="percent")})
note("DBSCAN's silhouette excludes noise, so it describes only the crimes it keeps. Selection rule: highest "
     "silhouette among models that assign at least 80% of crimes to a zone - a patrol plan has to cover the city.")

left, right = st.columns(2)
with left:
    fig = go.Figure()
    for i, (m, lab) in enumerate((("silhouette", "Silhouette ↑"), ("davies_bouldin", "Davies-Bouldin ↓"))):
        fig.add_bar(x=comp["algorithm"], y=comp[m], name=lab, marker_color=CATEGORICAL[i],
                    hovertemplate="%{x}: %{y:.3f}<extra>" + lab + "</extra>")
    fig.add_hline(y=0.5, line=dict(color=INK_2, dash="dash", width=1), annotation_text="silhouette target 0.5", annotation_position="top left")
    fig.update_layout(barmode="group", title="Silhouette vs Davies-Bouldin", height=380)
    chart(fig)
with right:
    km = pd.DataFrame(clu["kmeans_search"])
    hc = pd.DataFrame(clu["hierarchical_search"])
    fig = go.Figure([
        go.Scatter(x=km["k"], y=km["silhouette"], mode="lines+markers", name="K-Means",
                   line=dict(color=CATEGORICAL[0], width=2), marker=dict(size=8)),
        go.Scatter(x=hc["k"], y=hc["silhouette"], mode="lines+markers", name="Hierarchical",
                   line=dict(color=CATEGORICAL[1], width=2), marker=dict(size=8))])
    fig.add_vrect(x0=4.5, x1=10.5, fillcolor=T["acc"], opacity=0.08, line_width=0,
                  annotation_text="brief: 5-10 zones", annotation_position="top left")
    fig.update_layout(title="Silhouette by number of clusters", xaxis_title="k", yaxis_title="Silhouette",
                      height=380, hovermode="x unified")
    chart(fig)

# ---- parameter searches ----------------------------------------------------------------------------------
section("Parameter searches", "the K-Means elbow and the DBSCAN eps × min_samples grid", "filter")
db = pd.DataFrame(clu["dbscan_search"])
left, right = st.columns(2)
with left:
    fig = go.Figure(go.Scatter(x=km["k"], y=km["inertia"], mode="lines+markers", line=dict(color=CATEGORICAL[0], width=2),
                               marker=dict(size=8), hovertemplate="k=%{x}: %{y:,.0f}<extra></extra>"))
    fig.add_vline(x=clu["best_k"], line=dict(color=CATEGORICAL[1], width=1.5), annotation_text=f"k={clu['best_k']}")
    fig.update_layout(title="K-Means elbow (inertia)", xaxis_title="k", yaxis_title="Inertia", height=380)
    chart(fig)
with right:
    piv = db.pivot_table(index="min_samples", columns="eps_km", values="n_clusters")
    fig = px.imshow(piv, text_auto=True, color_continuous_scale=T["ramp"], aspect="auto",
                    labels=dict(x="eps (km)", y="min_samples", color="Clusters"))
    fig.update_traces(xgap=3, ygap=3)
    fig.update_layout(title="DBSCAN grid: clusters found (60K sample)", height=380)
    chart(fig)
with st.expander("DBSCAN grid - full results"):
    st.dataframe(db.round(3), hide_index=True, width="stretch")

# ---- temporal clustering: chart + table, two equal columns ------------------------------------------------
section("Temporal clustering", "choosing the number of time patterns", "clock")
ts = pd.DataFrame(clu["temporal_search"])
fig = go.Figure(go.Bar(x=ts["k"], y=ts["silhouette"], marker_color=T["acc"], width=0.5,
                       hovertemplate="k=%{x}: silhouette %{y:.3f}<extra></extra>"))
fig.update_layout(title="Temporal K-Means: silhouette by k", xaxis_title="k", yaxis_title="Silhouette", height=320,
                  xaxis=dict(dtick=1))
chart(fig)
st.dataframe(ts.round(3), hide_index=True, width="stretch")

# ---- MLflow ---------------------------------------------------------------------------------------------
section("MLflow experiment tracking", "runs, parameters, metrics and the model registry", "database")
stats([("Tracked runs", len(runs), "SQLite backend", "database"),
       ("Experiments", runs["experiment"].nunique(), "geo · temporal · dimred", "layers"),
       ("Registered model versions", len(reg), "MLflow model registry", "check")])
with st.container(key="panel_ctl"):
    exp = st.selectbox("Experiment", sorted(runs["experiment"].unique()))
    r = runs[runs["experiment"] == exp].dropna(axis=1, how="all")
    r.columns = [col.replace("params.", "").replace("metrics.", "") for col in r.columns]
    r = r.loc[:, ~r.columns.duplicated()]  # "algorithm" is both a tag and a param
    st.dataframe(r, hide_index=True, width="stretch", height=320)
if not reg.empty:
    st.dataframe(reg, hide_index=True, width="stretch")
note("Snapshot of the local MLflow tracking server. Locally, run <b>mlflow ui --backend-store-uri sqlite:///mlflow.db</b> "
     "to browse runs, artifacts (figures, CSVs) and registered models.")

# ---- about me: a brief of the whole app --------------------------------------------------------------
section("About me", "SPD · States Patrol Delta in brief", "shield")
s = load_summary()
n_zones = int(comp.loc[comp["algorithm"] == sel, "n_clusters"].iloc[0])
st.markdown(
    '<div class="piq-about"><p><b>SPD - States Patrol Delta</b> is a crime-intelligence app that helps police '
    f'decide <b>where</b> and <b>when</b> to patrol. It learns from <b>{s["total_crimes"]:,}</b> real Chicago crimes '
    f'({pd.Timestamp(s["date_min"]):%b %Y} - {pd.Timestamp(s["date_max"]):%b %Y}) using unsupervised machine '
    'learning: no labels, only patterns found in the data.</p></div>', unsafe_allow_html=True)
card_grid([
    '<div class="k">01 · Data</div><div class="v">Chicago Data Portal</div>'
    '<div class="d">600,000 records via the SODA API, cleaned to 596,033 with 11 validation checks and '
    '25 engineered features.</div>',
    f'<div class="k">02 · Where</div><div class="v">{n_zones} hotspot zones</div>'
    f'<div class="d">4 algorithms compared (K-Means, DBSCAN, Hierarchical, GMM); {sel} deployed, each zone '
    'rated High / Medium / Low risk.</div>',
    '<div class="k">03 · When</div><div class="v">5 time patterns</div>'
    '<div class="d">Temporal K-Means finds shift-like patterns; PCA, t-SNE and UMAP show that time of day '
    'drives crime most.</div>',
    '<div class="k">04 · Built with</div><div class="v">Python · Streamlit · MLflow</div>'
    '<div class="d">scikit-learn, Plotly, pandas; 65 MLflow runs, 3 registered models, Docker-ready.</div>',
])
note("Built as the GUVI × HCL capstone project <b>PatrolIQ - Smart Safety Analytics Platform</b>. "
     "Open the <b>Patrol Planner</b> to turn these models into a shift-by-shift deployment plan.")

footer()
