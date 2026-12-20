"""Pattern Explorer (pink theme): PCA variance & feature importance, interactive 2-D / 3-D PCA, t-SNE and UMAP."""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from app_utils import (chart, CATEGORICAL, INK_2, NOISE_GREY, OTHER_GREY, ZONE_COLS, footer, hero, load_clustering,
                       load_dimred, load_embeddings, load_sample, note, page_theme, section, stats)

T = page_theme("pink")
dr = load_dimred()
clu = load_clustering()
p = dr["pca"]
algo = clu["selected_algorithm"]
tnames = {int(k): v for k, v in clu["temporal_names"].items()}

hero('Pattern <span class="acc">Explorer</span>',
     "What drives crime patterns, and how 25 engineered features fold down into 2-D and 3-D maps of every crime.",
     eyebrow="Dimensionality reduction", icon_name="scatter",
     chips=[("layers", "PCA"), ("sparkles", "t-SNE"), ("scatter", "UMAP")])

# ---- PCA summary: four equal tiles ---------------------------------------------------------------------
evr = np.array(p["explained_variance_ratio"]) * 100
cum = np.cumsum(evr)
stats([("Input features", len(evr), "time · location · crime type", "database"),
       ("Variance in PC1–PC3", f"{cum[2]:.1f}%", "first three components", "layers"),
       ("PCs for 70%", p["components_for_70"], "components needed", "target"),
       ("PCs for 80%", p["components_for_80"], "components needed", "chart")])

section("Principal components", "how much each component explains, and which features matter most", "layers")
left, right = st.columns(2)
with left:
    x = [f"PC{i}" for i in range(1, len(evr) + 1)]
    fig = go.Figure([go.Bar(x=x, y=evr, name="Per component", marker_color=CATEGORICAL[0],
                            hovertemplate="%{x}: %{y:.1f}%<extra></extra>"),
                     go.Scatter(x=x, y=cum, name="Cumulative", mode="lines+markers",
                                line=dict(color=CATEGORICAL[1], width=2), marker=dict(size=8),
                                hovertemplate="%{x}: %{y:.1f}% cumulative<extra></extra>")])
    for y in (70, 80):
        fig.add_hline(y=y, line=dict(color=INK_2, dash="dash", width=1), annotation_text=f"{y}%", annotation_position="top left")
    fig.update_layout(title="Scree plot · variance explained", yaxis_title="% variance", height=420)
    chart(fig)
with right:
    imp = pd.Series(p["feature_importance"]).sort_values()
    groups = {"time": 0, "location": 1, "crime type": 2}
    from src.feature_engineering import FEATURE_GROUPS  # noqa: E402

    g_of = {f: g for g, fs in FEATURE_GROUPS.items() for f in fs}
    fig = go.Figure()
    for g, i in groups.items():
        sub = imp[[f for f in imp.index if g_of[f] == g]]
        fig.add_bar(x=sub.values, y=sub.index, orientation="h", name=g, marker_color=CATEGORICAL[i],
                    hovertemplate="%{y}: %{x:.1f}%<extra></extra>")
    fig.update_layout(title=f"Feature importance · first {p['components_for_70']} PCs", height=420,
                      barmode="stack", yaxis=dict(categoryorder="array", categoryarray=list(imp.index)),
                      xaxis_title="% importance")
    chart(fig)
gi = p["group_importance"]
note(f"<b>Top 5 features:</b> {', '.join(p['top5_features'])} &nbsp;·&nbsp; <b>By group:</b> "
     + " > ".join(f"{g} ({v:.0f}%)" for g, v in gi.items()))

with st.expander("Why don't 2-3 components explain 70% of the variance?"):
    st.markdown(
        f"PC1-PC3 hold {cum[2]:.1f}% of the variance. The 25 engineered features describe *independent* aspects "
        "of a crime - when, where and what - and time features are nearly uncorrelated with location features, so "
        "the variance cannot collapse onto 2-3 axes. "
        f"{p['components_for_70']} components are needed for 70% and {p['components_for_80']} for 80%. The "
        "strongly correlated blocks (latitude / district / ward / community area; severity / violent / domestic) "
        "are what the first components capture.")
    rec = pd.Series(p["reconstruction_mse"]).rename(index=int).sort_index()
    st.dataframe(rec.rename("Reconstruction MSE").to_frame().T, width="stretch")

# ---- interactive scatter -------------------------------------------------------------------------------
section("Explore crimes in reduced space", "every dot is a crime · nearby dots are similar crimes", "scatter")
COLOR_OPTS = {"Crime type": "type", "Time of day": "time_period", f"Geographic zone ({algo})": "zone",
              "Temporal pattern": "tpattern", "Arrest made": "arrest_lbl"}
emb_all = load_embeddings()
types_avail = sorted(load_sample()["primary_type"].cat.categories)
with st.container(key="panel_ctl"):
    f1, f2, f3, f4 = st.columns(4)
    method = f1.selectbox("Method", ["t-SNE", "UMAP", "PCA 2-D", "PCA 3-D"])
    color_by = f2.selectbox("Colour by", list(COLOR_OPTS))
    drill = f3.multiselect("Drill down to crime types", types_avail, placeholder="All crime types")
    n_pts = f4.select_slider("Points", [2000, 5000, 8000, 15000], value=8000)

if method.startswith("PCA"):
    d = load_sample()
    d = d.assign(dim1=d["PC1"], dim2=d["PC2"], dim3=d["PC3"])
elif method == "UMAP" and (emb_all["method"] == "UMAP").any():
    d = emb_all[emb_all["method"] == "UMAP"]
else:
    d = emb_all[emb_all["method"] == "t-SNE"]
if drill:
    d = d[d["primary_type"].isin(drill)]
if d.empty:
    st.warning("No crimes match these filters.")
    st.stop()
d = d.sample(min(n_pts, len(d)), random_state=0).copy()

top_types = load_sample()["primary_type"].value_counts().head(7).index
d["type"] = d["primary_type"].astype(str).where(d["primary_type"].isin(top_types) | bool(drill), "OTHER").str.title()
zcol = ZONE_COLS[algo]
d["zone"] = d[zcol].map(lambda z: "Noise" if z < 0 else f"Zone {z}")
d["tpattern"] = d["temporal_cluster"].map(tnames)
d["arrest_lbl"] = d["arrest"].map({1: "Arrest", 0: "No arrest", True: "Arrest", False: "No arrest"})
col = COLOR_OPTS[color_by]
cats = d[col].value_counts().index.tolist()
if col == "time_period":
    cats = ["Late Night (0-5)", "Morning (6-11)", "Afternoon (12-17)", "Evening (18-23)"]
elif col == "zone":
    cats = sorted(cats, key=lambda z: (z == "Noise", int(z.split()[-1]) if z != "Noise" else 0))
cats = [c for c in cats if c != "Other"] + (["Other"] if "Other" in cats else [])
cmap = {c: (NOISE_GREY if c == "Noise" else OTHER_GREY if c == "Other" or i >= 8 else CATEGORICAL[i])
        for i, c in enumerate(cats)}
d["Type"] = d["primary_type"].astype(str).str.title()
hover = {"Type": True, "time_period": True, "zone": True, "dim1": False, "dim2": False}

if method == "PCA 3-D":
    fig = px.scatter_3d(d, x="dim1", y="dim2", z="dim3", color=col, color_discrete_map=cmap,
                        category_orders={col: cats}, opacity=0.6, hover_data=hover,
                        labels={"dim1": "PC1", "dim2": "PC2", "dim3": "PC3", col: color_by})
    fig.update_traces(marker=dict(size=2.5))
    fig.update_layout(height=480 if T["mobile"] else 660)
else:
    lab = ("PC1", "PC2") if method.startswith("PCA") else (f"{method} 1", f"{method} 2")
    fig = px.scatter(d, x="dim1", y="dim2", color=col, color_discrete_map=cmap, category_orders={col: cats},
                     opacity=0.6, hover_data=hover, labels={"dim1": lab[0], "dim2": lab[1], col: color_by})
    fig.update_traces(marker=dict(size=5, line=dict(width=0)))
    fig.update_layout(height=480 if T["mobile"] else 640)
    if not method.startswith("PCA"):
        fig.update_xaxes(showticklabels=False)
        fig.update_yaxes(showticklabels=False)
fig.update_layout(legend=dict(itemsizing="constant", title=color_by))
chart(fig)
if len(cats) > 8:
    note("Only the first 8 categories get their own colour; the rest are grey. Use the drill-down to focus.")

r = dr["tsne"]
best = next(x for x in r["runs"] if x["perplexity"] == r["best_perplexity"])
msg = (f"t-SNE: 8,000-crime stratified sample, perplexity {r['best_perplexity']}, trustworthiness "
       f"{best['trustworthiness']:.3f}.")
if "umap" in dr:
    msg += f" UMAP: 30,000 crimes, trustworthiness {dr['umap']['trustworthiness']:.3f}."
msg += " PCA: 100K-crime app sample projected with the PCA fitted on all crimes."
note(msg + " Trustworthiness near 1 = local neighbourhoods are preserved.")

footer()
