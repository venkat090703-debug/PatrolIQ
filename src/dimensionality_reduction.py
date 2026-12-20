"""STEP 5 - Dimensionality reduction: PCA (all rows) + t-SNE and UMAP (stratified samples).

* PCA on the 25 standardised engineered features: scree plot, cumulative variance, reconstruction
  error per number of components, loadings, top-5 features and group-level importance.
* t-SNE (sklearn, 8K sample) and UMAP (30K sample) 2-D embeddings, coloured by crime type,
  time period and geographic zone; quality measured with trustworthiness.

Input : data/processed/crimes_features.parquet, data/processed/cluster_labels.parquet
Output: models/pca_model.joblib, models/dimred_results.json, data/processed/embeddings.parquet,
        reports/dimensionality_reduction_report.md

Run:  python -m src.dimensionality_reduction
"""
from __future__ import annotations

import json
import time

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE, trustworthiness
from sklearn.metrics import silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import (FEATURES_PARQUET, FIGURES_DIR, MLFLOW_EXPERIMENT_DIMRED, MLFLOW_URI, MODELS_DIR,
                        PROCESSED_DIR, RANDOM_STATE, REPORTS_DIR, ensure_dirs)
from src.feature_engineering import FEATURE_GROUPS, MODEL_FEATURES
from src.viz_style import CATEGORICAL, INK_2, OTHER_GREY, apply_matplotlib_style

TSNE_N = 8_000
UMAP_N = 30_000
TOP_TYPES = 7  # colour the 7 most common types, fold the rest into "Other" (fixed palette has 8 slots)


def log_figure(fig, name):
    path = FIGURES_DIR / f"{name}.png"
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    mlflow.log_artifact(str(path), "figures")
    return f"figures/{name}.png"


def stratified_sample(df: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """Proportional by crime type but every type gets at least 20 rows, so rare types are visible."""
    frac = n / len(df)
    parts = [g.sample(min(len(g), max(20, int(round(len(g) * frac)))), random_state=seed)
             for _, g in df.groupby("primary_type")]
    return pd.concat(parts).sample(frac=1, random_state=seed)


def type_group(s: pd.Series, top) -> pd.Series:
    return s.where(s.isin(top), "OTHER").str.title()


def scatter_by(ax, emb, cats: pd.Series, order, title):
    for i, c in enumerate(order):
        m = (cats == c).to_numpy()
        ax.scatter(emb[m, 0], emb[m, 1], s=3, alpha=0.55, rasterized=True, label=c,
                   color=OTHER_GREY if c in ("Other", "noise") else CATEGORICAL[i % len(CATEGORICAL)])
    ax.set_title(title)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.legend(markerscale=4, fontsize=7, loc="best")


def main() -> None:
    ensure_dirs()
    apply_matplotlib_style()
    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT_DIMRED)

    df = pd.read_parquet(FEATURES_PARQUET)
    labels = pd.read_parquet(PROCESSED_DIR / "cluster_labels.parquet")
    df = df.merge(labels, on="id", how="left")
    geo_algo = joblib.load(MODELS_DIR / "geo_hotspot_model.joblib")["algorithm"]
    geo_col = {"KMeans": "geo_kmeans", "DBSCAN": "geo_dbscan", "Hierarchical": "geo_hierarchical",
               "GMM": "geo_gmm"}[geo_algo]
    X = df[MODEL_FEATURES].to_numpy(dtype="float64")
    figs, results = {}, {}

    # =============================================== PCA ============================================
    with mlflow.start_run(run_name="pca_full"):
        mlflow.set_tags({"algorithm": "PCA", "stage": "production"})
        pipe = Pipeline([("scaler", StandardScaler()), ("pca", PCA(random_state=RANDOM_STATE))]).fit(X)
        pca = pipe.named_steps["pca"]
        Xs = pipe.named_steps["scaler"].transform(X)
        evr = pca.explained_variance_ratio_
        cum = np.cumsum(evr)
        n70, n80, n90 = (int(np.searchsorted(cum, t) + 1) for t in (0.70, 0.80, 0.90))

        # reconstruction error (mean squared error in standardised units) per number of components
        recon = {}
        sub = Xs[np.random.default_rng(0).choice(len(Xs), 50_000, replace=False)]
        for k in [2, 3, 5, n70, n80, 10, 15]:
            p = PCA(n_components=k, random_state=RANDOM_STATE).fit(Xs)
            recon[k] = float(np.mean((sub - p.inverse_transform(p.transform(sub))) ** 2))
            with mlflow.start_run(run_name=f"pca_k{k}", nested=True):
                mlflow.log_params({"algorithm": "PCA", "n_components": k, "n_features": len(MODEL_FEATURES)})
                mlflow.log_metrics({"explained_variance": float(cum[k - 1]), "reconstruction_mse": recon[k]})

        loadings = pd.DataFrame(pca.components_.T, index=MODEL_FEATURES,
                                columns=[f"PC{i + 1}" for i in range(len(evr))])
        # importance = |loading| weighted by each component's explained variance, over the PCs reaching 70%
        imp = (loadings.iloc[:, :n70].abs() * evr[:n70]).sum(axis=1)
        imp = (100 * imp / imp.sum()).sort_values(ascending=False)
        group_of = {f: g for g, fs in FEATURE_GROUPS.items() for f in fs}
        group_imp = imp.groupby(imp.index.map(group_of)).sum().sort_values(ascending=False)

        mlflow.log_params({"n_features": len(MODEL_FEATURES), "n_samples": len(X),
                           "components_for_70pct": n70, "components_for_80pct": n80, "components_for_90pct": n90})
        mlflow.log_metrics({"pc1_variance": float(evr[0]), "pc2_variance": float(evr[1]),
                            "variance_2pc": float(cum[1]), "variance_3pc": float(cum[2]),
                            **{f"reconstruction_mse_k{k}": v for k, v in recon.items()}})
        loadings.round(4).to_csv(REPORTS_DIR / "pca_loadings.csv")
        mlflow.log_artifact(str(REPORTS_DIR / "pca_loadings.csv"))

        fig, ax = plt.subplots(figsize=(11, 4))
        ax.bar(range(1, len(evr) + 1), 100 * evr, color=CATEGORICAL[0], width=0.7, label="per component")
        ax.plot(range(1, len(evr) + 1), 100 * cum, color=CATEGORICAL[1], marker="o", markersize=4,
                label="cumulative")
        for t, nn in ((70, n70), (80, n80)):
            ax.axhline(t, color=INK_2, linestyle="--", linewidth=1)
            ax.text(len(evr) + 0.3, t, f"{t}% at {nn} PCs", va="center", fontsize=8, color=INK_2)
        ax.set_xlabel("Principal component")
        ax.set_ylabel("Explained variance (%)")
        ax.set_title("PCA scree plot")
        ax.set_xticks(range(1, len(evr) + 1))
        ax.legend(loc="center right")
        figs["scree"] = log_figure(fig, "30_pca_scree")

        fig, ax = plt.subplots(figsize=(8, 6))
        ax.barh(imp.index[::-1], imp.values[::-1],
                color=[CATEGORICAL[list(FEATURE_GROUPS).index(group_of[f])] for f in imp.index[::-1]], height=0.7)
        handles = [plt.Rectangle((0, 0), 1, 1, color=CATEGORICAL[i]) for i in range(len(FEATURE_GROUPS))]
        ax.legend(handles, list(FEATURE_GROUPS), title="feature group", loc="lower right")
        ax.set_xlabel("Importance (% of variance-weighted loadings)")
        ax.set_title(f"Feature importance from PCA (first {n70} components)")
        ax.grid(axis="y", visible=False)
        figs["importance"] = log_figure(fig, "31_pca_feature_importance")

        fig, ax = plt.subplots(figsize=(10, 7))
        L = loadings.iloc[:, :6]
        im = ax.imshow(L.values, cmap="RdBu_r", vmin=-0.7, vmax=0.7, aspect="auto")
        ax.set_yticks(range(len(L)), L.index, fontsize=8)
        ax.set_xticks(range(L.shape[1]), [f"{c}\n{100 * evr[i]:.1f}%" for i, c in enumerate(L.columns)])
        ax.set_title("PCA loadings (first 6 components)")
        ax.grid(False)
        fig.colorbar(im, ax=ax, shrink=0.7)
        figs["loadings"] = log_figure(fig, "32_pca_loadings")

        pcs = pipe.transform(X)[:, :3].astype("float32")
        df[["PC1", "PC2", "PC3"]] = pcs
        s = df.sample(40_000, random_state=1)
        top = df["primary_type"].value_counts().head(TOP_TYPES).index
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        cats = type_group(s["primary_type"], top)
        scatter_by(axes[0], s[["PC1", "PC2"]].to_numpy(), cats, [t.title() for t in top] + ["Other"],
                   "PCA: PC1 vs PC2 by crime type")
        scatter_by(axes[1], s[["PC1", "PC2"]].to_numpy(), s["time_period"],
                   sorted(s["time_period"].unique(), key=lambda x: int(x.split("(")[1].split("-")[0])),
                   "PCA: PC1 vs PC2 by time period")
        for a in axes:
            a.set_xlabel("PC1")
            a.set_ylabel("PC2")
        figs["pca_scatter"] = log_figure(fig, "33_pca_scatter")

        mlflow.sklearn.log_model(pipe, name="pca_pipeline", registered_model_name="PatrolIQ-PCA",
                                 input_example=X[:5])
        joblib.dump(pipe, MODELS_DIR / "pca_model.joblib")
        results["pca"] = {
            "explained_variance_ratio": evr.round(5).tolist(), "cumulative": cum.round(5).tolist(),
            "components_for_70": n70, "components_for_80": n80, "components_for_90": n90,
            "reconstruction_mse": recon, "feature_importance": imp.round(3).to_dict(),
            "group_importance": group_imp.round(2).to_dict(), "top5_features": imp.head(5).index.tolist(),
            "loadings_top3": loadings.iloc[:, :3].round(4).to_dict(),
        }
        print(f"PCA: 2 PCs = {100 * cum[1]:.1f}%, 3 PCs = {100 * cum[2]:.1f}%, 70% needs {n70} PCs, "
              f"80% needs {n80}. Top-5 features: {imp.head(5).index.tolist()}")

    # ============================================ t-SNE ============================================
    base = stratified_sample(df, TSNE_N, seed=2)
    Xb = pipe.named_steps["scaler"].transform(base[MODEL_FEATURES].to_numpy(dtype="float64"))
    tsne_runs = []
    for perplexity in (30, 50):
        with mlflow.start_run(run_name=f"tsne_perplexity{perplexity}"):
            mlflow.set_tag("algorithm", "t-SNE")
            t0 = time.time()
            ts = TSNE(n_components=2, perplexity=perplexity, init="pca", learning_rate="auto",
                      random_state=RANDOM_STATE, n_jobs=-1)
            emb = ts.fit_transform(Xb)
            tw = trustworthiness(Xb[:3000], emb[:3000], n_neighbors=10)
            sil = silhouette_score(emb, base[geo_col].to_numpy()) if base[geo_col].nunique() > 1 else np.nan
            m = {"kl_divergence": float(ts.kl_divergence_), "trustworthiness": float(tw),
                 "silhouette_geo_zones_2d": float(sil), "fit_seconds": time.time() - t0}
            mlflow.log_params({"algorithm": "t-SNE", "perplexity": perplexity, "n_samples": TSNE_N,
                               "init": "pca", "n_features": len(MODEL_FEATURES)})
            mlflow.log_metrics(m)
            tsne_runs.append((perplexity, emb, m))
            print(f"t-SNE perplexity={perplexity}: KL={m['kl_divergence']:.3f} trust={tw:.3f}")
    perplexity, tsne_emb, tsne_m = max(tsne_runs, key=lambda r: r[2]["trustworthiness"])
    results["tsne"] = {"best_perplexity": perplexity,
                       "runs": [{"perplexity": p, **m} for p, _, m in tsne_runs]}

    # ============================================ UMAP =============================================
    umap_emb, umap_base = None, None
    try:
        import umap

        umap_base = stratified_sample(df, UMAP_N, seed=3)
        Xu = pipe.named_steps["scaler"].transform(umap_base[MODEL_FEATURES].to_numpy(dtype="float64"))
        with mlflow.start_run(run_name="umap"):
            mlflow.set_tag("algorithm", "UMAP")
            t0 = time.time()
            um = umap.UMAP(n_neighbors=30, min_dist=0.1, random_state=RANDOM_STATE)
            umap_emb = um.fit_transform(Xu)
            tw = trustworthiness(Xu[:3000], umap_emb[:3000], n_neighbors=10)
            m = {"trustworthiness": float(tw), "fit_seconds": time.time() - t0}
            mlflow.log_params({"algorithm": "UMAP", "n_neighbors": 30, "min_dist": 0.1, "n_samples": UMAP_N})
            mlflow.log_metrics(m)
            results["umap"] = {"n_neighbors": 30, "min_dist": 0.1, **m}
            print(f"UMAP: trust={tw:.3f}")
    except ImportError:
        print("umap-learn not installed - skipping UMAP")

    # =========================================== figures ===========================================
    top = df["primary_type"].value_counts().head(TOP_TYPES).index
    type_order = [t.title() for t in top] + ["Other"]
    tp_order = ["Late Night (0-5)", "Morning (6-11)", "Afternoon (12-17)", "Evening (18-23)"]
    with mlflow.start_run(run_name="embedding_figures"):
        for name, emb, b in (("tsne", tsne_emb, base), ("umap", umap_emb, umap_base)):
            if emb is None:
                continue
            title = {"tsne": "t-SNE", "umap": "UMAP"}[name]
            fig, axes = plt.subplots(1, 3, figsize=(19, 6))
            scatter_by(axes[0], emb, type_group(b["primary_type"], top), type_order, f"{title} by crime type")
            scatter_by(axes[1], emb, b["time_period"], tp_order, f"{title} by time of day")
            zones = b[geo_col].map(lambda z: "noise" if z < 0 else f"Zone {z}")
            scatter_by(axes[2], emb, zones, sorted(zones.unique(), key=lambda z: (z == "noise", z)),
                       f"{title} by {geo_algo} zone")
            figs[name] = log_figure(fig, f"34_{name}_embeddings")

    # ========================================= save outputs =========================================
    keep = ["id", "primary_type", "time_period", "hour", "day_of_week", "is_weekend", "district", "arrest",
            "domestic", "crime_severity_score", "location_group", "geo_kmeans", "geo_dbscan",
            "geo_hierarchical", "geo_gmm", "temporal_cluster", "PC1", "PC2", "PC3"]
    t_out = base[keep].assign(method="t-SNE", dim1=tsne_emb[:, 0], dim2=tsne_emb[:, 1])
    parts = [t_out]
    if umap_emb is not None:
        parts.append(umap_base[keep].assign(method="UMAP", dim1=umap_emb[:, 0], dim2=umap_emb[:, 1]))
    pd.concat(parts).to_parquet(PROCESSED_DIR / "embeddings.parquet", index=False)
    df[["id", "PC1", "PC2", "PC3"]].to_parquet(PROCESSED_DIR / "pca_coords.parquet", index=False)
    (MODELS_DIR / "dimred_results.json").write_text(json.dumps(results, indent=2, default=float), encoding="utf-8")
    write_report(results, figs)


def write_report(r, figs):
    p = r["pca"]
    cum = p["cumulative"]
    imp = pd.Series(p["feature_importance"])
    lines = [
        "# PatrolIQ - Dimensionality Reduction Report", "",
        f"## PCA ({len(MODEL_FEATURES)} standardised features, all crimes)", "",
        f"- PC1 explains {100 * p['explained_variance_ratio'][0]:.1f}%, PC1+PC2 {100 * cum[1]:.1f}%, "
        f"PC1-PC3 {100 * cum[2]:.1f}% of the variance.",
        f"- 70% of the variance needs **{p['components_for_70']}** components, 80% needs "
        f"**{p['components_for_80']}**, 90% needs {p['components_for_90']} "
        f"(down from {len(MODEL_FEATURES)} features).",
        "- Why 2-3 components do not reach 70% here: the engineered features describe *independent* aspects "
        "of a crime (when, where, what). Time features are almost uncorrelated with location features, so "
        "the variance cannot collapse onto 2-3 axes. The only strongly correlated blocks are the "
        "location codes (district / ward / community area / latitude) and the crime-type block "
        "(severity / violent / domestic) - which is exactly what PC1-PC3 capture.",
        f"- **Top 5 features driving crime patterns:** {', '.join(p['top5_features'])}",
        "- **Importance by feature group:** " + ", ".join(f"{g} {v:.1f}%" for g, v in p["group_importance"].items()),
        "", "### Reconstruction error (MSE, standardised units)", "",
        "| components | MSE |", "|---:|---:|", *[f"| {k} | {v:.3f} |" for k, v in p["reconstruction_mse"].items()],
        "", "### Feature importance (all features)", "", imp.round(2).to_frame("importance %").to_markdown(), "",
        f"![scree]({figs['scree']})", f"![importance]({figs['importance']})", f"![loadings]({figs['loadings']})",
        f"![pca scatter]({figs['pca_scatter']})", "",
        "## t-SNE", "", pd.DataFrame(r["tsne"]["runs"]).round(3).to_markdown(index=False), "",
        f"Selected perplexity: {r['tsne']['best_perplexity']} (higher trustworthiness = local neighbourhoods "
        f"better preserved).", "", f"![tsne]({figs.get('tsne', '')})", "",
    ]
    if "umap" in r:
        lines += ["## UMAP", "", f"Trustworthiness {r['umap']['trustworthiness']:.3f} on {UMAP_N:,} crimes, "
                  f"fitted in {r['umap']['fit_seconds']:.0f}s.", "", f"![umap]({figs.get('umap', '')})"]
    (REPORTS_DIR / "dimensionality_reduction_report.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
