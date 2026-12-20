"""STEP 4 - Unsupervised learning: geographic hotspot clustering + temporal pattern clustering.

Geographic (on x_km / y_km, a local projection where Euclidean distance = real km):
  * K-Means          - all ~600K points, k = 2..12 (elbow + silhouette + Davies-Bouldin)
  * DBSCAN           - grid over eps / min_samples on a 60K sample, extended to all points via
                       nearest core point (points farther than eps from every core point = noise)
  * Hierarchical     - Ward linkage on a 10K sample (dendrogram), extended via nearest centroid
  * Gaussian Mixture - bonus 4th algorithm, soft elliptical zones
Temporal:
  * K-Means on cyclical hour / day / month features (k = 3..6)
  * Crime-type temporal profiles: K-Means over each crime type's 24-hour + weekly signature

Every configuration is an MLflow run; the best models go to the MLflow Model Registry.

Input : data/processed/crimes_features.parquet
Output: data/processed/cluster_labels.parquet, models/*.joblib, models/*.json, reports/clustering_report.md

Run:  python -m src.clustering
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
from scipy.cluster.hierarchy import dendrogram, fcluster, linkage
from scipy.spatial import ConvexHull
from sklearn.cluster import DBSCAN, KMeans
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import KNeighborsClassifier, NearestCentroid, NearestNeighbors
from sklearn.preprocessing import StandardScaler

from src.config import (DAY_ORDER, FEATURES_PARQUET, FIGURES_DIR, MLFLOW_EXPERIMENT_GEO, MLFLOW_EXPERIMENT_TEMPORAL,
                        MLFLOW_URI, MODELS_DIR, PROCESSED_DIR, RANDOM_STATE, REPORTS_DIR, ensure_dirs)
from src.feature_engineering import DOWNTOWN, KM_PER_DEG_LAT, KM_PER_DEG_LON
from src.viz_style import CATEGORICAL, INK_2, NOISE_GREY, OTHER_GREY, RISK_COLORS, apply_matplotlib_style

GEO_COLS = ["x_km", "y_km"]
# Time of day drives the patterns officers plan around; weekend is a strong second signal, month a weak one.
# Weights multiply the standardised columns (K-Means is distance based, so weight = influence).
TEMPORAL_WEIGHTS = {"hour_sin": 1.0, "hour_cos": 1.0, "is_weekend": 1.0, "month_sin": 0.3, "month_cos": 0.3}
TEMPORAL_COLS = list(TEMPORAL_WEIGHTS)
EVAL_N = 20_000         # common evaluation sample for silhouette (O(n^2))
DBSCAN_N = 60_000
HIER_N = 10_000
K_RANGE = range(2, 13)
TARGET_K = range(5, 11)  # brief: 5-10 hotspot zones
MIN_COVERAGE = 0.80      # a deployable zone model must assign >= 80% of crimes to a zone

rng = np.random.default_rng(RANDOM_STATE)


# ------------------------------------------------------------------------------------------- helpers
def km_to_latlon(x, y):
    return DOWNTOWN[0] + np.asarray(y) / KM_PER_DEG_LAT, DOWNTOWN[1] + np.asarray(x) / KM_PER_DEG_LON


def evaluate(X: np.ndarray, labels: np.ndarray, eval_idx: np.ndarray) -> dict:
    """Silhouette on the shared sample (noise excluded), DB and CH on all non-noise points."""
    mask = labels >= 0
    n_clusters = len(set(labels[mask]))
    out = {"n_clusters": n_clusters, "coverage": float(mask.mean()), "noise_ratio": float(1 - mask.mean())}
    if n_clusters < 2:
        return {**out, "silhouette": np.nan, "davies_bouldin": np.nan, "calinski_harabasz": np.nan}
    ev = eval_idx[mask[eval_idx]]
    out["silhouette"] = float(silhouette_score(X[ev], labels[ev]))
    sub = np.flatnonzero(mask)
    if sub.size > 200_000:
        sub = rng.choice(sub, 200_000, replace=False)
    out["davies_bouldin"] = float(davies_bouldin_score(X[sub], labels[sub]))
    out["calinski_harabasz"] = float(calinski_harabasz_score(X[sub], labels[sub]))
    return out


def relabel_by_size(labels: np.ndarray) -> np.ndarray:
    """Cluster 0 = largest zone, 1 = next ... (noise stays -1) so colours/ids are stable and readable."""
    valid = labels[labels >= 0]
    order = pd.Series(valid).value_counts().index
    mapping = {old: new for new, old in enumerate(order)}
    return np.array([mapping.get(l, -1) for l in labels])


def log_figure(fig, name: str) -> str:
    path = FIGURES_DIR / f"{name}.png"
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    mlflow.log_artifact(str(path), "figures")
    return f"figures/{name}.png"


# -------------------------------------------------------------------------------------- geographic
def run_kmeans(X, eval_idx):
    results, models = [], {}
    with mlflow.start_run(run_name="kmeans_k_search"):
        mlflow.set_tags({"algorithm": "KMeans", "stage": "search"})
        for k in K_RANGE:
            t0 = time.time()
            km = KMeans(n_clusters=k, n_init=5, random_state=RANDOM_STATE).fit(X)
            m = evaluate(X, km.labels_, eval_idx)
            m.update(k=k, inertia=float(km.inertia_), fit_seconds=time.time() - t0)
            with mlflow.start_run(run_name=f"kmeans_k{k}", nested=True):
                mlflow.set_tag("algorithm", "KMeans")
                mlflow.log_params({"algorithm": "KMeans", "n_clusters": k, "n_init": 5, "metric": "euclidean (km)",
                                   "features": ",".join(GEO_COLS), "n_samples": len(X)})
                mlflow.log_metrics({kk: v for kk, v in m.items() if kk != "k"})
            results.append(m)
            models[k] = km
            print(f"   KMeans k={k:2d}: silhouette={m['silhouette']:.3f}  DB={m['davies_bouldin']:.3f}  "
                  f"inertia={m['inertia']:.3e}")
        res = pd.DataFrame(results)
        in_target = res[res["k"].isin(TARGET_K)]
        best_k = int(in_target.loc[in_target["silhouette"].idxmax(), "k"])
        mlflow.log_param("best_k", best_k)

        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        axes[0].plot(res["k"], res["inertia"], marker="o", color=CATEGORICAL[0])
        axes[0].set_title("Elbow method (inertia)")
        axes[1].plot(res["k"], res["silhouette"], marker="o", color=CATEGORICAL[0])
        axes[1].axhline(0.5, color=INK_2, linestyle="--", linewidth=1)
        axes[1].set_title("Silhouette score (higher = better)")
        axes[2].plot(res["k"], res["davies_bouldin"], marker="o", color=CATEGORICAL[0])
        axes[2].set_title("Davies-Bouldin index (lower = better)")
        for a in axes:
            a.axvspan(TARGET_K.start - 0.5, TARGET_K.stop - 0.5, color="#cce3fd", alpha=0.5, lw=0)
            a.axvline(best_k, color=CATEGORICAL[1], linewidth=1.5)
            a.set_xlabel("k")
        log_figure(fig, "20_kmeans_elbow_silhouette")
    return res, models[best_k], best_k


def run_dbscan(X, eval_idx):
    sample = rng.choice(len(X), DBSCAN_N, replace=False)
    Xs = X[sample]
    scale = len(X) / DBSCAN_N
    # Chicago crime covers the city continuously: small min_samples chains everything into a few city-wide
    # blobs. Large min_samples keeps only the genuinely dense cores = hotspots; the rest becomes noise.
    grid = [(eps, ms) for eps in (0.2, 0.3, 0.4, 0.5) for ms in (40, 80, 120, 160, 220, 300)]
    rows = []
    with mlflow.start_run(run_name="dbscan_grid_search"):
        mlflow.set_tags({"algorithm": "DBSCAN", "stage": "search"})
        for eps, ms in grid:
            db = DBSCAN(eps=eps, min_samples=ms, n_jobs=-1).fit(Xs)
            lab = db.labels_
            mask = lab >= 0
            n_cl = len(set(lab[mask]))
            m = {"eps_km": eps, "min_samples": ms, "n_clusters": n_cl, "noise_ratio": float(1 - mask.mean())}
            if n_cl >= 2:
                ev = rng.choice(np.flatnonzero(mask), min(EVAL_N, mask.sum()), replace=False)
                m["silhouette"] = float(silhouette_score(Xs[ev], lab[ev]))
                m["davies_bouldin"] = float(davies_bouldin_score(Xs[mask], lab[mask]))
            else:
                m["silhouette"] = m["davies_bouldin"] = np.nan
            with mlflow.start_run(run_name=f"dbscan_eps{eps}_ms{ms}", nested=True):
                mlflow.set_tag("algorithm", "DBSCAN")
                mlflow.log_params({"algorithm": "DBSCAN", "eps_km": eps, "min_samples": ms,
                                   "min_samples_equiv_full_data": round(ms * scale), "n_samples": DBSCAN_N})
                mlflow.log_metrics({k: v for k, v in m.items() if k not in ("eps_km", "min_samples")
                                    and not pd.isna(v)})
            rows.append(m)
            print(f"   DBSCAN eps={eps} ms={ms:3d}: clusters={n_cl:4d} noise={m['noise_ratio']:.2f} "
                  f"silhouette={m['silhouette']:.3f}")
        res = pd.DataFrame(rows)
        # a usable hotspot map = 5-30 distinct dense areas (not 1-3 blobs, not hundreds of specks)
        ok = res[res["n_clusters"].between(5, 30) & (res["noise_ratio"] <= 0.85)]  # hotspots hold >= 15% of crimes
        best = (ok if len(ok) else res.dropna(subset=["silhouette"])).sort_values("silhouette").iloc[-1]
        eps, ms = float(best["eps_km"]), int(best["min_samples"])
        mlflow.log_params({"best_eps_km": eps, "best_min_samples": ms})

    db = DBSCAN(eps=eps, min_samples=ms, n_jobs=-1).fit(Xs)
    core = db.core_sample_indices_
    # extend to all points: label of nearest core point if within eps, else noise
    knn = KNeighborsClassifier(n_neighbors=1).fit(Xs[core], db.labels_[core])
    dist, _ = NearestNeighbors(n_neighbors=1).fit(Xs[core]).kneighbors(X)
    full = knn.predict(X)
    full[dist[:, 0] > eps] = -1
    full = relabel_by_size(full)
    return res, full, {"eps_km": eps, "min_samples": ms, "knn": knn}


def run_hierarchical(X, eval_idx):
    sample = rng.choice(len(X), HIER_N, replace=False)
    Xs = X[sample]
    Z = linkage(Xs, method="ward")
    rows, best = [], None
    with mlflow.start_run(run_name="hierarchical_ward"):
        mlflow.set_tags({"algorithm": "Hierarchical", "stage": "search"})
        for k in TARGET_K:
            lab_s = fcluster(Z, k, criterion="maxclust") - 1
            nc = NearestCentroid().fit(Xs, lab_s)
            full = nc.predict(X)
            m = evaluate(X, full, eval_idx)
            m["k"] = k
            with mlflow.start_run(run_name=f"hierarchical_k{k}", nested=True):
                mlflow.set_tag("algorithm", "Hierarchical")
                mlflow.log_params({"algorithm": "Agglomerative (Ward)", "n_clusters": k, "linkage": "ward",
                                   "n_samples_linkage": HIER_N})
                mlflow.log_metrics({kk: v for kk, v in m.items() if kk != "k"})
            rows.append(m)
            print(f"   Hierarchical k={k:2d}: silhouette={m['silhouette']:.3f}  DB={m['davies_bouldin']:.3f}")
            if best is None or m["silhouette"] > best[0]:
                best = (m["silhouette"], k, full, nc)
        res = pd.DataFrame(rows)
        _, k, full, nc = best
        mlflow.log_param("best_k", k)

        fig, ax = plt.subplots(figsize=(13, 5))
        dendrogram(Z, truncate_mode="lastp", p=30, ax=ax, color_threshold=Z[-(k - 1), 2],
                   above_threshold_color=INK_2, leaf_font_size=8)
        ax.axhline(Z[-(k - 1), 2], color=CATEGORICAL[1], linestyle="--", linewidth=1)
        ax.set_title(f"Ward dendrogram of crime locations ({HIER_N:,}-point sample, cut at k={k})")
        ax.set_ylabel("Ward linkage distance")
        ax.grid(axis="x", visible=False)
        log_figure(fig, "21_dendrogram")

    # nested structure: how the 3 broad regions split into the k zones
    # (zone ids use the same size-ranked numbering as the map; regions are labelled by their centre point)
    order = pd.Series(full).value_counts().index
    to_zone = {old: new for new, old in enumerate(order)}
    broad = fcluster(Z, 3, criterion="maxclust") - 1
    fine = np.array([to_zone[l] for l in fcluster(Z, k, criterion="maxclust") - 1])
    region_name = {}
    for r in np.unique(broad):
        lat, lon = km_to_latlon(*Xs[broad == r].mean(axis=0))
        region_name[r] = f"Region {r} (centre {lat:.3f}, {lon:.3f})"
    nesting = pd.crosstab(pd.Series([region_name[r] for r in broad], name="region"),
                          pd.Series([f"Zone {z}" for z in fine], name="zone"))
    return res, np.array([to_zone[l] for l in full]), {"k": k, "nearest_centroid": nc, "nesting": nesting}


def run_gmm(X, eval_idx, k):
    with mlflow.start_run(run_name=f"gmm_k{k}"):
        mlflow.set_tag("algorithm", "GaussianMixture")
        gmm = GaussianMixture(n_components=k, covariance_type="full", random_state=RANDOM_STATE).fit(X)
        lab = gmm.predict(X)
        m = evaluate(X, lab, eval_idx)
        m.update(bic=float(gmm.bic(X[eval_idx])), k=k)
        mlflow.log_params({"algorithm": "GaussianMixture", "n_components": k, "covariance_type": "full"})
        mlflow.log_metrics({kk: v for kk, v in m.items() if kk != "k"})
    print(f"   GMM k={k}: silhouette={m['silhouette']:.3f}  DB={m['davies_bouldin']:.3f}")
    return m, relabel_by_size(lab), gmm


def zone_profiles(df: pd.DataFrame, labels: np.ndarray, algorithm: str) -> tuple[pd.DataFrame, dict]:
    """Per-zone stats + risk level + convex-hull boundary (lat/lon) for the map."""
    d = df.assign(zone=labels)
    d = d[d["zone"] >= 0]
    prof, hulls = [], {}
    for z, g in d.groupby("zone"):
        xy = g[GEO_COLS].to_numpy()
        c = xy.mean(axis=0)
        # boundary = convex hull of the 95% of points closest to the centre (ignores stray points)
        r = np.hypot(*(xy - c).T)
        core = xy[r <= np.quantile(r, 0.95)]
        if len(core) > 20_000:
            core = core[rng.choice(len(core), 20_000, replace=False)]
        if len(core) < 3:
            core = xy
        hull = ConvexHull(core, qhull_options="QJ")  # QJ: joggle input so tiny / collinear zones still work
        area = float(hull.volume)  # 2-D "volume" = area in km^2
        poly = core[hull.vertices]
        lat, lon = km_to_latlon(poly[:, 0], poly[:, 1])
        hulls[int(z)] = list(zip(lat.round(5).tolist(), lon.round(5).tolist()))
        clat, clon = km_to_latlon(c[0], c[1])
        top = g["primary_type"].value_counts(normalize=True).head(3)
        prof.append({
            "algorithm": algorithm, "zone": int(z), "crimes": len(g), "share_pct": 100 * len(g) / len(d),
            "area_km2": area, "crimes_per_km2": len(g) / max(area, 0.01),
            "centroid_lat": float(clat), "centroid_lon": float(clon),
            "top_crime_types": ", ".join(f"{t.title()} ({100 * p:.0f}%)" for t, p in top.items()),
            "arrest_rate_pct": 100 * g["arrest"].mean(), "violent_pct": 100 * g["is_violent"].mean(),
            "domestic_pct": 100 * g["domestic"].mean(), "avg_severity": g["crime_severity_score"].mean(),
            "main_districts": ", ".join(map(str, g["district"].value_counts().head(3).index)),
        })
    prof = pd.DataFrame(prof)
    # risk = severity-weighted crime density, split into thirds (red / yellow / green)
    prof["risk_score"] = prof["crimes_per_km2"] * prof["avg_severity"]
    prof["risk_score"] = 100 * prof["risk_score"] / prof["risk_score"].max()
    ranks = prof["risk_score"].rank(ascending=False, method="first")
    n = len(prof)
    prof["risk_level"] = np.where(ranks <= np.ceil(n / 3), "High", np.where(ranks <= np.ceil(2 * n / 3), "Medium", "Low"))
    return prof.sort_values("risk_score", ascending=False), hulls


def plot_zones(df, labels, title, name):
    """Zones 0-7 get the fixed categorical hues; zones 8+ fold into one dark-grey 'other zones' group."""
    sub = rng.choice(len(df), 60_000, replace=False)
    lon, lat, lab = df["longitude"].to_numpy()[sub], df["latitude"].to_numpy()[sub], labels[sub]
    fig, ax = plt.subplots(figsize=(6.5, 8.5))
    groups = [("noise / background", lab < 0, NOISE_GREY, 0.2)]
    groups += [(f"zone {z}", lab == z, CATEGORICAL[z], 0.4) for z in range(min(8, lab.max() + 1))]
    if lab.max() >= 8:
        groups.append((f"zones 8-{lab.max()}", lab >= 8, OTHER_GREY, 0.5))
    for text, m, col, alpha in groups:
        if m.any():
            ax.scatter(lon[m], lat[m], s=1.5, c=col, alpha=alpha, label=text, rasterized=True)
    ax.set_aspect(1 / np.cos(np.radians(41.85)))
    ax.set_title(title)
    ax.legend(markerscale=6, loc="lower left", fontsize=8)
    return log_figure(fig, name)


# -------------------------------------------------------------------------------------- temporal
def name_temporal_cluster(g: pd.DataFrame) -> str:
    ang = np.arctan2(g["hour_sin"].mean(), g["hour_cos"].mean())
    mean_hour = (ang * 24 / (2 * np.pi)) % 24
    if 5 <= mean_hour < 11:
        part = "Morning-Midday"
    elif 11 <= mean_hour < 15:
        part = "Midday"
    elif 15 <= mean_hour < 20:
        part = "Afternoon / Evening Rush"
    else:
        part = "Evening / Night"
    wk = g["is_weekend"].mean()
    prefix = "Weekend " if wk > 0.6 else ("Weekday " if wk < 0.15 else "")
    if prefix != "Weekday ":  # rush hour is a commuting (weekday) pattern
        part = part.replace(" Rush", "")
    return f"{prefix}{part}"


def run_temporal(df: pd.DataFrame):
    scaler = StandardScaler().fit(df[TEMPORAL_COLS].to_numpy(dtype="float32"))
    X = scaler.transform(df[TEMPORAL_COLS].to_numpy(dtype="float32")) * np.array(list(TEMPORAL_WEIGHTS.values()))
    eval_idx = rng.choice(len(X), EVAL_N, replace=False)
    rows, models = [], {}
    with mlflow.start_run(run_name="temporal_kmeans_search"):
        for k in range(3, 7):
            km = KMeans(n_clusters=k, n_init=5, random_state=RANDOM_STATE).fit(X)
            m = {"k": k, "inertia": float(km.inertia_),
                 "silhouette": float(silhouette_score(X[eval_idx], km.labels_[eval_idx])),
                 "davies_bouldin": float(davies_bouldin_score(X[eval_idx], km.labels_[eval_idx]))}
            with mlflow.start_run(run_name=f"temporal_kmeans_k{k}", nested=True):
                mlflow.set_tag("algorithm", "KMeans")
                mlflow.log_params({"algorithm": "KMeans", "n_clusters": k, "features": ",".join(TEMPORAL_COLS),
                                   "feature_weights": str(TEMPORAL_WEIGHTS)})
                mlflow.log_metrics({kk: v for kk, v in m.items() if kk != "k"})
            rows.append(m)
            models[k] = km
            print(f"   Temporal KMeans k={k}: silhouette={m['silhouette']:.3f}  DB={m['davies_bouldin']:.3f}")
        res = pd.DataFrame(rows)
        best_k = int(res[res["k"] <= 5].sort_values("silhouette").iloc[-1]["k"])  # brief: 3-5 patterns
        mlflow.log_param("best_k", best_k)
    km = models[best_k]
    labels = relabel_by_size(km.labels_)

    d = df.assign(tcluster=labels)
    prof, names = [], {}
    for c, g in d.groupby("tcluster"):
        name = name_temporal_cluster(g)
        names[int(c)] = name
        hours = g["hour"].value_counts(normalize=True)
        prof.append({
            "cluster": int(c), "pattern": name, "crimes": len(g), "share_pct": 100 * len(g) / len(d),
            "peak_hours": ", ".join(f"{h:02d}:00" for h in hours.head(3).index),
            "weekend_pct": 100 * g["is_weekend"].mean(),
            "top_months": ", ".join(pd.to_datetime(g["month"].value_counts().head(3).index.astype(int).astype(str),
                                                   format="%m").strftime("%b")),
            "top_crime_types": ", ".join(t.title() for t in g["primary_type"].value_counts().head(3).index),
            "violent_pct": 100 * g["is_violent"].mean(), "arrest_rate_pct": 100 * g["arrest"].mean(),
        })
    prof = pd.DataFrame(prof)
    # make duplicate names unique (e.g. two "Evening" clusters differing by season)
    dup = prof["pattern"].duplicated(keep=False)
    prof.loc[dup, "pattern"] = prof.loc[dup, "pattern"] + " (" + prof.loc[dup, "top_months"].str[:3] + "-peak)"
    names = dict(zip(prof["cluster"], prof["pattern"]))
    return res, labels, km, prof, names, scaler


def crime_type_profiles(df: pd.DataFrame):
    """Cluster crime types by WHEN they happen (24-h shape + weekend share) -> temporal crime profiles."""
    counts = df["primary_type"].value_counts()
    keep = counts[counts >= 300].index
    d = df[df["primary_type"].isin(keep) & (df["hour"] != 0)]  # drop 00:00 date-only artefacts
    H = pd.crosstab(d["primary_type"], d["hour"], normalize="index")
    H["weekend"] = d.groupby("primary_type")["is_weekend"].mean()
    X = StandardScaler().fit_transform(H.to_numpy())
    best = None
    for k in range(3, 6):
        km = KMeans(n_clusters=k, n_init=20, random_state=RANDOM_STATE).fit(X)
        s = silhouette_score(X, km.labels_)
        if best is None or s > best[0]:
            best = (s, k, km.labels_)
    s, k, lab = best
    H["profile"] = lab
    out = []
    for p, g in H.groupby("profile"):
        shape = g.drop(columns=["weekend", "profile"]).mean()
        peak = int(shape.idxmax())
        night = shape.loc[[20, 21, 22, 23, 1, 2, 3, 4, 5]].sum()
        label = ("Daytime" if 7 <= peak <= 16 else "Evening" if 17 <= peak <= 20 else "Late-night")
        out.append({"profile": int(p), "label": f"{label} crimes (peak {peak:02d}:00)",
                    "crime_types": ", ".join(t.title() for t in g.index), "n_types": len(g),
                    "night_share_pct": 100 * night, "weekend_pct": 100 * g["weekend"].mean(),
                    "hourly_shape": shape.round(4).tolist()})
    return pd.DataFrame(out), {"silhouette": float(s), "k": int(k)}


def peak_danger_times(df: pd.DataFrame) -> dict:
    v = df[(df["is_violent"] == 1) & (df["hour"] != 0)]
    slots = v.groupby(["day_of_week", "hour"]).size().sort_values(ascending=False).head(10)
    all_slots = df[df["hour"] != 0].groupby(["day_of_week", "hour"]).size().sort_values(ascending=False).head(10)
    return {
        "violent_top_slots": [{"day": d, "hour": int(h), "crimes": int(c)} for (d, h), c in slots.items()],
        "all_top_slots": [{"day": d, "hour": int(h), "crimes": int(c)} for (d, h), c in all_slots.items()],
        "violent_share_by_hour": (df.groupby("hour")["is_violent"].mean() * 100).round(2).to_dict(),
    }


# ---------------------------------------------------------------------------------------------- main
def main() -> None:
    ensure_dirs()
    apply_matplotlib_style()
    mlflow.set_tracking_uri(MLFLOW_URI)
    df = pd.read_parquet(FEATURES_PARQUET)
    X = df[GEO_COLS].to_numpy(dtype="float64")
    eval_idx = rng.choice(len(X), EVAL_N, replace=False)
    print(f"Geographic clustering on {len(X):,} crimes")

    mlflow.set_experiment(MLFLOW_EXPERIMENT_GEO)
    km_res, km_best, best_k = run_kmeans(X, eval_idx)
    km_labels = relabel_by_size(km_best.labels_)
    db_res, db_labels, db_info = run_dbscan(X, eval_idx)
    hc_res, hc_labels, hc_info = run_hierarchical(X, eval_idx)
    gmm_m, gmm_labels, gmm = run_gmm(X, eval_idx, best_k)

    all_labels = {"KMeans": km_labels, "DBSCAN": db_labels, "Hierarchical": hc_labels, "GMM": gmm_labels}
    params = {"KMeans": f"k={best_k}", "DBSCAN": f"eps={db_info['eps_km']} km, min_samples={db_info['min_samples']}",
              "Hierarchical": f"Ward, k={hc_info['k']}", "GMM": f"k={best_k}, full covariance"}
    comp = []
    for algo, lab in all_labels.items():
        m = evaluate(X, lab, eval_idx)
        comp.append({"algorithm": algo, "parameters": params[algo], **m})
    comp = pd.DataFrame(comp)
    comp["deployable"] = comp["coverage"] >= MIN_COVERAGE
    best_algo = comp[comp["deployable"]].sort_values("silhouette").iloc[-1]["algorithm"]
    comp["selected"] = comp["algorithm"] == best_algo
    print(comp.round(3).to_string())

    profiles, hulls = [], {}
    for algo, lab in all_labels.items():
        p, h = zone_profiles(df, lab, algo)
        profiles.append(p)
        hulls[algo] = h
    profiles = pd.concat(profiles, ignore_index=True)

    figs = {}
    with mlflow.start_run(run_name="algorithm_comparison"):
        mlflow.set_tag("stage", "comparison")
        for algo, lab in all_labels.items():
            figs[algo] = plot_zones(df, lab, f"{algo} crime zones", f"22_zones_{algo.lower()}")

        # risk map for the selected algorithm
        sel = profiles[profiles["algorithm"] == best_algo]
        risk_of = dict(zip(sel["zone"], sel["risk_level"]))
        sub = rng.choice(len(df), 60_000, replace=False)
        fig, ax = plt.subplots(figsize=(6.5, 8.5))
        lab_sel = all_labels[best_algo][sub]
        for lvl in ["Low", "Medium", "High"]:
            m = np.array([risk_of.get(l) == lvl for l in lab_sel])
            ax.scatter(df["longitude"].to_numpy()[sub][m], df["latitude"].to_numpy()[sub][m], s=1.5,
                       c=RISK_COLORS[lvl], alpha=0.35, label=f"{lvl} risk", rasterized=True)
        for _, r in sel.iterrows():
            ax.annotate(f"Z{r['zone']}", (r["centroid_lon"], r["centroid_lat"]), fontsize=9, weight="bold",
                        ha="center", bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#c2c2c2"))
        ax.set_aspect(1 / np.cos(np.radians(41.85)))
        ax.set_title(f"Risk zones ({best_algo})")
        ax.legend(markerscale=6, loc="lower left")
        for _, r in comp.iterrows():
            mlflow.log_metrics({f"{r['algorithm']}_silhouette": r["silhouette"],
                                f"{r['algorithm']}_davies_bouldin": r["davies_bouldin"],
                                f"{r['algorithm']}_coverage": r["coverage"]})
        mlflow.log_param("selected_algorithm", best_algo)
        figs["risk"] = log_figure(fig, "23_risk_zones")
        comp.to_csv(REPORTS_DIR / "clustering_comparison.csv", index=False)
        mlflow.log_artifact(str(REPORTS_DIR / "clustering_comparison.csv"))

    # ---------------- register the deployable geographic model -------------------------------------
    with mlflow.start_run(run_name=f"production_{best_algo.lower()}_geo"):
        mlflow.set_tags({"algorithm": best_algo, "stage": "production"})
        row = comp[comp["algorithm"] == best_algo].iloc[0]
        mlflow.log_params({"algorithm": best_algo, "parameters": params[best_algo]})
        mlflow.log_metrics({k: float(row[k]) for k in ["silhouette", "davies_bouldin", "calinski_harabasz",
                                                       "coverage", "n_clusters"]})
        model = {"KMeans": km_best, "GMM": gmm, "DBSCAN": db_info["knn"],
                 "Hierarchical": hc_info["nearest_centroid"]}[best_algo]
        mlflow.sklearn.log_model(model, name="geo_hotspot_model",
                                 registered_model_name="PatrolIQ-GeoHotspot",
                                 input_example=X[:5])

    # ---------------- temporal ---------------------------------------------------------------------
    mlflow.set_experiment(MLFLOW_EXPERIMENT_TEMPORAL)
    print("Temporal clustering")
    t_res, t_labels, t_km, t_prof, t_names, t_scaler = run_temporal(df)
    type_prof, type_meta = crime_type_profiles(df)
    peaks = peak_danger_times(df)
    with mlflow.start_run(run_name="production_temporal_kmeans"):
        mlflow.set_tags({"algorithm": "KMeans", "stage": "production"})
        best = t_res.loc[t_res["k"] == t_km.n_clusters].iloc[0]
        mlflow.log_params({"n_clusters": t_km.n_clusters, "features": ",".join(TEMPORAL_COLS),
                           "feature_weights": str(TEMPORAL_WEIGHTS)})
        mlflow.log_metrics({"silhouette": best["silhouette"], "davies_bouldin": best["davies_bouldin"],
                            "crime_type_profile_silhouette": type_meta["silhouette"]})
        t_prof.to_csv(REPORTS_DIR / "temporal_profiles.csv", index=False)
        type_prof.drop(columns="hourly_shape").to_csv(REPORTS_DIR / "crime_type_time_profiles.csv", index=False)
        mlflow.log_artifact(str(REPORTS_DIR / "temporal_profiles.csv"))
        mlflow.log_artifact(str(REPORTS_DIR / "crime_type_time_profiles.csv"))
        fig, ax = plt.subplots(figsize=(11, 4.2))
        hp = pd.crosstab(df["hour"], t_labels)  # crimes per hour, split by pattern
        bottom = np.zeros(24)
        for c in hp.columns:
            ax.bar(hp.index, hp[c], bottom=bottom, color=CATEGORICAL[c], label=t_names[c], width=0.8,
                   edgecolor="white", linewidth=0.6)
            bottom += hp[c].to_numpy()
        ax.set_xticks(range(24))
        ax.set_xlabel("Hour")
        ax.set_ylabel("Crimes")
        ax.set_title("Temporal crime patterns: which pattern each hour's crimes belong to")
        ax.grid(axis="x", visible=False)
        ax.legend(fontsize=8, ncols=3, loc="upper left")
        figs["temporal"] = log_figure(fig, "24_temporal_clusters")
        mlflow.sklearn.log_model(t_km, name="temporal_pattern_model",
                                 registered_model_name="PatrolIQ-TemporalPattern")

    # ---------------- save everything the app and later steps need ----------------------------------
    labels_df = pd.DataFrame({"id": df["id"].to_numpy(), "geo_kmeans": km_labels, "geo_dbscan": db_labels,
                              "geo_hierarchical": hc_labels, "geo_gmm": gmm_labels, "temporal_cluster": t_labels})
    labels_df.to_parquet(PROCESSED_DIR / "cluster_labels.parquet", index=False)
    joblib.dump({"algorithm": best_algo, "model": model, "kmeans": km_best, "features": GEO_COLS,
                 "downtown": DOWNTOWN, "km_per_deg": (KM_PER_DEG_LAT, KM_PER_DEG_LON),
                 "dbscan_eps_km": db_info["eps_km"]}, MODELS_DIR / "geo_hotspot_model.joblib")
    joblib.dump({"model": t_km, "scaler": t_scaler, "weights": TEMPORAL_WEIGHTS, "names": t_names},
                MODELS_DIR / "temporal_model.joblib")
    profiles.to_csv(MODELS_DIR / "zone_profiles.csv", index=False)
    meta = {
        "selected_algorithm": best_algo, "best_k": best_k, "comparison": comp.to_dict("records"),
        "kmeans_search": km_res.to_dict("records"), "dbscan_search": db_res.to_dict("records"),
        "hierarchical_search": hc_res.to_dict("records"), "gmm": gmm_m,
        "hulls": {a: {str(z): pts for z, pts in h.items()} for a, h in hulls.items()},
        "hierarchy_nesting": hc_info["nesting"].to_dict(),
        "temporal_search": t_res.to_dict("records"), "temporal_names": {str(k): v for k, v in t_names.items()},
        "temporal_profiles": t_prof.to_dict("records"), "crime_type_profiles": type_prof.to_dict("records"),
        "crime_type_profile_meta": type_meta, "peak_danger": peaks,
    }
    (MODELS_DIR / "clustering_results.json").write_text(json.dumps(meta, indent=2, default=float), encoding="utf-8")
    write_report(comp, best_algo, profiles, hc_info, t_prof, t_res, type_prof, type_meta, peaks, figs, km_res, db_res)
    print(f"Selected geographic model: {best_algo}")


def write_report(comp, best_algo, profiles, hc_info, t_prof, t_res, type_prof, type_meta, peaks, figs, km_res, db_res):
    sel = profiles[profiles["algorithm"] == best_algo]
    best_sil = comp["silhouette"].max()
    lines = [
        "# PatrolIQ - Clustering Report", "",
        "## Geographic hotspot clustering - algorithm comparison", "",
        "All silhouette scores use the same 20,000-point evaluation sample (DBSCAN: noise points excluded).", "",
        comp.round(3).to_markdown(index=False), "",
        f"**Selected for deployment: {best_algo}** - the highest silhouette among models that place at least "
        f"{int(100 * MIN_COVERAGE)}% of crimes in a zone (a patrol plan cannot ignore half the city).", "",
        f"Best silhouette achieved: **{best_sil:.3f}** (target > 0.5: "
        f"{'met' if best_sil > 0.5 else 'not met'}).", "",
        "### K-Means k search", "", km_res.round(3).to_markdown(index=False), "",
        f"![elbow](figures/20_kmeans_elbow_silhouette.png)", "",
        "### DBSCAN parameter grid (60K sample)", "", db_res.round(3).to_markdown(index=False), "",
        "### Hierarchical: nested regions", "",
        "Rows = the 3 broad regions at the top of the dendrogram, columns = the finer zones they split into "
        "(counts from the 10K linkage sample):", "", hc_info["nesting"].to_markdown(), "",
        "![dendrogram](figures/21_dendrogram.png)", "",
        f"## Zone profiles ({best_algo})", "",
        sel[["zone", "risk_level", "crimes", "area_km2", "crimes_per_km2", "top_crime_types", "arrest_rate_pct",
             "violent_pct", "main_districts"]].round(1).to_markdown(index=False), "",
        f"![risk]({figs['risk']})", "",
        *[f"![{a}]({p})" for a, p in figs.items() if a in ("KMeans", "DBSCAN", "Hierarchical", "GMM")], "",
        "## Temporal pattern clustering", "", t_res.round(3).to_markdown(index=False), "",
        t_prof.round(1).to_markdown(index=False), "", f"![temporal]({figs['temporal']})", "",
        f"### Crime-type temporal profiles (k={type_meta['k']}, silhouette {type_meta['silhouette']:.3f})", "",
        type_prof.drop(columns="hourly_shape").round(1).to_markdown(index=False), "",
        "### Peak danger times - violent crimes (excluding 00:00 date-only records)", "",
        pd.DataFrame(peaks["violent_top_slots"]).to_markdown(index=False),
    ]
    (REPORTS_DIR / "clustering_report.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
