"""STEP 6 - Package what the Streamlit app needs into small files (data/app/), and export MLflow runs.

Streamlit Cloud has ~1 GB RAM and no MLflow server, so the app reads:
  * app_sample.parquet   - 100K random crimes with features, zone labels and PCA coordinates (maps)
  * temporal_agg.parquet - FULL-data counts by crime type x hour x weekday x month (temporal charts)
  * daily_counts.parquet - FULL-data counts per day x crime type (trend chart)
  * zone_hour.parquet    - FULL-data counts per zone x hour x weekday (patrol planner)
  * embeddings.parquet   - t-SNE / UMAP coordinates
  * summary.json         - KPIs computed on all crimes
  * mlflow_runs.csv, mlflow_registry.json - snapshot of the tracking server + model registry
Also writes data/processed/patroliq_cleaned_data.csv: ALL cleaned crimes with features, zone / risk labels,
temporal pattern and PCA coordinates (too large for GitHub - kept locally).

Run:  python -m src.export_app_data
"""
from __future__ import annotations

import json
import shutil

import joblib
import mlflow
import pandas as pd
from mlflow.tracking import MlflowClient

from src.config import (APP_DATA_DIR, APP_SAMPLE_N, FEATURES_PARQUET, FULL_CLEAN_CSV, MLFLOW_URI, MODELS_DIR, PROCESSED_DIR, REPORTS_DIR,
                        RANDOM_STATE, ensure_dirs)

SAMPLE_COLS = [
    "id", "date", "primary_type", "description", "location_description", "location_group", "block", "arrest",
    "domestic", "beat", "district", "ward", "community_area", "latitude", "longitude", "hour", "day_of_week",
    "day_of_week_num", "month", "season", "is_weekend", "time_period", "crime_severity_score", "is_violent",
    "geo_kmeans", "geo_dbscan", "geo_hierarchical", "geo_gmm", "temporal_cluster", "PC1", "PC2", "PC3",
]


def export_mlflow() -> None:
    mlflow.set_tracking_uri(MLFLOW_URI)
    client = MlflowClient()
    exps = [e for e in client.search_experiments() if e.name.startswith("PatrolIQ")]
    runs = mlflow.search_runs(experiment_ids=[e.experiment_id for e in exps], max_results=5000)
    names = {e.experiment_id: e.name for e in exps}
    runs["experiment"] = runs["experiment_id"].map(names)
    keep = ["experiment", "tags.mlflow.runName", "tags.algorithm", "tags.stage", "start_time", "status"]
    keep += [c for c in runs.columns if c.startswith(("params.", "metrics."))]
    runs = runs[keep].rename(columns={"tags.mlflow.runName": "run_name", "tags.algorithm": "algorithm",
                                      "tags.stage": "stage"})
    runs.to_csv(APP_DATA_DIR / "mlflow_runs.csv", index=False)

    registry = []
    for rm in client.search_registered_models():
        for v in client.search_model_versions(f"name='{rm.name}'"):
            registry.append({"name": rm.name, "version": int(v.version), "run_id": v.run_id,
                             "status": v.status, "created": pd.to_datetime(v.creation_timestamp, unit="ms").isoformat()})
    (APP_DATA_DIR / "mlflow_registry.json").write_text(json.dumps(registry, indent=2), encoding="utf-8")
    print(f"MLflow export: {len(runs)} runs, {len(registry)} registered model versions")


CSV_COLS = [
    # cleaned source columns
    "id", "case_number", "date", "block", "iucr", "primary_type", "description", "location_description", "arrest",
    "domestic", "beat", "district", "ward", "community_area", "fbi_code", "x_coordinate", "y_coordinate", "year",
    "updated_on", "latitude", "longitude", "location",
    # engineered features shown in the app
    "hour", "day_of_week", "month", "season", "is_weekend", "is_night", "time_period", "crime_severity_score",
    "is_violent", "location_group", "dist_downtown_km", "grid_cell", "district_cluster",
    # model outputs
    "geo_kmeans", "geo_dbscan", "geo_hierarchical", "geo_gmm", "zone", "zone_risk_level", "temporal_cluster",
    "temporal_pattern", "PC1", "PC2", "PC3",
]


def export_full_csv(df: pd.DataFrame, zone_col: str, algo: str) -> None:
    """Every cleaned crime with the features, zone / risk labels and PCA coordinates the app is built on."""
    prof = pd.read_csv(MODELS_DIR / "zone_profiles.csv").query("algorithm == @algo")
    names = json.loads((MODELS_DIR / "clustering_results.json").read_text(encoding="utf-8"))["temporal_names"]
    out = df.assign(zone=df[zone_col],
                    zone_risk_level=df[zone_col].map(dict(zip(prof["zone"], prof["risk_level"]))),
                    temporal_pattern=df["temporal_cluster"].astype(str).map(names))[CSV_COLS]
    out.sort_values("date", ascending=False).to_csv(FULL_CLEAN_CSV, index=False, float_format="%.6f")
    print(f"Full cleaned data: {len(out):,} rows x {out.shape[1]} columns -> {FULL_CLEAN_CSV} "
          f"({FULL_CLEAN_CSV.stat().st_size / 1e6:.0f} MB)")


def main() -> None:
    ensure_dirs()
    df = pd.read_parquet(FEATURES_PARQUET)
    df = df.merge(pd.read_parquet(PROCESSED_DIR / "cluster_labels.parquet"), on="id")
    df = df.merge(pd.read_parquet(PROCESSED_DIR / "pca_coords.parquet"), on="id")
    geo = joblib.load(MODELS_DIR / "geo_hotspot_model.joblib")
    zone_col = {"KMeans": "geo_kmeans", "DBSCAN": "geo_dbscan", "Hierarchical": "geo_hierarchical",
                "GMM": "geo_gmm"}[geo["algorithm"]]

    sample = df.sample(APP_SAMPLE_N, random_state=RANDOM_STATE)[SAMPLE_COLS].copy()
    for c in ["primary_type", "description", "location_description", "location_group", "day_of_week", "season",
              "time_period"]:
        sample[c] = sample[c].astype("category")
    for c in ["latitude", "longitude"]:
        sample[c] = sample[c].astype("float32")
    sample.to_parquet(APP_DATA_DIR / "app_sample.parquet", index=False)

    agg = (df.groupby(["primary_type", "hour", "day_of_week_num", "month"], observed=True)
             .agg(crimes=("id", "size"), arrests=("arrest", "sum"), violent=("is_violent", "sum"),
                  domestic=("domestic", "sum"))
             .reset_index())
    agg.to_parquet(APP_DATA_DIR / "temporal_agg.parquet", index=False)

    daily = df.groupby(["date_only", "primary_type"]).size().rename("crimes").reset_index()
    daily.to_parquet(APP_DATA_DIR / "daily_counts.parquet", index=False)

    zh = (df.groupby([zone_col, "hour", "day_of_week_num", "primary_type"])
            .agg(crimes=("id", "size"), violent=("is_violent", "sum")).reset_index()
            .rename(columns={zone_col: "zone"}))
    zh.to_parquet(APP_DATA_DIR / "zone_hour.parquet", index=False)

    shutil.copy(PROCESSED_DIR / "embeddings.parquet", APP_DATA_DIR / "embeddings.parquet")

    summary = {
        "raw_rows": int(json.loads((REPORTS_DIR / "data_quality.json").read_text(encoding="utf-8"))["raw"]["rows"]),
        "total_crimes": int(len(df)), "date_min": str(df["date"].min()), "date_max": str(df["date"].max()),
        "n_days": int(df["date_only"].nunique()), "crime_types": int(df["primary_type"].nunique()),
        "districts": int(df["district"].nunique()), "beats": int(df["beat"].nunique()),
        "community_areas": int(df["community_area"].nunique()),
        "arrest_rate": float(df["arrest"].mean()), "domestic_rate": float(df["domestic"].mean()),
        "violent_rate": float(df["is_violent"].mean()), "app_sample_size": APP_SAMPLE_N,
        "zone_algorithm": geo["algorithm"], "zone_column": zone_col,
        "top_types": df["primary_type"].value_counts().head(10).to_dict(),
    }
    (APP_DATA_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    export_full_csv(df, zone_col, geo["algorithm"])
    export_mlflow()
    for f in sorted(APP_DATA_DIR.iterdir()):
        print(f"  {f.name:28s} {f.stat().st_size / 1e6:6.2f} MB")


if __name__ == "__main__":
    main()
