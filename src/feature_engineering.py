"""STEP 3 - Feature engineering.

Creates temporal, geographic and crime-type features, encodes categoricals and normalises
coordinates. The resulting numeric feature matrix (MODEL_FEATURES) feeds PCA / t-SNE / UMAP.

Input : data/processed/crimes_clean.parquet
Output: data/processed/crimes_features.parquet, models/feature_artifacts.joblib

Run:  python -m src.feature_engineering
"""
from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from src.config import (CLEAN_PARQUET, DEFAULT_SEVERITY, FEATURES_PARQUET, MODELS_DIR, RANDOM_STATE,
                        SEASONS, SEVERITY, VIOLENT_TYPES, ensure_dirs)

# Chicago downtown (the Loop, State & Madison) - reference point for distance features
DOWNTOWN = (41.8819, -87.6278)
KM_PER_DEG_LAT = 110.57
KM_PER_DEG_LON = 111.32 * np.cos(np.radians(DOWNTOWN[0]))  # ~83 km at Chicago's latitude
GRID_DEG = 0.01   # coordinate binning: ~1.1 km x 0.83 km cells

TOP_LOCATIONS = 20

LOCATION_GROUPS = [  # first matching keyword wins
    ("Residential", ["RESIDENCE", "APARTMENT", "HOUSE", "PORCH", "YARD", "GARAGE", "CHA ", "NURSING", "DRIVEWAY"]),
    ("Street / Outdoor", ["STREET", "SIDEWALK", "ALLEY", "PARKING", "PARK", "VACANT", "HIGHWAY", "LAKEFRONT",
                          "BRIDGE", "GAS STATION", "CAR WASH", "VEHICLE"]),
    ("Transit", ["CTA", "TRAIN", "BUS", "TAXI", "AIRPORT", "RAILROAD", "TRANSPORTATION", "RIDE SHARE"]),
    ("Commercial", ["STORE", "RESTAURANT", "BAR", "TAVERN", "SHOP", "BANK", "HOTEL", "MOTEL", "OFFICE",
                    "COMMERCIAL", "RETAIL", "MALL", "WAREHOUSE", "CURRENCY", "PAWN", "BUSINESS", "THEATER",
                    "BARBER", "CLEANING", "DEALERSHIP", "APPLIANCE", "LIQUOR", "ATM", "CREDIT UNION"]),
    ("Public / Institutional", ["SCHOOL", "COLLEGE", "UNIVERSITY", "HOSPITAL", "GOVERNMENT", "POLICE", "CHURCH",
                                "LIBRARY", "JAIL", "FIRE STATION", "FEDERAL", "MEDICAL", "DAY CARE", "SPORTS",
                                "ATHLETIC", "POOL"]),
]

TIME_PERIODS = [(0, 5, "Late Night (0-5)"), (6, 11, "Morning (6-11)"),
                (12, 17, "Afternoon (12-17)"), (18, 23, "Evening (18-23)")]
TIME_PERIOD_ORDER = [p[2] for p in TIME_PERIODS]

# Numeric features used for dimensionality reduction (24 features, grouped for importance roll-ups)
FEATURE_GROUPS = {
    "time": ["hour", "hour_sin", "hour_cos", "day_of_week_num", "dow_sin", "dow_cos", "month", "month_sin",
             "month_cos", "is_weekend", "is_night"],
    "location": ["latitude", "longitude", "dist_downtown_km", "district", "community_area", "ward",
                 "cell_crime_log", "district_cluster", "location_group_code"],
    "crime type": ["crime_severity_score", "is_violent", "primary_type_freq", "domestic", "arrest"],
}
MODEL_FEATURES = [f for group in FEATURE_GROUPS.values() for f in group]


def location_group(desc: str) -> str:
    d = f"{desc} "
    for name, keys in LOCATION_GROUPS:
        if any(k in d for k in keys):
            return name
    return "Other"


def time_period(hour: int) -> str:
    for lo, hi, name in TIME_PERIODS:
        if lo <= hour <= hi:
            return name
    return TIME_PERIOD_ORDER[0]


def add_temporal(df: pd.DataFrame) -> pd.DataFrame:
    df["season"] = df["month"].map(SEASONS)
    df["is_weekend"] = df["day_of_week_num"].ge(5).astype("int8")
    df["is_night"] = ((df["hour"] >= 20) | (df["hour"] <= 5)).astype("int8")
    df["time_period"] = df["hour"].map({h: time_period(h) for h in range(24)})
    df["is_rush_hour"] = df["hour"].isin([7, 8, 9, 16, 17, 18]).astype("int8")
    # cyclical encodings: 23:00 and 00:00 are neighbours, December and January are neighbours
    for col, period in (("hour", 24), ("day_of_week_num", 7), ("month", 12)):
        name = {"day_of_week_num": "dow"}.get(col, col)
        df[f"{name}_sin"] = np.sin(2 * np.pi * df[col] / period).astype("float32")
        df[f"{name}_cos"] = np.cos(2 * np.pi * df[col] / period).astype("float32")
    return df


def add_geographic(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    # local planar coordinates in km (Euclidean distance == real distance, needed for K-Means/DBSCAN)
    df["x_km"] = ((df["longitude"] - DOWNTOWN[1]) * KM_PER_DEG_LON).astype("float32")
    df["y_km"] = ((df["latitude"] - DOWNTOWN[0]) * KM_PER_DEG_LAT).astype("float32")
    df["dist_downtown_km"] = np.hypot(df["x_km"], df["y_km"]).astype("float32")

    # coordinate binning -> grid cells and their crime density
    df["lat_bin"] = (np.floor(df["latitude"] / GRID_DEG) * GRID_DEG).round(3)
    df["lon_bin"] = (np.floor(df["longitude"] / GRID_DEG) * GRID_DEG).round(3)
    df["grid_cell"] = df["lat_bin"].astype(str) + "_" + df["lon_bin"].astype(str)
    df["cell_crime_count"] = df.groupby("grid_cell")["id"].transform("size").astype("int32")
    df["cell_crime_log"] = np.log1p(df["cell_crime_count"]).astype("float32")

    # beat / district level context
    df["beat_crime_count"] = df.groupby("beat")["id"].transform("size").astype("int32")
    df["beat_arrest_rate"] = df.groupby("beat")["arrest"].transform("mean").astype("float32")

    # district clustering: group the 22 police districts by their crime-type mix
    mix = pd.crosstab(df["district"], df["primary_type"], normalize="index")
    km = KMeans(n_clusters=4, n_init=20, random_state=RANDOM_STATE).fit(StandardScaler().fit_transform(mix))
    district_cluster = dict(zip(mix.index, km.labels_))
    df["district_cluster"] = df["district"].map(district_cluster).astype("int8")

    # normalised coordinates for distance-based calculations
    coord_scaler = StandardScaler().fit(df[["latitude", "longitude"]])
    df[["lat_scaled", "lon_scaled"]] = coord_scaler.transform(df[["latitude", "longitude"]]).astype("float32")
    return df, {"coord_scaler": coord_scaler, "district_cluster": district_cluster}


def add_crime_features(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    df["crime_severity_score"] = df["primary_type"].map(SEVERITY).fillna(DEFAULT_SEVERITY).astype("int8")
    df["is_violent"] = df["primary_type"].isin(VIOLENT_TYPES).astype("int8")
    df["arrest"] = df["arrest"].astype("int8")
    df["domestic"] = df["domestic"].astype("int8")

    # categorical encoding
    type_freq = df["primary_type"].value_counts(normalize=True)
    df["primary_type_freq"] = df["primary_type"].map(type_freq).astype("float32")
    type_codes = {t: i for i, t in enumerate(sorted(df["primary_type"].unique()))}
    df["primary_type_code"] = df["primary_type"].map(type_codes).astype("int16")

    top_locs = df["location_description"].value_counts().head(TOP_LOCATIONS).index
    df["location_top"] = df["location_description"].where(df["location_description"].isin(top_locs), "OTHER")
    loc_codes = {t: i for i, t in enumerate(sorted(df["location_top"].unique()))}
    df["location_code"] = df["location_top"].map(loc_codes).astype("int16")
    df["location_group"] = df["location_description"].map(
        {d: location_group(d) for d in df["location_description"].unique()})
    group_codes = {g: i for i, g in enumerate([g for g, _ in LOCATION_GROUPS] + ["Other"])}
    df["location_group_code"] = df["location_group"].map(group_codes).astype("int8")
    fbi_codes = {t: i for i, t in enumerate(sorted(df["fbi_code"].dropna().unique()))}
    df["fbi_code_code"] = df["fbi_code"].map(fbi_codes).fillna(-1).astype("int16")
    return df, {"type_codes": type_codes, "type_freq": type_freq.to_dict(), "location_codes": loc_codes,
                "location_group_codes": group_codes, "fbi_codes": fbi_codes}


def build_features(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    df = add_temporal(df)
    df, geo_art = add_geographic(df)
    df, crime_art = add_crime_features(df)
    artifacts = {**geo_art, **crime_art, "model_features": MODEL_FEATURES, "feature_groups": FEATURE_GROUPS,
                 "downtown": DOWNTOWN, "km_per_deg": (KM_PER_DEG_LAT, KM_PER_DEG_LON)}
    return df, artifacts


def main() -> pd.DataFrame:
    ensure_dirs()
    df = pd.read_parquet(CLEAN_PARQUET)
    df, artifacts = build_features(df)
    df.to_parquet(FEATURES_PARQUET, index=False)
    joblib.dump(artifacts, MODELS_DIR / "feature_artifacts.joblib")
    print(f"{len(df):,} rows, {df.shape[1]} columns; {len(MODEL_FEATURES)} numeric model features")
    print(f"Saved -> {FEATURES_PARQUET}")
    return df


if __name__ == "__main__":
    main()
