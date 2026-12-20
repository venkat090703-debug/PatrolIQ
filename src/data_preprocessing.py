"""STEP 1b - Data quality assessment, cleaning, temporal extraction and validation.

Input : data/raw/chicago_crimes_500k.csv          (from src.download_data)
Output: data/processed/crimes_clean.parquet
        reports/data_quality_report.md  +  reports/data_quality.json

Run:  python -m src.data_preprocessing
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.config import (CLEAN_PARQUET, LAT_RANGE, LON_RANGE, RAW_COLUMNS, RAW_CSV, REPORTS_DIR,
                        ensure_dirs)

DTYPES = {
    "id": "Int64", "case_number": "string", "block": "string", "iucr": "string",
    "primary_type": "string", "description": "string", "location_description": "string",
    "beat": "Int64", "district": "Int64", "ward": "Int64", "community_area": "Int64",
    "fbi_code": "string", "x_coordinate": "float64", "y_coordinate": "float64",
    "year": "Int64", "latitude": "float64", "longitude": "float64", "location": "string",
}

# Spelling variants used by CPD over the years -> one canonical label.
TYPE_FIXES = {
    "CRIM SEXUAL ASSAULT": "CRIMINAL SEXUAL ASSAULT",
    "NON - CRIMINAL": "NON-CRIMINAL",
    "NON-CRIMINAL (SUBJECT SPECIFIED)": "NON-CRIMINAL",
}


def load_raw() -> pd.DataFrame:
    df = pd.read_csv(RAW_CSV, dtype=DTYPES, usecols=RAW_COLUMNS, low_memory=False)
    return df


def quality_assessment(df: pd.DataFrame) -> dict:
    """Profile the raw data BEFORE cleaning (this is what the report documents)."""
    n = len(df)
    missing = df.isna().sum()
    lat, lon = df["latitude"], df["longitude"]
    out_of_box = (lat.notna() & ~lat.between(*LAT_RANGE)) | (lon.notna() & ~lon.between(*LON_RANGE))
    parsed = pd.to_datetime(df["date"], errors="coerce")
    return {
        "rows": n,
        "columns": df.shape[1],
        "duplicate_ids": int(df["id"].duplicated().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "missing_by_column": {c: int(v) for c, v in missing.items() if v > 0},
        "missing_pct_by_column": {c: round(100 * v / n, 3) for c, v in missing.items() if v > 0},
        "coords_outside_chicago": int(out_of_box.sum()),
        "unparseable_dates": int(parsed.isna().sum() - df["date"].isna().sum()),
        "date_min": str(parsed.min()),
        "date_max": str(parsed.max()),
        "primary_types": int(df["primary_type"].nunique()),
        "location_descriptions": int(df["location_description"].nunique()),
        "districts": int(df["district"].nunique()),
        "arrest_values": df["arrest"].astype(str).value_counts().to_dict(),
        "midnight_timestamps_pct": round(100 * float((parsed.dt.hour.eq(0) & parsed.dt.minute.eq(0)).mean()), 2),
    }


def _to_bool(s: pd.Series) -> pd.Series:
    return s.astype(str).str.strip().str.lower().map({"true": True, "false": False}).fillna(False).astype(bool)


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    log: dict[str, int] = {"start": len(df)}

    # 1. exact duplicate records (same id) - keep the latest updated version
    df = df.sort_values("updated_on").drop_duplicates("id", keep="last")
    log["after_dedup"] = len(df)

    # 2. dates
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["updated_on"] = pd.to_datetime(df["updated_on"], errors="coerce")
    df = df.dropna(subset=["date"])
    log["after_bad_dates"] = len(df)

    # 3. text standardisation
    for c in ["primary_type", "description", "location_description", "block", "fbi_code", "iucr"]:
        df[c] = df[c].str.strip().str.upper()
    df["primary_type"] = df["primary_type"].replace(TYPE_FIXES)
    df["location_description"] = df["location_description"].fillna("UNKNOWN").replace("", "UNKNOWN")
    # Socrata CSV packs an empty address block before the point: keep only "(lat, lon)"
    df["location"] = df["location"].str.extract(r"(\([-\d.]+, [-\d.]+\))", expand=False)

    # 4. booleans
    df["arrest"] = _to_bool(df["arrest"])
    df["domestic"] = _to_bool(df["domestic"])

    # 5. geography - required for hotspot clustering, so rows without valid coordinates are dropped
    df = df.dropna(subset=["latitude", "longitude"])
    log["after_missing_coords"] = len(df)
    df = df[df["latitude"].between(*LAT_RANGE) & df["longitude"].between(*LON_RANGE)]
    log["after_bbox_filter"] = len(df)

    # 6. administrative codes: fill rare gaps with the most common value inside the same beat
    for col in ["ward", "community_area", "district"]:
        df[col] = df[col].mask(df[col] == 0)  # CPD uses 0 as an "unknown" placeholder
        if df[col].isna().any():
            mode_by_beat = df.groupby("beat")[col].agg(lambda s: s.mode().iloc[0] if s.notna().any() else pd.NA)
            df[col] = df[col].fillna(df["beat"].map(mode_by_beat))
    df = df.dropna(subset=["district", "beat", "ward", "community_area"])
    log["after_admin_fill"] = len(df)

    # 7. coordinates in State-Plane feet: recompute missing ones is not possible - fill from lat/lon fit
    if df["x_coordinate"].isna().any() or (df["x_coordinate"] == 0).any():
        ok = df["x_coordinate"].notna() & (df["x_coordinate"] > 0)
        for target, src in (("x_coordinate", "longitude"), ("y_coordinate", "latitude")):
            coef = np.polyfit(df.loc[ok, src], df.loc[ok, target], 1)
            bad = ~ok
            df.loc[bad, target] = np.polyval(coef, df.loc[bad, src])

    # 8. temporal extraction (brief: hour, day of week, month)
    df["year"] = df["date"].dt.year.astype("int16")
    df["month"] = df["date"].dt.month.astype("int8")
    df["hour"] = df["date"].dt.hour.astype("int8")
    df["day_of_week"] = df["date"].dt.day_name()
    df["day_of_week_num"] = df["date"].dt.day_of_week.astype("int8")  # Monday = 0
    df["date_only"] = df["date"].dt.normalize()

    for col in ["beat", "district", "ward", "community_area"]:
        df[col] = df[col].astype("int32")

    df = df.sort_values("date", ascending=False).reset_index(drop=True)
    log["final"] = len(df)
    return df, log


def validate(df: pd.DataFrame) -> list[str]:
    """Hard validation checks; raise if any fails so a bad file never reaches modelling."""
    checks = {
        "no duplicate ids": df["id"].is_unique,
        "no missing coordinates": df[["latitude", "longitude"]].notna().all().all(),
        "latitude inside Chicago": df["latitude"].between(*LAT_RANGE).all(),
        "longitude inside Chicago": df["longitude"].between(*LON_RANGE).all(),
        "hour in 0-23": df["hour"].between(0, 23).all(),
        "month in 1-12": df["month"].between(1, 12).all(),
        "district in 1-31": df["district"].between(1, 31).all(),
        "ward in 1-50": df["ward"].between(1, 50).all(),
        "community area in 1-77": df["community_area"].between(1, 77).all(),
        "arrest is boolean": df["arrest"].dtype == bool,
        "primary type never blank": df["primary_type"].notna().all(),
    }
    failed = [name for name, ok in checks.items() if not ok]
    if failed:
        raise ValueError(f"Validation failed: {failed}")
    return list(checks)


def write_report(q: dict, log: dict, passed: list[str], df: pd.DataFrame) -> None:
    lines = [
        "# PatrolIQ - Data Quality Report", "",
        f"Source: Chicago Data Portal, *Crimes - 2001 to Present* (ijzp-q8t2), the {q['rows']:,} most recent records "
        f"(ORDER BY date DESC).", "",
        "## Raw data profile", "",
        f"- Rows: **{q['rows']:,}**, columns: **{q['columns']}**",
        f"- Date range: {q['date_min']} -> {q['date_max']}",
        f"- Duplicate ids: {q['duplicate_ids']:,}; fully duplicate rows: {q['duplicate_rows']:,}",
        f"- Coordinates outside the Chicago bounding box: {q['coords_outside_chicago']:,}",
        f"- Distinct crime types: {q['primary_types']}, location descriptions: {q['location_descriptions']}, "
        f"districts: {q['districts']}",
        f"- Records stamped exactly 00:00: {q['midnight_timestamps_pct']}% (date-only reports, e.g. fraud - "
        "this inflates the midnight hour and is called out in the EDA)", "",
        "### Missing values (raw)", "", "| column | missing | % |", "|---|---:|---:|",
    ]
    for c, v in q["missing_by_column"].items():
        lines.append(f"| {c} | {v:,} | {q['missing_pct_by_column'][c]} |")
    lines += [
        "", "## Cleaning steps", "", "| step | rows remaining |", "|---|---:|",
        *[f"| {k.replace('_', ' ')} | {v:,} |" for k, v in log.items()],
        "", "Actions: duplicate ids removed (latest `updated_on` kept); unparseable dates dropped; text upper-cased "
        "and trimmed; legacy crime-type spellings merged (e.g. CRIM SEXUAL ASSAULT -> CRIMINAL SEXUAL ASSAULT); "
        "missing location description -> UNKNOWN; rows without coordinates or outside the city dropped (they "
        "cannot be placed on a map); missing ward / community area / district filled with the most common value "
        "for the same police beat.",
        "", "## Validation checks (all passed)", "", *[f"- [x] {p}" for p in passed],
        "", "## Clean data", "",
        f"- Rows: **{len(df):,}** ({100 * len(df) / q['rows']:.2f}% of raw retained)",
        f"- Date range: {df['date'].min()} -> {df['date'].max()}",
        f"- Crime types after merging spellings: {df['primary_type'].nunique()}",
    ]
    (REPORTS_DIR / "data_quality_report.md").write_text("\n".join(lines), encoding="utf-8")
    (REPORTS_DIR / "data_quality.json").write_text(json.dumps({"raw": q, "cleaning": log}, indent=2, default=str),
                                                   encoding="utf-8")


def main() -> pd.DataFrame:
    ensure_dirs()
    print("Loading raw CSV ...")
    raw = load_raw()
    print(f"  {len(raw):,} rows x {raw.shape[1]} columns")
    q = quality_assessment(raw)
    df, log = clean(raw)
    passed = validate(df)
    df.to_parquet(CLEAN_PARQUET, index=False)
    write_report(q, log, passed, df)
    print("Cleaning log:", log)
    print(f"Saved -> {CLEAN_PARQUET}")
    return df


if __name__ == "__main__":
    main()
