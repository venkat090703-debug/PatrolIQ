"""Central configuration: paths, column lists and domain constants used by every module."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

RAW_CSV = RAW_DIR / "chicago_crimes_raw.csv"
FULL_CLEAN_CSV = PROCESSED_DIR / "patroliq_cleaned_data.csv"   # all cleaned rows used by the app
CLEAN_PARQUET = PROCESSED_DIR / "crimes_clean.parquet"
FEATURES_PARQUET = PROCESSED_DIR / "crimes_features.parquet"
APP_DATA_DIR = DATA_DIR / "app"            # small files shipped to Streamlit Cloud (committed to git)
APP_SAMPLE_N = 100_000

MLFLOW_URI = f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}"
MLFLOW_EXPERIMENT_GEO = "PatrolIQ-Geographic-Clustering"
MLFLOW_EXPERIMENT_TEMPORAL = "PatrolIQ-Temporal-Clustering"
MLFLOW_EXPERIMENT_DIMRED = "PatrolIQ-Dimensionality-Reduction"

RANDOM_STATE = 42
SAMPLE_SIZE = 600_000   # 500K first download + 100K extension

# ---- Download (Chicago Data Portal, Socrata SODA API) -----------------------------------------
DATASET_URL = "https://data.cityofchicago.org/resource/ijzp-q8t2.csv"
RAW_COLUMNS = [
    "id", "case_number", "date", "block", "iucr", "primary_type", "description",
    "location_description", "arrest", "domestic", "beat", "district", "ward",
    "community_area", "fbi_code", "x_coordinate", "y_coordinate", "year", "updated_on",
    "latitude", "longitude", "location",
]  # the 22 input variables from the brief

# Chicago city bounding box (brief: lat 41.6-42.0, lon -87.9 to -87.5; slightly padded for O'Hare)
LAT_RANGE = (41.60, 42.03)
LON_RANGE = (-87.95, -87.50)

# ---- Crime severity (1 = minor ... 10 = most severe) -------------------------------------------
# Based on harm to persons first, then property / public-order offences (FBI UCR Part I vs Part II).
SEVERITY = {
    "HOMICIDE": 10, "CRIMINAL SEXUAL ASSAULT": 9, "CRIM SEXUAL ASSAULT": 9, "KIDNAPPING": 9,
    "HUMAN TRAFFICKING": 9, "ROBBERY": 8, "ARSON": 8, "BATTERY": 7, "ASSAULT": 6,
    "WEAPONS VIOLATION": 7, "SEX OFFENSE": 7, "OFFENSE INVOLVING CHILDREN": 7,
    "STALKING": 6, "INTIMIDATION": 6, "BURGLARY": 6, "MOTOR VEHICLE THEFT": 5,
    "NARCOTICS": 5, "OTHER NARCOTIC VIOLATION": 5, "THEFT": 4, "CRIMINAL DAMAGE": 4,
    "INTERFERENCE WITH PUBLIC OFFICER": 4, "PROSTITUTION": 3, "CRIMINAL TRESPASS": 3,
    "DECEPTIVE PRACTICE": 3, "PUBLIC PEACE VIOLATION": 3, "CONCEALED CARRY LICENSE VIOLATION": 3,
    "OBSCENITY": 2, "PUBLIC INDECENCY": 2, "LIQUOR LAW VIOLATION": 2, "GAMBLING": 2,
    "OTHER OFFENSE": 2, "NON-CRIMINAL": 1, "NON - CRIMINAL": 1,
    "NON-CRIMINAL (SUBJECT SPECIFIED)": 1, "RITUALISM": 2,
}
DEFAULT_SEVERITY = 3

VIOLENT_TYPES = {
    "HOMICIDE", "CRIMINAL SEXUAL ASSAULT", "CRIM SEXUAL ASSAULT", "KIDNAPPING", "ROBBERY",
    "BATTERY", "ASSAULT", "HUMAN TRAFFICKING", "WEAPONS VIOLATION",
}

SEASONS = {12: "Winter", 1: "Winter", 2: "Winter", 3: "Spring", 4: "Spring", 5: "Spring",
           6: "Summer", 7: "Summer", 8: "Summer", 9: "Fall", 10: "Fall", 11: "Fall"}
DAY_ORDER = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
SEASON_ORDER = ["Winter", "Spring", "Summer", "Fall"]


def ensure_dirs() -> None:
    for d in (RAW_DIR, PROCESSED_DIR, MODELS_DIR, REPORTS_DIR, FIGURES_DIR, APP_DATA_DIR):
        d.mkdir(parents=True, exist_ok=True)
