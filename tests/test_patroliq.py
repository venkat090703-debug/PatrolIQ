"""PatrolIQ tests.

python -m pytest tests -q
(app tests need the pipeline outputs in data/app/ and models/)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "app"))

from src.data_preprocessing import clean, validate  # noqa: E402
from src.feature_engineering import MODEL_FEATURES, build_features, location_group, time_period  # noqa: E402


def raw_frame(n: int = 400) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    types = ["THEFT", "BATTERY", "CRIM SEXUAL ASSAULT", "NARCOTICS", "HOMICIDE"]
    return pd.DataFrame({
        "id": pd.array(np.arange(n), dtype="Int64"),
        "case_number": [f"JK{i}" for i in range(n)],
        "date": pd.date_range("2025-01-01", periods=n, freq="7h").strftime("%Y-%m-%dT%H:%M:%S.000"),
        "block": "001XX W TEST ST", "iucr": "0820",
        "primary_type": rng.choice(types, n), "description": "X",
        "location_description": rng.choice(["STREET", "APARTMENT", None], n),
        "arrest": rng.choice(["true", "false"], n), "domestic": rng.choice(["true", "false"], n),
        "beat": pd.array(rng.integers(111, 2535, n), dtype="Int64"),
        "district": pd.array(rng.integers(1, 26, n), dtype="Int64"),
        "ward": pd.array(rng.integers(1, 51, n), dtype="Int64"),
        "community_area": pd.array(rng.integers(1, 78, n), dtype="Int64"),
        "fbi_code": "06", "x_coordinate": 1170000.0, "y_coordinate": 1900000.0,
        "year": pd.array([2025] * n, dtype="Int64"), "updated_on": "2025-06-01T00:00:00.000",
        "latitude": rng.uniform(41.65, 42.0, n), "longitude": rng.uniform(-87.85, -87.55, n),
        "location": '"\n,  \n(41.9, -87.6)"',
    })


def test_clean_and_validate():
    raw = raw_frame()
    raw.loc[0, "latitude"] = np.nan          # dropped: no coordinates
    raw.loc[1, "longitude"] = -80.0          # dropped: outside Chicago
    raw = pd.concat([raw, raw.iloc[[5]]])    # duplicate id
    df, log = clean(raw)
    validate(df)
    assert log["final"] == 398
    assert df["id"].is_unique
    assert "CRIM SEXUAL ASSAULT" not in set(df["primary_type"])
    assert (df["location_description"] != "").all() and df["location_description"].notna().all()
    assert df["arrest"].dtype == bool
    assert df["hour"].between(0, 23).all()


def test_build_features():
    df, _ = clean(raw_frame())
    df, art = build_features(df)
    assert len(MODEL_FEATURES) >= 22
    assert not df[MODEL_FEATURES].isna().any().any()
    assert set(df["season"]) <= {"Winter", "Spring", "Summer", "Fall"}
    assert df.loc[df["primary_type"] == "HOMICIDE", "crime_severity_score"].eq(10).all()
    assert np.allclose(df["hour_sin"] ** 2 + df["hour_cos"] ** 2, 1, atol=1e-5)
    assert (df["is_weekend"] == df["day_of_week_num"].ge(5)).all()


@pytest.mark.parametrize("hour,expected", [(0, "Late Night (0-5)"), (8, "Morning (6-11)"),
                                           (15, "Afternoon (12-17)"), (23, "Evening (18-23)")])
def test_time_period(hour, expected):
    assert time_period(hour) == expected


def test_location_group():
    assert location_group("APARTMENT") == "Residential"
    assert location_group("CTA TRAIN") == "Transit"
    assert location_group("SMALL RETAIL STORE") == "Commercial"
    assert location_group("SOMETHING ODD") == "Other"


# ---------------------------------------------------------------------------- app (needs pipeline outputs)
APP_READY = (ROOT / "data" / "app" / "app_sample.parquet").exists()
PAGES = ["hotspots", "temporal", "patrol", "dimred", "performance"]


@pytest.mark.skipif(not APP_READY, reason="run the pipeline first")
def test_home_launcher():
    """The entry point renders the Home launcher: hero + one navigation card per module, nothing else."""
    from streamlit.testing.v1 import AppTest

    from app_utils import PAGES as APP_PAGES

    at = AppTest.from_file(str(ROOT / "app" / "Home.py"), default_timeout=180).run()
    assert not at.exception, [e.value for e in at.exception]
    html = " ".join(m.value for m in at.markdown)
    assert "SP<span class=\"iq\">D</span>" in html and "<b>D</b>elta" in html
    assert html.count('class="piq-nav"') == len(APP_PAGES) == 5
    for p in APP_PAGES:
        assert p["title"] in html
    # only navigation on Home: no input widgets
    assert not (at.selectbox or at.multiselect or at.toggle or at.number_input or at.slider)


@pytest.mark.parametrize("key", ["blue", "red", "yellow", "green", "pink", "grey"])
@pytest.mark.skipif(not APP_READY, reason="run the pipeline first")
def test_theme_css(key):
    """Every page theme builds valid-looking CSS with both background art layers embedded."""
    from app_utils import _theme_css

    css = _theme_css(key)
    assert css.startswith("<style>") and css.endswith("</style>")
    assert css.count("data:image/svg+xml") == 2


@pytest.mark.skipif(not APP_READY, reason="run the pipeline first")
@pytest.mark.parametrize("page", PAGES)
def test_page_renders(page):
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT / "app" / "views" / f"{page}.py"), default_timeout=120).run()
    assert not at.exception, [e.value for e in at.exception]


@pytest.mark.skipif(not APP_READY, reason="run the pipeline first")
def test_hotspot_filters_and_algorithms():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT / "app" / "views" / "hotspots.py"), default_timeout=120).run()
    for algo in ["KMeans", "DBSCAN", "Hierarchical", "GMM"]:
        at.selectbox[0].set_value(algo).run()
        assert not at.exception, (algo, [e.value for e in at.exception])
    for view in ["Zone", "Density heatmap", "Risk level"]:
        at.selectbox[1].set_value(view).run()
        assert not at.exception
    at.multiselect[0].set_value(["HOMICIDE"]).run()
    assert not at.exception


@pytest.mark.skipif(not APP_READY, reason="run the pipeline first")
def test_patrol_planner_inputs():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT / "app" / "views" / "patrol.py"), default_timeout=120).run()
    at.selectbox[0].set_value("Saturday").run()
    at.selectbox[1].set_value(22).run()
    at.selectbox[3].set_value("Violent crimes only").run()
    at.number_input[0].set_value(7).run()
    assert not at.exception, [e.value for e in at.exception]
    at.number_input[1].set_value(41.70).run()   # far south location
    assert not at.exception


@pytest.mark.skipif(not APP_READY, reason="run the pipeline first")
def test_pattern_explorer_methods():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT / "app" / "views" / "dimred.py"), default_timeout=120).run()
    for method in ["t-SNE", "UMAP", "PCA 2-D", "PCA 3-D"]:
        at.selectbox[0].set_value(method).run()
        assert not at.exception, (method, [e.value for e in at.exception])
    for c in at.selectbox[1].options:
        at.selectbox[1].set_value(c).run()
        assert not at.exception, c
