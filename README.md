# PatrolIQ - Smart Safety Analytics Platform

**App: SPD - States Patrol Delta**

[![Open the live app](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://venkat090703-debug-patroliq-apphome-ejorfr.streamlit.app/)
**Live app:** https://venkat090703-debug-patroliq-apphome-ejorfr.streamlit.app/

Unsupervised machine learning on the **600,000 most recent Chicago crime records** (596,033 after cleaning) to find crime hotspots,
time-based crime patterns and the factors that drive them - delivered as a multi-page Streamlit app with
full MLflow experiment tracking.

| | |
|---|---|
| **Data** | Chicago Data Portal - *Crimes 2001 to Present* (`ijzp-q8t2`), 600K most recent records (Jun 2024 - Dec 2026), 22 variables |
| **Clustering** | K-Means, DBSCAN, Hierarchical (Ward), Gaussian Mixture on location; K-Means on time |
| **Dimensionality reduction** | PCA (25 engineered features), t-SNE, UMAP |
| **Tracking** | MLflow (SQLite backend) - every run logged, best models in the Model Registry |
| **App** | **SPD - States Patrol Delta**. Streamlit (6 pages, one colour theme each): Home launcher, Crime Hotspots, Temporal Patterns, Patrol Planner, Pattern Explorer, Model Performance |
| **Deployment** | Streamlit Community Cloud from GitHub; Docker + docker-compose (bonus) |

## Quick start

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt

python -m src.run_pipeline          # download -> clean -> features -> EDA -> clustering -> PCA/t-SNE/UMAP -> export
streamlit run app/Home.py           # http://localhost:8501
mlflow ui --backend-store-uri sqlite:///mlflow.db    # http://localhost:5000
python -m pytest tests -q
```

The app only needs `data/app/`, `models/` and `reports/figures/`, which are committed - so it runs on
Streamlit Cloud without re-running the pipeline.

The full cleaned dataset behind the app - every crime with its features, zone, risk level, temporal pattern
and PCA coordinates - is saved as `data/processed/patroliq_cleaned_data.csv` (596,033 rows x 46 columns,
232 MB; kept out of git because of its size).

## Project structure

```
PatrolIQ/
├── src/
│   ├── config.py                    paths, severity scores, constants
│   ├── download_data.py             STEP 1a  SODA API download (600K rows, keyset-paged; --more N to extend)
│   ├── data_preprocessing.py        STEP 1b  quality report, cleaning, validation
│   ├── eda.py                       STEP 2   13 charts + written insights
│   ├── feature_engineering.py       STEP 3   temporal / geographic / crime features, encodings
│   ├── clustering.py                STEP 4   geographic + temporal clustering, MLflow, registry
│   ├── dimensionality_reduction.py  STEP 5   PCA, t-SNE, UMAP, MLflow, registry
│   ├── export_app_data.py           STEP 6   small app files + MLflow snapshot + full cleaned CSV
│   ├── run_pipeline.py              runs all steps
│   └── viz_style.py                 one colour system for every chart
├── app/                             STEP 7   Streamlit app "SPD" (Home.py, app_utils.py, theme.py, assets/, views/)
├── data/app/                        files the app reads (committed)
├── models/                          joblib models, zone profiles, results JSON
├── reports/                         data quality, EDA, clustering, dimensionality-reduction reports + figures
├── tests/test_patroliq.py           22 tests: unit + every app page and theme rendered headlessly
├── Dockerfile, docker-compose.yml   container deployment (bonus)
└── requirements.txt / requirements-dev.txt
```
