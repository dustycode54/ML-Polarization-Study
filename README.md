# Pennsylvania County Political Polarization

**CMPSC 445 Final Project**

**Live app:** <https://ml-polarization-study-stegwx8anq4w2ffgy64a63.streamlit.app> · **Demo video:** <https://drive.google.com/file/d/1xk8ZXLnhIhzbGxaVIvGFXCKxTneU0x4Y/view> · **Report:** <https://docs.google.com/document/d/1XD-hmKZDNkPDt_A9_Y65hdhS9gUCVs6VcHUAfeFGPa0/edit?usp=sharing> (`docs/final_deliverables/`)

## Summary

Which demographic and economic factors predict how a Pennsylvania county votes, and which counties are outliers? Pennsylvania is a close swing state overall, but most of its 67 counties are not close. This project combines county-level presidential results (2008–2024) with Census ACS, BLS and USDA data. It uses supervised classifiers to predict each county's winner from structural features alone (no past vote history). It uses PCA and K-means to group counties into data-driven "types", and flags counties that vote differently from what their profile predicts. A Streamlit web app lets users explore the map, county profiles and clusters, and adjust inputs to see how the predicted outcome changes.

See [docs/overview.md](docs/overview.md) for the full project design and [docs/implementation/implementation_plan.md](docs/implementation/implementation_plan.md) for the build plan.

## Setup

Requires **Python 3.13**.

```bash
git clone <repo-url>
cd ML-Polarization-Study
python3.13 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env               # then add your Census API key
```

Get a free Census API key at <https://api.census.gov/data/key_signup.html> and set `CENSUS_API_KEY` in `.env`. Never commit `.env`.

## Usage

_Commands will be added as each pipeline stage is built:_

```bash
# 1. Download raw data (Phase 1). Cached in data/raw/; add --force to re-download.
python -m src.data.download_elections   # MIT election returns (needs DATAVERSE_* in .env)
python -m src.data.download_acs         # Census ACS 5-year (needs CENSUS_API_KEY)
python -m src.data.download_bls         # BLS county unemployment
python -m src.data.download_geo         # land area, USDA rural-urban codes, PA county boundaries
# 2. Merge sources + engineer features (Phase 2) -> data/processed/pa_county_year.csv + data_dictionary.md
python -m src.data.build_dataset
# 3. Feature selection (Phase 3): shared pipeline/CV in src/features/preprocess.py
jupyter nbconvert --to notebook --execute --inplace notebooks/02_feature_selection.ipynb
# 4. PCA + K-means county types (Phase 4) -> models/cluster_pipeline.joblib, outputs/county_results.csv
python -m src.analysis.cluster
jupyter nbconvert --to notebook --execute --inplace notebooks/03_pca_clustering.ipynb   # figures + write-up
# 5. Classifiers (Phases 5-6, ~2-3 min) -> models/classifier.joblib, outputs/metrics.json, shap_values.csv, county_results.csv predictions
python -m src.models.train
jupyter nbconvert --to notebook --execute --inplace notebooks/04_classification.ipynb   # comparison + interpretation write-up
# 6. Extra models: SVM + MLP (Phase 6) are trained by the same `python -m src.models.train` run above
jupyter nbconvert --to notebook --execute --inplace notebooks/05_extra_models.ipynb     # capacity / bias-variance write-up
# 7. Change over time (Phase 7) -> outputs/temporal/*.csv and trend/transition figures
python -m src.analysis.temporal
# 8. Clustering method comparison (Phase 8) -> outputs/cluster_comparison/*.csv, dendrogram / k-distance / method figures
python -m src.analysis.cluster_compare
jupyter nbconvert --to notebook --execute --inplace notebooks/06_cluster_comparison.ipynb  # K-means vs Ward vs DBSCAN write-up
# 9. Outlier analysis (Phase 9) -> is_outlier / outlier_reason in county_results.csv, outputs/outliers/*.csv, outlier figures
python -m src.analysis.outliers
jupyter nbconvert --to notebook --execute --inplace notebooks/07_outliers.ipynb       # persistent outliers + report table
pytest                          # run tests (tests/test_app.py runs every app page headlessly)
# 10. Web app (Phase 10): reads models/ and outputs/ only, no retraining
streamlit run app/streamlit_app.py   # opens http://localhost:8501
```

### Web app

Live at <https://ml-polarization-study-stegwx8anq4w2ffgy64a63.streamlit.app> (Streamlit Community Cloud, deployed from `main`).

`app/streamlit_app.py` is the entry point; pages are `app/home.py` (county map) and `app/pages/` (County Profile, What-If Predictor, County Types, Over Time, Model Comparison, About & Method). Shared loaders are in `app/common.py`.

**Deploying to Streamlit Community Cloud:** at [share.streamlit.io](https://share.streamlit.io) choose *Create app* → this repo, branch `main`, main file `app/streamlit_app.py`, and under *Advanced settings* pick Python 3.13. No secrets are needed: the app reads only committed files.

## Repository Layout

```
data/raw/          downloaded source files (git-ignored; regenerate with src/data/ scripts)
data/processed/    merged county-year dataset + data dictionary
notebooks/         EDA, feature selection, experiments
src/data/          download, clean, merge scripts
src/features/      feature engineering, preprocessing pipeline
src/models/        training, tuning, evaluation
src/analysis/      PCA, clustering, temporal, outliers, SHAP
app/               Streamlit app (streamlit_app.py router, home.py map, pages/, common.py)
models/            saved .joblib pipelines
outputs/           results CSVs, metrics, figures
tests/             pytest data/pipeline tests
docs/              overview, requirements, implementation plan, AI-usage log, final deliverables
```

## Team

| Role | Member |
|---|---|
| A: Data & Features | _name_ |
| B: Modeling & Analysis | _name_ |
| C: App, Hosting & Report | _name_ |

## License

MIT. See [LICENSE](LICENSE).
