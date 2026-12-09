"""Shared loaders, labels and chart helpers for the Streamlit app.

Every page imports from here, so file paths, colors and feature labels live in
one place. Models are loaded once per server with ``st.cache_resource``; CSVs
and JSON once per session with ``st.cache_data``.

The app only *reads* the pipeline outputs (hand-off contracts in
``docs/implementation/implementation_plan.md``). It never retrains anything,
so it starts in a couple of seconds on Streamlit Community Cloud.
"""

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# The repo root must be importable: ``cluster_pipeline.joblib`` pickles the
# custom ``YearAligner`` from ``src``, and the feature lists live in ``src``.
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import DATA_PROCESSED, ELECTION_YEARS, FIGURES_DIR, MODELS_DIR, OUTPUTS_DIR  # noqa: E402
from src.features.preprocess import MODEL_FEATURES  # noqa: E402

LATEST_YEAR = ELECTION_YEARS[-1]
# Erie is one of the closest counties, so the what-if sliders flip it easily.
DEFAULT_COUNTY = "Erie"

# --- Colors -----------------------------------------------------------------
# Party colors are semantic (the US convention), not a categorical palette.
PARTY = {"R": "#d6453d", "D": "#2f6fd0"}
PARTY_NAME = {"R": "Republican", "D": "Democratic"}
NEUTRAL = "#d4d4d4"
# Diverging margin scale: D blue -> neutral gray at 0 -> R red.
MARGIN_SCALE = [[0.0, "#1f4f99"], [0.3, "#6f9be0"], [0.5, "#e6e6e6"], [0.7, "#e88a84"], [1.0, "#a52a24"]]
# Cluster ids 0/1/2 always get the same hue (identity follows the entity).
# These are slots 1-3 of the validated reference palette, the largest set that
# stays colorblind-safe on scatter plots and maps where every pair can touch.
CLUSTER_COLORS = {
    "Rural & small-town": "#00a88f",
    "Suburban & exurban": "#f47230",
    "Urban & metro core": "#6a4ce2",
}
# Categorical series (counties, models) on line charts: no pure red or blue,
# so a series is never mistaken for a party.
SERIES_COLORS = ["#257de0", "#f47230", "#00b894", "#6a4ce2", "#ee7fac", "#008a17", "#f2a600", "#7f7f7f"]
OUTLIER_COLORS = {"Outlier": "#e0a100", "Not flagged": NEUTRAL}

# --- Feature labels ---------------------------------------------------------
# Plain-language label and unit for every model feature. The model sees the
# logged columns; the app shows the natural units next to them.
FEATURE_LABELS = {
    "pct_bachelors": "Bachelor's degree or higher (%)",
    "pct_black": "Black, non-Hispanic (%)",
    "pct_hispanic": "Hispanic or Latino (%)",
    "pct_foreign_born": "Foreign-born (%)",
    "median_age": "Median age (years)",
    "pct_veterans": "Veterans, adults 18+ (%)",
    "log_density": "Population density (per sq mi)",
    "pop_change_pct": "Population change since last election (%)",
    "log_income": "Median household income (2024 $)",
    "pct_poverty": "Below poverty line (%)",
    "unemployment_rate": "Unemployment rate (%)",
    "pct_manufacturing": "Jobs in manufacturing (%)",
    "pct_ag_mining": "Jobs in agriculture & mining (%)",
    "pct_owner_occupied": "Owner-occupied homes (%)",
    "rucc": "Rural-urban code (1 = big metro, 9 = rural)",
    # In FEATURES (clustering) but not in the classifier:
    "pct_white_nh": "White, non-Hispanic (%)",
    "log_pop": "Population",
    "log_home_value": "Median home value (2024 $)",
}
# Logged features shown in natural units: model column -> display column.
NATURAL_UNITS = {"log_density": "density", "log_income": "median_hh_income_2024usd"}


def feature_label(feature: str) -> str:
    return FEATURE_LABELS.get(feature, feature)


# --- Loaders ----------------------------------------------------------------
@st.cache_resource
def load_classifier():
    """Final classifier pipeline (preprocessing + logistic regression)."""
    return joblib.load(MODELS_DIR / "classifier.joblib")


@st.cache_resource
def load_cluster_pipeline():
    return joblib.load(MODELS_DIR / "cluster_pipeline.joblib")


def _read(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype={"fips": str})


@st.cache_data
def load_dataset() -> pd.DataFrame:
    """``pa_county_year.csv``: features + election results, one row per county-year."""
    return _read(DATA_PROCESSED / "pa_county_year.csv")


@st.cache_data
def load_results() -> pd.DataFrame:
    """``county_results.csv`` joined with the actual margin and vote totals."""
    res = _read(OUTPUTS_DIR / "county_results.csv")
    ds = load_dataset()[["fips", "year", "margin", "dem_votes", "rep_votes", "total_votes", "population"]]
    res = res.merge(ds, on=["fips", "year"], how="left", validate="one_to_one")
    res["outlier_reason"] = res["outlier_reason"].fillna("")
    res["outlier_label"] = np.where(res["is_outlier"] == 1, "Outlier", "Not flagged")
    return res


@st.cache_data
def load_shap() -> pd.DataFrame:
    return _read(OUTPUTS_DIR / "shap_values.csv")


@st.cache_data
def load_metrics() -> dict:
    return json.loads((OUTPUTS_DIR / "metrics.json").read_text())


@st.cache_data
def load_geojson() -> dict:
    return json.loads((DATA_PROCESSED / "pa_counties.geojson").read_text())


@st.cache_data
def load_csv(relative: str) -> pd.DataFrame:
    """Any CSV under ``outputs/`` (path relative to that folder)."""
    return _read(OUTPUTS_DIR / relative)


def figure_path(name: str) -> Path:
    return FIGURES_DIR / name


@st.cache_data
def county_options() -> pd.DataFrame:
    """fips + county name, sorted by name (for dropdowns)."""
    return load_dataset()[["fips", "county"]].drop_duplicates().sort_values("county").reset_index(drop=True)


def county_select(label: str = "County", key: str = "county_pick") -> tuple[str, str]:
    """A county dropdown that remembers the last county picked on any page.

    Returns ``(fips, county)``. The choice is kept in ``st.session_state["fips"]``
    (not the widget key, which Streamlit clears when the page changes), so a
    county clicked on the home map opens on the profile and what-if pages.
    """
    opts = county_options()
    names = opts["county"].tolist()
    current = st.session_state.get("fips")
    default = names.index(opts.set_index("fips").loc[current, "county"]) if current in set(opts["fips"]) else names.index(DEFAULT_COUNTY)
    name = st.selectbox(label, names, index=default, key=key)
    fips = opts.loc[opts["county"] == name, "fips"].iloc[0]
    st.session_state["fips"] = fips
    return fips, name


def year_select(label: str = "Election", key: str = "year_pick", default: int = LATEST_YEAR) -> int:
    year = st.segmented_control(label, ELECTION_YEARS, default=default, required=True, key=key)
    return int(year)


# --- Model helpers ----------------------------------------------------------
@st.cache_data
def scaled_feature_means() -> np.ndarray:
    """Mean of each preprocessed feature over the training data (SHAP background)."""
    clf = load_classifier()
    return np.asarray(clf[:-1].transform(load_dataset()[MODEL_FEATURES])).mean(axis=0)


def explain(features: pd.DataFrame) -> tuple[float, pd.Series, float]:
    """P(R), per-feature contributions and the base value for one row of features.

    The final model is logistic regression, so its exact SHAP values are
    ``coef * (z - mean z)`` on the scaled features, in log-odds of R. This
    matches ``outputs/shap_values.csv`` to 1e-5 and lets the what-if page
    recompute the explanation live as sliders move.
    """
    clf = load_classifier()
    z = np.asarray(clf[:-1].transform(features[MODEL_FEATURES]))[0]
    coef = clf[-1].coef_[0]
    means = scaled_feature_means()
    contrib = pd.Series(coef * (z - means), index=MODEL_FEATURES)
    base = float(clf[-1].intercept_[0] + coef @ means)
    p_rep = float(clf.predict_proba(features[MODEL_FEATURES])[0, 1])
    return p_rep, contrib, base


def contribution_chart(contrib: pd.Series, title: str, top: int = 10) -> go.Figure:
    """Horizontal bar chart of SHAP contributions, largest |value| on top."""
    top_idx = contrib.abs().sort_values(ascending=False).index[:top][::-1]
    vals = contrib[top_idx]
    colors = [PARTY["R"] if v > 0 else PARTY["D"] for v in vals]
    fig = go.Figure(go.Bar(
        x=vals, y=[feature_label(f) for f in top_idx], orientation="h",
        marker=dict(color=colors, line=dict(width=0), cornerradius=4),
        hovertemplate="%{y}<br>%{x:+.2f} log-odds<extra></extra>",
    ))
    fig.add_vline(x=0, line_width=1, line_color="#888888")
    fig.update_layout(
        title=dict(text=title, font=dict(size=15)), height=60 + 32 * len(vals),
        margin=dict(l=10, r=10, t=50, b=40), bargap=0.35,
        xaxis=dict(title="log-odds   (← D · R →)", zeroline=False, gridcolor="rgba(128,128,128,0.2)"),
    )
    return fig


def fmt_margin(m: float) -> str:
    """Two-party margin as "R+12.3" / "D+4.0"."""
    if pd.isna(m):
        return "n/a"
    return f"R+{m:.1f}" if m >= 0 else f"D+{-m:.1f}"


def page_header(title: str, intro: str) -> None:
    st.title(title)
    st.caption(intro)
