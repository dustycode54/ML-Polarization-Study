"""Step 2.3: feature engineering on the merged county-year table.

``add_features`` turns the raw counts and medians from Phase 1 into features
that are comparable across counties of very different sizes:

* counts -> percentages of the matching ACS universe (e.g. bachelor's+ / pop 25+)
* skewed size / money measures -> natural logs (``log_pop``, ``log_density``,
  ``log_income``, ``log_home_value``)
* ``pop_change_pct``: % change in population since the previous election's
  ACS release
* ``rucc`` (USDA 1-9, ordinal) and a ``metro`` flag (RUCC 1-3)

Step 2.4 (leakage rule, overview section 3): past vote margins are never in
``FEATURES``. ``temporal_prev_margin`` exists only for the change-over-time
extension (Phase 7) and is listed in ``LEAKY_COLUMNS`` so models can exclude
it explicitly.

``FEATURES`` is the frozen model input list (step 2.7). Every model, the
preprocessing pipeline and the app import it from here.
"""

import numpy as np
import pandas as pd

from src.config import ELECTION_YEARS

# (feature, numerator, denominator) for count -> percentage conversions.
PERCENT_FEATURES = [
    ("pct_bachelors", "bachelors_plus", "pop_25plus"),
    ("pct_white_nh", "white_nh", "race_universe"),
    ("pct_black", "black_nh", "race_universe"),
    ("pct_hispanic", "hispanic", "race_universe"),
    ("pct_poverty", "below_poverty", "poverty_universe"),
    ("pct_owner_occupied", "owner_occupied", "occupied_units"),
    ("pct_foreign_born", "foreign_born", "nativity_universe"),
    ("pct_veterans", "veterans", "civ_pop_18plus"),
    ("pct_manufacturing", "emp_manufacturing", "employed_16plus"),
    ("pct_ag_mining", "emp_ag_mining", "employed_16plus"),
]

# Model input features (frozen in step 2.7, B signed off 2026-12-06;
# see docs/implementation/feature_freeze.md and data/processed/data_dictionary.md).
FEATURES = [
    # education / race / ethnicity
    "pct_bachelors", "pct_white_nh", "pct_black", "pct_hispanic", "pct_foreign_born",
    # age / population
    "median_age", "pct_veterans", "log_pop", "log_density", "pop_change_pct",
    # economy
    "log_income", "pct_poverty", "unemployment_rate", "pct_manufacturing", "pct_ag_mining",
    # housing
    "pct_owner_occupied", "log_home_value",
    # urban-rural
    "rucc",
]
ORDINAL_FEATURES = ["rucc"]

# Redundant per the EDA correlation check (|r| > 0.85, pooled 2008-2024; see
# notebooks/01_eda.ipynb). Kept in FEATURES so Phase 3.3 can compare selection
# methods; REDUCED_FEATURES is the "unsupervised drop" set from 3.3.
#   log_pop        ~ log_density    r = +0.93  (keep density: stronger urban-rural signal)
#   log_home_value ~ log_income     r = +0.89  (keep income: standard economic measure)
#   pct_white_nh   ~ pct_black      r = -0.87, ~ pct_foreign_born r = -0.86
#                  (keep the specific minority shares; white NH is close to their complement)
REDUNDANT_FEATURES = ["log_pop", "log_home_value", "pct_white_nh"]
REDUCED_FEATURES = [f for f in FEATURES if f not in REDUNDANT_FEATURES]
NUMERIC_FEATURES = [f for f in FEATURES if f not in ORDINAL_FEATURES]

# Columns derived from vote results. Never use these as model inputs.
TARGET_COLUMNS = ["dem_votes", "rep_votes", "total_votes", "margin", "winner", "abs_margin"]
LEAKY_COLUMNS = TARGET_COLUMNS + ["temporal_prev_margin"]


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return ``df`` with the engineered columns added.

    Expects one row per (fips, year) with the Phase 1 columns from
    ``pa_acs.csv``, ``pa_unemployment.csv``, ``pa_geo.csv`` and
    ``pa_elections.csv``.
    """
    df = df.sort_values(["fips", "year"]).copy()

    for name, part, whole in PERCENT_FEATURES:
        df[name] = df[part] / df[whole] * 100

    df["density"] = df["population"] / df["land_area_sqmi"]
    df["log_pop"] = np.log(df["population"])
    df["log_density"] = np.log(df["density"])
    # Dollar measures use constant 2024 dollars so years are comparable.
    df["log_income"] = np.log(df["median_hh_income_2024usd"])
    df["log_home_value"] = np.log(df["median_home_value_2024usd"])

    df["pop_change_pct"] = _pop_change_pct(df)

    df["metro"] = (df["rucc"] <= 3).astype(int)

    # Phase 7 only (not a model feature): the county's margin in the previous
    # election in the data. Missing for 2008.
    df["temporal_prev_margin"] = df.groupby("fips")["margin"].shift(1)

    return df.sort_values(["year", "fips"]).reset_index(drop=True)


def _pop_change_pct(df: pd.DataFrame) -> pd.Series:
    """% population change since the previous election year's ACS release.

    2008 is the first year in the data, so it has no previous row. It is
    imputed with the county's own 2008->2012 value (ACS 2009 -> 2012), on the
    assumption that a county's growth trend is persistent. This is
    documented in the data dictionary.
    """
    years = df["year"].unique()
    assert sorted(years) == ELECTION_YEARS, years
    change = df.groupby("fips")["population"].pct_change() * 100
    next_change = change.groupby(df["fips"]).shift(-1)
    return change.fillna(next_change.where(df["year"] == ELECTION_YEARS[0]))
