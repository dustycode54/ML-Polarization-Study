"""Steps 2.1 and 2.5: merge the Phase 1 sources and write the modeling dataset.

Inputs (written by the Phase 1 download scripts):
    data/processed/pa_elections.csv     MIT election returns
    data/processed/pa_acs.csv           Census ACS 5-year
    data/processed/pa_unemployment.csv  BLS LAUS
    data/processed/pa_geo.csv           Census Gazetteer + USDA RUCC

Every source has one row per (fips, year). They are inner-joined on
``fips`` (5-digit zero-padded string) and ``year`` with one-to-one validation,
and the join must keep all 335 rows. Features are added by
``src.features.build_features.add_features``.

Outputs (hand-off contracts in docs/implementation/implementation_plan.md):
    data/processed/pa_county_year.csv
    data/processed/data_dictionary.md   (generated from ``COLUMNS`` below)

Usage:
    python -m src.data.build_dataset
"""

import pandas as pd

from src.config import DATA_PROCESSED, ELECTION_YEARS, N_COUNTIES
from src.features.build_features import FEATURES, add_features

SOURCES = ["pa_elections", "pa_acs", "pa_unemployment", "pa_geo"]
OUT_FILE = DATA_PROCESSED / "pa_county_year.csv"
DICT_FILE = DATA_PROCESSED / "data_dictionary.md"

ACS = "Census ACS 5-year"
ELEC = "MIT Election Lab"

# Output columns, in order: name -> (description, source, ACS table / code, units, transform).
COLUMNS = {
    # identifiers
    "fips": ("County FIPS code (state 42 + 3-digit county)", "Census", "", "5-char string", "zero-padded"),
    "county": ("County name", ELEC, "", "text", ""),
    "year": ("Presidential election year", "", "", "year", ""),
    "acs_year": ("ACS 5-year release matched to the election (2008 uses 2009, the first county-level release)", ACS, "", "year", ""),
    "rucc_edition": ("USDA RUCC edition used (2013 for 2008-2016, 2023 for 2020-2024)", "USDA ERS", "", "year", ""),
    # features
    "pct_bachelors": ("Adults 25+ with a bachelor's degree or higher", ACS, "B15002 (bachelor's, master's, professional, doctorate; male + female) / B15002_001", "%", "count / universe x 100"),
    "pct_white_nh": ("White alone, not Hispanic", ACS, "B03002 white alone not Hispanic / B03002_001", "%", "count / universe x 100"),
    "pct_black": ("Black alone, not Hispanic", ACS, "B03002 Black alone not Hispanic / B03002_001", "%", "count / universe x 100"),
    "pct_hispanic": ("Hispanic or Latino (any race)", ACS, "B03002 Hispanic or Latino / B03002_001", "%", "count / universe x 100"),
    "pct_foreign_born": ("Foreign-born population", ACS, "B05002 foreign born / B05002_001", "%", "count / universe x 100"),
    "median_age": ("Median age", ACS, "B01002_001", "years", "none"),
    "pct_veterans": ("Veterans among the civilian population 18+", ACS, "B21001 veteran leaf rows by sex and age / B21001_001", "%", "count / universe x 100"),
    "log_pop": ("Total population", ACS, "B01003_001", "ln(people)", "natural log"),
    "log_density": ("Population per square mile of land", "ACS + Census Gazetteer 2024", "B01003_001 / ALAND_SQMI", "ln(people / sq mi)", "natural log"),
    "pop_change_pct": ("Population change since the previous election's ACS release (2008: imputed with the county's own 2008->2012 change, since no earlier release exists; the 2009->2012 interval is 3 years, later ones 4)", ACS, "B01003_001", "%", "(pop_t / pop_prev - 1) x 100"),
    "log_income": ("Median household income in constant 2024 dollars", ACS + " + BLS CPI-U", "B19013_001", "ln(2024 USD)", "CPI-U adjusted, natural log"),
    "pct_poverty": ("Population below the poverty line", ACS, "B17001_002 / B17001_001", "%", "count / universe x 100"),
    "unemployment_rate": ("Annual average unemployment rate in the election year", "BLS LAUS", "LAUCN<fips>0000000004 / ...06", "%", "unemployed / labor force x 100, annual average of monthly NSA"),
    "pct_manufacturing": ("Civilian employed 16+ working in manufacturing", ACS, "C24030 manufacturing (male + female) / C24030_001", "%", "count / universe x 100"),
    "pct_ag_mining": ("Civilian employed 16+ in agriculture, forestry, fishing, hunting and mining", ACS, "C24030 ag/mining (male + female) / C24030_001", "%", "count / universe x 100"),
    "pct_owner_occupied": ("Occupied housing units that are owner-occupied", ACS, "B25003_002 / B25003_001", "%", "count / universe x 100"),
    "log_home_value": ("Median value of owner-occupied homes in constant 2024 dollars", ACS + " + BLS CPI-U", "B25077_001", "ln(2024 USD)", "CPI-U adjusted, natural log"),
    "rucc": ("Rural-Urban Continuum Code: 1 = metro 1M+ ... 9 = completely rural, not metro-adjacent", "USDA ERS", "RUCC_2013 / RUCC_2023", "ordinal 1-9", "none"),
    # reference (not model inputs)
    "metro": ("Metro county flag (RUCC 1-3). Redundant with rucc; for display and grouping", "USDA ERS", "", "0/1", "rucc <= 3"),
    "population": ("Total population (unlogged, for display)", ACS, "B01003_001", "people", "none"),
    "density": ("Population per square mile (unlogged, for display)", "ACS + Census Gazetteer 2024", "", "people / sq mi", "none"),
    "median_hh_income_2024usd": ("Median household income (unlogged, for display)", ACS + " + BLS CPI-U", "B19013_001", "2024 USD", "CPI-U adjusted"),
    "median_home_value_2024usd": ("Median home value (unlogged, for display)", ACS + " + BLS CPI-U", "B25077_001", "2024 USD", "CPI-U adjusted"),
    # Phase 7 only: leaks the outcome, never a model input
    "temporal_prev_margin": ("**Not a model feature (leakage).** Margin in the previous election in the data; for the change-over-time extension only. Missing for 2008", ELEC, "", "pct points", "margin shifted by one election"),
    # targets
    "dem_votes": ("Democratic presidential votes", ELEC, "", "votes", "sum of vote modes"),
    "rep_votes": ("Republican presidential votes", ELEC, "", "votes", "sum of vote modes"),
    "total_votes": ("All presidential votes, including third parties", ELEC, "", "votes", "sum of vote modes"),
    "margin": ("Two-party margin, R% - D% (positive = Republican)", ELEC, "", "pct points", "(R - D) / (R + D) x 100"),
    "winner": ("Two-party winner (classification target)", ELEC, "", "R / D", "sign of margin"),
    "abs_margin": ("Absolute two-party margin", ELEC, "", "pct points", "|margin|"),
}


def load_sources() -> pd.DataFrame:
    """Inner-join every Phase 1 table on (fips, year)."""
    merged = None
    for name in SOURCES:
        path = DATA_PROCESSED / f"{name}.csv"
        if not path.exists():
            raise SystemExit(f"Missing {path}; run the Phase 1 download scripts first (see README)")
        df = pd.read_csv(path, dtype={"fips": str})
        df["fips"] = df["fips"].str.zfill(5)
        assert not df.duplicated(["fips", "year"]).any(), f"duplicate (fips, year) in {name}"
        merged = df if merged is None else merged.merge(df, on=["fips", "year"], how="inner", validate="one_to_one")
    expected = N_COUNTIES * len(ELECTION_YEARS)
    assert len(merged) == expected, f"merge kept {len(merged)} of {expected} rows; FIPS or years disagree between sources"
    return merged


def build() -> pd.DataFrame:
    df = add_features(load_sources())
    missing = [c for c in COLUMNS if c not in df.columns]
    assert not missing, missing
    assert set(FEATURES) <= set(COLUMNS)
    out = df[list(COLUMNS)]
    return out.round(4)


def write_dictionary(df: pd.DataFrame) -> None:
    lines = [
        "# Data Dictionary: `pa_county_year.csv`",
        "",
        "Generated by `python -m src.data.build_dataset` (`COLUMNS` in `src/data/build_dataset.py`). Do not edit by hand.",
        "",
        f"One row per Pennsylvania county per presidential election year: {df['fips'].nunique()} counties x "
        f"{df['year'].nunique()} years ({', '.join(map(str, sorted(df['year'].unique())))}) = {len(df)} rows. "
        "Raw source files and download dates are in [`data/raw/SOURCES.md`](../raw/SOURCES.md).",
        "",
        "**Model features** are the columns in `FEATURES` (`src/features/build_features.py`). "
        "**Reference** columns are for display only. `temporal_prev_margin` and the **target** columns must never be model inputs (leakage rule).",
        "",
        "Notes:",
        "",
        "- **ACS alignment:** each election uses the 5-year release ending that year. 2008 uses the 2009 release (2005-2009), the first with county-level 5-year data.",
        "- **Education** uses table B15002 in every year because B15003 does not exist before the 2012 release.",
        "- **Dollars** are converted from each release's final-year dollars to 2024 dollars with the BLS CPI-U annual average (`CPI_U_ANNUAL` in `src/config.py`).",
        "- **Land area** uses the 2024 Gazetteer for every year; PA county boundaries did not change 2008-2024.",
        "- **Missing values:** none in features or targets. The one imputation is `pop_change_pct` for 2008 (see below).",
        "",
        "| Column | Role | Description | Source | ACS table / code | Units | Transform |",
        "|---|---|---|---|---|---|---|",
    ]
    for col, (desc, source, code, units, transform) in COLUMNS.items():
        if col in FEATURES:
            role = "feature"
        elif col in ("dem_votes", "rep_votes", "total_votes", "margin", "winner", "abs_margin"):
            role = "target"
        elif col == "temporal_prev_margin":
            role = "temporal only"
        elif col in ("fips", "county", "year", "acs_year", "rucc_edition"):
            role = "id"
        else:
            role = "reference"
        lines.append(f"| `{col}` | {role} | {desc} | {source} | {code} | {units} | {transform} |")
    DICT_FILE.write_text("\n".join(lines) + "\n")


def main() -> None:
    out = build()
    out.to_csv(OUT_FILE, index=False)
    write_dictionary(out)
    print(f"Wrote {OUT_FILE} ({len(out)} rows, {out.shape[1]} columns, {len(FEATURES)} features)")
    print(f"Wrote {DICT_FILE}")
    print(out.groupby("year")["winner"].value_counts().unstack().to_string())


if __name__ == "__main__":
    main()
